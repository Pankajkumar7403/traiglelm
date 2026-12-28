"""The training messages: every planned message the teacher wrote, in one recorded file (T2.1d3).

`python -m triagelm.data.generation.message_writer` plans messages from both scenario files and runs
the batches that have no record yet. A recorded batch is never rerun, not even for the messages it
is missing: only the whole set can be made again (ADR-0012).
"""

from __future__ import annotations

import argparse
import inspect
import logging
import os
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field

from triagelm.config import (
    MessageConfig,
    TeacherConfig,
    load_message_config,
    load_message_plan_config,
    load_teacher_config,
)
from triagelm.data import kb_checks, message_checks, message_plan, scenarios
from triagelm.data import text as text_rules
from triagelm.data.code_version import CodeVersion, GitError, read_code_version
from triagelm.data.files import replace_atomically
from triagelm.data.generation import message_drafting, message_prompts, replies
from triagelm.data.generation.manifest import (
    CallRecord,
    ManifestError,
    call_record,
    load_recorded,
    models_sha256,
    recipe_sha256,
    unfinished,
)
from triagelm.data.generation.message_drafting import write_batch
from triagelm.data.generation.message_prompts import (
    CHECK_PROMPT,
    LABEL_PROMPT,
    WRITE_PROMPT,
    Policies,
)
from triagelm.data.generation.scenario_writer import load_scenario_set
from triagelm.data.message_plan import MessageSpec, plan_messages
from triagelm.data.messages import GeneratedMessage
from triagelm.data.scenarios import Scenario, load_human_scenarios
from triagelm.data.text import normalise_text
from triagelm.inference.client import ChatClient, ChatClientError, Transport, urllib_transport
from triagelm.retrieval.kb import load_kb_docs
from triagelm.schemas import TRAINABLE_PROVENANCE, Intent, PolicySnippet

logger = logging.getLogger(__name__)

KEPT = Path("data/messages.json")


class BatchRecord(CallRecord):
    """One batch's messages, how they were made and what was refused on the way."""

    sha256: str  # of the messages, so an edited or removed one is noticed
    missing: tuple[str, ...]  # planned ids that failed every attempt
    rejected: dict[str, int]  # "<intent>: <kind of problem>" over every attempt
    messages: tuple[GeneratedMessage, ...]


class MessageSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batches: dict[str, BatchRecord] = Field(default_factory=dict)

    def messages(self) -> tuple[GeneratedMessage, ...]:
        return tuple(m for record in self.batches.values() for m in record.messages)


class _Run(NamedTuple):
    out: Path
    config: TeacherConfig
    version: CodeVersion
    recipe: str
    batches: dict[str, tuple[MessageSpec, ...]]
    policies: Policies
    done: MessageSet


def load_message_set(path: Path) -> MessageSet:
    """The recorded set, or an empty one if there is no file. Raises `ManifestError`."""
    done = load_recorded(path, MessageSet, "message set")
    edited = sorted(b for b, r in done.batches.items() if models_sha256(r.messages) != r.sha256)
    if edited:
        raise ManifestError(f"{path}: messages of {edited} do not match their record")
    return done


def _policies(kb_dir: Path) -> Policies:
    """The KB docs by intent. Replies are training targets, so every doc must be trainable."""
    by_intent: dict[Intent, list[PolicySnippet]] = {}
    for doc in load_kb_docs(kb_dir):
        if doc.provenance not in TRAINABLE_PROVENANCE:
            raise ManifestError(f"{kb_dir}: {doc.id} is {doc.provenance}, not trainable (ADR-0005)")
        text = f"{doc.title}\n\n{doc.body}"
        snippet = PolicySnippet(doc_id=doc.id, text=text, provenance=doc.provenance)
        for intent in doc.intents:
            by_intent.setdefault(intent, []).append(snippet)
    return by_intent


def _recipe(
    config: TeacherConfig, batches: Mapping[str, Sequence[MessageSpec]], kb: Policies
) -> str:
    """Everything that shapes the set. The specs carry the scenarios, plan settings and count."""
    modules = (
        message_checks, message_drafting, message_plan, message_prompts, replies, kb_checks,
        scenarios, text_rules,
    )  # fmt: skip
    code = [inspect.getsource(part) for part in (*modules, _run_batches)]
    # The prompts as sent: they include definitions from the schemas.
    prompts = (WRITE_PROMPT, LABEL_PROMPT, CHECK_PROMPT)
    specs = [f"{b}: {spec.model_dump_json()}" for b, group in batches.items() for spec in group]
    docs = [f"{i.value}: {d.model_dump_json()}" for i, group in kb.items() for d in group]
    return recipe_sha256(config, (*code, *prompts, *specs, *docs))


def _batches(
    planned: Sequence[Scenario], args: argparse.Namespace, settings: MessageConfig
) -> dict[str, tuple[MessageSpec, ...]]:
    """The plan in shuffled batches. In plan order, intents would follow the taxonomy's order, and
    the blind label could be guessed from a message's place."""
    if args.intents:
        planned = [s for s in planned if s.intent.value in args.intents]
    count = args.trial if args.trial is not None else settings.count
    plan = load_message_plan_config(args.plan)
    specs = list(plan_messages(planned, count, plan))
    random.Random(f"{plan.seed}:batches").shuffle(specs)
    size = settings.batch_size
    return {
        f"batch-{i // size:04d}": tuple(specs[i : i + size]) for i in range(0, len(specs), size)
    }


def _run_batches(run: _Run, client: ChatClient, todo: Sequence[str]) -> None:
    """Run each batch and save it at once, so a rerun resumes after the last finished one.

    Stops after a batch that kept nothing: the next ones would likely be paid for in vain too.
    """
    for batch in todo:
        specs = run.batches[batch]
        taken = {normalise_text(m.message.text) for m in run.done.messages()}
        result = write_batch(client, specs, run.policies, taken, run.config.max_drafts)
        made = call_record(run.config, run.version, run.recipe, result.completions, result.drafts)
        written = {m.message.id for m in result.messages}
        record = run.done.batches[batch] = BatchRecord(
            **made.model_dump(),
            sha256=models_sha256(result.messages),
            missing=tuple(spec.id for spec in specs if spec.id not in written),
            rejected=result.rejected,
            messages=result.messages,
        )
        run.out.parent.mkdir(parents=True, exist_ok=True)
        replace_atomically(run.out, run.done.model_dump_json(indent=2) + "\n")
        logger.info(
            "%s: kept %d of %d (%d attempts, %s prompt + %s completion tokens)",
            batch,
            len(written),
            len(specs),
            result.drafts,
            record.prompt_tokens,
            record.completion_tokens,
        )
        if not result.messages:
            logger.error(
                "%s kept nothing, so the run stops. Move the file away and start over if the "
                "teacher or a setting failed; a rerun goes on without this batch's messages",
                batch,
            )
            return


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Have the teacher write the planned messages.")
    parser.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    parser.add_argument("--settings", type=Path, default=Path("configs/messages.yaml"))
    parser.add_argument("--plan", type=Path, default=Path("configs/message_plan.yaml"))
    parser.add_argument("--scenarios", type=Path, default=Path("data/scenarios.json"))
    parser.add_argument("--human", type=Path, default=Path("data/scenarios_human.json"))
    parser.add_argument("--kb", type=Path, default=Path("data/kb_v1"))
    parser.add_argument("--out", type=Path, default=KEPT)
    parser.add_argument("--trial", type=int, metavar="COUNT", help="plan only this many messages")
    parser.add_argument(
        "--intents", nargs="+", choices=[i.value for i in Intent], help="only these (trial)"
    )
    args = parser.parse_args(argv)
    if args.trial is not None and args.trial < 1:
        parser.error("--trial must be at least 1")
    if args.intents and args.trial is None:
        parser.error("--intents is for trials: give --trial too")
    if args.trial is not None and args.out.resolve() == KEPT.resolve():
        parser.error("a trial needs its own --out, so it never becomes the kept set")
    return args


def _prepare(args: argparse.Namespace, repo: Path) -> _Run:
    config = load_teacher_config(args.config)
    teacher_set = load_scenario_set(args.scenarios).scenarios()
    planned = (*teacher_set, *load_human_scenarios(args.human))
    batches = _batches(planned, args, load_message_config(args.settings))
    policies = _policies(args.kb)
    return _Run(
        out=args.out,
        config=config,
        version=read_code_version(repo),  # fail before spending, not after
        recipe=_recipe(config, batches, policies),
        batches=batches,
        policies=policies,
        done=load_message_set(args.out),
    )


def _gaps(run: _Run) -> list[str]:
    """Planned intents and escalation reasons that no kept message has."""
    specs = {spec.id: spec for group in run.batches.values() for spec in group}
    kept = {m.message.id for m in run.done.messages()}

    def covered(ids: set[str]) -> set[str]:
        found = [specs[i].scenario for i in ids]
        return {s.intent.value for s in found} | {f"reason {s.reason}" for s in found if s.reason}

    return sorted(covered(set(specs)) - covered(kept))


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: Transport = urllib_transport,
    env: Mapping[str, str] = os.environ,
    repo: Path = Path(),
) -> int:
    """Run the missing batches. Exit status 1 if some didn't run or an intent or reason has none."""
    args = _parse_args(argv)
    try:
        run = _prepare(args, repo)
        client = ChatClient(run.config, env=env, transport=transport)
        todo = unfinished(run.out, run.recipe, run.done.batches, list(run.batches))
    except (OSError, ValueError, yaml.YAMLError, ChatClientError, GitError) as err:
        raise SystemExit(f"error: {err}") from err
    try:
        _run_batches(run, client, todo)
    except ChatClientError as err:
        raise SystemExit(f"error: {err}; finished batches are kept, rerun to continue") from err
    gaps = _gaps(run)
    if gaps:
        logger.error("no message was kept for: %s", ", ".join(gaps))
    return 1 if gaps or len(run.done.batches) < len(run.batches) else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
