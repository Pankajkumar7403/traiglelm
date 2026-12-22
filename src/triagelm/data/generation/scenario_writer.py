"""The scenario set: every job's situations and labels in one recorded file (T2.1d2, ADR-0012).

`python -m triagelm.data.generation.scenario_writer` runs the jobs that have no record yet. It never
reruns a recorded job, not even one that kept nothing: only the whole set can be made again.
"""

from __future__ import annotations

import argparse
import inspect
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from triagelm.config import (
    ScenarioConfig,
    TeacherConfig,
    load_scenario_config,
    load_teacher_config,
)
from triagelm.data import scenarios as scenario_rules
from triagelm.data.code_version import CodeVersion, GitError, read_code_version
from triagelm.data.files import replace_atomically
from triagelm.data.generation import scenario_drafting, scenario_prompts
from triagelm.data.generation.drafting import EMPTY_REPLY_NUDGE
from triagelm.data.generation.manifest import (
    CallRecord,
    ManifestError,
    call_record,
    recipe_sha256,
    sha256_text,
)
from triagelm.data.generation.scenario_drafting import write_job
from triagelm.data.generation.scenario_prompts import JOBS, Job, label_prompt, propose_messages
from triagelm.data.kb_checks import REAL_NAMES
from triagelm.data.scenarios import Scenario
from triagelm.inference.client import ChatClient, ChatClientError, Transport, urllib_transport

logger = logging.getLogger(__name__)

KEPT = Path("data/scenarios.json")


class JobRecord(CallRecord):
    """One job's kept scenarios and how they were made."""

    sha256: str  # of the scenarios, so an edited or removed one is noticed
    scenarios: tuple[Scenario, ...]


class ScenarioSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobs: dict[str, JobRecord] = Field(default_factory=dict)

    def scenarios(self) -> tuple[Scenario, ...]:
        return tuple(s for record in self.jobs.values() for s in record.scenarios)


class _Run(NamedTuple):
    out: Path
    config: TeacherConfig
    settings: ScenarioConfig
    version: CodeVersion
    recipe: str
    jobs: tuple[Job, ...]
    done: ScenarioSet


def _digest(scenarios: Sequence[Scenario]) -> str:
    return sha256_text(*(s.model_dump_json() for s in scenarios))


def load_scenario_set(path: Path) -> ScenarioSet:
    """The recorded set, or an empty one if there is no file. Raises `ManifestError`."""
    if not path.exists():
        return ScenarioSet()
    try:
        done = ScenarioSet.model_validate_json(path.read_bytes())
    except ValidationError as err:
        # Without the input: errors must not put situations in a log (ADR-0011).
        kinds = sorted({e["type"] for e in err.errors(include_input=False)})
        raise ManifestError(f"{path}: not a scenario set ({', '.join(kinds)})") from None
    edited = sorted(job for job, r in done.jobs.items() if _digest(r.scenarios) != r.sha256)
    if edited:
        raise ManifestError(f"{path}: scenarios of {edited} do not match their record")
    return done


def _recipe(config: TeacherConfig, settings: ScenarioConfig) -> str:
    """Everything that shapes the set: code, settings, and prompts with the schemas' definitions."""
    code = [
        inspect.getsource(module)
        for module in (scenario_drafting, scenario_prompts, scenario_rules)
    ]
    prompts = [m.content for job in JOBS for m in propose_messages(job, settings.proposals)]
    shared = (settings.model_dump_json(), label_prompt(), EMPTY_REPLY_NUDGE, REAL_NAMES.pattern)
    return recipe_sha256(config, (*code, *shared, *prompts))


def _todo(run: _Run) -> list[Job]:
    if any(record.recipe_sha256 != run.recipe for record in run.done.jobs.values()):
        raise ManifestError(
            f"{run.out}: prompts, checks, settings or teacher changed; move the file away to make "
            "the whole set again"
        )
    # Jobs run in order, so a gap means a record was removed to have that job run again. Removing
    # the last ones can't be told from an interrupted run.
    done = len(run.done.jobs)
    if list(run.done.jobs) != [job.id for job in run.jobs[:done]]:
        raise ManifestError(
            f"{run.out}: a job's record is missing; move the file away to start over"
        )
    return list(run.jobs[done:])


def _run_jobs(run: _Run, client: ChatClient, todo: Sequence[Job]) -> None:
    """Run each job and save it at once, so a rerun resumes after the last finished one."""
    for job in todo:
        taken = [s.situation for s in run.done.scenarios()]
        result = write_job(client, job, taken, run.settings, run.config.max_drafts)
        made = call_record(run.config, run.version, run.recipe, result.completions, result.drafts)
        record = run.done.jobs[job.id] = JobRecord(
            **made.model_dump(), sha256=_digest(result.scenarios), scenarios=result.scenarios
        )
        run.out.parent.mkdir(parents=True, exist_ok=True)
        replace_atomically(run.out, run.done.model_dump_json(indent=2) + "\n")
        logger.info(
            "%s: kept %d of %d (%d replies, %s prompt + %s completion tokens)",
            job.id,
            len(result.scenarios),
            run.settings.keep,
            result.drafts,
            record.prompt_tokens,
            record.completion_tokens,
        )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Have the teacher propose labelled situations.")
    parser.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    parser.add_argument("--settings", type=Path, default=Path("configs/scenarios.yaml"))
    parser.add_argument("--out", type=Path, default=KEPT)
    parser.add_argument(
        "--trial",
        nargs="+",
        metavar="JOB",
        choices=[job.id for job in JOBS],
        help="only these jobs",
    )
    args = parser.parse_args(argv)
    if args.trial and args.out.resolve() == KEPT.resolve():
        parser.error("a trial needs its own --out, so it never becomes the kept set")
    return args


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: Transport = urllib_transport,
    env: Mapping[str, str] = os.environ,
    repo: Path = Path(),
) -> int:
    """Run the missing jobs. Exit status 1 if any job in the set kept nothing."""
    args = _parse_args(argv)
    try:
        config = load_teacher_config(args.config)
        settings = load_scenario_config(args.settings)
        run = _Run(
            out=args.out,
            config=config,
            settings=settings,
            version=read_code_version(repo),  # fail before spending, not after
            recipe=_recipe(config, settings),
            jobs=tuple(job for job in JOBS if not args.trial or job.id in args.trial),
            done=load_scenario_set(args.out),
        )
        client = ChatClient(config, env=env, transport=transport)
        todo = _todo(run)
    except (OSError, ValueError, yaml.YAMLError, ChatClientError, GitError) as err:
        raise SystemExit(f"error: {err}") from err
    try:
        _run_jobs(run, client, todo)
    except ChatClientError as err:
        raise SystemExit(f"error: {err}; finished jobs are kept, rerun to continue") from err
    empty = [job for job, record in run.done.jobs.items() if not record.scenarios]
    if empty:
        logger.error("jobs that kept nothing: %s", ", ".join(empty))
    return 1 if empty else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
