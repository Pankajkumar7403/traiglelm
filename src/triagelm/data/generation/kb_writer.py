"""KB v1: the open-weight teacher writes each policy doc from its facts (T2.1c, ADR-0005/0011).

`python -m triagelm.data.generation.kb_writer` writes the docs that are missing. It never
deletes or replaces one: if inputs or docs changed, the whole set must be written again.
"""

from __future__ import annotations

import argparse
import inspect
import logging
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import yaml

from triagelm.config import TeacherConfig, load_teacher_config
from triagelm.data import kb_checks
from triagelm.data.code_version import CodeVersion, GitError, read_code_version
from triagelm.data.files import replace_atomically
from triagelm.data.generation import drafting
from triagelm.data.generation.drafting import Result, write_doc
from triagelm.data.generation.manifest import (
    MANIFEST,
    DocRecord,
    KBManifest,
    ManifestError,
    file_sha256,
    load_manifest,
    recipe_sha256,
    save_manifest,
    sha256_text,
)
from triagelm.data.kb_facts import DocFacts, load_kb_facts
from triagelm.inference.client import ChatClient, ChatClientError, Transport, urllib_transport
from triagelm.retrieval.kb import load_kb_docs

logger = logging.getLogger(__name__)

_START_OVER = "move the directory away to write the whole set again"


class _Job(NamedTuple):
    out: Path
    config: TeacherConfig
    version: CodeVersion
    recipe: str
    references: tuple[str, ...]
    manifest: KBManifest


def _acceptance_code() -> tuple[str, ...]:
    """Source of the prompts and checks: any edit to them changes the recipe (ADR-0011)."""
    return tuple(inspect.getsource(module) for module in (drafting, kb_checks))


def _doc_path(out: Path, facts: DocFacts) -> Path:
    return out / facts.domain / f"{facts.id}.md"


def _save(path: Path, facts: DocFacts, title: str, body: str) -> None:
    meta = {
        "id": facts.id,
        "title": title.strip(),
        "intents": [i.value for i in facts.intents],
        "effective_date": facts.effective_date,
        "provenance": "open_weight",
    }
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_atomically(path, f"---\n{front}---\n{body.strip()}\n")


def _tokens(result: Result) -> tuple[int | None, int | None]:
    """Prompt and completion tokens over every call; None if the server omitted any."""
    usages = [c.call.usage for c in result.completions]
    known = [u for u in usages if u is not None]
    if len(known) != len(usages):
        return None, None
    return sum(u.prompt_tokens for u in known), sum(u.completion_tokens for u in known)


def _record(job: _Job, facts: DocFacts, result: Result) -> DocRecord:
    calls = [c.call for c in result.completions]
    prompt_tokens, completion_tokens = _tokens(result)
    return DocRecord(
        sha256=file_sha256(_doc_path(job.out, facts)),
        recipe_sha256=job.recipe,
        model=job.config.model,
        served_models=tuple(sorted({c.served_model for c in calls if c.served_model})),
        system_fingerprints=tuple(
            sorted({c.system_fingerprint for c in calls if c.system_fingerprint})
        ),
        weights=job.config.weights,
        licence=job.config.licence,
        base_url=job.config.base_url,
        decoding=job.config.decoding,
        git_sha=job.version.git_sha,
        git_dirty=job.version.dirty,
        drafts=result.drafts,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        written_at=datetime.now(UTC),
    )


def _missing(job: _Job, facts: Sequence[DocFacts]) -> list[DocFacts]:
    """The docs still to write, after checking that every existing one is exactly as recorded.

    Refusing (not rewriting) changed or removed docs stops anyone resampling one doc until it
    reads well, which would be selection (ADR-0011).
    """
    recorded = {_doc_path(job.out, f): job.manifest.docs.get(f.id) for f in facts}
    known = {path: record for path, record in recorded.items() if record is not None}
    if any(record.recipe_sha256 != job.recipe for record in known.values()):
        raise ManifestError(f"{job.out}: facts, prompts, checks or teacher changed; {_START_OVER}")
    on_disk = set(job.out.rglob("*.md"))
    changed = {p for p, r in known.items() if p not in on_disk or file_sha256(p) != r.sha256}
    odd = sorted(str(p) for p in changed | (on_disk - known.keys()))
    if odd or len(known) != len(job.manifest.docs):
        raise ManifestError(f"{job.out}: docs do not match {MANIFEST} {odd}; {_START_OVER}")
    return [f for f in facts if _doc_path(job.out, f) not in known]


def _write_all(job: _Job, client: ChatClient, todo: Sequence[DocFacts]) -> list[str]:
    """Write each doc, saving its record at once; return the ids that failed every draft.

    A kill between the two saves leaves a doc with no record, which stops the next run. That doc
    was never accepted into the set, so deleting just that file is safe (ADR-0011).
    """
    failed = []
    for facts in todo:
        result = write_doc(client, facts, job.references, job.config.max_drafts)
        if result.draft is None:
            failed.append(facts.id)
            logger.error(
                "no draft of %s passed (%s prompt + %s completion tokens)",
                facts.id,
                *_tokens(result),
            )
            continue
        _save(_doc_path(job.out, facts), facts, result.draft.title, result.draft.body)
        record = job.manifest.docs[facts.id] = _record(job, facts, result)
        save_manifest(job.out, job.manifest)  # after every doc, so a rerun resumes here
        logger.info(
            "wrote %s (%d drafts, %s prompt + %s completion tokens)",
            facts.id,
            result.drafts,
            record.prompt_tokens,
            record.completion_tokens,
        )
    return failed


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write KB v1 with the open-weight teacher.")
    parser.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    parser.add_argument("--facts", type=Path, default=Path("data/kb_facts"))
    parser.add_argument("--reference-kb", type=Path, default=Path("data/kb"))
    parser.add_argument("--out", type=Path, default=Path("data/kb_v1"))
    parser.add_argument("--limit", type=int, help="write at most this many docs (trial run)")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must not be negative")
    if args.out.resolve() == args.reference_kb.resolve():
        parser.error("--out must not be the reference KB")
    return args


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: Transport = urllib_transport,
    env: Mapping[str, str] = os.environ,
    repo: Path = Path(),
) -> int:
    """Write the missing docs. Exit status 1 when any doc failed every draft."""
    args = _parse_args(argv)
    try:
        config = load_teacher_config(args.config)
        facts = load_kb_facts(args.facts)
        references = tuple(doc.body for doc in load_kb_docs(args.reference_kb))
        table = sha256_text(*(f.model_dump_json() for f in facts))
        inputs = (*_acceptance_code(), sha256_text(*references), table)
        job = _Job(
            out=args.out,
            config=config,
            version=read_code_version(repo),  # fail before spending, not after
            recipe=recipe_sha256(config, inputs),
            references=references,
            manifest=load_manifest(args.out),
        )
        client = ChatClient(config, env=env, transport=transport)
        todo = _missing(job, facts)[: args.limit]
    except (OSError, ValueError, yaml.YAMLError, ChatClientError, GitError) as err:
        # ValueError covers config, facts, KB and manifest errors.
        raise SystemExit(f"error: {err}") from err
    try:
        failed = _write_all(job, client, todo)
    except ChatClientError as err:
        raise SystemExit(f"error: {err}; finished docs are kept, rerun to continue") from err
    if failed:
        logger.error("failed after %d drafts: %s", config.max_drafts, ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
