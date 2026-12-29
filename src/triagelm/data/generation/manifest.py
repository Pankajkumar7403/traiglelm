"""Recording the teacher's calls and resuming a run; the KB v1 MANIFEST."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from triagelm.config import TeacherConfig
from triagelm.data.call_records import CallRecord, ManifestError, load_recorded, sha256_text
from triagelm.data.code_version import CodeVersion
from triagelm.data.files import replace_atomically
from triagelm.inference.client import Completion

MANIFEST = "MANIFEST.json"
# Connection settings don't change what is written, so changing them keeps existing docs.
_NOT_IN_RECIPE = {"api_key_env", "timeout_s", "max_retries", "backoff_s", "max_backoff_s"}


class DocRecord(CallRecord):
    sha256: str  # of the file


class KBManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    docs: dict[str, DocRecord] = Field(default_factory=dict)


def recipe_sha256(config: TeacherConfig, inputs: tuple[str, ...]) -> str:
    """Hash of everything that shapes the docs; `inputs` are all of it but the config."""
    return sha256_text(config.model_dump_json(exclude=_NOT_IN_RECIPE), *inputs)


def token_totals(completions: Sequence[Completion]) -> tuple[int | None, int | None]:
    """Prompt and completion tokens over every call; None if the server omitted any."""
    usages = [c.call.usage for c in completions]
    known = [u for u in usages if u is not None]
    if len(known) != len(usages):
        return None, None
    return sum(u.prompt_tokens for u in known), sum(u.completion_tokens for u in known)


def call_record(
    config: TeacherConfig,
    version: CodeVersion,
    recipe: str,
    completions: Sequence[Completion],
    drafts: int,
) -> CallRecord:
    calls = [c.call for c in completions]
    prompt_tokens, completion_tokens = token_totals(completions)
    return CallRecord(
        recipe_sha256=recipe,
        model=config.model,
        served_models=tuple(sorted({c.served_model for c in calls if c.served_model})),
        system_fingerprints=tuple(
            sorted({c.system_fingerprint for c in calls if c.system_fingerprint})
        ),
        weights=config.weights,
        licence=config.licence,
        base_url=config.base_url,
        decoding=config.decoding,
        git_sha=version.git_sha,
        git_dirty=version.dirty,
        drafts=drafts,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        written_at=datetime.now(UTC),
    )


def unfinished(
    out: Path, recipe: str, records: Mapping[str, CallRecord], order: Sequence[str]
) -> list[str]:
    """The ids of `order` still to run. Raises `ManifestError` if the record can't be continued."""
    if any(record.recipe_sha256 != recipe for record in records.values()):
        raise ManifestError(
            f"{out}: prompts, checks, settings or teacher changed; move the file away to make "
            "the whole set again"
        )
    # Units run in order, so a gap means a record was removed to have that unit run again. Removing
    # the last ones can't be told from an interrupted run.
    done = len(records)
    if list(records) != list(order[:done]):
        raise ManifestError(f"{out}: a record is missing; move the file away to start over")
    return list(order[done:])


def load_manifest(out: Path) -> KBManifest:
    """The MANIFEST in `out`, or an empty one. Raises `ManifestError` if it is unreadable."""
    return load_recorded(out / MANIFEST, KBManifest, "KB manifest")


def save_manifest(out: Path, manifest: KBManifest) -> None:
    out.mkdir(parents=True, exist_ok=True)
    replace_atomically(out / MANIFEST, manifest.model_dump_json(indent=2) + "\n")
