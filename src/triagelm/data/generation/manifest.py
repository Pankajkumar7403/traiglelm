"""KB v1 MANIFEST: who wrote each doc, from which inputs, at what token cost (DATA_SPEC)."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from triagelm.config import DecodingSettings, TeacherConfig
from triagelm.data.files import replace_atomically

MANIFEST = "MANIFEST.json"
# Connection settings don't change what is written, so changing them keeps existing docs.
_NOT_IN_RECIPE = {"api_key_env", "timeout_s", "max_retries", "backoff_s", "max_backoff_s"}


class ManifestError(ValueError):
    """The output directory is not what the MANIFEST and the current inputs say it is."""


class DocRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: str
    recipe_sha256: str  # facts, prompts, checks, teacher config, reference docs (ADR-0011)
    model: str
    served_models: tuple[str, ...]  # what the endpoint said answered
    system_fingerprints: tuple[str, ...]
    weights: str
    licence: str
    base_url: str
    decoding: DecodingSettings
    git_sha: str
    git_dirty: bool
    drafts: int = Field(ge=1)
    prompt_tokens: int | None  # every call for this doc; None if the server omitted usage
    completion_tokens: int | None
    written_at: datetime


class KBManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    docs: dict[str, DocRecord] = Field(default_factory=dict)


def sha256_text(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recipe_sha256(config: TeacherConfig, inputs: tuple[str, ...]) -> str:
    """Hash of everything that shapes the docs; `inputs` are all of it but the config."""
    return sha256_text(config.model_dump_json(exclude=_NOT_IN_RECIPE), *inputs)


def load_manifest(out: Path) -> KBManifest:
    """The MANIFEST in `out`, or an empty one. Raises `ManifestError` if it is unreadable."""
    path = out / MANIFEST
    if not path.exists():
        return KBManifest()
    try:
        return KBManifest.model_validate_json(path.read_bytes())
    except ValidationError as err:
        raise ManifestError(f"{path}: not a KB manifest ({err})") from err


def save_manifest(out: Path, manifest: KBManifest) -> None:
    out.mkdir(parents=True, exist_ok=True)
    replace_atomically(out / MANIFEST, manifest.model_dump_json(indent=2) + "\n")
