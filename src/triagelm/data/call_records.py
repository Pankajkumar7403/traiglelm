"""Who made each generated unit, from which inputs, at what token cost: read by every data module.

Written by `data.generation`, which other modules can't import (ADR-0010).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from triagelm.config import DecodingSettings

_Recorded = TypeVar("_Recorded", bound=BaseModel)


class ManifestError(ValueError):
    """The output directory is not what the MANIFEST and the current inputs say it is."""


class CallRecord(BaseModel):
    """How the teacher made one unit of output (a doc, a job)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe_sha256: str  # inputs, prompts, checks, teacher config (ADR-0011)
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
    prompt_tokens: int | None  # over every call made; None if the server omitted usage
    completion_tokens: int | None
    written_at: datetime


def sha256_text(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def models_sha256(models: Sequence[BaseModel]) -> str:
    """Hash of a record's contents, so an edited or removed one is noticed."""
    return sha256_text(*(m.model_dump_json() for m in models))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_recorded(path: Path, model: type[_Recorded], what: str) -> _Recorded:
    """The recorded set in `path`, or an empty one if there is no file. Raises `ManifestError`."""
    if not path.exists():
        return model()
    try:
        return model.model_validate_json(path.read_bytes())
    except ValidationError as err:
        # Without the input: errors must not put the teacher's text in a log (ADR-0011).
        kinds = sorted({e["type"] for e in err.errors(include_input=False)})
        raise ManifestError(f"{path}: not a {what} ({', '.join(kinds)})") from None
