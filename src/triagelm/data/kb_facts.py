"""The KB facts table: what KB v0 states, without its wording (ADR-0005, T2.1b).

`<dir>/<domain>.yaml` lists one entry per policy doc. Every value is a quantity, a flag or short
slugs, so prose cannot get in. The teacher writes KB v1 from this, never from v0 text.
"""

from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, model_validator

from triagelm.retrieval.kb import DocId, DocIntents, Domain, KBError, load_yaml_unique

Unit = Literal[
    "seconds",
    "minutes",
    "hours",
    "days",
    "business_days",
    "working_days",
    "months",
    "rupees",
    "percent",
    "times",
    "am",  # clock hours
    "pm",
]
# A slug of at most 6 words, so no single value is a sentence of v0. A content test checks that
# neighbouring values do not add up to an 8-word run either (ADR-0005).
Token = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+){0,5}$")]
Number = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]


class Quantity(BaseModel):
    """An amount with a unit: either `exact`, or a range with `min` and/or `max`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unit: Unit
    exact: Number | None = None
    min: Number | None = None
    max: Number | None = None

    @model_validator(mode="after")
    def _is_exact_or_a_range(self) -> Self:
        bounds = [b for b in (self.min, self.max) if b is not None]
        if (self.exact is None) == (not bounds):
            raise ValueError("give either 'exact', or 'min' and/or 'max'")
        if bounds != sorted(bounds):
            raise ValueError("'min' must not exceed 'max'")
        return self


FactValue = StrictBool | Token | Quantity | Annotated[tuple[Token, ...], Field(min_length=1)]


class DocFacts(BaseModel):
    """The facts of one policy doc."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: DocId
    domain: Domain
    intents: DocIntents
    effective_date: date = Field(strict=True)
    topic: Token
    facts: dict[Token, FactValue] = Field(min_length=1)


def load_kb_facts(facts_dir: Path) -> tuple[DocFacts, ...]:
    """Load and validate every `<domain>.yaml` in `facts_dir`, sorted by id. Raises `KBError`."""
    misnamed = sorted(p.name for p in facts_dir.glob("*.yml"))
    if misnamed:
        raise KBError(f"{facts_dir}: rename {misnamed} to *.yaml")
    paths = sorted(facts_dir.glob("*.yaml"))
    if not paths:
        raise KBError(f"{facts_dir}: no facts files (<domain>.yaml) found")
    docs = [doc for path in paths for doc in _load_file(path)]
    dupes = sorted(doc_id for doc_id, n in Counter(d.id for d in docs).items() if n > 1)
    if dupes:
        files = sorted({f"{d.domain}.yaml" for d in docs if d.id in dupes})
        raise KBError(f"{facts_dir}: duplicate doc ids {dupes} across {files}")
    return tuple(sorted(docs, key=lambda d: d.id))


def _load_file(path: Path) -> list[DocFacts]:
    if path.stem not in get_args(Domain):
        raise KBError(f"{path}: the file name must be a KB domain {get_args(Domain)}")
    try:
        entries = load_yaml_unique(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as err:
        raise KBError(f"{path}: cannot load ({err})") from err
    if not isinstance(entries, list) or not entries:
        raise KBError(f"{path}: must be a non-empty list of docs")
    try:
        return [_to_doc(entry, path) for entry in entries]
    except ValidationError as err:
        raise KBError(f"{path}: {err}") from err


def _to_doc(entry: object, path: Path) -> DocFacts:
    if not isinstance(entry, dict) or "domain" in entry:
        raise KBError(f"{path}: every doc is a mapping without a 'domain' key (set by file name)")
    return DocFacts.model_validate({**entry, "domain": path.stem})
