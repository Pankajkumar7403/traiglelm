"""Policy knowledge base: markdown docs with YAML front matter, loaded as `PolicySnippet`s.

Layout and rules: `<kb_dir>/<domain>/<id>.md`, see docs/DATA_SPEC.md ("Policy KB").
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections import Counter
from collections.abc import Hashable
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from triagelm.schemas import Intent, PolicySnippet, Provenance

Domain = Literal["orders", "payments", "telecom", "account", "general"]

_FENCE = "---"
_DOC_SUFFIX = ".md"
_DERIVED_KEYS = frozenset({"domain", "body"})
_DOC_PATH_PARTS = 2  # <domain>/<id>.md relative to the KB root


class KBError(ValueError):
    """A KB file or directory breaks the format. The message names the offending path."""


def _are_unique(intents: tuple[Intent, ...]) -> tuple[Intent, ...]:
    if len(set(intents)) != len(intents):
        raise ValueError(f"duplicate intents: {[i.value for i in intents]}")
    return intents


DocId = Annotated[str, Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]
DocIntents = Annotated[tuple[Intent, ...], Field(min_length=1), AfterValidator(_are_unique)]


class PolicyDoc(BaseModel):
    """One validated policy document. KB-internal: only `PolicySnippet` leaves this package."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: DocId
    title: str = Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")  # one non-blank line
    domain: Domain
    intents: DocIntents
    effective_date: date = Field(strict=True)  # an unquoted YAML date, not a number or string
    provenance: Provenance
    body: str = Field(min_length=1)


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of silently keeping the last."""


def _construct_unique_mapping(
    loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Hashable, Any]:
    keys = [loader.construct_object(key_node, deep=deep) for key_node, _ in node.value]
    dupes = sorted({str(k) for k in keys if keys.count(k) > 1})
    if dupes:
        raise yaml.constructor.ConstructorError(
            None, None, f"duplicate keys {dupes}", node.start_mark
        )
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def load_yaml_unique(text: str) -> object:
    """`yaml.safe_load` that rejects duplicate mapping keys. Raises `yaml.YAMLError`."""
    # _UniqueKeyLoader subclasses SafeLoader, so this constructs plain data only.
    try:
        return yaml.load(text, Loader=_UniqueKeyLoader)
    except ValueError as e:  # PyYAML lets an impossible date such as 2026-13-01 escape as this
        raise yaml.YAMLError(f"invalid value: {e}") from e


def load_kb(kb_dir: Path) -> list[PolicySnippet]:
    """Load the KB as snippets (title, blank line, body), sorted by doc id."""
    return [
        PolicySnippet(doc_id=doc.id, text=f"{doc.title}\n\n{doc.body}", provenance=doc.provenance)
        for doc in load_kb_docs(kb_dir)
    ]


def kb_fingerprint(kb_dir: Path) -> str:
    """SHA-256 of every validated doc (text, metadata, provenance) in id order (ADR-0005).

    Two eval runs can be compared only if their fingerprints are equal.
    """
    canonical = "\n".join(doc.model_dump_json() for doc in load_kb_docs(kb_dir))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_kb_docs(kb_dir: Path) -> list[PolicyDoc]:
    """Load and validate every doc under `kb_dir`, sorted by id. Raises `KBError`."""
    if not kb_dir.is_dir():
        raise KBError(f"{kb_dir}: KB directory not found")
    paths = _doc_paths(kb_dir)
    if not paths:
        raise KBError(f"{kb_dir}: no policy docs (*{_DOC_SUFFIX}) found")
    docs = [_parse_doc(path, kb_dir) for path in paths]
    dupes = sorted(doc_id for doc_id, n in Counter(d.id for d in docs).items() if n > 1)
    if dupes:
        files = [str(p.relative_to(kb_dir)) for p in paths if p.stem in dupes]
        raise KBError(f"{kb_dir}: duplicate doc ids {dupes} in {files}")
    return sorted(docs, key=lambda d: d.id)


def _doc_paths(kb_dir: Path) -> list[Path]:
    """Every doc file, with the same result on case-sensitive and case-insensitive filesystems."""
    paths = []
    for entry in sorted(kb_dir.rglob("*")):
        if entry.is_symlink():
            raise KBError(f"{entry}: symlinks are not allowed in the KB")
        if entry.is_file() and entry.suffix.lower() == _DOC_SUFFIX:
            if entry.suffix != _DOC_SUFFIX:
                raise KBError(f"{entry}: extension must be lowercase '{_DOC_SUFFIX}'")
            paths.append(entry)
    return paths


def _parse_doc(path: Path, kb_dir: Path) -> PolicyDoc:
    rel = path.relative_to(kb_dir)
    if len(rel.parts) != _DOC_PATH_PARTS:
        raise KBError(f"{path}: docs must live at <domain>/<id>{_DOC_SUFFIX}")
    meta, body = _split_front_matter(_read_text(path), path)
    reserved = sorted(_DERIVED_KEYS & meta.keys())
    if reserved:
        raise KBError(f"{path}: {reserved} are not front-matter keys (set by folder and text)")
    try:
        doc = PolicyDoc.model_validate({**meta, "domain": rel.parts[0], "body": body})
    except ValidationError as e:
        raise KBError(f"{path}: {e}") from e
    if doc.id != path.stem:
        raise KBError(f"{path}: id {doc.id!r} must equal the file name {path.stem!r}")
    return doc


def _read_text(path: Path) -> str:
    """UTF-8 (BOM allowed), universal newlines, NFC-normalised so Devanagari matches reliably."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise KBError(f"{path}: not valid UTF-8 ({e.reason} at byte {e.start})") from e
    except OSError as e:
        raise KBError(f"{path}: cannot read ({e.strerror})") from e
    return unicodedata.normalize("NFC", text)


def _split_front_matter(text: str, path: Path) -> tuple[dict[str, Any], str]:
    lines = text.split("\n")
    if lines[0].strip() != _FENCE:
        raise KBError(f"{path}: missing front matter (first line must be '---')")
    end = next((i for i, line in enumerate(lines[1:], start=1) if line.strip() == _FENCE), None)
    if end is None:
        raise KBError(f"{path}: front matter is not closed with '---'")
    try:
        meta = load_yaml_unique("\n".join(lines[1:end]))
    except yaml.YAMLError as e:
        raise KBError(f"{path}: invalid YAML front matter: {e}") from e
    if not isinstance(meta, dict):
        raise KBError(f"{path}: front matter must be a mapping")
    return meta, "\n".join(lines[end + 1 :]).strip()
