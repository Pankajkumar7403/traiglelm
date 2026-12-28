"""Content checks on test_v0 (ADR-0006): the candidates and the promoted frozen set."""

import hashlib
import json
import re
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from triagelm.config import load_eval_gate
from triagelm.data.agreement import cohen_kappa
from triagelm.data.test_set import check_manifest, load_records
from triagelm.data.text import normalise_text
from triagelm.schemas import EvalRecord, Intent, Language

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = ROOT / "data" / "eval" / "candidates"
FROZEN = ROOT / "data" / "eval" / "frozen" / "test_v0.jsonl"
EXPECTED_RECORDS = 150
MIN_PER_INTENT = 3
MIN_SHARE_PER_LANGUAGE = 0.2
SHINGLE = 4  # words; a shared 4-word sequence counts as copying
ROUNDS = ("round1", "round2")
ANNOTATIONS = [f"{rnd}.labels_{who}" for rnd in ROUNDS for who in "ab"]
KAPPA_FIELDS = ("intent", "urgency", "language", "tool")
EXACT_FIELDS = ("tool_args", "entities")
REPORTED_DECIMALS = 3
# Changing the frozen set means changing this line, so it cannot pass review unnoticed.
FROZEN_SHA256 = "35c628be4e41561a9a5f56cc73fd623a6c4714fc61441f8c03ec754d372e95fb"
QUOTED = re.compile(r'"([^"|\n]+(?:\n[^"|\n]+)?)"')  # one quote, may wrap once, never across cells


@cache
def _records() -> tuple[EvalRecord, ...]:
    return tuple(load_records(CANDIDATES / "test_v0.jsonl"))


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", normalise_text(text))
    return {tuple(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}


def _copies(sources: list[str]) -> dict[str, list[str]]:
    """Test ids sharing a SHINGLE-word sequence (or the whole text) with any source text."""
    found: dict[str, list[str]] = {}
    source_shingles = [(s, _shingles(s), normalise_text(s)) for s in sources]
    for record in _records():
        text = normalise_text(record.message.text)
        own = _shingles(text)
        hits = [s for s, shingles, norm in source_shingles if shingles & own or norm == text]
        if hits:
            found[record.message.id] = hits
    return found


def test_has_the_expected_number_of_records() -> None:
    assert len(_records()) == EXPECTED_RECORDS


def test_frozen_set_is_the_reviewed_candidates_and_matches_its_manifest() -> None:
    digest = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    assert digest == FROZEN_SHA256
    assert check_manifest(FROZEN, digest, EXPECTED_RECORDS)
    assert tuple(load_records(FROZEN)) == _records()


def test_every_record_is_an_untrainable_test_record() -> None:
    assert {(r.split, r.provenance, r.source) for r in _records()} == {
        ("test_frozen", "frontier_draft", "claude_drafted")
    }


def test_every_intent_has_enough_items() -> None:
    counts = Counter(r.label.intent for r in _records())
    assert {i: counts[i] for i in Intent if counts[i] < MIN_PER_INTENT} == {}


def test_every_language_is_well_represented() -> None:
    counts = Counter(r.label.language for r in _records())
    share = {lang: counts[lang] / len(_records()) for lang in Language}
    assert {lang: s for lang, s in share.items() if s < MIN_SHARE_PER_LANGUAGE} == {}


def test_texts_are_unique() -> None:
    texts = [normalise_text(r.message.text) for r in _records()]
    assert [t for t, n in Counter(texts).items() if n > 1] == []


def test_no_text_copies_a_taxonomy_example() -> None:
    examples = QUOTED.findall((ROOT / "docs" / "TAXONOMY.md").read_text(encoding="utf-8"))
    assert _copies([e for e in examples if len(e.split()) > 1]) == {}


def test_no_text_copies_a_golden_fixture_message() -> None:
    gate = load_eval_gate(ROOT / "configs" / "eval_gate.yaml")
    golden = [r.message.text for r in load_records(ROOT / gate.golden_set)]
    assert _copies(golden) == {}


def _labels(name: str) -> list[dict[str, Any]]:
    lines = (CANDIDATES / f"test_v0.{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.mark.parametrize("name", ANNOTATIONS)
def test_every_annotation_covers_the_same_ids(name: str) -> None:
    assert [row["id"] for row in _labels(name)] == [r.message.id for r in _records()]


def _reported(rnd: str) -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, dict[str, float]]] = json.loads(
        (CANDIDATES / "test_v0.agreement.json").read_text(encoding="utf-8")
    )
    return report[rnd]


def _values(row: dict[str, Any], field: str) -> object:
    """A field as compared in the log: dict values trimmed and case-folded, empty values dropped."""
    value = row[field]
    if isinstance(value, dict):
        return {k: str(v).strip().casefold() for k, v in value.items() if v not in (None, "")}
    return value


def _agreement(rnd: str, field: str) -> float:
    a, b = _labels(f"{rnd}.labels_a"), _labels(f"{rnd}.labels_b")
    same = sum(_values(x, field) == _values(y, field) for x, y in zip(a, b, strict=True))
    return round(same / len(a), REPORTED_DECIMALS)


@pytest.mark.parametrize("rnd", ROUNDS)
@pytest.mark.parametrize("field", KAPPA_FIELDS)
def test_reported_kappa_and_agreement_reproduce(rnd: str, field: str) -> None:
    a, b = _labels(f"{rnd}.labels_a"), _labels(f"{rnd}.labels_b")
    kappa = cohen_kappa([row[field] for row in a], [row[field] for row in b])
    reported = _reported(rnd)[field]
    assert round(kappa, REPORTED_DECIMALS) == reported["kappa"]
    assert _agreement(rnd, field) == reported["agreement"]


@pytest.mark.parametrize("rnd", ROUNDS)
@pytest.mark.parametrize("field", EXACT_FIELDS)
def test_reported_exact_match_reproduces(rnd: str, field: str) -> None:
    assert _agreement(rnd, field) == _reported(rnd)[field]["exact_match"]
