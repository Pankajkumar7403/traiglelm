"""The committed facts table covers KB v0: same docs, same numbers, nothing invented (T2.1b).

Tests may read the `frontier_draft` docs; the generator (T2.1c) may not.
"""

import re
from functools import cache
from pathlib import Path

import pytest

from triagelm.data.kb_facts import DocFacts, Quantity, load_kb_facts
from triagelm.retrieval.kb import PolicyDoc, load_kb_docs

ROOT = Path(__file__).resolve().parents[2]
STATED_WORDS = {"two": 2, "three": 3, "third": 3}  # always a quantity: must be in the facts
# Often a pronoun, "when" or "double": these may justify a fact but do not require one.
LOOSE_WORDS = {"one": 1, "once": 1, "twice": 2}
LAKH = 100_000
RUN = 8  # words; ADR-0005


@cache
def _facts() -> dict[str, DocFacts]:
    return {d.id: d for d in load_kb_facts(ROOT / "data" / "kb_facts")}


@cache
def _docs() -> dict[str, PolicyDoc]:
    return {d.id: d for d in load_kb_docs(ROOT / "data" / "kb")}


def _stated_numbers(body: str) -> set[float]:
    """Numbers the facts must hold: digits, "2 lakh", "two", "third" ("3G" is not one)."""
    found: set[float] = set()
    for value, lakh in re.findall(r"\b(\d[\d,]*)\b( lakh)?", body):
        found.add(int(value.replace(",", "")) * (LAKH if lakh else 1))
    return found | _word_numbers(body, STATED_WORDS)


def _word_numbers(body: str, words: dict[str, int]) -> set[float]:
    return {words[w] for w in re.findall(r"[a-z]+", body.lower()) if w in words}


def _fact_numbers(doc: DocFacts) -> set[float]:
    quantities = [v for v in doc.facts.values() if isinstance(v, Quantity)]
    return {n for q in quantities for n in (q.exact, q.min, q.max) if n is not None}


def test_number_extraction() -> None:
    body = "Up to 10,000 or 2 lakh rupees, once, one of 3 to 5 days, a third time, 3G only."

    assert _stated_numbers(body) == {10000, 200000, 3, 5}
    assert _word_numbers(body, LOOSE_WORDS) == {1}
    assert _word_numbers("fails twice", LOOSE_WORDS) == {2}


def test_every_v0_doc_has_facts_and_nothing_else_does() -> None:
    assert sorted(_facts()) == sorted(_docs())


@pytest.mark.parametrize("doc_id", sorted(_docs()))
def test_metadata_matches_v0(doc_id: str) -> None:
    facts, doc = _facts()[doc_id], _docs()[doc_id]

    assert (facts.domain, facts.intents, facts.effective_date) == (
        doc.domain,
        doc.intents,
        doc.effective_date,
    )


@pytest.mark.parametrize("doc_id", sorted(_docs()))
def test_numbers_match_v0_both_ways(doc_id: str) -> None:
    body, in_facts = _docs()[doc_id].body, _fact_numbers(_facts()[doc_id])
    stated = _stated_numbers(body)

    assert sorted(stated - in_facts) == [], "numbers in the doc but not in the facts"
    invented = in_facts - stated - _word_numbers(body, LOOSE_WORDS)
    assert sorted(invented) == [], "numbers in the facts but not in the doc"


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


@pytest.mark.parametrize("doc_id", sorted(_docs()))
def test_no_eight_word_run_of_v0_survives_in_the_facts(doc_id: str) -> None:
    facts = _facts()[doc_id]
    table = _words(f"{facts.topic} {facts.model_dump_json(include={'facts'})}".replace("_", " "))
    body = _words(_docs()[doc_id].body).split()
    runs = [" ".join(body[i : i + RUN]) for i in range(len(body) - RUN + 1)]

    assert [run for run in runs if run in table] == []


@pytest.mark.parametrize("doc_id", sorted(_docs()))
def test_topic_is_not_the_v0_title(doc_id: str) -> None:
    assert _words(_facts()[doc_id].topic.replace("_", " ")) != _words(_docs()[doc_id].title)
