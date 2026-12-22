"""The committed facts table covers KB v0: same docs, same numbers, nothing invented (T2.1b).

Tests may read the `frontier_draft` docs; the generator (T2.1c) may not.
"""

import re
from functools import cache
from pathlib import Path

import pytest

from triagelm.data.kb_checks import (
    LOOSE_WORDS,
    fact_numbers,
    shared_runs,
    stated_numbers,
    word_numbers,
)
from triagelm.data.kb_facts import DocFacts, load_kb_facts
from triagelm.retrieval.kb import PolicyDoc, load_kb_docs

ROOT = Path(__file__).resolve().parents[2]


@cache
def _facts() -> dict[str, DocFacts]:
    return {d.id: d for d in load_kb_facts(ROOT / "data" / "kb_facts")}


@cache
def _docs() -> dict[str, PolicyDoc]:
    return {d.id: d for d in load_kb_docs(ROOT / "data" / "kb")}


def test_number_extraction() -> None:
    body = "Up to 10,000 or 2 lakh rupees, once, one of 3 to 5 days, a third time, 3G only."

    assert stated_numbers(body) == {10000, 200000, 3, 5}
    assert word_numbers(body, LOOSE_WORDS) == {1}
    assert word_numbers("fails twice", LOOSE_WORDS) == {2}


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
    body, in_facts = _docs()[doc_id].body, fact_numbers(_facts()[doc_id])
    stated = stated_numbers(body)

    assert sorted(stated - in_facts) == [], "numbers in the doc but not in the facts"
    invented = in_facts - stated - word_numbers(body, LOOSE_WORDS)
    assert sorted(invented) == [], "numbers in the facts but not in the doc"


@pytest.mark.parametrize("doc_id", sorted(_docs()))
def test_no_eight_word_run_of_v0_survives_in_the_facts(doc_id: str) -> None:
    facts = _facts()[doc_id]
    table = f"{facts.topic} {facts.model_dump_json(include={'facts'})}".replace("_", " ")

    assert shared_runs(table, [_docs()[doc_id].body]) == []


@pytest.mark.parametrize("doc_id", sorted(_docs()))
def test_topic_is_not_the_v0_title(doc_id: str) -> None:
    title = re.sub(r"[^a-z0-9]+", "_", _docs()[doc_id].title.lower()).strip("_")

    assert _facts()[doc_id].topic != title
