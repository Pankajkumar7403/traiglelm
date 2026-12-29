"""KB v1 as committed: recorded, and accepted by code and the teacher, no frontier model (ADR-0011).

Failures name doc ids and problem kinds only, so nobody has to read a doc to act on one.
"""

from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from triagelm.config import APPROVED_TEACHERS
from triagelm.data.call_records import file_sha256, sha256_text
from triagelm.data.generation.manifest import (
    KBManifest,
    load_manifest,
)
from triagelm.data.kb_checks import draft_problems
from triagelm.data.kb_facts import DocFacts, load_kb_facts
from triagelm.retrieval.kb import PolicyDoc, load_kb_docs
from triagelm.schemas import Intent

DATA = Path(__file__).resolve().parents[2] / "data"
KB_V1 = DATA / "kb_v1"
# Every draft of these failed the checks. A fixed seed repeats them, so v1 ships without them.
NOT_WRITTEN = {"card-declined"}
# The facts v1 was written from. If they change, v1 is stale and has to be written again.
FACTS_SHA256 = "9697f56dfbc4883915bbee32c39416bb10b88f414ae625a8b80c0ea2c53c2945"


@cache
def _facts() -> dict[str, DocFacts]:
    return {f.id: f for f in load_kb_facts(DATA / "kb_facts")}


@cache
def _docs() -> dict[str, PolicyDoc]:
    return {d.id: d for d in load_kb_docs(KB_V1)}


@cache
def _v0_bodies() -> tuple[str, ...]:
    return tuple(d.body for d in load_kb_docs(DATA / "kb"))


@cache
def _manifest() -> KBManifest:
    return load_manifest(KB_V1)


def test_docs_manifest_and_facts_list_the_same_ids() -> None:
    assert _docs().keys() == _manifest().docs.keys() == _facts().keys() - NOT_WRITTEN


def test_the_facts_have_not_changed_since_v1_was_written() -> None:
    digest = sha256_text(*(f.model_dump_json() for f in load_kb_facts(DATA / "kb_facts")))
    assert digest == FACTS_SHA256


def test_every_doc_is_open_weight_and_every_intent_is_still_covered() -> None:
    # Plain sets, so a failure prints labels and not whole docs.
    provenances = {d.provenance for d in _docs().values()}
    uncovered = set(Intent) - {i for d in _docs().values() for i in d.intents}
    assert provenances == {"open_weight"}
    assert uncovered == {Intent.OTHER}


def test_one_approved_teacher_and_one_recipe_wrote_the_whole_set_from_clean_code() -> None:
    records = _manifest().docs.values()

    assert len({r.recipe_sha256 for r in records}) == 1
    assert not any(r.git_dirty for r in records)
    used = {(r.model, r.weights, r.licence, urlsplit(r.base_url).hostname) for r in records}
    assert used <= APPROVED_TEACHERS
    assert {r.served_models for r in records} == {("qwen-3.8-27b",)}


@pytest.mark.parametrize("doc_id", sorted(_docs()))
def test_doc_matches_its_record_its_facts_and_the_checks(doc_id: str) -> None:
    doc, facts = _docs()[doc_id], _facts()[doc_id]
    path = KB_V1 / doc.domain / f"{doc_id}.md"

    assert file_sha256(path) == _manifest().docs[doc_id].sha256
    metadata = (doc.domain, doc.intents, doc.effective_date)
    assert metadata == (facts.domain, facts.intents, facts.effective_date)
    kinds = [p.split(":")[0] for p in draft_problems(facts, doc.title, doc.body, _v0_bodies())]
    assert kinds == []
