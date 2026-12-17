"""Content checks on the real policy KB in data/kb/ (format rules live in test_kb.py)."""

import re
from functools import cache
from pathlib import Path
from typing import get_args

from triagelm.retrieval.kb import Domain, PolicyDoc, load_kb, load_kb_docs
from triagelm.schemas import Intent

KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"
DIGIT_GAP = re.compile(r"(?<=\d)[\s-]+(?=\d)")  # "98765 43210", "1800-419-0000" -> one run
LONG_NUMBER = re.compile(r"\d{8,}")  # phone, toll-free or account numbers; amounts use commas
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# The KB describes one fictional, unnamed super-app; it must not name real companies or regulators.
REAL_NAMES = re.compile(
    r"\b(amazon|flipkart|myntra|meesho|snapdeal|nykaa|ajio|swiggy|zomato|paytm|phonepe|gpay|"
    r"google pay|bhim|razorpay|mobikwik|jio|airtel|vodafone|bsnl|hdfc|icici|sbi|axis bank|kotak|"
    r"yes bank|bajaj|rbi|npci|trai)\b",
    re.IGNORECASE,
)


@cache
def _docs() -> tuple[PolicyDoc, ...]:
    return tuple(load_kb_docs(KB_DIR))


def test_kb_has_40_to_80_docs() -> None:
    assert 40 <= len(_docs()) <= 80


def test_kb_ids_are_unique() -> None:
    ids = [s.doc_id for s in load_kb(KB_DIR)]
    assert len(ids) == len(set(ids))


def test_every_intent_except_other_is_covered() -> None:
    covered = {intent for doc in _docs() for intent in doc.intents}
    assert set(Intent) - covered == {Intent.OTHER}


def test_kb_v0_is_entirely_frontier_draft() -> None:
    # Pins ADR-0005: relabelling a v0 doc as trainable must fail here. T2.1 replaces this test when
    # the open-weight KB v1 lands (with its manifest of teacher model id and doc hashes).
    assert {doc.provenance for doc in _docs()} == {"frontier_draft"}


def test_every_domain_has_docs() -> None:
    assert {doc.domain for doc in _docs()} == set(get_args(Domain))


def test_doc_bodies_are_50_to_200_words() -> None:
    lengths = {doc.id: len(doc.body.split()) for doc in _docs()}
    assert {i: n for i, n in lengths.items() if not 50 <= n <= 200} == {}


def _contact_details(text: str) -> list[str]:
    return LONG_NUMBER.findall(DIGIT_GAP.sub("", text)) + EMAIL.findall(text)


def test_contact_detector_catches_common_formats() -> None:
    for sample in ("98765 43210", "+91 98765-43210", "1800-419-0000", "011-2345 6789", "a@b.in"):
        assert _contact_details(f"call {sample} now"), sample
    assert _contact_details("up to 10,000 rupees within 2 to 5 days") == []


def test_kb_contains_no_phone_numbers_or_emails() -> None:
    leaks = {doc.id: found for doc in _docs() if (found := _contact_details(doc.body))}
    assert leaks == {}


def test_kb_names_no_real_companies_or_regulators() -> None:
    hits = {
        doc.id: matches
        for doc in _docs()
        if (matches := REAL_NAMES.findall(f"{doc.title} {doc.body}"))
    }
    assert hits == {}
