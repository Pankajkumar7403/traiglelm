"""Leakage checks between training records and texts they may not repeat (ADR-0014)."""

import pytest

from tests.fakes import make_record
from triagelm.data.leakage import Reference, closest, comparison_words, jaccard, leaks, shingles
from triagelm.schemas import EvalRecord

LIMIT = 0.8
RUN = "one two three four five six seven eight"


def _record(text: str, reply: str = "Fine.", record_id: str = "new") -> EvalRecord:
    record = make_record(record_id=record_id)
    return record.model_copy(
        update={
            "message": record.message.model_copy(update={"text": text}),
            "label": record.label.model_copy(update={"reply": reply}),
        }
    )


def _leaks(record: EvalRecord, *drafted: str) -> list[str]:
    tests = [_record("mera refund kab aayega, order 6650", "We are checking it.", "t1")]
    return leaks(record, Reference.of(tests, drafted), LIMIT)


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Order #4521, KAB aayega?", ["order", "0", "kab", "aayega"]),
        ("₹1,299 wapas", ["0", "0", "wapas"]),
        ("मेरा रिफंड कहाँ है?", ["मेरा", "रिफंड", "कहाँ", "है"]),
        ("क्\u200dया", ["क्या"]),
        ("?!", []),
    ],
)
def test_comparison_words_ignore_case_punctuation_and_numbers(text: str, words: list[str]) -> None:
    assert comparison_words(text) == words


def test_similarity_runs_from_zero_to_one() -> None:
    assert jaccard(shingles("mera refund"), shingles("Mera refund!")) == 1.0
    assert jaccard(shingles("mera refund"), shingles("xyz")) == 0.0
    assert closest(shingles("mera refund"), [shingles("xyz"), shingles("mera refund")]) == 1.0
    assert closest(shingles("mera refund"), []) == 0.0


def test_a_new_message_is_clean() -> None:
    assert _leaks(_record("sim activate nahi ho raha")) == []


def test_leakage_by_id_and_by_the_same_text_with_another_number() -> None:
    assert _leaks(_record("sim band hai", record_id="t1")) == ["test id"]
    assert _leaks(_record("Mera refund kab aayega? Order 1111")) == [
        "test text",
        "close to a test message",
    ]


def test_leakage_by_a_near_copy() -> None:
    assert _leaks(_record("mera refund kab aayega, order 6650 ji")) == ["close to a test message"]


def test_leakage_by_a_run_of_eight_words_in_the_message_or_the_reply() -> None:
    assert _leaks(_record(f"well {RUN}"), RUN) == ["message shares a run of words"]
    assert _leaks(_record("sim band hai", reply=RUN.title()), f"x {RUN} y") == [
        "reply shares a run of words"
    ]
    assert _leaks(_record(RUN.removesuffix(" eight")), RUN) == []


def test_leakage_by_a_run_of_words_from_a_test_reply() -> None:
    reference = Reference.of([_record("sim band hai", reply=RUN, record_id="t1")], [])
    assert leaks(_record("naya sawal", reply=RUN), reference, LIMIT) == [
        "reply shares a run of words"
    ]
