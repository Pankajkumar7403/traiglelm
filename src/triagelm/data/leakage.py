"""What a training record may not share with test sets and frontier-drafted text (ADR-0014)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import NamedTuple, Self

from triagelm.data.kb_checks import RUN_WORDS
from triagelm.schemas import EvalRecord

SHINGLE_CHARS = 5
_KEPT_CATEGORIES = "LMN"  # letters, combining marks (Devanagari vowel signs) and numbers

Shingles = frozenset[str]


def comparison_words(text: str) -> list[str]:
    """The words of a text in either script, without case or punctuation, every number made `0`."""
    folded = unicodedata.normalize("NFC", text).casefold()
    joined = "".join(c for c in folded if unicodedata.category(c) != "Cf")  # joiners inside words
    kept = "".join(c if unicodedata.category(c)[0] in _KEPT_CATEGORIES else " " for c in joined)
    return re.sub(r"\d+", "0", kept).split()


def shingles(text: str) -> Shingles:
    joined = " ".join(comparison_words(text))
    last = max(1, len(joined) - SHINGLE_CHARS + 1)
    return frozenset(joined[i : i + SHINGLE_CHARS] for i in range(last))


def jaccard(a: Shingles, b: Shingles) -> float:
    return len(a & b) / len(a | b)


def closest(text: Shingles, others: Iterable[Shingles]) -> float:
    """The highest similarity to any of the others; 0 if there are none."""
    return max((jaccard(text, other) for other in others), default=0.0)


def word_runs(text: str) -> frozenset[tuple[str, ...]]:
    words = comparison_words(text)
    return frozenset(tuple(words[i : i + RUN_WORDS]) for i in range(len(words) - RUN_WORDS + 1))


class Reference(NamedTuple):
    """Everything a training record is compared with."""

    ids: frozenset[str]
    messages: tuple[Shingles, ...]
    texts: frozenset[tuple[str, ...]]  # whole messages, for those too short to share a run
    runs: frozenset[tuple[str, ...]]

    @classmethod
    def of(cls, tests: Sequence[EvalRecord], drafted: Sequence[str]) -> Self:
        """From labelled test records and other frontier-drafted texts."""
        messages = [record.message.text for record in tests]
        texts = [*messages, *(record.label.reply for record in tests), *drafted]
        return cls(
            ids=frozenset(record.message.id for record in tests),
            messages=tuple(shingles(message) for message in messages),
            texts=frozenset(tuple(comparison_words(message)) for message in messages),
            runs=frozenset().union(*(word_runs(text) for text in texts)),
        )


def leaks(record: EvalRecord, reference: Reference, max_jaccard: float) -> list[str]:
    """The kinds of leakage found in a record; never quotes a text."""
    message, reply = record.message.text, record.label.reply
    found = {
        "test id": record.message.id in reference.ids,
        "test text": tuple(comparison_words(message)) in reference.texts,
        "close to a test message": closest(shingles(message), reference.messages) >= max_jaccard,
        "message shares a run of words": not word_runs(message).isdisjoint(reference.runs),
        "reply shares a run of words": not word_runs(reply).isdisjoint(reference.runs),
    }
    return [kind for kind, present in found.items() if present]
