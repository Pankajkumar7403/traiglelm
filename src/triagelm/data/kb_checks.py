"""Pure checks on policy-doc text, for generated KB docs and their tests (T2.1c)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from triagelm.data.kb_facts import DocFacts, Quantity

RUN_WORDS = 8  # ADR-0005: v1 shares no run of this many words with v0
MIN_WORDS, MAX_WORDS = 50, 200
_LAKH = 100_000
STATED_WORDS = {"two": 2, "three": 3, "third": 3}  # always a quantity
# Often a pronoun, "when" or "double": these may justify a fact but do not require one.
LOOSE_WORDS = {"one": 1, "once": 1, "twice": 2}
# Number words a draft must write as digits, unless the facts themselves use the word.
_SPELLED = re.compile(
    r"\b(four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|"
    r"thousand|fourth|fifth|sixth|seventh|eighth|ninth|tenth|fifteenth|thirtieth|fortnight|thrice|dozen|half)\b"
)
_AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?)(?:[\s-]*(lakh|crore|k)s?\b)?")
_SCALES = {"crore": 100 * _LAKH, "lakh": _LAKH, "k": 1000}
_DIGIT_GAP = re.compile(r"(?<=\d)[\s-]+(?=\d)")  # "98765 43210", "1800-419-0000" -> one run
_LONG_NUMBER = re.compile(r"\d{8,}")  # phone, toll-free or account numbers; amounts use commas
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# The KB describes one fictional, unnamed super-app; it must not name real companies or regulators.
REAL_NAMES = re.compile(
    r"\b(amazon|flipkart|myntra|meesho|snapdeal|nykaa|ajio|swiggy|zomato|paytm|phonepe|gpay|"
    r"google pay|bhim|razorpay|mobikwik|jio|airtel|vodafone|bsnl|hdfc|icici|sbi|axis bank|kotak|"
    r"yes bank|bajaj|rbi|npci|trai)\b",
    re.IGNORECASE,
)


def stated_numbers(text: str) -> set[float]:
    """Numbers a text states: digits, "2 lakh", "two", "third" ("3G" is not one)."""
    found: set[float] = set()
    for value, lakh in re.findall(r"\b(\d[\d,]*)\b( lakh)?", text):
        found.add(int(value.replace(",", "")) * (_LAKH if lakh else 1))
    return found | word_numbers(text, STATED_WORDS)


def word_numbers(text: str, words: dict[str, int]) -> set[float]:
    return {words[w] for w in _words(text) if w in words}


def fact_numbers(doc: DocFacts) -> set[float]:
    quantities = [v for v in doc.facts.values() if isinstance(v, Quantity)]
    return {n for q in quantities for n in (q.exact, q.min, q.max) if n is not None}


def contact_details(text: str) -> list[str]:
    return _LONG_NUMBER.findall(_DIGIT_GAP.sub("", text)) + _EMAIL.findall(text)


def shared_runs(text: str, references: Sequence[str], length: int = RUN_WORDS) -> list[str]:
    """Spans of at least `length` words that `text` shares with a reference (case and punctuation
    aside). Overlapping and touching runs are merged into one span."""
    theirs: set[tuple[str, ...]] = set()
    for reference in references:
        theirs.update(_runs(_words(reference), length))
    words = _words(text)
    spans: list[tuple[int, int]] = []
    for start, run in enumerate(_runs(words, length)):
        if run not in theirs:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], start + length)
        else:
            spans.append((start, start + length))
    return [" ".join(words[start:end]) for start, end in spans]


def draft_numbers(text: str, facts: DocFacts) -> set[float]:
    """Every number a generated text claims, including ones glued to letters ("48hrs", "10k")."""
    cleaned = text.lower().replace("third-party", "").replace("third party", "")
    cleaned = re.sub(r":00\b", "", cleaned)
    for term in _fact_words(facts):  # names such as "3g" are not quantities
        if re.search(r"\d", term) and re.search(r"[a-z]", term):
            cleaned = re.sub(rf"\b{term}\b", " ", cleaned)
    found: set[float] = set()
    for value, scale in _AMOUNT.findall(cleaned):
        found.add(float(value.replace(",", "")) * _SCALES.get(scale, 1))
    return found | word_numbers(cleaned, STATED_WORDS)


def _fact_words(facts: DocFacts) -> set[str]:
    return set(
        _words(f"{facts.topic} {facts.model_dump_json(include={'facts'})}".replace("_", " "))
    )


def draft_problems(facts: DocFacts, title: str, body: str, references: Sequence[str]) -> list[str]:
    """Why a generated doc is unusable; empty when it passes.

    Overlaps are quoted from the draft itself, so its writer learns nothing new of a reference.
    """
    problems = _number_problems(facts, f"{title}\n{body}")
    if "\n" in title.strip() or not title.strip():
        problems.append("the title must be one line")
    if not MIN_WORDS <= len(body.split()) <= MAX_WORDS:
        problems.append(f"the body must be {MIN_WORDS} to {MAX_WORDS} words")
    text = f"{title} {body}"
    if contact_details(text):
        problems.append("remove every phone number or email address")
    if REAL_NAMES.search(text):
        problems.append("do not name any real company or regulator")
    runs = shared_runs(text, references)
    if runs:
        quoted = "; ".join(f'"{run}"' for run in runs)
        problems.append(
            "these phrases of yours are too close to an existing document, so reword them, reorder "
            f"their lists or split the sentence: {quoted}"
        )
    return problems


def _number_problems(facts: DocFacts, text: str) -> list[str]:
    wanted, stated = fact_numbers(facts), draft_numbers(text, facts)
    missing = wanted - stated - word_numbers(text, LOOSE_WORDS)
    invented = stated - wanted
    problems = []
    if missing:
        problems.append(f"missing numbers: {_listed(missing)}")
    if invented:
        problems.append(f"numbers that are not in the facts: {_listed(invented)}")
    spelled = set(_SPELLED.findall(text.lower())) - _fact_words(facts)
    if spelled:
        problems.append(f"write digits, not spelled-out numbers: {', '.join(sorted(spelled))}")
    return problems


def _listed(numbers: set[float]) -> str:
    return ", ".join(str(int(n)) if n.is_integer() else str(n) for n in sorted(numbers))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _runs(words: list[str], length: int) -> list[tuple[str, ...]]:
    return [tuple(words[i : i + length]) for i in range(len(words) - length + 1)]
