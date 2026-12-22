"""Checks a generated policy doc must pass (T2.1c)."""

from datetime import date

import pytest

from triagelm.data.kb_checks import contact_details, draft_problems, shared_runs
from triagelm.data.kb_facts import DocFacts, Quantity
from triagelm.schemas import Intent

FACTS = DocFacts(
    id="wallet-caps",
    domain="payments",
    intents=(Intent.WALLET_ISSUE,),
    effective_date=date(2026, 1, 1),
    topic="wallet_caps",
    facts={"cap": Quantity(max=200000, unit="rupees"), "once": Quantity(exact=1, unit="times")},
)
FILLER = " ".join(["plain"] * 50)
GOOD = f"We let one wallet hold up to 2 lakh rupees. {FILLER}"
V0 = "Wallets with full KYC can hold a balance of up to the stated limit at any time."


def test_a_faithful_draft_has_no_problems() -> None:
    assert draft_problems(FACTS, "Wallet caps", GOOD, [V0]) == []


@pytest.mark.parametrize(
    ("title", "body", "problem"),
    [
        ("Caps", f"We let one wallet hold money. {FILLER}", "missing numbers: 200000"),
        ("Caps", f"{GOOD} It resets after 45 days.", "numbers that are not in the facts: 45"),
        ("Caps", "Up to 2 lakh rupees, once.", "50 to 200 words"),
        ("Caps", f"{GOOD} {FILLER} {FILLER} {FILLER}", "50 to 200 words"),
        ("Caps", f"{GOOD} Write to help@shop.in today.", "phone number or email"),
        ("Caps", f"{GOOD} Pay through Paytm.", "real company"),
        ("Two\nlines", GOOD, "one line"),
        ("  ", GOOD, "one line"),
        ("Refunds in 7 days", GOOD, "numbers that are not in the facts: 7"),
        ("Caps", f"{GOOD} Wait 48hrs.", "numbers that are not in the facts: 48"),
        ("Caps", f"{GOOD} Pay INR200.", "numbers that are not in the facts: 200"),
        ("Caps", f"{GOOD} Up to 10k more.", "numbers that are not in the facts: 10000"),
        ("Caps", f"{GOOD} Never above 3 lakhs.", "numbers that are not in the facts: 300000"),
        ("Caps", f"{GOOD} A 3-lakh limit.", "numbers that are not in the facts: 300000"),
        ("Caps", f"{GOOD} Never above 1 crore.", "numbers that are not in the facts: 10000000"),
        ("Caps", f"{GOOD} Half of it.", "spelled-out numbers: half"),
        ("Caps", f"{GOOD} We reply in thirty days.", "spelled-out numbers: thirty"),
        ("Caps", f"{GOOD} Due on the fifth.", "spelled-out numbers: fifth"),
        ("Caps", f"{GOOD} {V0}", "too close to an existing document"),
    ],
)
def test_each_problem_is_named(title: str, body: str, problem: str) -> None:
    problems = draft_problems(FACTS, title, body, [V0])

    assert any(problem in p for p in problems), problems


def test_an_overlap_is_quoted_from_the_draft_and_nothing_more_of_the_reference() -> None:
    body = f"{GOOD} Wallets with full KYC can hold a balance of plenty."

    (problem,) = draft_problems(FACTS, "Caps", body, [V0])

    assert '"wallets with full kyc can hold a balance of"' in problem
    assert "stated limit" not in problem


def test_shared_runs_ignore_case_punctuation_and_shorter_overlaps() -> None:
    assert shared_runs("a B, c d e f g h!", ["x a b c d e f g h y"], 8) == ["a b c d e f g h"]
    assert shared_runs("a b c d e f g h i j", ["a b c d e f g h i"], 8) == ["a b c d e f g h i"]
    twice = "a b c d e f g h x a b c d e f g h"
    assert shared_runs(twice, ["a b c d e f g h"], 8) == ["a b c d e f g h"] * 2
    assert shared_runs("a b c d e f g", ["a b c d e f g"], 8) == []
    assert shared_runs("za b c d e f g h", ["a b c d e f g h"], 8) == []


def test_contact_details() -> None:
    assert contact_details("call +91 98765-43210 now")
    assert contact_details("up to 10,000 rupees within 2 to 5 days") == []


@pytest.mark.parametrize(
    "extra",
    [
        "2 Lakh is the most.",
        "2 lakhs is the most.",
        "Ask a third-party bank.",
        "Opens at 8:00 AM.",
        "Use 3G mode.",
    ],
)
def test_harmless_forms_are_not_counted_as_new_numbers(extra: str) -> None:
    facts = FACTS.model_copy(
        update={
            "facts": {
                "cap": Quantity(max=200000, unit="rupees"),
                "opens": Quantity(exact=8, unit="am"),
                "mode": "network_mode_3g_only",
            }
        }
    )
    body = f"We open at 8 and hold up to 2 lakh rupees. {FILLER} {extra}"

    assert draft_problems(facts, "Caps", body, []) == []
