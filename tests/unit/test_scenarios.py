"""What a valid scenario is (T2.1d1)."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from triagelm.data.scenarios import Scenario, load_human_scenarios, named_instruments

BASE = {
    "id": "feedback-00",
    "intent": "feedback",
    "situation": "Happy with how quickly the parcel came",
    "urgency": "low",
    "tool": "none",
}
ESCALATE = {"tool": "escalate_to_human", "urgency": "high"}


def test_a_valid_scenario_with_names_and_an_instrument() -> None:
    raw = BASE | {
        "situation": "Paid by card for headphones and loves them",
        "payment_method": "card",
        "needs": ["product_name"],
        "products": ["headphones"],
    }
    assert Scenario.model_validate(raw).payment_method == "card"


def test_a_network_generation_is_not_an_identifier() -> None:
    raw = BASE | {"situation": "Happy that 5G works at home"}
    assert Scenario.model_validate(raw).situation.endswith("home")


def test_an_emi_situation_may_name_the_card_it_runs_on() -> None:
    raw = BASE | {"intent": "emi_query", "payment_method": "emi"}
    raw["situation"] = "Wants to convert a credit card purchase to EMI"
    assert Scenario.model_validate(raw).payment_method == "emi"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tool": "cancel_order"}, "not allowed"),
        ({"tool": "escalate_to_human"}, "a reason goes with"),
        ({"reason": "fraud"}, "a reason goes with"),
        ({"needs": ["amount"], "may": ["amount"]}, "listed twice"),
        ({"needs": ["payment_method"]}, "its own field"),
        ({"needs": ["product_name"]}, "give products"),
        ({"products": ["headphones"]}, "give products"),
        ({"may": ["plan_name"]}, "give plans"),
        ({"plans": ["family pack"]}, "give plans"),
        ({"may": ["product_name"], "products": ["Headphones!"]}, "products"),
        ({"situation": "Happy that the wallet is quick"}, "names"),
        ({"situation": "Happy with wallet and UPI", "payment_method": "upi"}, "wallet"),
        ({"may": ["plan_name"], "plans": ["499"]}, "needs a letter"),
        ({"situation": "Happy with order 48213 today"}, "digits or calendar dates"),
        ({"situation": "Happy since the last week of June"}, "digits or calendar dates"),
        ({"intent": "emi_query"}, "always 'emi'"),
        ({"intent": "card_blocked", "payment_method": "upi"}, "always 'card'"),
        ({"intent": "wallet_issue"}, "always 'wallet'"),
        (ESCALATE | {"intent": "unauthorized_transaction", "reason": "legal"}, "always 'fraud'"),
        (ESCALATE | {"intent": "request_human", "reason": "legal"}, "always 'customer_request'"),
        (ESCALATE | {"reason": "legal", "urgency": "medium"}, "always high"),
    ],
)
def test_an_inconsistent_scenario_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Scenario.model_validate(BASE | change)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Paid with UPI", {"upi"}),
        ("Debit card was declined", {"card"}),
        ("Lost the SIM card and wants a gift card", set()),
        ("Used net-banking, then Cash on Delivery", {"netbanking", "cod"}),
        ("Money missing from wallet", {"wallet"}),
        ("Memory card and voter ID card are missing", set()),
        ("Received a torn leather wallet", set()),
        ("Paid card bill twice", {"card"}),
        ("Asks about monthly instalments", {"emi"}),
        ("Wants installments", {"emi"}),
        ("Upset about the discarded parcel", set()),
    ],
)
def test_named_instruments(text: str, expected: set[str]) -> None:
    assert named_instruments(text) == expected


def test_human_scenarios_load_as_written(tmp_path: Path) -> None:
    path = tmp_path / "human.json"
    path.write_text(json.dumps([BASE]), encoding="utf-8")

    assert load_human_scenarios(path) == (Scenario.model_validate(BASE),)


def test_an_invalid_human_scenario_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "human.json"
    path.write_text(json.dumps([BASE | {"tool": "get_order_status"}]), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_human_scenarios(path)


def test_repeated_human_ids_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "human.json"
    path.write_text(json.dumps([BASE, BASE]), encoding="utf-8")

    with pytest.raises(ValueError, match="repeat"):
        load_human_scenarios(path)
