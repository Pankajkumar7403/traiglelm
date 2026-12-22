"""The seeded message plan (T2.1d1): deterministic, balanced, and always a valid label."""

import random
import re
from collections import Counter
from pathlib import Path
from typing import get_args

import pytest

from triagelm.config import MessagePlanConfig, load_message_plan_config
from triagelm.data.message_plan import MessageSpec, _identifier, plan_messages
from triagelm.data.scenarios import Scenario
from triagelm.schemas import (
    ALLOWED_TOOLS,
    EntityKey,
    EvalRecord,
    Intent,
    Language,
    SupportMessage,
    TriageOutput,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_message_plan_config(ROOT / "configs" / "message_plan.yaml")
KEYS = tuple(k for k in get_args(EntityKey) if k != "payment_method")
PER_INTENT = 3
REASONS = {Intent.UNAUTHORIZED_TRANSACTION: "fraud", Intent.REQUEST_HUMAN: "customer_request"}
METHODS = {Intent.EMI_QUERY: "emi", Intent.CARD_BLOCKED: "card", Intent.WALLET_ISSUE: "wallet"}


def _scenario(intent: Intent, number: int) -> Scenario:
    """A placeholder with every key; the first of each intent has all of them in every message."""
    tool = sorted(ALLOWED_TOOLS[intent])[number % len(ALLOWED_TOOLS[intent])]
    escalated = tool == "escalate_to_human"
    return Scenario.model_validate(
        {
            "id": f"{intent.value}-{number:02d}",
            "intent": intent,
            "situation": "placeholder situation",
            "urgency": "high" if escalated else "low",
            "tool": tool,
            "reason": REASONS.get(intent, "legal") if escalated else None,
            "payment_method": METHODS.get(intent, "upi" if number == 1 else None),
            "needs": KEYS if number == 0 else (),
            "may": () if number == 0 else KEYS,
            "products": ("lamp", "kettle"),
            "plans": ("basic pack",),
        }
    )


SCENARIOS = [_scenario(intent, n) for intent in Intent for n in range(PER_INTENT)]
PLAN = plan_messages(SCENARIOS, len(SCENARIOS) * 10, CONFIG)
LABEL_FORMS: dict[EntityKey, str] = {
    "order_id": r"(OD|ORD)?\d{6,8}",
    "transaction_id": r"(TXN|T|UTR)\d{10}",
    "amount": r"[1-9]\d*",
    "payment_method": r"upi|card|wallet|emi",
    "card_last4": r"\d{4}",
    "phone_number": r"[6-9]\d{9}",
    "pincode": r"[1-8]\d{5}",
    "date": rf"{CONFIG.year}-\d\d-\d\d",
    "billing_month": rf"{CONFIG.year}-\d\d",
    "product_name": r"lamp|kettle",
    "plan_name": r"basic pack",
}
MONTHS = "January February March April May June July August September October November December"


def test_the_same_config_gives_the_same_plan_and_another_seed_does_not() -> None:
    other = CONFIG.model_copy(update={"seed": CONFIG.seed + 1})

    assert plan_messages(SCENARIOS, 200, CONFIG) == PLAN[:200]
    assert plan_messages(SCENARIOS, 200, other) != PLAN[:200]


def test_a_longer_plan_extends_a_shorter_one() -> None:
    assert plan_messages(SCENARIOS, 40, CONFIG) == plan_messages(SCENARIOS, 90, CONFIG)[:40]


def test_scenarios_are_balanced_and_ids_are_unique_and_neutral() -> None:
    assert set(Counter(s.group_id for s in PLAN).values()) == {10}
    assert len({s.id for s in PLAN}) == len(PLAN)
    assert not any(i.value in s.id for s in PLAN for i in Intent)


def test_an_intent_with_fewer_scenarios_still_gets_as_many_messages() -> None:
    fewer = [s for s in SCENARIOS if s.intent != Intent.FEEDBACK or s.id == "feedback-00"]
    counts = Counter(s.scenario.intent for s in plan_messages(fewer, 330, CONFIG))
    assert set(counts.values()) == {10}


def test_languages_follow_the_weights() -> None:
    total = sum(CONFIG.languages.values())
    for language in Language:
        share = sum(s.language == language for s in PLAN) / len(PLAN)
        assert share == pytest.approx(CONFIG.languages[language] / total, abs=0.05)


def _label(spec: MessageSpec) -> TriageOutput:
    label = TriageOutput(
        intent=spec.scenario.intent,
        entities=spec.entities,
        urgency=spec.scenario.urgency,
        language=spec.language,
        tool_call=spec.tool_call(),
        reply="ok",
    )
    EvalRecord(
        message=SupportMessage(id=spec.id, text="text"),
        label=label,
        source="plan",
        split="train",
        provenance="open_weight",
    )
    return label


def test_every_spec_is_a_valid_label_with_each_identifier_copied_into_the_args() -> None:
    for spec in PLAN:
        args = _label(spec).tool_call.args
        given = args.model_dump(exclude_none=True, exclude={"reason"})
        takes = type(args).model_fields.keys() - {"reason"}
        assert given == {k: v for k, v in spec.entities.items() if k in takes}, spec.id


def test_slots_follow_the_scenario_and_the_label_conventions() -> None:
    for spec in PLAN:
        scenario, keys = spec.scenario, set(spec.entities)
        assert set(scenario.needs) <= keys
        assert ("payment_method" in keys) == (scenario.payment_method is not None)
        for slot in spec.slots:
            assert re.fullmatch(LABEL_FORMS[slot.key], slot.label), (spec.id, slot)
    optional = [s for s in PLAN if s.scenario.may]
    drawn = sum("amount" in s.entities for s in optional) / len(optional)
    assert drawn == pytest.approx(CONFIG.optional_slot_rate, abs=0.05)


def test_the_written_form_says_the_same_as_the_label() -> None:
    for slot in (slot for spec in PLAN for slot in spec.slots):
        if slot.key in ("date", "billing_month"):
            *day, month, year = slot.written.split()
            number = MONTHS.split().index(month) + 1
            parts = [year, f"{number:02d}", *(f"{int(d):02d}" for d in day)]
            assert "-".join(parts) == slot.label
        else:
            assert slot.label in slot.written.lower().replace(",", "") or slot.label in slot.written


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        (
            {"intent": "refund_status", "tool": "get_refund_status", "needs": ["order_id"]},
            {"order_id": "order_id"},
        ),
        (
            {
                "intent": "payment_failed",
                "tool": "get_transaction_status",
                "needs": ["amount", "transaction_id", "pincode"],
            },
            {"amount": "amount", "transaction_id": "transaction_id"},
        ),
        (
            {"intent": "network_issue", "tool": "check_service_status", "needs": ["pincode"]},
            {"pincode": "pincode"},
        ),
        (
            {
                "intent": "bill_query",
                "tool": "get_bill_details",
                "needs": ["billing_month", "amount"],
            },
            {"billing_month": "billing_month"},
        ),
        ({"intent": "kyc_issue", "tool": "get_kyc_status", "needs": ["phone_number"]}, {}),
    ],
)
def test_the_tool_call_takes_exactly_the_args_its_tool_has(
    label: dict[str, object], expected: dict[str, str]
) -> None:
    raw = {"id": "x-00", "situation": "placeholder situation", "urgency": "medium"} | label
    (spec,) = plan_messages([Scenario.model_validate(raw)], 1, CONFIG)

    call = spec.tool_call().model_dump(exclude_none=True)

    values = {arg: spec.entities[key] for arg, key in expected.items()}
    assert call == {"name": label["tool"], "args": values}


def test_an_escalation_carries_the_scenario_reason() -> None:
    raw = {"id": "x-00", "situation": "placeholder situation", "urgency": "high"}
    raw |= {"intent": "complaint", "tool": "escalate_to_human", "reason": "abuse"}
    (spec,) = plan_messages([Scenario.model_validate(raw)], 1, CONFIG)

    assert spec.tool_call().model_dump() == {
        "name": "escalate_to_human",
        "args": {"reason": "abuse"},
    }


@pytest.mark.parametrize(
    ("method", "written"),
    [
        ("upi", "UPI"),
        ("card", "card"),
        ("netbanking", "net banking"),
        ("wallet", "wallet"),
        ("cod", "COD"),
        ("emi", "EMI"),
    ],
)
def test_each_instrument_has_a_written_form(method: str, written: str) -> None:
    raw = {"id": "x-00", "situation": "placeholder situation", "urgency": "low", "tool": "none"}
    raw |= {"intent": "policy_query", "payment_method": method}
    (spec,) = plan_messages([Scenario.model_validate(raw)], 1, CONFIG)

    (slot,) = spec.slots
    assert (slot.key, slot.label, slot.written) == ("payment_method", method, written)


def test_repeated_scenario_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="ids repeat"):
        plan_messages([SCENARIOS[0], SCENARIOS[0]], 5, CONFIG)


def test_an_empty_scenario_list_raises() -> None:
    with pytest.raises(ValueError, match="no scenarios"):
        plan_messages([], 5, CONFIG)


def test_a_key_without_a_generator_raises_instead_of_guessing() -> None:
    with pytest.raises(ValueError, match="payment_method"):
        _identifier("payment_method", random.Random(0))


def test_a_zero_weight_is_refused() -> None:
    raw = CONFIG.model_dump() | {"typos": {"none": 0}}
    with pytest.raises(ValueError, match="typos"):
        MessagePlanConfig.model_validate(raw)
