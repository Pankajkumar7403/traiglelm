"""A seeded plan of training messages: every label is fixed before a word is written (T2.1d).

Label parts come from the teacher's `Scenario`s (ADR-0012); code draws the style and identifiers.
"""

from __future__ import annotations

import calendar
import random
from collections.abc import Mapping, Sequence
from typing import TypeVar, get_args

from pydantic import BaseModel, ConfigDict, TypeAdapter

from triagelm.config import Length, MessagePlanConfig, Tone, Typos
from triagelm.data.scenarios import PaymentMethod, Scenario
from triagelm.schemas import EntityKey, Intent, Language, ToolCall

_T = TypeVar("_T")

_TOOL_CALL: TypeAdapter[ToolCall] = TypeAdapter(ToolCall)
# Read from the contracts, so a new tool arg is never dropped silently.
_TOOL_ARGS: Mapping[str, frozenset[str]] = {
    tool.model_fields["name"].default: frozenset(tool.model_fields["args"].annotation.model_fields)
    for tool in get_args(get_args(ToolCall)[0])
}
_METHOD_TEXT: Mapping[PaymentMethod, str] = {
    "upi": "UPI",
    "card": "card",
    "netbanking": "net banking",
    "wallet": "wallet",
    "cod": "COD",
    "emi": "EMI",
}


class Slot(BaseModel):
    """One entity: how the message shows it and what the label records."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: EntityKey
    written: str
    label: str


class MessageSpec(BaseModel):
    """Everything about one message except its words."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    scenario: Scenario
    language: Language
    tone: Tone
    length: Length
    typos: Typos
    slots: tuple[Slot, ...]

    @property
    def group_id(self) -> str:
        return self.scenario.id

    @property
    def entities(self) -> dict[EntityKey, str]:
        return {slot.key: slot.label for slot in self.slots}

    def tool_call(self) -> ToolCall:
        """The labelled call: the scenario's tool with every identifier it takes (rule 4)."""
        takes = _TOOL_ARGS[self.scenario.tool]
        args: dict[str, str] = {k: v for k, v in self.entities.items() if k in takes}
        if self.scenario.reason is not None:
            args["reason"] = self.scenario.reason
        return _TOOL_CALL.validate_python({"name": self.scenario.tool, "args": args})


def plan_messages(
    scenarios: Sequence[Scenario], n: int, config: MessagePlanConfig
) -> tuple[MessageSpec, ...]:
    """`n` specs, balanced over intents and then scenarios. A longer plan extends a shorter one."""
    by_intent: dict[Intent, list[Scenario]] = {}
    for scenario in scenarios:
        by_intent.setdefault(scenario.intent, []).append(scenario)
    if not by_intent:
        raise ValueError("no scenarios to plan from")
    if len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError("scenario ids repeat, which would merge split groups")
    groups = list(by_intent.values())
    specs = []
    for index in range(n):
        turn, intent = divmod(index, len(groups))
        # One generator per message, so its draws don't depend on the plan's length.
        rng = random.Random(f"{config.seed}:{index}")
        specs.append(_spec(groups[intent][turn % len(groups[intent])], index, config, rng))
    return tuple(specs)


def _spec(
    scenario: Scenario, index: int, config: MessagePlanConfig, rng: random.Random
) -> MessageSpec:
    optional = [key for key in scenario.may if rng.random() < config.optional_slot_rate]
    slots = [_slot(key, scenario, config.year, rng) for key in (*scenario.needs, *optional)]
    if scenario.payment_method is not None:
        method = scenario.payment_method
        slots.append(Slot(key="payment_method", written=_METHOD_TEXT[method], label=method))
    return MessageSpec(
        id=f"gen-{index:05d}",
        scenario=scenario,
        language=_weighted(config.languages, rng),
        tone=_weighted(config.tones, rng),
        length=_weighted(config.lengths, rng),
        typos=_weighted(config.typos, rng),
        slots=tuple(slots),
    )


def _weighted(weights: Mapping[_T, int], rng: random.Random) -> _T:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def _slot(key: EntityKey, scenario: Scenario, year: int, rng: random.Random) -> Slot:
    match key:
        case "product_name":
            label = written = rng.choice(scenario.products)
        case "plan_name":
            label = written = rng.choice(scenario.plans)
        case "date" | "billing_month":
            label, written = _calendar(key == "date", year, rng)
        case _:
            label, written = _identifier(key, rng)
    return Slot(key=key, written=written, label=label)


def _calendar(with_day: bool, year: int, rng: random.Random) -> tuple[str, str]:
    month = rng.randint(1, 12)
    label, written = f"{year}-{month:02d}", f"{calendar.month_name[month]} {year}"
    if not with_day:
        return label, written
    day = rng.randint(1, calendar.monthrange(year, month)[1])
    return f"{label}-{day:02d}", f"{day} {written}"


def _identifier(key: EntityKey, rng: random.Random) -> tuple[str, str]:
    """A made-up identifier: its label form, then how the customer types it."""
    match key:
        case "order_id":
            value = rng.choice(("OD", "ORD", "")) + _digits(rng, rng.choice((6, 8)))
            return value, rng.choice(("", "#")) + value
        case "transaction_id":
            value = rng.choice(("TXN", "T", "UTR")) + _digits(rng, 10)
            return value, value
        case "phone_number":
            value = _digits(rng, 10, first="6789")
            return value, rng.choice(("", "+91 ")) + value
        case "card_last4" | "pincode":
            value = _digits(rng, 4 if key == "card_last4" else 6)
            return value, value
        case "amount":
            number = rng.choice((rng.randrange(49, 1000), rng.randrange(1000, 20000)))
            forms = (f"₹{number:,}", f"{number} rs", f"Rs {number}", f"{number} rupees")
            return str(number), rng.choice(forms)
        case _:
            raise ValueError(f"no identifier can be drawn for {key!r}")


def _digits(rng: random.Random, n: int, first: str = "12345678") -> str:
    return rng.choice(first) + "".join(rng.choices("0123456789", k=n - 1))
