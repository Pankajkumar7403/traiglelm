"""Situations that generated training messages are planned from (T2.1d, ADR-0012).

The open-weight teacher proposes them with their labels (ADR-0012), or the human writes them; this
module says what a valid one is and reads the human's file.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

from triagelm.schemas import ALLOWED_TOOLS, EntityKey, EscalationReason, Intent, ToolName, Urgency

PaymentMethod = Literal["upi", "card", "netbanking", "wallet", "cod", "emi"]
# A product or plan name as its label records it: lower case.
Name = Annotated[
    str, StringConstraints(pattern=r"^[a-z0-9]+(?: [a-z0-9]+){0,3}$", min_length=3, max_length=40)
]
# Things called a card or a wallet that nobody pays with.
_OTHER_CARDS = (
    "sim", "gift", "pan", "aadhaar", "id", "identity", "voter", "ration", "memory", "sd",
    "greeting", "graphics", "business",
)  # fmt: skip
_OTHER_WALLETS = ("leather", "physical")


def _not_after(words: tuple[str, ...]) -> str:
    return "".join(rf"(?<!\b{word} )" for word in words)


_INSTRUMENTS: dict[PaymentMethod, re.Pattern[str]] = {
    "upi": re.compile(r"\bupi\b"),
    "card": re.compile(rf"{_not_after(_OTHER_CARDS)}\bcards?\b"),
    "netbanking": re.compile(r"\bnet ?banking\b"),
    "wallet": re.compile(rf"{_not_after(_OTHER_WALLETS)}\bwallets?\b"),
    "cod": re.compile(r"\bcod\b|\bcash on delivery\b"),
    "emi": re.compile(r"\bemis?\b|\binstal?lments?\b"),
}

# What docs/TAXONOMY.md fixes for a label, whatever the situation.
_REASON_OF: Mapping[Intent, EscalationReason] = {
    Intent.UNAUTHORIZED_TRANSACTION: "fraud",
    Intent.REQUEST_HUMAN: "customer_request",
}
_METHOD_OF: Mapping[Intent, PaymentMethod] = {
    Intent.EMI_QUERY: "emi",
    Intent.CARD_BLOCKED: "card",
    Intent.WALLET_ISSUE: "wallet",
}
_ALWAYS_HIGH: frozenset[EscalationReason] = frozenset({"fraud", "legal", "abuse"})
# A situation with an identifier or a date would put an entity in the message that no slot records.
# "May" is left out (mostly the verb), and 4G or 5G is allowed.
_SPECIFICS = re.compile(
    r"\d(?!g\b)|\b(?:january|february|march|april|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)


def named_instruments(text: str) -> frozenset[PaymentMethod]:
    """Payment instruments an English text names."""
    lowered = text.lower().replace("-", " ")
    return frozenset(m for m, pattern in _INSTRUMENTS.items() if pattern.search(lowered))


class Scenario(BaseModel):
    """One situation, with everything about its label that a message must fit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9_-]+$")  # also the split group (DATA_SPEC)
    intent: Intent
    situation: str = Field(min_length=10, max_length=200)
    urgency: Urgency
    tool: ToolName
    reason: EscalationReason | None = None
    payment_method: PaymentMethod | None = None  # the instrument every message names
    needs: tuple[EntityKey, ...] = ()  # identifiers in every message
    may: tuple[EntityKey, ...] = ()  # identifiers in some messages
    products: tuple[Name, ...] = ()
    plans: tuple[Name, ...] = ()

    @model_validator(mode="after")
    def _is_a_valid_label(self) -> Self:
        if self.tool not in ALLOWED_TOOLS[self.intent]:
            raise ValueError(f"tool {self.tool!r} is not allowed for {self.intent.value!r}")
        if (self.reason is not None) != (self.tool == "escalate_to_human"):
            raise ValueError("a reason goes with escalate_to_human, and only with it")
        fixed = _REASON_OF.get(self.intent, self.reason)
        if self.reason != fixed:
            raise ValueError(f"the reason for {self.intent.value!r} is always {fixed!r}")
        if self.reason in _ALWAYS_HIGH and self.urgency != Urgency.HIGH:
            raise ValueError(f"{self.reason!r} is always high urgency")
        return self

    @model_validator(mode="after")
    def _entities_are_consistent(self) -> Self:
        keys = (*self.needs, *self.may)
        if len(set(keys)) != len(keys):
            raise ValueError("an entity key is listed twice")
        if "payment_method" in keys:
            raise ValueError("payment_method has its own field")
        if ("product_name" in keys) != bool(self.products):
            raise ValueError("give products exactly when product_name is used")
        if ("plan_name" in keys) != bool(self.plans):
            raise ValueError("give plans exactly when plan_name is used")
        if any(name.replace(" ", "").isdigit() for name in (*self.products, *self.plans)):
            raise ValueError("a product or plan name needs a letter")
        return self

    @model_validator(mode="after")
    def _situation_matches_the_entities(self) -> Self:
        if _SPECIFICS.search(self.situation):
            raise ValueError("the situation must not contain digits or calendar dates")
        method = _METHOD_OF.get(self.intent, self.payment_method)
        if self.payment_method != method:
            raise ValueError(f"the payment_method for {self.intent.value!r} is always {method!r}")
        undeclared = named_instruments(self.situation) - {self.payment_method}
        if self.intent == Intent.EMI_QUERY:
            undeclared -= {"card"}  # EMIs run on a card; the label is still `emi`
        if undeclared:
            raise ValueError(f"the situation names {sorted(undeclared)}, not its payment_method")
        return self


_SCENARIOS: TypeAdapter[tuple[Scenario, ...]] = TypeAdapter(tuple[Scenario, ...])


def load_human_scenarios(path: Path) -> tuple[Scenario, ...]:
    """Situations and labels the human wrote, apart from the teacher's recorded set."""
    scenarios = _SCENARIOS.validate_json(path.read_bytes())
    if len({s.id for s in scenarios}) != len(scenarios):
        raise ValueError(f"{path}: scenario ids repeat")
    return scenarios
