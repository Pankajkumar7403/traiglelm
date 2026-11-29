"""Contracts shared by every package. Imports nothing from the project.

Changing a field or protocol here is an interface change: write an ADR first.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Intent(StrEnum):
    """Starter taxonomy. Expand to 30-35 intents in task T0.2."""

    REFUND_STATUS = "refund_status"
    ORDER_STATUS = "order_status"
    CANCEL_ORDER = "cancel_order"
    PAYMENT_FAILED = "payment_failed"
    KYC_ISSUE = "kyc_issue"
    COMPLAINT = "complaint"
    OTHER = "other"


class Urgency(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Language(StrEnum):
    ENGLISH = "en"
    HINDI = "hi"
    HINGLISH = "hinglish"


ToolName = Literal[
    "get_refund_status",
    "get_order_status",
    "cancel_order",
    "retry_payment",
    "start_kyc",
    "escalate_to_human",
    "none",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SupportMessage(_Strict):
    id: str
    text: str = Field(min_length=1, max_length=4000)
    order_context: dict[str, str] | None = None


class PolicySnippet(_Strict):
    doc_id: str
    text: str
    score: float = 0.0


class ToolCall(_Strict):
    name: ToolName
    args: dict[str, str] = Field(default_factory=dict)


class TriageOutput(_Strict):
    """What the model must emit. Validated on every prediction."""

    intent: Intent
    entities: dict[str, str] = Field(default_factory=dict)
    urgency: Urgency
    language: Language
    tool_call: ToolCall
    reply: str = Field(max_length=1000)

    @field_validator("entities")
    @classmethod
    def _entity_keys_are_snake_case(cls, v: dict[str, str]) -> dict[str, str]:
        bad = [k for k in v if not k.replace("_", "").isalnum() or k.lower() != k]
        if bad:
            raise ValueError(f"entity keys must be lower snake_case: {bad}")
        return v


Route = Literal["student", "frontier"]


class TriagePrediction(_Strict):
    """A system's answer plus metadata the harness and cascade need."""

    output: TriageOutput | None  # None when the raw output failed validation
    raw_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    route: Route = "student"
    latency_ms: float = Field(ge=0.0)


Split = Literal["train", "dev", "test_frozen"]


class EvalRecord(_Strict):
    message: SupportMessage
    label: TriageOutput
    source: str
    split: Split


class TriageModel(Protocol):
    """Every system compared in the eval (base, student, frontier, cascade) implements this."""

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction: ...


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[PolicySnippet]: ...
