"""Contracts shared by every package. Imports nothing from the project.

Changing a field or protocol here is an interface change: write an ADR first.
The v1 taxonomy is recorded in ADR-0004; definitions for labellers live in docs/TAXONOMY.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Any, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Intent(StrEnum):
    """v1 taxonomy: 33 intents across orders, payments, telecom, account and general."""

    # Orders
    ORDER_STATUS = "order_status"
    DELIVERY_DELAYED = "delivery_delayed"
    CANCEL_ORDER = "cancel_order"
    RETURN_REQUEST = "return_request"
    EXCHANGE_REQUEST = "exchange_request"
    REFUND_STATUS = "refund_status"
    WRONG_ITEM = "wrong_item"
    DAMAGED_ITEM = "damaged_item"
    MISSING_ITEM = "missing_item"
    CHANGE_DELIVERY_ADDRESS = "change_delivery_address"
    # Payments
    PAYMENT_FAILED = "payment_failed"
    DOUBLE_CHARGED = "double_charged"
    UNAUTHORIZED_TRANSACTION = "unauthorized_transaction"
    CARD_BLOCKED = "card_blocked"
    KYC_ISSUE = "kyc_issue"
    EMI_QUERY = "emi_query"
    CASHBACK_MISSING = "cashback_missing"
    WALLET_ISSUE = "wallet_issue"
    # Telecom
    NETWORK_ISSUE = "network_issue"
    RECHARGE_NOT_CREDITED = "recharge_not_credited"
    BILL_QUERY = "bill_query"
    PLAN_CHANGE = "plan_change"
    SIM_ISSUE = "sim_issue"
    DATA_BALANCE = "data_balance"
    # Account
    LOGIN_ISSUE = "login_issue"
    OTP_NOT_RECEIVED = "otp_not_received"
    UPDATE_ACCOUNT_DETAILS = "update_account_details"
    CLOSE_ACCOUNT = "close_account"
    # General
    POLICY_QUERY = "policy_query"
    COMPLAINT = "complaint"
    REQUEST_HUMAN = "request_human"
    FEEDBACK = "feedback"
    OTHER = "other"


class Urgency(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Language(StrEnum):
    ENGLISH = "en"
    HINDI = "hi"
    HINGLISH = "hinglish"


EntityKey = Literal[
    "order_id",
    "transaction_id",
    "amount",
    "payment_method",
    "card_last4",
    "phone_number",
    "pincode",
    "date",
    "billing_month",
    "product_name",
    "plan_name",
]

EscalationReason = Literal[
    "fraud", "legal", "abuse", "repeat_contact", "policy_exception", "customer_request"
]

NonEmptyStr = Annotated[str, Field(min_length=1)]


class _Strict(BaseModel):
    # Defaulted fields are still required in the serialization schema: see output_json_schema.
    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )


class SupportMessage(_Strict):
    id: str
    text: str = Field(min_length=1, max_length=4000)
    order_context: dict[str, str] | None = None


# Who wrote a piece of text. Frontier-API text must never reach training data (ADR-0002, ADR-0005).
Provenance = Literal["human", "open_weight", "frontier_draft"]
TRAINABLE_PROVENANCE: frozenset[Provenance] = frozenset({"human", "open_weight"})


class PolicySnippet(_Strict):
    doc_id: str
    text: str
    provenance: Provenance  # training code must check it against TRAINABLE_PROVENANCE
    score: float = 0.0


# Tool arguments. Identifier args are optional: support chats are authenticated, so the
# backend can look up the customer's recent items when the message gives no ID (ADR-0004).


class NoArgs(_Strict):
    pass


class OrderArgs(_Strict):
    order_id: NonEmptyStr | None = None


class TransactionArgs(_Strict):
    transaction_id: NonEmptyStr | None = None
    amount: NonEmptyStr | None = None


class ServiceArgs(_Strict):
    pincode: NonEmptyStr | None = None
    phone_number: NonEmptyStr | None = None


class BillArgs(_Strict):
    phone_number: NonEmptyStr | None = None
    billing_month: NonEmptyStr | None = None


class EscalationArgs(_Strict):
    reason: EscalationReason


# One model per tool; `name` discriminates the union so constrained decoding can enforce args.


class GetOrderStatus(_Strict):
    name: Literal["get_order_status"] = "get_order_status"
    args: OrderArgs = Field(default_factory=OrderArgs)


class CancelOrder(_Strict):
    name: Literal["cancel_order"] = "cancel_order"
    args: OrderArgs = Field(default_factory=OrderArgs)


class GetRefundStatus(_Strict):
    name: Literal["get_refund_status"] = "get_refund_status"
    args: OrderArgs = Field(default_factory=OrderArgs)


class GetTransactionStatus(_Strict):
    name: Literal["get_transaction_status"] = "get_transaction_status"
    args: TransactionArgs = Field(default_factory=TransactionArgs)


class GetKycStatus(_Strict):
    name: Literal["get_kyc_status"] = "get_kyc_status"
    args: NoArgs = Field(default_factory=NoArgs)


class CheckServiceStatus(_Strict):
    name: Literal["check_service_status"] = "check_service_status"
    args: ServiceArgs = Field(default_factory=ServiceArgs)


class GetBillDetails(_Strict):
    name: Literal["get_bill_details"] = "get_bill_details"
    args: BillArgs = Field(default_factory=BillArgs)


class EscalateToHuman(_Strict):
    name: Literal["escalate_to_human"] = "escalate_to_human"
    args: EscalationArgs


class NoTool(_Strict):
    """No tool needed: the reply answers from the policy KB."""

    name: Literal["none"] = "none"
    args: NoArgs = Field(default_factory=NoArgs)


ToolCall = Annotated[
    GetOrderStatus
    | CancelOrder
    | GetRefundStatus
    | GetTransactionStatus
    | GetKycStatus
    | CheckServiceStatus
    | GetBillDetails
    | EscalateToHuman
    | NoTool,
    Field(discriminator="name"),
]

ToolName = Literal[
    "get_order_status",
    "cancel_order",
    "get_refund_status",
    "get_transaction_status",
    "get_kyc_status",
    "check_service_status",
    "get_bill_details",
    "escalate_to_human",
    "none",
]


def _allowed(*tools: ToolName) -> frozenset[ToolName]:
    """Escalation is always an acceptable action, whatever the intent."""
    return frozenset((*tools, "escalate_to_human"))


ALLOWED_TOOLS: Mapping[Intent, frozenset[ToolName]] = MappingProxyType(
    {
        Intent.ORDER_STATUS: _allowed("get_order_status"),
        Intent.DELIVERY_DELAYED: _allowed("get_order_status"),
        Intent.CANCEL_ORDER: _allowed("cancel_order"),
        Intent.RETURN_REQUEST: _allowed("get_order_status", "none"),
        Intent.EXCHANGE_REQUEST: _allowed("get_order_status", "none"),
        Intent.REFUND_STATUS: _allowed("get_refund_status"),
        Intent.WRONG_ITEM: _allowed("get_order_status", "none"),
        Intent.DAMAGED_ITEM: _allowed("get_order_status", "none"),
        Intent.MISSING_ITEM: _allowed("get_order_status", "none"),
        Intent.CHANGE_DELIVERY_ADDRESS: _allowed("get_order_status", "none"),
        Intent.PAYMENT_FAILED: _allowed("get_transaction_status"),
        Intent.DOUBLE_CHARGED: _allowed("get_transaction_status"),
        Intent.UNAUTHORIZED_TRANSACTION: _allowed(),
        Intent.CARD_BLOCKED: _allowed("none"),
        Intent.KYC_ISSUE: _allowed("get_kyc_status"),
        Intent.EMI_QUERY: _allowed("none"),
        Intent.CASHBACK_MISSING: _allowed("get_transaction_status", "none"),
        Intent.WALLET_ISSUE: _allowed("get_transaction_status", "none"),
        Intent.NETWORK_ISSUE: _allowed("check_service_status"),
        Intent.RECHARGE_NOT_CREDITED: _allowed("get_transaction_status"),
        Intent.BILL_QUERY: _allowed("get_bill_details"),
        Intent.PLAN_CHANGE: _allowed("none"),
        Intent.SIM_ISSUE: _allowed("check_service_status", "none"),
        Intent.DATA_BALANCE: _allowed("get_bill_details"),
        Intent.LOGIN_ISSUE: _allowed("none"),
        Intent.OTP_NOT_RECEIVED: _allowed("none"),
        Intent.UPDATE_ACCOUNT_DETAILS: _allowed("none"),
        Intent.CLOSE_ACCOUNT: _allowed("none"),
        Intent.POLICY_QUERY: _allowed("none"),
        Intent.COMPLAINT: _allowed("none"),
        Intent.REQUEST_HUMAN: _allowed(),
        Intent.FEEDBACK: _allowed("none"),
        Intent.OTHER: _allowed("none"),
    }
)


class TriageOutput(_Strict):
    """What the model must emit. Validated on every prediction (structure only)."""

    intent: Intent
    entities: dict[EntityKey, NonEmptyStr] = Field(default_factory=dict)
    urgency: Urgency
    language: Language
    tool_call: ToolCall
    reply: str = Field(min_length=1, max_length=1000)


def output_json_schema() -> dict[str, Any]:
    """The schema constrained decoding must use for `TriageOutput`.

    Serialization mode marks defaulted fields (tool `name`, `args`, `entities`) as required, so a
    schema-following decoder can't omit the tool name that discriminates the `ToolCall` union.
    """
    return TriageOutput.model_json_schema(mode="serialization")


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
    """A labelled example. Labels must also respect ALLOWED_TOOLS; predictions need not."""

    message: SupportMessage
    label: TriageOutput
    source: str
    split: Split

    @model_validator(mode="after")
    def _tool_allowed_for_intent(self) -> Self:
        tool, intent = self.label.tool_call.name, self.label.intent
        if tool not in ALLOWED_TOOLS[intent]:
            raise ValueError(f"tool {tool!r} is not allowed for intent {intent.value!r}")
        return self


class TriageModel(Protocol):
    """Every system compared in the eval (base, student, frontier, cascade) implements this."""

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction: ...


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[PolicySnippet]: ...
