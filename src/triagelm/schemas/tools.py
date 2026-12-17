"""Tool calls the model may emit, and which tools a label may use for each intent."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import Field

from triagelm.schemas._base import NonEmptyStr, StrictModel
from triagelm.schemas.taxonomy import EscalationReason, Intent

# Tool arguments. Identifier args are optional: support chats are authenticated, so the
# backend can look up the customer's recent items when the message gives no ID (ADR-0004).


class NoArgs(StrictModel):
    pass


class OrderArgs(StrictModel):
    order_id: NonEmptyStr | None = None


class TransactionArgs(StrictModel):
    transaction_id: NonEmptyStr | None = None
    amount: NonEmptyStr | None = None


class ServiceArgs(StrictModel):
    pincode: NonEmptyStr | None = None
    phone_number: NonEmptyStr | None = None


class BillArgs(StrictModel):
    phone_number: NonEmptyStr | None = None
    billing_month: NonEmptyStr | None = None


class EscalationArgs(StrictModel):
    reason: EscalationReason


# One model per tool; `name` discriminates the union so constrained decoding can enforce args.


class GetOrderStatus(StrictModel):
    name: Literal["get_order_status"] = "get_order_status"
    args: OrderArgs = Field(default_factory=OrderArgs)


class CancelOrder(StrictModel):
    name: Literal["cancel_order"] = "cancel_order"
    args: OrderArgs = Field(default_factory=OrderArgs)


class GetRefundStatus(StrictModel):
    name: Literal["get_refund_status"] = "get_refund_status"
    args: OrderArgs = Field(default_factory=OrderArgs)


class GetTransactionStatus(StrictModel):
    name: Literal["get_transaction_status"] = "get_transaction_status"
    args: TransactionArgs = Field(default_factory=TransactionArgs)


class GetKycStatus(StrictModel):
    name: Literal["get_kyc_status"] = "get_kyc_status"
    args: NoArgs = Field(default_factory=NoArgs)


class CheckServiceStatus(StrictModel):
    name: Literal["check_service_status"] = "check_service_status"
    args: ServiceArgs = Field(default_factory=ServiceArgs)


class GetBillDetails(StrictModel):
    name: Literal["get_bill_details"] = "get_bill_details"
    args: BillArgs = Field(default_factory=BillArgs)


class EscalateToHuman(StrictModel):
    name: Literal["escalate_to_human"] = "escalate_to_human"
    args: EscalationArgs


class NoTool(StrictModel):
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
