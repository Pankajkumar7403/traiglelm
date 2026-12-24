"""Label values: the v1 taxonomy (ADR-0004). Definitions for labellers: docs/TAXONOMY.md."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Literal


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


# "Use when the customer..." for each intent. Kept equal to the docs/TAXONOMY.md table by a test;
# prompts (inference) and data generation read this, never the doc.
INTENT_DEFINITIONS: Mapping[Intent, str] = MappingProxyType(
    {
        Intent.ORDER_STATUS: "asks where an order is",
        Intent.DELIVERY_DELAYED: "says delivery is late vs the promised date",
        Intent.CANCEL_ORDER: "wants to cancel an order",
        Intent.RETURN_REQUEST: "wants to return an item",
        Intent.EXCHANGE_REQUEST: "wants a different size/colour/item instead",
        Intent.REFUND_STATUS: "asks about a refund for an order",
        Intent.WRONG_ITEM: "received a different item",
        Intent.DAMAGED_ITEM: "received a broken or defective item",
        Intent.MISSING_ITEM: "package arrived without an item",
        Intent.CHANGE_DELIVERY_ADDRESS: "wants to change the delivery address",
        Intent.PAYMENT_FAILED: "payment failed, incl. money deducted but not received",
        Intent.DOUBLE_CHARGED: "was charged twice for one purchase",
        Intent.UNAUTHORIZED_TRANSACTION: "reports a transaction they didn't make",
        Intent.CARD_BLOCKED: "card blocked, declined or needs unblocking",
        Intent.KYC_ISSUE: "KYC pending, rejected or stuck",
        Intent.EMI_QUERY: "asks about EMI amount, dates or conversion",
        Intent.CASHBACK_MISSING: "promised cashback/reward not received",
        Intent.WALLET_ISSUE: "wallet balance, top-up or transfer problems",
        Intent.NETWORK_ISSUE: "no signal, slow data, call drops",
        Intent.RECHARGE_NOT_CREDITED: "recharge paid but plan/balance not applied",
        Intent.BILL_QUERY: "questions a bill amount or charges",
        Intent.PLAN_CHANGE: "wants to change or compare plans",
        Intent.SIM_ISSUE: "SIM not working, replacement, activation",
        Intent.DATA_BALANCE: "asks remaining data/talktime",
        Intent.LOGIN_ISSUE: "can't log in, password, locked account",
        Intent.OTP_NOT_RECEIVED: "OTP not arriving",
        Intent.UPDATE_ACCOUNT_DETAILS: "change email, phone, name, bank details",
        Intent.CLOSE_ACCOUNT: "wants to close or delete the account",
        Intent.POLICY_QUERY: "general policy question, no specific order",
        Intent.COMPLAINT: "dissatisfied, no specific intent fits",
        Intent.REQUEST_HUMAN: "asks for a human agent",
        Intent.FEEDBACK: "praise or suggestion",
        Intent.OTHER: "off-topic or unintelligible",
    }
)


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


# Mirrors of the docs/TAXONOMY.md definition tables, kept equal by tests/unit/test_schemas.py.
# Prompts (inference) and data generation read these, never the doc.
URGENCY_DEFINITIONS: Mapping[Urgency, str] = MappingProxyType(
    {
        Urgency.HIGH: "money lost or stuck, fraud, service fully down, account locked, legal/abuse",
        Urgency.MEDIUM: "delayed or degraded, no money lost yet",
        Urgency.LOW: "information, plans, feedback",
    }
)

# How the levels apply to common cases (ADR-0013). Mirrors the list under the urgency table.
URGENCY_RULES: tuple[str, ...] = (
    (
        "A refund is `high` only when the customer says it is late or overdue, or that this is a "
        "repeat contact. A plain status ask is `medium`."
    ),
    "A blocked or declined card is `medium` unless there's fraud or lost money.",
    "A failed transfer with no debit mentioned is `medium`.",
    (
        "A routine request (return, exchange, profile or bank-detail change) with no delay, "
        "deadline or money at risk is `low`. A lost registered number is `medium`, because "
        "account access is at risk."
    ),
    '"Not shipped yet" with an empty tracking page counts as degraded, so `medium`.',
    "A SIM that doesn't work at all (new or damaged) counts as service fully down, so `high`.",
    (
        "A policy question stays `low` even when a suspicious event prompted it, unless the "
        "customer reports a loss or shared credentials."
    ),
)

LANGUAGE_DEFINITIONS: Mapping[Language, str] = MappingProxyType(
    {
        Language.ENGLISH: "English only, including a message with no Hindi words",
        Language.HINDI: "Hindi in Devanagari script (English loanwords allowed)",
        Language.HINGLISH: (
            "Hindi in Roman script, or any Hindi-English code-mix in Roman script, including Roman"
            " text with a few Devanagari words"
        ),
    }
)

_AS_WRITTEN_ID = "as written, without a leading `#`"
_PRODUCT_OR_PLAN = (
    'a specific product or plan as written, lower-cased, never a category ("electronics",'
    ' "fashion"); for a missing part, the product that was ordered ("charger missing from the'
    ' phone box" -> `phone`)'
)
ENTITY_CONVENTIONS: Mapping[EntityKey, str] = MappingProxyType(
    {
        "order_id": _AS_WRITTEN_ID,
        "transaction_id": _AS_WRITTEN_ID,
        "amount": 'digits only, no currency symbol or commas: "₹1,299" -> `1299`',
        "payment_method": (
            "one of `upi`, `card`, `netbanking`, `wallet`, `cod`, `emi`; record it whenever the"
            ' message names the instrument used or affected (e.g. "UPI se bheja tha" -> `upi`;'
            " an EMI question -> `emi`)"
        ),
        "card_last4": "4 digits; never record a full card number",
        "phone_number": "10 digits, no `+91`",
        "pincode": "6 digits",
        "date": (
            "an explicit calendar date only: ISO `YYYY-MM-DD`, or as written if the year is"
            ' missing. Relative times ("kal", "3 days ago", "last week") are not recorded'
        ),
        "billing_month": "`YYYY-MM`",
        "product_name": _PRODUCT_OR_PLAN,
        "plan_name": _PRODUCT_OR_PLAN,
    }
)

ESCALATION_REASON_DEFINITIONS: Mapping[EscalationReason, str] = MappingProxyType(
    {
        "fraud": "unauthorised transactions, account takeover",
        "legal": "legal threats, consumer court",
        "abuse": "threats or harassment",
        "repeat_contact": "customer says it's the 3rd+ contact for the same issue",
        "policy_exception": "asks for something only a human can approve",
        "customer_request": "explicitly asks for a human",
    }
)
