"""Label values: the v1 taxonomy (ADR-0004). Definitions for labellers: docs/TAXONOMY.md."""

from __future__ import annotations

from enum import StrEnum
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
