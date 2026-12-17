"""Contracts shared by every package. Imports nothing from the project.

Changing a field or protocol here is an interface change: write an ADR first.
The v1 taxonomy is recorded in ADR-0004; definitions for labellers live in docs/TAXONOMY.md.
Import from `triagelm.schemas`, not from its submodules.
"""

from triagelm.schemas._base import NonEmptyStr
from triagelm.schemas.records import (
    TRAINABLE_PROVENANCE,
    EvalRecord,
    PolicySnippet,
    Provenance,
    Retriever,
    Route,
    Split,
    SupportMessage,
    TrainingExample,
    TriageModel,
    TriageOutput,
    TriagePrediction,
    output_json_schema,
)
from triagelm.schemas.taxonomy import EntityKey, EscalationReason, Intent, Language, Urgency
from triagelm.schemas.tools import (
    ALLOWED_TOOLS,
    BillArgs,
    CancelOrder,
    CheckServiceStatus,
    EscalateToHuman,
    EscalationArgs,
    GetBillDetails,
    GetKycStatus,
    GetOrderStatus,
    GetRefundStatus,
    GetTransactionStatus,
    NoArgs,
    NoTool,
    OrderArgs,
    ServiceArgs,
    ToolCall,
    ToolName,
    TransactionArgs,
)

__all__ = [
    "ALLOWED_TOOLS",
    "TRAINABLE_PROVENANCE",
    "BillArgs",
    "CancelOrder",
    "CheckServiceStatus",
    "EntityKey",
    "EscalateToHuman",
    "EscalationArgs",
    "EscalationReason",
    "EvalRecord",
    "GetBillDetails",
    "GetKycStatus",
    "GetOrderStatus",
    "GetRefundStatus",
    "GetTransactionStatus",
    "Intent",
    "Language",
    "NoArgs",
    "NoTool",
    "NonEmptyStr",
    "OrderArgs",
    "PolicySnippet",
    "Provenance",
    "Retriever",
    "Route",
    "ServiceArgs",
    "Split",
    "SupportMessage",
    "ToolCall",
    "ToolName",
    "TrainingExample",
    "TransactionArgs",
    "TriageModel",
    "TriageOutput",
    "TriagePrediction",
    "Urgency",
    "output_json_schema",
]
