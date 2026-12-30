import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from tests.fakes import FakeTriageModel, make_output
from triagelm.schemas import (
    ALLOWED_TOOLS,
    ENTITY_CONVENTIONS,
    ESCALATION_REASON_DEFINITIONS,
    INTENT_DEFINITIONS,
    LANGUAGE_DEFINITIONS,
    TRAINABLE_PROVENANCE,
    URGENCY_DEFINITIONS,
    URGENCY_RULES,
    BillArgs,
    CancelOrder,
    CheckServiceStatus,
    EntityKey,
    EscalateToHuman,
    EscalationArgs,
    EscalationReason,
    EvalRecord,
    GetBillDetails,
    GetKycStatus,
    GetOrderStatus,
    GetRefundStatus,
    GetTransactionStatus,
    Intent,
    Language,
    NoTool,
    OrderArgs,
    PolicySnippet,
    Provenance,
    ServiceArgs,
    SupportMessage,
    ToolCall,
    ToolName,
    TransactionArgs,
    TriageModel,
    TriageOutput,
    Urgency,
    decoding_json_schema,
    output_json_schema,
)

TOOL_CALLS: list[Any] = [
    GetOrderStatus(args=OrderArgs(order_id="8812")),
    CancelOrder(),
    GetRefundStatus(args=OrderArgs(order_id="4521")),
    GetTransactionStatus(args=TransactionArgs(transaction_id="T99", amount="1299")),
    GetKycStatus(),
    CheckServiceStatus(args=ServiceArgs(pincode="560001", phone_number="9876543210")),
    GetBillDetails(args=BillArgs(phone_number="9876543210", billing_month="2026-11")),
    EscalateToHuman(args=EscalationArgs(reason="fraud")),
    NoTool(),
]
TOOL_CALL_ADAPTER: TypeAdapter[Any] = TypeAdapter(ToolCall)


def _record(intent: Intent, tool_call: dict[str, Any]) -> dict[str, Any]:
    label = make_output().model_dump() | {"intent": intent, "tool_call": tool_call}
    return {
        "message": {"id": "m1", "text": "kuch toh gadbad hai"},
        "label": label,
        "source": "handwritten",
        "split": "dev",
        "provenance": "human",
    }


@pytest.mark.parametrize("tool_call", TOOL_CALLS, ids=lambda t: t.name)
def test_valid_output_round_trips_through_json(tool_call: Any) -> None:
    out = make_output().model_copy(update={"tool_call": tool_call})
    assert TriageOutput.model_validate_json(out.model_dump_json()) == out


def test_intent_count_is_within_prd_range() -> None:
    assert 30 <= len(Intent) <= 35


def test_tool_count_is_within_prd_range() -> None:
    assert 6 <= len([n for n in get_args(ToolName) if n != "none"]) <= 8


def test_tool_name_literal_matches_union_members() -> None:
    members = get_args(get_args(ToolCall)[0])
    assert {m.model_fields["name"].default for m in members} == set(get_args(ToolName))


def test_tool_name_discriminates_args() -> None:
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python(
            {"name": "get_order_status", "args": {"transaction_id": "T1"}}
        )


def test_unknown_tool_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python({"name": "delete_database", "args": {}})


def test_unknown_arg_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python({"name": "none", "args": {"order_id": "1"}})


def test_empty_arg_value_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python({"name": "cancel_order", "args": {"order_id": ""}})


def test_identifier_args_are_optional() -> None:
    call = TOOL_CALL_ADAPTER.validate_python({"name": "get_refund_status", "args": {}})
    assert call == GetRefundStatus()


def test_escalation_requires_reason() -> None:
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python({"name": "escalate_to_human", "args": {}})


def test_escalation_reason_must_be_known() -> None:
    with pytest.raises(ValidationError):
        TOOL_CALL_ADAPTER.validate_python(
            {"name": "escalate_to_human", "args": {"reason": "bored"}}
        )


def test_extra_fields_are_rejected() -> None:
    data = make_output().model_dump() | {"confidence": 0.5}
    with pytest.raises(ValidationError):
        TriageOutput.model_validate(data)


def test_unknown_entity_key_is_rejected() -> None:
    data = make_output().model_dump() | {"entities": {"order_number": "1"}}
    with pytest.raises(ValidationError):
        TriageOutput.model_validate(data)


def test_empty_entity_value_is_rejected() -> None:
    data = make_output().model_dump() | {"entities": {"order_id": ""}}
    with pytest.raises(ValidationError):
        TriageOutput.model_validate(data)


def test_empty_reply_is_rejected() -> None:
    data = make_output().model_dump() | {"reply": ""}
    with pytest.raises(ValidationError):
        TriageOutput.model_validate(data)


def test_reply_over_max_length_is_rejected() -> None:
    data = make_output().model_dump() | {"reply": "a" * 1001}
    with pytest.raises(ValidationError):
        TriageOutput.model_validate(data)


def test_every_intent_has_allowed_tools() -> None:
    assert set(ALLOWED_TOOLS) == set(Intent)


def test_escalation_allowed_for_every_intent() -> None:
    assert all("escalate_to_human" in tools for tools in ALLOWED_TOOLS.values())


def test_every_tool_is_allowed_for_some_intent() -> None:
    reachable = set().union(*ALLOWED_TOOLS.values())
    assert reachable == set(get_args(ToolName))


def test_eval_record_accepts_tool_allowed_for_intent() -> None:
    data = _record(Intent.REFUND_STATUS, {"name": "get_refund_status", "args": {}})
    assert EvalRecord.model_validate(data).label.intent is Intent.REFUND_STATUS


def test_eval_record_rejects_tool_not_allowed_for_intent() -> None:
    data = _record(Intent.REFUND_STATUS, {"name": "get_kyc_status", "args": {}})
    with pytest.raises(ValidationError, match="not allowed for intent"):
        EvalRecord.model_validate(data)


def test_model_copy_revalidates_every_contract() -> None:
    record = EvalRecord.model_validate(
        _record(Intent.REFUND_STATUS, {"name": "get_refund_status", "args": {}})
    )
    bad_label = make_output(Intent.REFUND_STATUS, tool_call=GetKycStatus())
    with pytest.raises(ValidationError, match="not allowed for intent"):
        record.model_copy(update={"label": bad_label})
    prediction = FakeTriageModel().triage(record.message, [])
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        prediction.model_copy(update={"confidence": 2.0})


def test_eval_record_requires_provenance() -> None:
    data = _record(Intent.REFUND_STATUS, {"name": "get_refund_status", "args": {}})
    del data["provenance"]
    with pytest.raises(ValidationError) as exc:
        EvalRecord.model_validate(data)
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [(("provenance",), "missing")]


def test_eval_record_rejects_unknown_provenance() -> None:
    data = _record(Intent.REFUND_STATUS, {"name": "get_refund_status", "args": {}})
    with pytest.raises(ValidationError) as exc:
        EvalRecord.model_validate(data | {"provenance": "claude"})
    assert [(e["loc"], e["type"]) for e in exc.value.errors()] == [
        (("provenance",), "literal_error")
    ]


def test_prediction_accepts_any_tool() -> None:
    out = make_output(Intent.REFUND_STATUS, tool_call=GetKycStatus())
    assert TriageOutput.model_validate_json(out.model_dump_json()).tool_call == GetKycStatus()


def test_decoding_schema_requires_tool_name_and_args() -> None:
    defs = output_json_schema()["$defs"]
    for member in get_args(get_args(ToolCall)[0]):
        assert {"name", "args"} <= set(defs[member.__name__]["required"]), member.__name__


def test_decoding_schema_requires_every_arg_as_value_or_null() -> None:
    # Decoders emit every arg (null when absent), so SFT targets must come from
    # model_dump_json(), not hand-written label JSON that omits empty args (ADR-0004).
    defs = output_json_schema()["$defs"]
    for name in ("OrderArgs", "TransactionArgs", "ServiceArgs", "BillArgs", "EscalationArgs"):
        assert set(defs[name]["required"]) == set(defs[name]["properties"]), name
    assert '"order_id":null' in make_output(tool_call=CancelOrder()).model_dump_json()


def test_decoding_schema_requires_every_output_field() -> None:
    assert set(output_json_schema()["required"]) == set(TriageOutput.model_fields)


def test_tool_call_with_explicit_null_arg_is_valid() -> None:
    call = TOOL_CALL_ADAPTER.validate_json(
        '{"name": "get_refund_status", "args": {"order_id": null}}'
    )
    assert call == GetRefundStatus(args=OrderArgs())


def test_policy_snippet_requires_provenance() -> None:
    with pytest.raises(ValidationError, match="provenance"):
        PolicySnippet.model_validate({"doc_id": "d", "text": "t"})


def test_frontier_drafts_are_not_trainable() -> None:
    assert set(get_args(Provenance)) == {"human", "open_weight", "frontier_draft"}
    assert {"human", "open_weight"} == TRAINABLE_PROVENANCE


def test_fake_model_satisfies_protocol() -> None:
    model: TriageModel = FakeTriageModel()
    pred = model.triage(SupportMessage(id="m1", text="refund kab aayega"), context=[])
    assert pred.output is not None
    assert pred.output.tool_call.name == "get_refund_status"


TAXONOMY = Path(__file__).resolve().parents[2] / "docs" / "TAXONOMY.md"
_TABLE_ROW = re.compile(r"^\| `(\w+)`(?:, `(\w+)`)? \| ([^|]+?) \|", re.MULTILINE)


def _taxonomy_table(heading: str) -> dict[str, str]:
    """`value -> text` from the first two columns of the table under `## <heading>`."""
    text = TAXONOMY.read_text(encoding="utf-8")
    section = re.search(rf"^## {re.escape(heading)}.*?$(.*?)(?=^## |\Z)", text, re.M | re.S)
    assert section is not None, heading
    rows: dict[str, str] = {}
    for first, second, cell in _TABLE_ROW.findall(section.group(1)):
        rows[first] = cell
        if second:
            rows[second] = cell
    return rows


@pytest.mark.parametrize(
    ("heading", "mirror", "values"),
    [
        ("Intents", INTENT_DEFINITIONS, {i.value for i in Intent}),
        ("Urgency", URGENCY_DEFINITIONS, {u.value for u in Urgency}),
        ("Language", LANGUAGE_DEFINITIONS, {lang.value for lang in Language}),
        ("Entity keys", ENTITY_CONVENTIONS, set(get_args(EntityKey))),
        ("Escalation reasons", ESCALATION_REASON_DEFINITIONS, set(get_args(EscalationReason))),
    ],
)
def test_definitions_mirror_the_taxonomy_tables(
    heading: str, mirror: Mapping[str, str], values: set[str]
) -> None:
    assert set(mirror) == values
    assert {str(k): v for k, v in mirror.items()} == _taxonomy_table(heading)


def test_urgency_rules_mirror_the_taxonomy_doc() -> None:
    text = TAXONOMY.read_text(encoding="utf-8")
    block = text.split("product rules since ADR-0013):\n")[1].split("\n## ")[0]
    bullets = [" ".join(b.split()) for b in re.split(r"^- ", block, flags=re.M)[1:]]
    assert list(URGENCY_RULES) == bullets


def test_decoding_schema_names_the_entity_keys_without_property_names() -> None:
    # vLLM 0.11's grammar backends refuse `propertyNames` with HTTP 400 (T1.3d3).
    schema = decoding_json_schema()
    assert "propertyNames" not in json.dumps(schema)
    entities = schema["properties"]["entities"]
    value = {"minLength": 1, "type": "string"}
    assert entities["properties"] == {key: value for key in get_args(EntityKey)}
    assert entities["additionalProperties"] is False
    assert "required" not in entities


def test_decoding_schema_differs_from_the_output_schema_only_in_entities() -> None:
    decoding, output = decoding_json_schema(), output_json_schema()
    allowed = output["properties"]["entities"]["propertyNames"]["enum"]  # the prompt's schema
    assert set(decoding["properties"]["entities"]["properties"]) == set(allowed)
    del decoding["properties"]["entities"], output["properties"]["entities"]
    assert decoding == output
