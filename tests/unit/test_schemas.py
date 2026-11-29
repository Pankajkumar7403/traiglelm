import pytest
from pydantic import ValidationError

from tests.fakes import FakeTriageModel, make_output
from triagelm.schemas import SupportMessage, ToolCall, TriageModel, TriageOutput


def test_valid_output_round_trips_through_json() -> None:
    out = make_output()
    assert TriageOutput.model_validate_json(out.model_dump_json()) == out


def test_unknown_tool_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ToolCall.model_validate({"name": "delete_database", "args": {}})


def test_extra_fields_are_rejected() -> None:
    data = make_output().model_dump() | {"confidence": 0.5}
    with pytest.raises(ValidationError):
        TriageOutput.model_validate(data)


def test_entity_keys_must_be_snake_case() -> None:
    data = make_output().model_dump() | {"entities": {"OrderID": "1"}}
    with pytest.raises(ValidationError):
        TriageOutput.model_validate(data)


def test_fake_model_satisfies_protocol() -> None:
    model: TriageModel = FakeTriageModel()
    pred = model.triage(SupportMessage(id="m1", text="refund kab aayega"), context=[])
    assert pred.output is not None
    assert pred.output.tool_call.name == "get_refund_status"
