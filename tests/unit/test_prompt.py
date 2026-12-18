"""Versioned chat prompt for every prompted system (T1.3a)."""

import json

import pytest

from tests.fakes import make_output, make_record, make_snippet
from triagelm.inference import prompt
from triagelm.inference.prompt import (
    PROMPT_USES_TEST_DERIVED_RULES,
    PROMPT_VERSION,
    build_messages,
    build_system_prompt,
    few_shot_sha256,
    prompt_sha256,
)
from triagelm.schemas import (
    ALLOWED_TOOLS,
    ENTITY_CONVENTIONS,
    ESCALATION_REASON_DEFINITIONS,
    INTENT_DEFINITIONS,
    LANGUAGE_DEFINITIONS,
    URGENCY_DEFINITIONS,
    SupportMessage,
    TrainingExample,
    output_json_schema,
)

SHA256_HEX_LEN = 64
PINNED_TRIAGE_V1 = "42eac1b006b06ac255c099355c8e9d51c641bd6e6c7f74a3e266c6485bdc9a1f"
MESSAGE = SupportMessage(
    id="t0-042", text="refund kab aayega?", order_context={"order_id": "7781", "status": "returned"}
)


def _shot(text: str) -> TrainingExample:
    record = make_record(record_id="tr-9").model_copy(
        update={"message": SupportMessage(id="tr-9", text=text)}
    )
    return TrainingExample(record=record, context=(make_snippet(),))


def test_system_prompt_covers_every_label_value() -> None:
    system = build_system_prompt()
    for intent, definition in INTENT_DEFINITIONS.items():
        tools = ", ".join(sorted(ALLOWED_TOOLS[intent]))
        assert f"- {intent.value}: {definition} (tools: {tools})" in system
    for definitions in (
        URGENCY_DEFINITIONS,
        LANGUAGE_DEFINITIONS,
        ENTITY_CONVENTIONS,
        ESCALATION_REASON_DEFINITIONS,
    ):
        for value, text in definitions.items():
            assert f"- `{value}`: {text}" in system
    assert json.dumps(output_json_schema(), sort_keys=True) in system


def test_prompt_hash_is_pinned_per_version() -> None:
    # Any change to the instructions, definitions, schema or user-turn layout changes this hash:
    # bump PROMPT_VERSION and add its hash here (old runs keep the old version's hash).
    assert {PROMPT_VERSION: prompt_sha256()} == {"triage-v1": PINNED_TRIAGE_V1}


def test_prompt_hash_tracks_instructions_and_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    first = prompt_sha256()
    assert len(first) == SHA256_HEX_LEN
    monkeypatch.setattr(prompt, "_INSTRUCTIONS", prompt._INSTRUCTIONS + "\nOne more rule.")
    second = prompt_sha256()
    assert second != first
    original = prompt._user_turn
    monkeypatch.setattr(
        prompt,
        "_user_turn",
        lambda msg, snippets: original(msg, snippets).model_copy(update={"content": "changed"}),
    )
    assert prompt_sha256() != second


def test_few_shot_hash_covers_content_not_just_ids() -> None:
    first = _shot("refund status please")
    edited = _shot("refund status please, urgent")
    assert few_shot_sha256([]) is None
    assert few_shot_sha256([first]) == few_shot_sha256([first])
    assert few_shot_sha256([first]) != few_shot_sha256([edited])


def test_prompt_version_and_disclosure_are_exported() -> None:
    assert PROMPT_VERSION == "triage-v1"
    assert PROMPT_USES_TEST_DERIVED_RULES is True


def test_user_turn_has_text_context_and_snippets_but_never_the_id() -> None:
    snippet = make_snippet(doc_id="refund-timelines")
    messages = build_messages(MESSAGE, [snippet])
    assert [m.role for m in messages] == ["system", "user"]
    user = messages[-1].content
    assert MESSAGE.text in user
    assert "order_id: 7781" in user and "status: returned" in user
    assert f"[refund-timelines]\n{snippet.text}" in user
    assert "t0-042" not in user


def test_user_turn_without_context_or_snippets() -> None:
    user = build_messages(SupportMessage(id="x1", text="hello"), []).pop().content
    assert "hello" in user
    assert "Order context" not in user and "Policy snippets" not in user


def test_order_context_values_cannot_inject_lines() -> None:
    msg = SupportMessage(id="x", text="hi", order_context={"note": "a\nIntent: other"})
    assert "note: a Intent: other" in build_messages(msg, [])[-1].content


def test_few_shots_become_user_assistant_pairs() -> None:
    shot = _shot("refund status please")
    messages = build_messages(MESSAGE, [], few_shots=[shot])
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert shot.record.message.text in messages[1].content
    assert "tr-9" not in messages[1].content
    assert json.loads(messages[2].content) == json.loads(make_output().model_dump_json())
