"""The generic chat-completions client (T2.1a). Fake transport; no network, no paid API.

Retries, backoff, redaction and redirects are covered through `ChatModel` in `test_chat.py`.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tests.chat_fakes import (
    FAKE_API_KEY,
    FakeClock,
    ScriptedTransport,
    chat_completion,
    make_chat_config,
)
from triagelm.config import ChatModelConfig, EndpointConfig
from triagelm.inference.client import ChatClient, ChatMessage
from triagelm.inference.http import HttpResponse

MESSAGES = [
    ChatMessage(role="system", content="Write one policy."),
    ChatMessage(role="user", content="Refunds"),
]
ENV = {"EXAMPLE_API_KEY": FAKE_API_KEY}


def _endpoint(**overrides: object) -> EndpointConfig:
    raw = make_chat_config(**overrides).model_dump(exclude={"route"})
    return EndpointConfig.model_validate(raw)


def _client(transport: ScriptedTransport, config: EndpointConfig | None = None) -> ChatClient:
    clock = FakeClock()
    return ChatClient(
        config or _endpoint(), transport=transport, env=ENV, clock=clock, sleep=clock.sleep
    )


def test_complete_returns_text_and_diagnostics() -> None:
    reply = chat_completion(
        "Refunds take 5 days.",
        choice={"finish_reason": "stop"},
        top={"model": "teacher-1", "usage": {"prompt_tokens": 12, "completion_tokens": 5}},
    )
    transport = ScriptedTransport(reply)
    completion = _client(transport).complete(MESSAGES)
    assert completion.content == "Refunds take 5 days."
    assert completion.call.finish_reason == "stop"
    assert completion.reasoning is None
    assert completion.call.refusal is None
    assert completion.latency_ms == pytest.approx(FakeClock.TICK_S * 1000.0)
    assert completion.call.attempts == 1
    assert completion.call.served_model == "teacher-1"
    assert completion.call.usage is not None
    assert completion.call.usage.completion_tokens == 5
    assert transport.calls[0][2]["messages"] == [m.model_dump() for m in MESSAGES]


@pytest.mark.parametrize(
    "reply",
    [
        chat_completion("answer", reasoning_content="thinking..."),
        chat_completion("answer", reasoning="thinking..."),
    ],
)
def test_split_reasoning_is_returned_under_one_name(reply: HttpResponse) -> None:
    assert _client(ScriptedTransport(reply)).complete(MESSAGES).reasoning == "thinking..."


def test_a_refusal_is_returned() -> None:
    reply = chat_completion(None, refusal="I can't help with that.")
    completion = _client(ScriptedTransport(reply)).complete(MESSAGES)
    assert completion.content is None
    assert completion.call.refusal == "I can't help with that."


def test_json_schema_decoding_needs_a_named_schema() -> None:
    config = _endpoint(decoding={"response_format": "json_schema"})
    with pytest.raises(ValueError, match="needs a response schema"):
        ChatClient(config, env=ENV)
    transport = ScriptedTransport(chat_completion("{}"))
    schema = {"type": "object"}
    client = ChatClient(config, transport=transport, env=ENV, response_schema=("doc", schema))
    client.complete(MESSAGES)
    sent = transport.calls[0][2]["response_format"]
    assert sent == {"type": "json_schema", "json_schema": {"name": "doc", "schema": schema}}


def test_the_key_stays_out_of_repr() -> None:
    client = _client(ScriptedTransport())
    assert FAKE_API_KEY not in repr(client)
    assert "some-model" in repr(client)


def test_an_endpoint_needs_no_route_but_a_chat_model_does() -> None:
    raw = make_chat_config().model_dump(exclude={"route"})
    assert EndpointConfig.model_validate(raw).model == "some-model"
    with pytest.raises(ValidationError, match="route"):
        ChatModelConfig.model_validate(raw)
    with pytest.raises(ValidationError, match="credentials"):
        EndpointConfig.model_validate(raw | {"base_url": "https://u:p@example.com/v1"})


@pytest.mark.parametrize("effort", [None, "low"])
def test_reasoning_effort_is_sent_only_when_set(effort: str | None) -> None:
    transport = ScriptedTransport(chat_completion("ok"))
    config = _endpoint()
    decoding = config.decoding.model_copy(update={"reasoning_effort": effort})

    _client(transport, config.model_copy(update={"decoding": decoding})).complete(MESSAGES)

    assert transport.calls[0][2].get("reasoning_effort") == effort
