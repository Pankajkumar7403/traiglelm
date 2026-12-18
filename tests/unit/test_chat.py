"""OpenAI-compatible chat model with a fake transport (T1.3b). No network, no paid API."""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest

from tests.fakes import FakeClock, ScriptedTransport, make_output, make_record, make_snippet
from triagelm.config import ChatModelConfig, RunSettings
from triagelm.inference.chat import ChatClientError, ChatModel
from triagelm.inference.http import HttpResponse
from triagelm.inference.prompt import build_messages
from triagelm.schemas import SupportMessage, TrainingExample, TriageModel, output_json_schema

MESSAGE = SupportMessage(id="m-1", text="refund kab aayega?")
SECRET = "sk-test-secret-value"
VALID = make_output().model_dump_json()
BACKOFF_S = 0.5
MAX_BACKOFF_S = 10.0


def _config(**overrides: Any) -> ChatModelConfig:
    decoding = {"temperature": 0.0, "max_tokens": 256} | overrides.pop("decoding", {})
    raw = {
        "base_url": "https://api.example.com/v1/",
        "model": "some-model",
        "route": "frontier",
        "api_key_env": "EXAMPLE_API_KEY",
        "decoding": decoding,
        "timeout_s": 7.0,
        "max_retries": 2,
        "backoff_s": BACKOFF_S,
        "max_backoff_s": MAX_BACKOFF_S,
    }
    return ChatModelConfig.model_validate(raw | overrides)


def _completion(content: str | None, **message: str) -> HttpResponse:
    body = {"choices": [{"message": {"role": "assistant", "content": content, **message}}]}
    return HttpResponse(status=200, body=json.dumps(body).encode())


def _model(
    transport: ScriptedTransport, config: ChatModelConfig | None = None, **kwargs: Any
) -> tuple[ChatModel, FakeClock]:
    clock = FakeClock()
    model = ChatModel(
        config or _config(),
        transport=transport,
        env={"EXAMPLE_API_KEY": SECRET},
        clock=clock,
        sleep=clock.sleep,
        **kwargs,
    )
    return model, clock


def test_satisfies_the_triage_model_protocol() -> None:
    model: TriageModel = _model(ScriptedTransport(_completion(VALID)))[0]  # checked by mypy
    assert model.triage(MESSAGE, []).output == make_output()


def test_request_carries_prompt_decoding_and_key() -> None:
    transport = ScriptedTransport(_completion(VALID))
    model, _ = _model(transport)
    snippets = [make_snippet()]
    model.triage(MESSAGE, snippets)
    url, headers, body, timeout_s = transport.calls[0]
    assert url == "https://api.example.com/v1/chat/completions"
    assert headers == {"Content-Type": "application/json", "Authorization": f"Bearer {SECRET}"}
    assert timeout_s == 7.0
    expected = [m.model_dump() for m in build_messages(MESSAGE, snippets)]
    assert body == {
        "model": "some-model",
        "messages": expected,
        "temperature": 0.0,
        "max_tokens": 256,
    }


def test_optional_decoding_fields_are_sent_when_set() -> None:
    transport = ScriptedTransport(_completion(VALID))
    decoding = {"seed": 7, "stop": ["\n\nUser:"], "response_format": "json_schema"}
    decoding |= {"temperature": 0.7, "top_p": 0.8}
    model, _ = _model(transport, _config(decoding=decoding | {"enable_thinking": False}))
    model.triage(MESSAGE, [])
    body = transport.calls[0][2]
    assert (body["seed"], body["stop"], body["top_p"]) == (7, ["\n\nUser:"], 0.8)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    schema = {"name": "triage_output", "schema": output_json_schema()}
    assert body["response_format"] == {"type": "json_schema", "json_schema": schema}


def test_json_object_mode() -> None:
    transport = ScriptedTransport(_completion(VALID))
    model, _ = _model(transport, _config(decoding={"response_format": "json_object"}))
    model.triage(MESSAGE, [])
    assert transport.calls[0][2]["response_format"] == {"type": "json_object"}


def test_local_server_needs_no_key() -> None:
    transport = ScriptedTransport(_completion(VALID))
    model, _ = _model(transport, _config(api_key_env=None))
    model.triage(MESSAGE, [])
    assert "Authorization" not in transport.calls[0][1]


def test_errors_without_a_key_show_the_body_as_is() -> None:
    transport = ScriptedTransport(HttpResponse(status=400, body=b"bad model name"))
    with pytest.raises(ChatClientError, match="HTTP 400: bad model name"):
        _model(transport, _config(api_key_env=None))[0].triage(MESSAGE, [])


def test_missing_key_env_var_fails_at_construction() -> None:
    with pytest.raises(ChatClientError, match="EXAMPLE_API_KEY is not set"):
        ChatModel(_config(), transport=ScriptedTransport(), env={})


def test_few_shots_are_rendered_into_the_request() -> None:
    transport = ScriptedTransport(_completion(VALID))
    shot = TrainingExample(record=make_record(), context=(make_snippet(),))
    model, _ = _model(transport, few_shots=[shot])
    model.triage(MESSAGE, [])
    expected = [m.model_dump() for m in build_messages(MESSAGE, [], few_shots=[shot])]
    assert transport.calls[0][2]["messages"] == expected


def test_valid_answer_becomes_a_prediction() -> None:
    model, _ = _model(ScriptedTransport(_completion(f"```json\n{VALID}\n```")))
    prediction = model.triage(MESSAGE, [])
    assert prediction.output == make_output()
    assert (prediction.confidence, prediction.route) == (1.0, "frontier")
    assert prediction.raw_text == f"```json\n{VALID}\n```"
    assert prediction.latency_ms == 250.0


@pytest.mark.parametrize("content", [None, "", "no json", '{"intent": "nope"}'])
def test_invalid_answer_is_an_invalid_prediction(content: str | None) -> None:
    model, _ = _model(ScriptedTransport(_completion(content)))
    prediction = model.triage(MESSAGE, [])
    assert (prediction.output, prediction.confidence) == (None, 0.0)
    assert prediction.raw_text == (content or "")


def test_thinking_without_a_reasoning_parser_needs_a_closed_trace() -> None:
    config = _config(decoding={"enable_thinking": True})
    cut_off = ScriptedTransport(_completion(f"thinking about {VALID} still"))
    assert _model(cut_off, config)[0].triage(MESSAGE, []).output is None
    closed = ScriptedTransport(_completion(f"thinking\n</think>\n{VALID}"))
    assert _model(closed, config)[0].triage(MESSAGE, []).output == make_output()


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_reasoning_split_by_the_server_is_not_expected_in_content(field: str) -> None:
    config = _config(decoding={"enable_thinking": True})
    transport = ScriptedTransport(_completion(VALID, **{field: "the customer wants..."}))
    assert _model(transport, config)[0].triage(MESSAGE, []).output == make_output()


@pytest.mark.parametrize("body", [b"not json", b"{}", b'{"choices": []}', b'{"choices": [{}]}'])
def test_a_malformed_envelope_raises(body: bytes) -> None:
    model, _ = _model(ScriptedTransport(HttpResponse(status=200, body=body)))
    with pytest.raises(ChatClientError, match="not a chat completion"):
        model.triage(MESSAGE, [])


def test_retryable_status_is_retried_with_backoff() -> None:
    transport = ScriptedTransport(
        HttpResponse(status=429, body=b"slow down"), OSError("reset"), _completion(VALID)
    )
    model, clock = _model(transport)
    prediction = model.triage(MESSAGE, [])
    assert prediction.output == make_output()
    assert clock.slept == [BACKOFF_S, 2 * BACKOFF_S]
    assert prediction.latency_ms == 250.0  # the successful attempt only, not the backoff


def test_retries_are_bounded() -> None:
    transport = ScriptedTransport(*[HttpResponse(status=503, body=b"down")] * 3)
    model, _ = _model(transport)
    with pytest.raises(ChatClientError, match=r"3 attempts.*HTTP 503"):
        model.triage(MESSAGE, [])
    assert len(transport.calls) == 3


def test_transport_errors_are_chained_after_the_last_attempt() -> None:
    transport = ScriptedTransport(*[TimeoutError("timed out")] * 3)
    model, _ = _model(transport)
    with pytest.raises(ChatClientError, match="TimeoutError") as info:
        model.triage(MESSAGE, [])
    assert isinstance(info.value.__cause__, TimeoutError)


@pytest.mark.parametrize("status", [400, 401, 404, 422])
def test_client_errors_are_not_retried(status: int) -> None:
    transport = ScriptedTransport(HttpResponse(status=status, body=b'{"error": "bad request"}'))
    model, _ = _model(transport)
    with pytest.raises(ChatClientError, match=rf"HTTP {status}.*bad request"):
        model.triage(MESSAGE, [])
    assert len(transport.calls) == 1


def test_the_key_never_leaks_into_repr_errors_logs_or_settings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    echo = f'{{"error": "bad key", "echo": "Authorization: Bearer {SECRET}"}}'.encode()
    padded = b"x" * 190 + SECRET.encode()  # the key straddles the preview cut
    transport = ScriptedTransport(
        HttpResponse(status=503, body=echo), HttpResponse(status=401, body=padded)
    )
    model, _ = _model(transport)
    with caplog.at_level(logging.WARNING), pytest.raises(ChatClientError) as info:
        model.triage(MESSAGE, [])
    for text in (str(info.value), caplog.text, repr(model), model.run_settings().model_dump_json()):
        assert SECRET not in text
        assert SECRET[:8] not in text
    assert "[redacted]" in caplog.text


def test_a_bad_envelope_does_not_chain_the_raw_body() -> None:
    model, _ = _model(ScriptedTransport(HttpResponse(status=200, body=f"<{SECRET}>".encode())))
    with pytest.raises(ChatClientError) as info:
        model.triage(MESSAGE, [])
    assert info.value.__cause__ is None
    assert SECRET not in str(info.value)


def test_run_settings_describe_the_endpoint_and_decoding() -> None:
    config = _config(decoding={"enable_thinking": True, "stop": ["</s>"]})
    assert _model(ScriptedTransport(), config)[0].run_settings() == RunSettings.of(config)


def test_retry_after_is_honoured_and_capped() -> None:
    transport = ScriptedTransport(
        HttpResponse(status=429, body=b"", retry_after_s=3.0),
        HttpResponse(status=429, body=b"", retry_after_s=600.0),
        _completion(VALID),
    )
    model, clock = _model(transport)
    model.triage(MESSAGE, [])
    assert clock.slept == [3.0, MAX_BACKOFF_S]


def test_retry_logs_count_retries_not_attempts(caplog: pytest.LogCaptureFixture) -> None:
    transport = ScriptedTransport(OSError("reset"), OSError("reset"), _completion(VALID))
    with caplog.at_level(logging.WARNING):
        _model(transport)[0].triage(MESSAGE, [])
    assert "retry 1/2" in caplog.text
    assert "retry 2/2" in caplog.text


def test_a_message_without_content_is_an_invalid_prediction() -> None:
    body = json.dumps({"choices": [{"message": {"role": "assistant", "tool_calls": []}}]})
    model, _ = _model(ScriptedTransport(HttpResponse(status=200, body=body.encode())))
    prediction = model.triage(MESSAGE, [])
    assert (prediction.output, prediction.raw_text) == (None, "")


def test_an_answer_only_in_the_reasoning_field_is_flagged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    transport = ScriptedTransport(_completion(None, reasoning=VALID))
    with caplog.at_level(logging.WARNING):
        prediction = _model(transport, _config(decoding={"enable_thinking": False}))[0].triage(
            MESSAGE, []
        )
    assert prediction.output is None
    assert "answer only in the reasoning field" in caplog.text


@pytest.mark.parametrize("status", [301, 302, 307])
def test_a_redirect_is_never_followed(status: int) -> None:
    transport = ScriptedTransport(HttpResponse(status=status, body=b""))
    with pytest.raises(ChatClientError, match=f"HTTP {status}"):
        _model(transport)[0].triage(MESSAGE, [])
    assert len(transport.calls) == 1
