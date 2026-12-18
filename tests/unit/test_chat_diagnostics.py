"""What a `ChatModel` prediction says about its call and its invalid outputs (T1.3c1, ADR-0008)."""

from __future__ import annotations

import pytest

from tests.chat_fakes import (
    CHAT_BACKOFF_S,
    FakeClock,
    ScriptedTransport,
    chat_completion,
    make_chat_config,
    make_chat_model,
)
from tests.fakes import (
    make_output,
)
from triagelm.inference.http import HttpResponse
from triagelm.schemas import CallDiagnostics, InvalidReason, SupportMessage, TokenUsage

MESSAGE = SupportMessage(id="m-1", text="refund kab aayega?")
VALID = make_output().model_dump_json()


def test_a_valid_answer_carries_the_call_details() -> None:
    reply = chat_completion(
        VALID,
        choice={"finish_reason": "stop"},
        top={
            "model": "served-model-2026-11",
            "system_fingerprint": "fp_123",
            "usage": {"prompt_tokens": 900, "completion_tokens": 80, "total_tokens": 980},
        },
    )
    prediction = make_chat_model(ScriptedTransport(reply))[0].triage(MESSAGE, [])
    assert prediction.invalid_reason is None
    assert prediction.call == CallDiagnostics(
        finish_reason="stop",
        usage=TokenUsage(prompt_tokens=900, completion_tokens=80),
        attempts=1,
        wall_ms=1000.0 * 2 * FakeClock.TICK_S,  # call start to response: two ticks
        served_model="served-model-2026-11",
        system_fingerprint="fp_123",
    )


def test_wall_time_and_attempts_cover_retries_and_backoff() -> None:
    transport = ScriptedTransport(HttpResponse(status=503, body=b""), chat_completion(VALID))
    model, clock = make_chat_model(transport)
    prediction = model.triage(MESSAGE, [])
    assert prediction.latency_ms == 1000.0 * FakeClock.TICK_S
    assert prediction.call is not None
    assert prediction.call.attempts == 2
    # After the call starts: attempt 1 (2 ticks), the backoff, attempt 2 (2 ticks).
    expected_s = 4 * FakeClock.TICK_S + CHAT_BACKOFF_S
    assert prediction.call.wall_ms == pytest.approx(1000.0 * expected_s)
    assert clock.slept == [CHAT_BACKOFF_S]


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (chat_completion(None, refusal="I can't help with that."), "refusal"),
        (chat_completion("", refusal="No."), "refusal"),
        (chat_completion(VALID[:40], choice={"finish_reason": "length"}), "cut_off"),
        (chat_completion("no json", choice={"finish_reason": "length"}), "cut_off"),
        (chat_completion("no json"), "no_object"),
        (chat_completion(None), "empty"),
        (chat_completion(None, choice={"finish_reason": "content_filter"}), "refusal"),
        (chat_completion(VALID.replace('"refund_status"', '"x"')), "schema"),
    ],
)
def test_an_invalid_answer_says_why(reply: HttpResponse, reason: InvalidReason) -> None:
    prediction = make_chat_model(ScriptedTransport(reply))[0].triage(MESSAGE, [])
    assert (prediction.output, prediction.invalid_reason) == (None, reason)


def test_a_refusal_is_recorded_even_beside_a_valid_answer() -> None:
    reply = chat_completion(VALID, refusal="partial refusal")
    prediction = make_chat_model(ScriptedTransport(reply))[0].triage(MESSAGE, [])
    assert prediction.output == make_output()
    assert prediction.call is not None
    assert prediction.call.refusal == "partial refusal"


def test_thinking_cut_off_is_reported_as_cut_off() -> None:
    config = make_chat_config(decoding={"enable_thinking": True})
    reply = chat_completion(f"reasoning about {VALID}")
    prediction = make_chat_model(ScriptedTransport(reply), config)[0].triage(MESSAGE, [])
    assert prediction.invalid_reason == "cut_off"


@pytest.mark.parametrize(
    "usage", [{"prompt_tokens": 9, "completion_tokens": None}, {"prompt_tokens": 9}, {}]
)
def test_incomplete_usage_is_dropped_not_fatal(usage: dict[str, int | None]) -> None:
    reply = chat_completion(VALID, top={"usage": usage})
    prediction = make_chat_model(ScriptedTransport(reply))[0].triage(MESSAGE, [])
    assert prediction.output == make_output()
    assert prediction.call is not None
    assert prediction.call.usage is None
