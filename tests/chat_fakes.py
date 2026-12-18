"""Fakes for the chat client: a scripted transport, a fake clock and a ready `ChatModel`.

Kept apart from `tests/fakes.py` so tests that don't touch the client don't import it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from triagelm.config import ChatModelConfig
from triagelm.inference.chat import ChatModel
from triagelm.inference.http import HttpResponse


class ScriptedTransport:
    """Replays responses (or raises errors) in order and records every request."""

    def __init__(self, *replies: HttpResponse | OSError) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, dict[str, str], dict[str, Any], float]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: bytes, timeout_s: float
    ) -> HttpResponse:
        self.calls.append((url, dict(headers), json.loads(body), timeout_s))
        reply = self.replies.pop(0)
        if isinstance(reply, OSError):
            raise reply
        return reply


class FakeClock:
    """Each call advances `TICK_S`; `sleep` advances by the slept time and records it."""

    TICK_S = 0.25

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        self.now += self.TICK_S
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


FAKE_API_KEY = "sk-test-secret-value"
CHAT_BACKOFF_S, CHAT_MAX_BACKOFF_S = 0.5, 10.0


def make_chat_config(**overrides: Any) -> ChatModelConfig:
    """A frontier-style endpoint config; `decoding=` overrides merge into the defaults."""
    decoding = {"temperature": 0.0, "max_tokens": 256} | overrides.pop("decoding", {})
    raw = {
        "base_url": "https://api.example.com/v1/",
        "model": "some-model",
        "route": "frontier",
        "api_key_env": "EXAMPLE_API_KEY",
        "decoding": decoding,
        "timeout_s": 7.0,
        "max_retries": 2,
        "backoff_s": CHAT_BACKOFF_S,
        "max_backoff_s": CHAT_MAX_BACKOFF_S,
    }
    return ChatModelConfig.model_validate(raw | overrides)


def chat_completion(
    content: str | None,
    *,
    choice: dict[str, Any] | None = None,
    top: dict[str, Any] | None = None,
    **message: str,
) -> HttpResponse:
    """A 200 chat-completions body; `choice`/`top` add fields to the choice or the envelope."""
    first = {"message": {"role": "assistant", "content": content, **message}} | (choice or {})
    body = {"choices": [first]} | (top or {})
    return HttpResponse(status=200, body=json.dumps(body).encode())


def make_chat_model(
    transport: ScriptedTransport, config: ChatModelConfig | None = None, **kwargs: Any
) -> tuple[ChatModel, FakeClock]:
    """A `ChatModel` on a scripted transport, with a fake clock and the fake key in its env."""
    clock = FakeClock()
    model = ChatModel(
        config or make_chat_config(),
        transport=transport,
        env={"EXAMPLE_API_KEY": FAKE_API_KEY},
        clock=clock,
        sleep=clock.sleep,
        **kwargs,
    )
    return model, clock
