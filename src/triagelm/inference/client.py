"""One client for any OpenAI-compatible `/chat/completions` endpoint (T2.1a, ADR-0010).

Triage (`ChatModel`) and the data-generation teacher both call models through it, so the
transport, key handling, bounded retries and call diagnostics exist once.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from triagelm.config import DecodingSettings, EndpointConfig
from triagelm.inference.http import HttpResponse, Transport, urllib_transport
from triagelm.schemas import CallDiagnostics, TokenUsage

# `Transport` and its default are re-exported: callers allowed to import only this module
# (ADR-0010) still need to inject or default them.
__all__ = [
    "ChatClient",
    "ChatClientError",
    "ChatMessage",
    "Completion",
    "ResponseSchema",
    "Role",
    "Transport",
    "urllib_transport",
]

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_ERROR_BODY_CHARS = 200
# (name, JSON schema) sent as `response_format` in `json_schema` decoding.
ResponseSchema = tuple[str, Mapping[str, Any]]


class ChatClientError(RuntimeError):
    """The endpoint failed (not the model's answer): bad status, bad envelope, retries spent."""


Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """One chat turn sent to a model (the client's input, ADR-0010)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    content: str


class _Message(BaseModel):
    content: str | None = None  # missing or null (a refusal, a tool-call-only answer)
    refusal: str | None = None
    reasoning_content: str | None = None  # vLLM's reasoning parser (older field name)
    reasoning: str | None = None  # vLLM's reasoning parser (newer field name)


class _Choice(BaseModel):
    message: _Message
    finish_reason: str | None = None


class _Usage(BaseModel):
    # Optional: usage is a diagnostic, so a server that omits a count must not fail the call.
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)

    def tokens(self) -> TokenUsage | None:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return TokenUsage(
            prompt_tokens=self.prompt_tokens, completion_tokens=self.completion_tokens
        )


class _Envelope(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
    model: str | None = None
    system_fingerprint: str | None = None
    usage: _Usage | None = None


class Completion(BaseModel):
    """The first choice of a successful call: a transport result, not a domain contract (what a
    model says enters the project only as validated `schemas` types, ADR-0010). `latency_ms` is
    the successful attempt; finish reason, refusal, attempts and wall time are in `call`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str | None
    reasoning: str | None  # split out by the server's reasoning parser, under either name
    latency_ms: float = Field(ge=0.0)
    call: CallDiagnostics


class _Exchange(NamedTuple):
    envelope: _Envelope
    latency_ms: float
    attempts: int
    wall_ms: float


class ChatClient:
    """POSTs chat messages with bounded retries; the API key never reaches repr, logs or errors."""

    def __init__(
        self,
        config: EndpointConfig,
        *,
        transport: Transport = urllib_transport,
        env: Mapping[str, str] = os.environ,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        response_schema: ResponseSchema | None = None,
    ) -> None:
        self._config = config
        self._transport, self._clock, self._sleep = transport, clock, sleep
        self._url = f"{config.base_url.rstrip('/')}/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        self._secret: str | None = None
        if config.api_key_env is not None:
            self._secret = env.get(config.api_key_env)
            if not self._secret:
                raise ChatClientError(f"env var {config.api_key_env} is not set")
            self._headers["Authorization"] = f"Bearer {self._secret}"
        if config.decoding.response_format == "json_schema" and response_schema is None:
            raise ValueError("json_schema decoding needs a response schema")
        self._body = _request_fields(config.model, config.decoding, response_schema)

    def __repr__(self) -> str:
        return f"ChatClient(model={self._config.model!r}, url={self._url!r})"

    def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        body = json.dumps(self._body | {"messages": [m.model_dump() for m in messages]})
        exchange = self._post(body.encode("utf-8"))
        envelope = exchange.envelope
        choice, usage = envelope.choices[0], envelope.usage
        message = choice.message
        return Completion(
            content=message.content,
            reasoning=message.reasoning_content
            if message.reasoning_content is not None
            else message.reasoning,
            latency_ms=exchange.latency_ms,
            call=CallDiagnostics(
                finish_reason=choice.finish_reason,
                refusal=message.refusal,
                usage=usage.tokens() if usage is not None else None,
                attempts=exchange.attempts,
                wall_ms=exchange.wall_ms,
                served_model=envelope.model,
                system_fingerprint=envelope.system_fingerprint,
            ),
        )

    def _post(self, body: bytes) -> _Exchange:
        """POST with bounded retries. Latency is the successful attempt; wall time is all of it."""
        retries = self._config.max_retries
        failure, cause, retry_after = "", None, None
        call_start = self._clock()
        for attempt in range(retries + 1):
            if attempt:
                logger.warning("chat request failed (%s); retry %d/%d", failure, attempt, retries)
                self._sleep(self._wait_s(attempt, retry_after))
            start = self._clock()
            try:
                response = self._transport(self._url, self._headers, body, self._config.timeout_s)
            except OSError as err:
                failure, cause, retry_after = type(err).__name__, err, None
                continue
            end = self._clock()
            if 200 <= response.status < 300:
                envelope = self._parse_envelope(response)
                latency_ms, wall_ms = (end - start) * 1000.0, (end - call_start) * 1000.0
                return _Exchange(envelope, latency_ms, attempt + 1, wall_ms)
            failure, cause = f"HTTP {response.status}: {self._preview(response)}", None
            retry_after = response.retry_after_s
            if response.status not in RETRYABLE_STATUSES:
                raise ChatClientError(failure)
        raise ChatClientError(f"gave up after {retries + 1} attempts: {failure}") from cause

    def _wait_s(self, attempt: int, retry_after_s: float | None) -> float:
        """Exponential backoff, or the server's `Retry-After` if longer; capped either way."""
        backoff = self._config.backoff_s * 2.0 ** (attempt - 1)
        return min(max(backoff, retry_after_s or 0.0), self._config.max_backoff_s)

    def _parse_envelope(self, response: HttpResponse) -> _Envelope:
        try:
            return _Envelope.model_validate_json(response.body)
        except ValidationError:  # not chained: pydantic's error would quote the raw body
            preview = self._preview(response)
            raise ChatClientError(f"response is not a chat completion: {preview}") from None

    def _preview(self, response: HttpResponse) -> str:
        """The start of a response body for an error message, with the key redacted."""
        text = response.body.decode("utf-8", errors="replace")
        if self._secret:
            text = text.replace(self._secret, "[redacted]")  # before cutting: no partial key
        return text[:_ERROR_BODY_CHARS]


def _request_fields(
    model: str, decoding: DecodingSettings, response_schema: ResponseSchema | None
) -> dict[str, Any]:
    """The request body apart from the messages; optional fields only when set."""
    fields: dict[str, Any] = {
        "model": model,
        "temperature": decoding.temperature,
        "max_tokens": decoding.max_tokens,
    }
    if decoding.top_p is not None:
        fields["top_p"] = decoding.top_p
    if decoding.seed is not None:
        fields["seed"] = decoding.seed
    if decoding.stop:
        fields["stop"] = list(decoding.stop)
    if decoding.response_format == "json_object":
        fields["response_format"] = {"type": "json_object"}
    elif decoding.response_format == "json_schema" and response_schema is not None:
        name, schema = response_schema
        fields["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": name, "schema": dict(schema)},
        }
    if decoding.enable_thinking is not None:
        fields["chat_template_kwargs"] = {"enable_thinking": decoding.enable_thinking}
    if decoding.reasoning_effort is not None:
        fields["reasoning_effort"] = decoding.reasoning_effort
    return fields
