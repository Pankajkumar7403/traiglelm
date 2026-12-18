"""`TriageModel` over any OpenAI-compatible `/chat/completions` endpoint (T1.3b).

vLLM serving Qwen3 and an OpenAI-compatible frontier API share this client, the T1.3a prompt and the
T1.3a parser, so baselines differ only in the endpoint and the decoding settings.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from pydantic import BaseModel, Field, ValidationError

from triagelm.config import ChatModelConfig, DecodingSettings, RunSettings
from triagelm.inference.http import HttpResponse, Transport, urllib_transport
from triagelm.inference.parse import ParseResult, parse
from triagelm.inference.prompt import ChatMessage, build_messages
from triagelm.schemas import (
    CallDiagnostics,
    PolicySnippet,
    SupportMessage,
    TokenUsage,
    TrainingExample,
    TriagePrediction,
    output_json_schema,
)

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_ERROR_BODY_CHARS = 200


class ChatClientError(RuntimeError):
    """The endpoint failed (not the model's answer): bad status, bad envelope, retries spent."""


class _Message(BaseModel):
    content: str | None = None  # missing or null (a refusal, a tool-call-only answer): invalid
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


class _Completion(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
    model: str | None = None
    system_fingerprint: str | None = None
    usage: _Usage | None = None


class _Exchange(NamedTuple):
    """A successful call: the completion, the last attempt's latency, and the whole call's cost."""

    completion: _Completion
    latency_ms: float
    attempts: int
    wall_ms: float


class ChatModel:
    """A prompted system behind a chat-completions endpoint.

    Confidence is not estimated here (the cascade's scoring is T4): it is 1.0 for a parsed output
    and 0.0 for an invalid one, never a calibrated probability.
    """

    def __init__(
        self,
        config: ChatModelConfig,
        *,
        transport: Transport = urllib_transport,
        env: Mapping[str, str] = os.environ,
        few_shots: Sequence[TrainingExample] = (),
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._transport, self._clock, self._sleep = transport, clock, sleep
        self._few_shots = tuple(few_shots)
        self._settings = RunSettings.of(config)
        self._url = f"{self._settings.base_url}/chat/completions"
        self._headers = {"Content-Type": "application/json"}
        self._secret: str | None = None
        if config.api_key_env is not None:
            self._secret = env.get(config.api_key_env)
            if not self._secret:
                raise ChatClientError(f"env var {config.api_key_env} is not set")
            self._headers["Authorization"] = f"Bearer {self._secret}"
        self._body = _request_fields(config.model, config.decoding)

    def __repr__(self) -> str:
        return f"ChatModel(model={self._config.model!r}, url={self._url!r})"

    def run_settings(self) -> RunSettings:
        return self._settings

    @property
    def few_shots(self) -> tuple[TrainingExample, ...]:
        """The few-shot examples sent with every request, so a run can hash what was used."""
        return self._few_shots

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction:
        exchange = self._complete(build_messages(msg, context, self._few_shots))
        completion = exchange.completion
        choice = completion.choices[0]
        raw_text = choice.message.content or ""
        output, reason = self._interpret(msg.id, choice)
        usage = completion.usage
        return TriagePrediction(
            output=output,
            raw_text=raw_text,
            confidence=1.0 if output is not None else 0.0,
            route=self._config.route,
            latency_ms=exchange.latency_ms,
            invalid_reason=reason,
            call=CallDiagnostics(
                finish_reason=choice.finish_reason,
                refusal=choice.message.refusal,
                usage=usage.tokens() if usage is not None else None,
                attempts=exchange.attempts,
                wall_ms=exchange.wall_ms,
                served_model=completion.model,
                system_fingerprint=completion.system_fingerprint,
            ),
        )

    def _interpret(self, item_id: str, choice: _Choice) -> ParseResult:
        """Parse the answer; a refusal or a length cut-off explains an invalid one (ADR-0008)."""
        message = choice.message
        raw_text = message.content or ""
        thinking = self._config.decoding.enable_thinking is True
        if (message.reasoning_content or message.reasoning) and not raw_text and not thinking:
            logger.warning("item %s: answer only in the reasoning field; check the server", item_id)
        reasoning_split = message.reasoning_content is not None or message.reasoning is not None
        result = parse(raw_text, expect_reasoning=thinking and not reasoning_split)
        if result.output is not None:
            return result
        if (message.refusal and not raw_text.strip()) or choice.finish_reason == "content_filter":
            return ParseResult(None, "refusal")
        if choice.finish_reason == "length":
            return ParseResult(None, "cut_off")
        return result

    def _complete(self, messages: Sequence[ChatMessage]) -> _Exchange:
        """POST with bounded retries. Latency is the successful attempt; wall time is all of it."""
        body = json.dumps(self._body | {"messages": [m.model_dump() for m in messages]})
        retries = self._config.max_retries
        failure, cause, retry_after = "", None, None
        call_start = self._clock()
        for attempt in range(retries + 1):
            if attempt:
                logger.warning("chat request failed (%s); retry %d/%d", failure, attempt, retries)
                self._sleep(self._wait_s(attempt, retry_after))
            start = self._clock()
            try:
                response = self._transport(
                    self._url, self._headers, body.encode("utf-8"), self._config.timeout_s
                )
            except OSError as err:
                failure, cause, retry_after = type(err).__name__, err, None
                continue
            end = self._clock()
            if 200 <= response.status < 300:
                wall_ms = (end - call_start) * 1000.0
                completion = self._parse_envelope(response)
                return _Exchange(completion, (end - start) * 1000.0, attempt + 1, wall_ms)
            failure, cause = f"HTTP {response.status}: {self._preview(response)}", None
            retry_after = response.retry_after_s
            if response.status not in RETRYABLE_STATUSES:
                raise ChatClientError(failure)
        raise ChatClientError(f"gave up after {retries + 1} attempts: {failure}") from cause

    def _wait_s(self, attempt: int, retry_after_s: float | None) -> float:
        """Exponential backoff, or the server's `Retry-After` if longer; capped either way."""
        backoff = self._config.backoff_s * 2.0 ** (attempt - 1)
        return min(max(backoff, retry_after_s or 0.0), self._config.max_backoff_s)

    def _parse_envelope(self, response: HttpResponse) -> _Completion:
        try:
            return _Completion.model_validate_json(response.body)
        except ValidationError:  # not chained: pydantic's error would quote the raw body
            preview = self._preview(response)
            raise ChatClientError(f"response is not a chat completion: {preview}") from None

    def _preview(self, response: HttpResponse) -> str:
        """The start of a response body for an error message, with the key redacted."""
        text = response.body.decode("utf-8", errors="replace")
        if self._secret:
            text = text.replace(self._secret, "[redacted]")  # before cutting: no partial key
        return text[:_ERROR_BODY_CHARS]


def _request_fields(model: str, decoding: DecodingSettings) -> dict[str, Any]:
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
    elif decoding.response_format == "json_schema":
        schema = {"name": "triage_output", "schema": output_json_schema()}
        fields["response_format"] = {"type": "json_schema", "json_schema": schema}
    if decoding.enable_thinking is not None:
        fields["chat_template_kwargs"] = {"enable_thinking": decoding.enable_thinking}
    return fields
