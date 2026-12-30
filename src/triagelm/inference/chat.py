"""`TriageModel` over any OpenAI-compatible `/chat/completions` endpoint (T1.3b).

vLLM serving Qwen3 and an OpenAI-compatible frontier API share this model, the T1.3a prompt and
the T1.3a parser, so baselines differ only in the endpoint and the decoding settings. The HTTP
side (key, retries, diagnostics) is `inference.client.ChatClient` (T2.1a).
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence

from triagelm.config import ChatModelConfig, RunSettings
from triagelm.inference.client import ChatClient, Completion
from triagelm.inference.http import Transport, urllib_transport
from triagelm.inference.parse import ParseResult, parse
from triagelm.inference.prompt import build_messages
from triagelm.schemas import (
    PolicySnippet,
    SupportMessage,
    TrainingExample,
    TriagePrediction,
    decoding_json_schema,
)

logger = logging.getLogger(__name__)

RESPONSE_SCHEMA_NAME = "triage_output"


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
        self._few_shots = tuple(few_shots)
        self._settings = RunSettings.of(config)
        self._client = ChatClient(
            config,
            transport=transport,
            env=env,
            clock=clock,
            sleep=sleep,
            response_schema=(RESPONSE_SCHEMA_NAME, decoding_json_schema()),
        )

    def __repr__(self) -> str:
        return f"ChatModel({self._client!r})"

    def run_settings(self) -> RunSettings:
        return self._settings

    @property
    def few_shots(self) -> tuple[TrainingExample, ...]:
        """The few-shot examples sent with every request, so a run can hash what was used."""
        return self._few_shots

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction:
        completion = self._client.complete(build_messages(msg, context, self._few_shots))
        output, reason = self._interpret(msg.id, completion)
        return TriagePrediction(
            output=output,
            raw_text=completion.content or "",
            confidence=1.0 if output is not None else 0.0,
            route=self._config.route,
            latency_ms=completion.latency_ms,
            invalid_reason=reason,
            call=completion.call,
        )

    def _interpret(self, item_id: str, completion: Completion) -> ParseResult:
        """Parse the answer; a refusal or a length cut-off explains an invalid one (ADR-0008)."""
        raw_text = completion.content or ""
        thinking = self._config.decoding.enable_thinking is True
        if completion.reasoning and not raw_text and not thinking:
            logger.warning("item %s: answer only in the reasoning field; check the server", item_id)
        reasoning_split = completion.reasoning is not None
        result = parse(raw_text, expect_reasoning=thinking and not reasoning_split)
        if result.output is not None:
            return result
        call = completion.call
        if (call.refusal and not raw_text.strip()) or call.finish_reason == "content_filter":
            return ParseResult(None, "refusal")
        if call.finish_reason == "length":
            return ParseResult(None, "cut_off")
        return result
