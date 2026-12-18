"""Deterministic fakes. Tests use these instead of real models or paid APIs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from triagelm.inference.http import HttpResponse
from triagelm.schemas import (
    EvalRecord,
    GetRefundStatus,
    Intent,
    Language,
    OrderArgs,
    PolicySnippet,
    Provenance,
    Split,
    SupportMessage,
    ToolCall,
    TriageOutput,
    TriagePrediction,
    Urgency,
)


def make_output(
    intent: Intent = Intent.REFUND_STATUS, tool_call: ToolCall | None = None
) -> TriageOutput:
    """A valid output. For labels, pass a `tool_call` allowed for `intent` (ALLOWED_TOOLS)."""
    if tool_call is None:
        tool_call = GetRefundStatus(args=OrderArgs(order_id="4521"))
    return TriageOutput(
        intent=intent,
        entities={"order_id": "4521"},
        urgency=Urgency.HIGH,
        language=Language.HINGLISH,
        tool_call=tool_call,
        reply="Aapka refund check kar rahe hain.",
    )


def make_record(
    split: Split = "train", provenance: Provenance = "open_weight", record_id: str = "r1"
) -> EvalRecord:
    """A valid labelled record with the default `make_output` label."""
    return EvalRecord(
        message=SupportMessage(id=record_id, text=f"refund abhi tak nahi aaya, ticket {record_id}"),
        label=make_output(),
        source="fake",
        split=split,
        provenance=provenance,
    )


def make_snippet(
    doc_id: str = "refund-timelines", provenance: Provenance = "open_weight"
) -> PolicySnippet:
    return PolicySnippet(
        doc_id=doc_id, text="Refunds take 1-3 working days.", provenance=provenance
    )


class FakeTriageModel:
    """Returns a fixed prediction. Satisfies the TriageModel protocol."""

    def __init__(self, output: TriageOutput | None = None, confidence: float = 0.9) -> None:
        self._output = output if output is not None else make_output()
        self._confidence = confidence

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction:
        return TriagePrediction(
            output=self._output,
            raw_text=self._output.model_dump_json(),
            confidence=self._confidence,
            latency_ms=1.0,
        )


class ScriptedTriageModel:
    """Answers each message from a dict keyed by message id; records what context it was given."""

    def __init__(
        self, outputs: dict[str, TriageOutput | None], latencies_ms: dict[str, float] | None = None
    ) -> None:
        self._outputs = outputs
        self._latencies = latencies_ms or {}
        self.contexts: dict[str, list[PolicySnippet]] = {}

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction:
        self.contexts[msg.id] = context
        output = self._outputs[msg.id]
        return TriagePrediction(
            output=output,
            raw_text=output.model_dump_json() if output is not None else "not json",
            confidence=0.5,
            latency_ms=self._latencies.get(msg.id, 1.0),
        )


class FakeRetriever:
    """Returns k numbered snippets for any query. Satisfies the Retriever protocol."""

    def __init__(self) -> None:
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[PolicySnippet]:
        self.queries.append((query, k))
        return [make_snippet(doc_id=f"doc-{i}") for i in range(k)]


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
    """Each call advances 0.25 s; `sleep` advances by the slept time and records it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        self.now += 0.25
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
