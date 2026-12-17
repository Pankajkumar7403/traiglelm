"""Deterministic fakes. Tests use these instead of real models or paid APIs."""

from __future__ import annotations

from triagelm.schemas import (
    GetRefundStatus,
    Intent,
    Language,
    OrderArgs,
    PolicySnippet,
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
