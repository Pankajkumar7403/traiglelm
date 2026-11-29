"""Deterministic fakes. Tests use these instead of real models or paid APIs."""

from __future__ import annotations

from triagelm.schemas import (
    Intent,
    Language,
    PolicySnippet,
    SupportMessage,
    ToolCall,
    TriageOutput,
    TriagePrediction,
    Urgency,
)


def make_output(intent: Intent = Intent.REFUND_STATUS) -> TriageOutput:
    return TriageOutput(
        intent=intent,
        entities={"order_id": "4521"},
        urgency=Urgency.HIGH,
        language=Language.HINGLISH,
        tool_call=ToolCall(name="get_refund_status", args={"order_id": "4521"}),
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
