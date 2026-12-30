"""Deterministic fakes. Tests use these instead of real models or paid APIs."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import TypeAdapter

from triagelm.schemas import (
    ALLOWED_TOOLS,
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
    ToolName,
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


def few_shot_record(
    tool: ToolName, language: Language, number: int = 0, split: Split = "train"
) -> EvalRecord:
    """A labelled record that calls `tool` in `language`, for choosing few-shot examples (T2.4)."""
    call = {"name": tool, "args": {"reason": "fraud"} if tool == "escalate_to_human" else {}}
    intent = next(i for i in Intent if tool in ALLOWED_TOOLS[i])
    label = make_output(intent, TypeAdapter(ToolCall).validate_python(call))
    record = make_record(split=split, record_id=f"{tool}-{language.value}-{number}")
    return EvalRecord.model_validate(
        record.model_dump() | {"label": label.model_dump() | {"language": language}}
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


def make_git_repo(path: Path) -> Path:
    """A committed, clean git repository at `path` (for code-version and checkpoint tests)."""
    path.mkdir(parents=True, exist_ok=True)
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "init"]):
        subprocess.run(["git", "-C", str(path), *identity, *args], check=True, capture_output=True)
    return path
