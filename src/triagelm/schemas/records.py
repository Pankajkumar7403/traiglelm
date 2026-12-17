"""Messages, outputs, predictions, labelled records and the model protocols."""

from __future__ import annotations

from typing import Any, Literal, Protocol, Self

from pydantic import Field, model_validator

from triagelm.schemas._base import NonEmptyStr, StrictModel
from triagelm.schemas.taxonomy import EntityKey, Intent, Language, Urgency
from triagelm.schemas.tools import ALLOWED_TOOLS, ToolCall


class SupportMessage(StrictModel):
    id: str
    text: str = Field(min_length=1, max_length=4000)
    order_context: dict[str, str] | None = None


# Who wrote a piece of text. Frontier-API text must never reach training data (ADR-0002, ADR-0005).
Provenance = Literal["human", "open_weight", "frontier_draft"]
TRAINABLE_PROVENANCE: frozenset[Provenance] = frozenset({"human", "open_weight"})


class PolicySnippet(StrictModel):
    doc_id: str
    text: str
    provenance: Provenance  # checked by TrainingExample before anything is trained on
    score: float = 0.0


class TriageOutput(StrictModel):
    """What the model must emit. Validated on every prediction (structure only)."""

    intent: Intent
    entities: dict[EntityKey, NonEmptyStr] = Field(default_factory=dict)
    urgency: Urgency
    language: Language
    tool_call: ToolCall
    reply: str = Field(min_length=1, max_length=1000)


def output_json_schema() -> dict[str, Any]:
    """The schema constrained decoding must use for `TriageOutput`.

    Serialization mode marks defaulted fields (tool `name`, `args`, `entities`) as required, so a
    schema-following decoder can't omit the tool name that discriminates the `ToolCall` union.
    """
    return TriageOutput.model_json_schema(mode="serialization")


Route = Literal["student", "frontier"]


class TriagePrediction(StrictModel):
    """A system's answer plus metadata the harness and cascade need."""

    output: TriageOutput | None  # None when the raw output failed validation
    raw_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    route: Route = "student"
    latency_ms: float = Field(ge=0.0)


Split = Literal["train", "dev", "test_frozen"]


class EvalRecord(StrictModel):
    """A labelled example. Labels must also respect ALLOWED_TOOLS; predictions need not."""

    message: SupportMessage
    label: TriageOutput
    source: str  # free-text origin tag, e.g. "teacher_v1"; provenance is the typed field
    split: Split
    # frontier_draft if a frontier model wrote, edited, labelled or selected any part of the record;
    # human editing never makes a record more trainable (ADR-0005).
    provenance: Provenance

    @model_validator(mode="after")
    def _tool_allowed_for_intent(self) -> Self:
        tool, intent = self.label.tool_call.name, self.label.intent
        if tool not in ALLOWED_TOOLS[intent]:
            raise ValueError(f"tool {tool!r} is not allowed for intent {intent.value!r}")
        return self


class TrainingExample(StrictModel):
    """The only input training code accepts. Building one checks split and declared provenance.

    It catches honest mislabelling, not deliberate relabelling: see ADR-0005 "Limits".
    """

    record: EvalRecord
    context: tuple[PolicySnippet, ...] = ()  # a tuple, so nothing can be added after the check

    @model_validator(mode="after")
    def _trainable(self) -> Self:
        rid, split = self.record.message.id, self.record.split
        if split != "train":
            raise ValueError(
                f"record {rid!r} is in split {split!r}; only 'train' can be trained on"
            )
        if self.record.provenance not in TRAINABLE_PROVENANCE:
            raise ValueError(f"record {rid!r} has provenance {self.record.provenance!r}")
        bad = sorted({s.doc_id for s in self.context if s.provenance not in TRAINABLE_PROVENANCE})
        if bad:
            raise ValueError(f"context docs {bad} are not trainable (ADR-0005)")
        return self


class TriageModel(Protocol):
    """Every system compared in the eval (base, student, frontier, cascade) implements this."""

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction: ...


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[PolicySnippet]: ...
