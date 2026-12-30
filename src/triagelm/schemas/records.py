"""Messages, outputs, predictions, labelled records and the model protocols."""

from __future__ import annotations

from typing import Any, Literal, Protocol, Self, get_args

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
    """The schema of `TriageOutput`, as the prompt shows it.

    Serialization mode marks defaulted fields (tool `name`, `args`, `entities`) as required, so a
    schema-following decoder can't omit the tool name that discriminates the `ToolCall` union.
    """
    return TriageOutput.model_json_schema(mode="serialization")


def decoding_json_schema() -> dict[str, Any]:
    """`output_json_schema()` for constrained decoding: the same objects are valid.

    The entity keys are optional properties instead of `propertyNames`, which vLLM's grammar
    backends refuse (T1.3d3). A grammar may then only write the keys in `EntityKey` order.
    """
    schema = output_json_schema()
    entities = schema["properties"]["entities"]
    del entities["propertyNames"]
    value = entities["additionalProperties"]
    entities["properties"] = {key: dict(value) for key in get_args(EntityKey)}
    entities["additionalProperties"] = False
    return schema


Route = Literal["student", "frontier"]


# Why an output is invalid (ADR-0008). Diagnostics only: validity itself is decided by ADR-0007.
InvalidReason = Literal[
    "empty", "cut_off", "refusal", "no_object", "not_json", "duplicate_key", "hedge", "schema"
]


class TokenUsage(StrictModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class CallDiagnostics(StrictModel):
    """How one remote call went (ADR-0008). In-process systems leave it unset."""

    finish_reason: str | None = None
    refusal: str | None = None
    usage: TokenUsage | None = None
    attempts: int = Field(ge=1)
    wall_ms: float = Field(ge=0.0)  # every attempt plus backoff; `latency_ms` is the last attempt
    served_model: str | None = None
    system_fingerprint: str | None = None


class TriagePrediction(StrictModel):
    """A system's answer plus metadata the harness and cascade need."""

    output: TriageOutput | None  # None when the raw output failed validation
    raw_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    route: Route = "student"
    latency_ms: float = Field(ge=0.0)
    invalid_reason: InvalidReason | None = None
    call: CallDiagnostics | None = None

    @model_validator(mode="after")
    def _reason_only_when_invalid(self) -> Self:
        if self.output is not None and self.invalid_reason is not None:
            raise ValueError("a valid output has no invalid_reason")
        return self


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
