"""What an eval run writes to disk and the CI gate reads back (T1.2).

These are run artifacts, not model inputs or outputs, so they live here rather than in `schemas/`;
they wrap the `schemas` contracts for the model's side.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from triagelm.config import RunSettings
from triagelm.evaluation.bootstrap import Estimate
from triagelm.schemas import (
    InvalidReason,
    TokenUsage,
    TriageOutput,
    TriagePrediction,
)

MetricName = Literal["json_validity", "intent_macro_f1", "entity_f1", "tool_call_exact_match"]
# Every invalid output is counted; `unknown` when the system gave no reason (ADR-0008).
ReasonCount = dict[InvalidReason | Literal["unknown"], int]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HeadlineMetrics(_Contract):
    """All four headline metrics, each required: validity always sits beside F1 (ADR-0007)."""

    json_validity: Estimate
    intent_macro_f1: Estimate
    entity_f1: Estimate
    tool_call_exact_match: Estimate


class LatencySummary(_Contract):
    """Percentiles of `TriagePrediction.latency_ms` as the model measured it, in milliseconds."""

    p50: float = Field(ge=0.0)
    p95: float = Field(ge=0.0)


class CallSummary(_Contract):
    """Remote-call costs over the items that carry call diagnostics (ADR-0008).

    Percentiles cover only those items; `latency_ms` covers every item. They match in a fully
    remote run, but differ in a mixed one (a cascade), where they describe different items.
    """

    items: int = Field(ge=1)
    served_models: list[str] = Field(default_factory=list)  # distinct; a change shows up here
    system_fingerprints: list[str] = Field(default_factory=list)
    retried_items: int = Field(ge=0)
    wall_p50: float = Field(ge=0.0)  # every attempt plus backoff, unlike `LatencySummary`
    wall_p95: float = Field(ge=0.0)
    tokens: TokenUsage | None  # the sum; None unless every one of those items reported usage


class SystemInfo(_Contract):
    """What the system under test was. Optional fields stay None for systems they don't fit."""

    name: str
    settings: RunSettings | None = None
    prompt_version: str | None = None
    prompt_sha256: str | None = None
    few_shot_sha256: str | None = None
    prompt_uses_test_derived_rules: bool | None = None  # ADR-0006 disclosure
    retriever: str | None = None


class CodeVersion(_Contract):
    """The commit the run's code came from, and whether the working tree had local changes."""

    git_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    dirty: bool


class RunOrigin(_Contract):
    """Where and when a run happened. The caller passes it in, so the harness is deterministic."""

    code: CodeVersion
    started_at: AwareDatetime


class ItemResult(_Contract):
    """One line of `predictions.jsonl`: the gold label and what the system returned."""

    id: str
    gold: TriageOutput
    prediction: TriagePrediction


class RunMetadata(_Contract):
    """Everything needed to reproduce a run or decide whether two runs are comparable.

    `system_info` (T1.3c1) has a default, so reports written before it still load.
    """

    run_id: str
    system: str
    code: CodeVersion
    dataset: str
    dataset_sha256: str
    n: int = Field(ge=1)
    kb_fingerprint: str  # ADR-0005: runs compare only when these are equal
    retrieval_k: int | None  # None when the system was given no retrieved context
    seed: int
    n_resamples: int = Field(ge=1)
    confidence: float = Field(gt=0.0, lt=1.0)
    ci_method: Literal["percentile"] = "percentile"
    started_at: AwareDatetime
    system_info: SystemInfo | None = None

    @model_validator(mode="after")
    def _system_info_matches_the_run(self) -> Self:
        info = self.system_info
        if info is None:
            return self
        if info.name != self.system:
            raise ValueError(f"system_info names {info.name!r}, not {self.system!r}")
        if (info.retriever is None) != (self.retrieval_k is None):
            raise ValueError("system_info.retriever must be set exactly when retrieval_k is")
        return self


class RunReport(_Contract):
    """`metrics.json`. Fields after `latency_ms` (T1.3c1) have defaults, so old reports load."""

    metadata: RunMetadata
    metrics: HeadlineMetrics
    latency_ms: LatencySummary
    invalid_reasons: ReasonCount = Field(default_factory=dict)
    calls: CallSummary | None = None
