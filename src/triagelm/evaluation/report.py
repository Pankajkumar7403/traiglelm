"""What an eval run writes to disk and the CI gate reads back (T1.2).

These are run artifacts, not model inputs or outputs, so they live here rather than in `schemas/`;
they wrap the `schemas` contracts for the model's side.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from triagelm.evaluation.bootstrap import Estimate
from triagelm.schemas import TriageOutput, TriagePrediction

MetricName = Literal["json_validity", "intent_macro_f1", "entity_f1", "tool_call_exact_match"]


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

    T1.3 adds typed fields for the system (model id, prompt version, decoding) with defaults, so
    reports written before then still load.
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


class RunReport(_Contract):
    """`metrics.json`."""

    metadata: RunMetadata
    metrics: HeadlineMetrics
    latency_ms: LatencySummary
