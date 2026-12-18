"""Pure per-run summaries beside the headline metrics: invalid reasons, latency, call costs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from triagelm.evaluation.bootstrap import percentile
from triagelm.evaluation.report import CallSummary, ItemResult, LatencySummary, ReasonCount
from triagelm.schemas import TokenUsage, TriagePrediction

P50, P95 = 0.5, 0.95


def summarise_latency(items: Sequence[ItemResult]) -> LatencySummary:
    """Model latency percentiles; end-to-end ones only when every item was timed by the harness."""
    latencies = [item.prediction.latency_ms for item in items]
    timed = [item.end_to_end_ms for item in items if item.end_to_end_ms is not None]
    end_to_end = len(timed) == len(items)
    return LatencySummary(
        p50=percentile(latencies, P50),
        p95=percentile(latencies, P95),
        end_to_end_p50=percentile(timed, P50) if end_to_end else None,
        end_to_end_p95=percentile(timed, P95) if end_to_end else None,
    )


def invalid_counts(predictions: Sequence[TriagePrediction]) -> ReasonCount:
    """How many outputs were invalid, by reason (`unknown` when the system gave none)."""
    counts: ReasonCount = Counter(
        p.invalid_reason or "unknown" for p in predictions if p.output is None
    )
    return dict(sorted(counts.items()))


def summarise_calls(predictions: Sequence[TriagePrediction]) -> CallSummary | None:
    """Retries, wall time and tokens over the predictions that came from remote calls."""
    calls = [p.call for p in predictions if p.call is not None]
    if not calls:
        return None
    walls = [call.wall_ms for call in calls]
    usages = [call.usage for call in calls if call.usage is not None]
    tokens = None
    if len(usages) == len(calls):
        tokens = TokenUsage(
            prompt_tokens=sum(u.prompt_tokens for u in usages),
            completion_tokens=sum(u.completion_tokens for u in usages),
        )
    return CallSummary(
        items=len(calls),
        served_models=sorted({c.served_model for c in calls if c.served_model is not None}),
        system_fingerprints=sorted(
            {c.system_fingerprint for c in calls if c.system_fingerprint is not None}
        ),
        retried_items=sum(call.attempts > 1 for call in calls),
        wall_p50=percentile(walls, P50),
        wall_p95=percentile(walls, P95),
        tokens=tokens,
    )
