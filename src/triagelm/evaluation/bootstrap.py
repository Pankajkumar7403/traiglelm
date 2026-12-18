"""Percentile bootstrap confidence intervals (ADR-0007)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import TypeVar

from pydantic import BaseModel, ConfigDict

from triagelm.evaluation.metrics import Metric, MetricError, Predictions, check_pairs
from triagelm.schemas import TriageOutput

T = TypeVar("T")


class Estimate(BaseModel):
    """A statistic on all items, with its bootstrap interval. Also the on-disk form (report.py)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: float
    low: float
    high: float


def percentile(values: Sequence[float], q: float) -> float:
    """The q-quantile (0 <= q <= 1) with linear interpolation, as numpy's default method."""
    if not values:
        raise MetricError("no values for a percentile")
    if not 0.0 <= q <= 1.0:
        raise MetricError(f"q must be between 0 and 1, got {q}")
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def bootstrap_ci(
    items: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> Estimate:
    """Resample items with replacement `n_resamples` times; take the central `confidence` share."""
    if not items:
        raise MetricError("no items to resample")
    if n_resamples < 1:
        raise MetricError(f"n_resamples must be at least 1, got {n_resamples}")
    if not 0.0 < confidence < 1.0:
        raise MetricError(f"confidence must be strictly between 0 and 1, got {confidence}")
    rng = random.Random(seed)
    scores = [statistic(rng.choices(items, k=len(items))) for _ in range(n_resamples)]
    tail = (1.0 - confidence) / 2
    return Estimate(
        value=statistic(items),
        low=percentile(scores, tail),
        high=percentile(scores, 1.0 - tail),
    )


def paired_ci(
    gold: Sequence[TriageOutput],
    pred: Predictions,
    metric: Metric,
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> Estimate:
    """Bootstrap a metric by resampling (gold, pred) pairs together.

    Resample indices depend only on the seed and the item count, so every metric bootstrapped with
    one seed over one dataset sees the same resamples.
    """
    check_pairs(gold, pred)
    pairs = list(zip(gold, pred, strict=True))

    def statistic(sample: Sequence[tuple[TriageOutput, TriageOutput | None]]) -> float:
        return metric([g for g, _ in sample], [p for _, p in sample])

    return bootstrap_ci(pairs, statistic, n_resamples=n_resamples, confidence=confidence, seed=seed)
