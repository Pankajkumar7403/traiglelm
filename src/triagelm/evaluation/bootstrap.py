"""Percentile bootstrap confidence intervals (ADR-0007)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from triagelm.evaluation.metrics import MetricError

T = TypeVar("T")


@dataclass(frozen=True)
class Estimate:
    """A statistic on all items, with its bootstrap interval."""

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
