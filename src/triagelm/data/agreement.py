"""Agreement between two annotators who labelled the same items (EVAL_SPEC, DATA_SPEC)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa: (observed - expected agreement) / (1 - expected agreement).

    `a[i]` and `b[i]` are the two annotators' labels for item i. Raises when kappa is undefined.
    """
    if len(a) != len(b):
        raise ValueError(f"annotators must label the same items ({len(a)} vs {len(b)} labels)")
    n = len(a)
    if n == 0:
        raise ValueError("no items to compare")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if expected == 1.0:
        raise ValueError("kappa is undefined when both annotators use one and the same label")
    return (observed - expected) / (1.0 - expected)
