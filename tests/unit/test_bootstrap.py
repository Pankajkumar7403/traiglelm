"""Percentile bootstrap (ADR-0007)."""

from collections.abc import Sequence

import pytest

from tests.fakes import make_output
from triagelm.evaluation.bootstrap import Estimate, bootstrap_ci, percentile
from triagelm.evaluation.metrics import MetricError, tool_call_exact_match
from triagelm.schemas import Intent, NoTool, TriageOutput

RESAMPLES = 1000
CONFIDENCE = 0.95


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def test_percentile_interpolates_linearly() -> None:
    # sorted [1, 2, 3, 4]: q=0.25 -> position 0.75 -> 1 + 0.75*(2-1) = 1.75 (numpy "linear")
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.25) == pytest.approx(1.75)
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.0) == 1.0
    assert percentile([4.0, 1.0, 3.0, 2.0], 1.0) == 4.0
    assert percentile([7.0], 0.5) == 7.0


def test_same_seed_gives_the_same_interval() -> None:
    items = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    first = bootstrap_ci(items, _mean, n_resamples=RESAMPLES, confidence=CONFIDENCE, seed=7)
    second = bootstrap_ci(items, _mean, n_resamples=RESAMPLES, confidence=CONFIDENCE, seed=7)
    assert first == second


def test_constant_statistic_has_zero_width() -> None:
    estimate = bootstrap_ci([1.0] * 10, _mean, n_resamples=RESAMPLES, confidence=CONFIDENCE, seed=0)
    assert estimate == Estimate(value=1.0, low=1.0, high=1.0)


def test_interval_brackets_the_point_estimate() -> None:
    items = [1.0] * 30 + [0.0] * 10
    estimate = bootstrap_ci(items, _mean, n_resamples=RESAMPLES, confidence=CONFIDENCE, seed=1)
    assert estimate.value == 0.75
    assert 0.55 < estimate.low < estimate.value < estimate.high < 0.95


def test_wider_confidence_gives_a_wider_interval() -> None:
    items = [1.0] * 30 + [0.0] * 10
    narrow = bootstrap_ci(items, _mean, n_resamples=RESAMPLES, confidence=0.5, seed=1)
    wide = bootstrap_ci(items, _mean, n_resamples=RESAMPLES, confidence=0.99, seed=1)
    assert wide.low <= narrow.low and narrow.high <= wide.high


@pytest.mark.parametrize(
    ("items", "n_resamples", "confidence", "message"),
    [
        ([], RESAMPLES, CONFIDENCE, "no items"),
        ([1.0], 0, CONFIDENCE, "n_resamples"),
        ([1.0], RESAMPLES, 0.0, "confidence"),
        ([1.0], RESAMPLES, 1.0, "confidence"),
    ],
)
def test_rejects_bad_arguments(
    items: list[float], n_resamples: int, confidence: float, message: str
) -> None:
    with pytest.raises(MetricError, match=message):
        bootstrap_ci(items, _mean, n_resamples=n_resamples, confidence=confidence, seed=0)


def test_percentile_rejects_empty_input() -> None:
    with pytest.raises(MetricError, match="no values"):
        percentile([], 0.5)


@pytest.mark.parametrize("q", [-0.1, 1.5])
def test_percentile_rejects_q_outside_unit_interval(q: float) -> None:
    with pytest.raises(MetricError, match="q must be"):
        percentile([1.0, 2.0], q)


def test_resampling_pairs_keeps_gold_and_pred_together() -> None:
    gold = [make_output(), make_output(intent=Intent.OTHER, tool_call=NoTool())]
    pairs = list(zip(gold, gold, strict=True))  # every prediction right; the two tools differ

    def tool_em(sample: Sequence[tuple[TriageOutput, TriageOutput]]) -> float:
        golds, preds = zip(*sample, strict=True)
        return tool_call_exact_match(golds, preds)

    # resampling whole pairs keeps each prediction with its gold, so every resample scores 1.0;
    # resampling gold and pred separately would mismatch the tools
    estimate = bootstrap_ci(pairs, tool_em, n_resamples=RESAMPLES, confidence=CONFIDENCE, seed=3)
    assert estimate == Estimate(value=1.0, low=1.0, high=1.0)
