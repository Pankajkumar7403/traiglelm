"""Headline metrics over gold labels and predictions (ADR-0007).

`pred[i]` is None when the system's raw output for item i did not validate as `TriageOutput`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from triagelm.evaluation.normalise import normalise_value
from triagelm.schemas import Intent, ToolCall, TriageOutput

Predictions = Sequence[TriageOutput | None]
Metric = Callable[[Sequence[TriageOutput], Predictions], float]


class MetricError(ValueError):
    """Metric inputs that cannot be scored."""


def check_pairs(gold: Sequence[TriageOutput], pred: Predictions) -> None:
    """Raise `MetricError` unless gold and pred are non-empty and of equal length."""
    if len(gold) != len(pred):
        raise MetricError(f"gold and pred must have the same length ({len(gold)} != {len(pred)})")
    if not gold:
        raise MetricError("no items to score")


def _f1(tp: int, fp: int, fn: int) -> float:
    """2TP / (2TP + FP + FN); 0 when there is nothing to count."""
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def json_validity(gold: Sequence[TriageOutput], pred: Predictions) -> float:
    """Share of predictions that validated."""
    check_pairs(gold, pred)
    return sum(p is not None for p in pred) / len(pred)


def _intent_f1(intent: Intent, gold: Sequence[TriageOutput], pred: Predictions) -> float:
    pairs = list(zip(gold, pred, strict=True))
    tp = sum(g.intent == intent and p is not None and p.intent == intent for g, p in pairs)
    fp = sum(p is not None and p.intent == intent and g.intent != intent for g, p in pairs)
    fn = sum(g.intent == intent and (p is None or p.intent != intent) for g, p in pairs)
    return _f1(tp, fp, fn)


def intent_macro_f1(gold: Sequence[TriageOutput], pred: Predictions) -> float:
    """Mean per-intent F1 over intents in gold or in a valid prediction.

    An invalid prediction is a miss for its gold intent; it is not a class of its own, so it adds
    no false positive and costs less than a wrong valid answer (ADR-0007: always report validity).
    """
    check_pairs(gold, pred)
    intents = {g.intent for g in gold} | {p.intent for p in pred if p is not None}
    return math.fsum(_intent_f1(i, gold, pred) for i in intents) / len(intents)


def _triples(outputs: Predictions) -> set[tuple[int, str, str]]:
    return {
        (item, key, normalise_value(key, value))
        for item, output in enumerate(outputs)
        if output is not None
        for key, value in output.entities.items()
    }


def entity_f1(gold: Sequence[TriageOutput], pred: Predictions) -> float:
    """Micro F1 over (item, key, normalised value) triples; 1.0 if neither side has any."""
    check_pairs(gold, pred)
    gold_triples, pred_triples = _triples(gold), _triples(pred)
    if not gold_triples and not pred_triples:
        return 1.0
    tp = len(gold_triples & pred_triples)
    return _f1(tp, len(pred_triples) - tp, len(gold_triples) - tp)


def _call_key(call: ToolCall) -> tuple[str, dict[str, str]]:
    """Tool name plus normalised args; an arg set to None counts as absent."""
    args = call.args.model_dump(mode="json", exclude_none=True)
    return call.name, {key: normalise_value(key, value) for key, value in args.items()}


def tool_call_exact_match(gold: Sequence[TriageOutput], pred: Predictions) -> float:
    """Share of items whose prediction is valid with the same tool name and normalised args."""
    check_pairs(gold, pred)
    hits = sum(
        p is not None and _call_key(p.tool_call) == _call_key(g.tool_call)
        for g, p in zip(gold, pred, strict=True)
    )
    return hits / len(gold)
