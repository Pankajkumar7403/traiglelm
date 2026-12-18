"""Headline metrics (ADR-0007). Expected values are worked out by hand in each test."""

from collections.abc import Callable, Sequence

import pytest

from tests.fakes import make_output
from triagelm.evaluation.metrics import (
    MetricError,
    Predictions,
    entity_f1,
    intent_macro_f1,
    json_validity,
    tool_call_exact_match,
)
from triagelm.schemas import (
    EscalateToHuman,
    EscalationArgs,
    GetRefundStatus,
    GetTransactionStatus,
    Intent,
    NoTool,
    OrderArgs,
    TransactionArgs,
    TriageOutput,
)

ORDER = Intent.ORDER_STATUS
REFUND = Intent.REFUND_STATUS
OTHER = Intent.OTHER


def _intents(*intents: Intent) -> list[TriageOutput]:
    return [make_output(intent=i, tool_call=NoTool()) for i in intents]


def _with_entities(entities: dict[str, str]) -> TriageOutput:
    return make_output().model_copy(update={"entities": entities})


def test_json_validity_is_the_share_of_valid_predictions() -> None:
    gold = _intents(ORDER, ORDER, ORDER, ORDER)
    assert json_validity(gold, [gold[0], None, gold[2], None]) == 0.5


def test_intent_macro_f1_three_class_worked_example() -> None:
    gold = _intents(ORDER, ORDER, REFUND, REFUND, OTHER)
    pred = _intents(ORDER, REFUND, REFUND, OTHER, OTHER)
    # order:  TP 1, FP 0, FN 1 -> F1 = 2/(2+0+1) = 2/3
    # refund: TP 1, FP 1, FN 1 -> F1 = 2/(2+1+1) = 1/2
    # other:  TP 1, FP 1, FN 0 -> F1 = 2/(2+1+0) = 2/3
    assert intent_macro_f1(gold, pred) == pytest.approx((2 / 3 + 1 / 2 + 2 / 3) / 3)


def test_invalid_prediction_is_a_miss_for_its_gold_intent() -> None:
    gold = _intents(ORDER, REFUND)
    pred: list[TriageOutput | None] = [_intents(ORDER)[0], None]
    # order: F1 1. refund: TP 0, FN 1 -> F1 0. No class for "invalid".
    assert intent_macro_f1(gold, pred) == pytest.approx(0.5)


def test_intent_seen_only_in_predictions_counts() -> None:
    gold = _intents(ORDER, ORDER)
    pred = _intents(ORDER, OTHER)
    # order: TP 1, FN 1 -> 2/3. other: FP 1 -> 0.
    assert intent_macro_f1(gold, pred) == pytest.approx(1 / 3)


def test_perfect_predictions_score_one() -> None:
    gold = _intents(ORDER, REFUND, OTHER)
    assert intent_macro_f1(gold, gold) == 1.0
    assert entity_f1(gold, gold) == 1.0
    assert tool_call_exact_match(gold, gold) == 1.0
    assert json_validity(gold, gold) == 1.0


def test_entity_f1_partial_overlap() -> None:
    gold = [
        _with_entities({"order_id": "4521", "amount": "1299"}),
        _with_entities({"pincode": "110092", "product_name": "phone"}),
    ]
    pred: list[TriageOutput | None] = [
        _with_entities({"order_id": "#4521", "amount": "₹1,299"}),
        _with_entities({"pincode": "110093"}),
    ]
    # gold 4 triples, predicted 3, 2 shared: P = 2/3, R = 1/2, F1 = 2*2/(4+3) = 4/7
    assert entity_f1(gold, pred) == pytest.approx(4 / 7)


def test_entity_f1_is_per_item() -> None:
    gold = [_with_entities({"order_id": "1"}), _with_entities({})]
    pred: list[TriageOutput | None] = [_with_entities({}), _with_entities({"order_id": "1"})]
    # the right value on the wrong item: 0 shared of 1 gold and 1 predicted
    assert entity_f1(gold, pred) == 0.0


def test_entity_f1_invalid_prediction_adds_no_triples() -> None:
    gold = [_with_entities({"order_id": "1"}), _with_entities({"order_id": "2"})]
    pred: list[TriageOutput | None] = [_with_entities({"order_id": "1"}), None]
    # 1 shared, 2 gold, 1 predicted: F1 = 2/(2+1)
    assert entity_f1(gold, pred) == pytest.approx(2 / 3)


def test_entity_f1_is_one_when_nothing_to_extract() -> None:
    gold = [_with_entities({}), _with_entities({})]
    assert entity_f1(gold, gold) == 1.0


def _tool(call: object) -> TriageOutput:
    return make_output().model_copy(update={"tool_call": call})


def test_tool_call_exact_match_cases() -> None:
    refund = GetRefundStatus(args=OrderArgs(order_id="4521"))
    gold = [_tool(refund)] * 5 + [_tool(EscalateToHuman(args=EscalationArgs(reason="fraud")))]
    pred: list[TriageOutput | None] = [
        _tool(GetRefundStatus(args=OrderArgs(order_id="#4521"))),  # match after normalisation
        _tool(GetTransactionStatus(args=TransactionArgs())),  # wrong name
        _tool(GetRefundStatus(args=OrderArgs(order_id="4522"))),  # wrong arg
        _tool(GetRefundStatus()),  # missing arg
        None,  # invalid
        _tool(EscalateToHuman(args=EscalationArgs(reason="customer_request"))),  # wrong reason
    ]
    assert tool_call_exact_match(gold, pred) == pytest.approx(1 / 6)


def test_invalid_scores_better_than_wrong_on_f1_by_design() -> None:
    gold = _intents(ORDER, REFUND)
    invalid: list[TriageOutput | None] = [gold[0], None]
    wrong: list[TriageOutput | None] = [gold[0], _intents(ORDER)[0]]
    # invalid: order 1, refund 0 -> 1/2. wrong: order 2/3 (FP), refund 0 -> 1/3. ADR-0007.
    assert intent_macro_f1(gold, invalid) == pytest.approx(1 / 2)
    assert intent_macro_f1(gold, wrong) == pytest.approx(1 / 3)


def test_all_invalid_predictions_score_zero() -> None:
    gold = [_with_entities({"order_id": "1"}), _with_entities({"order_id": "2"})]
    nothing: list[TriageOutput | None] = [None, None]
    assert json_validity(gold, nothing) == 0.0
    assert intent_macro_f1(gold, nothing) == 0.0
    assert entity_f1(gold, nothing) == 0.0
    assert tool_call_exact_match(gold, nothing) == 0.0


def test_amount_arg_is_normalised() -> None:
    gold = [_tool(GetTransactionStatus(args=TransactionArgs(amount="1299")))]
    pred: list[TriageOutput | None] = [
        _tool(GetTransactionStatus(args=TransactionArgs(amount="Rs. 1,299")))
    ]
    assert tool_call_exact_match(gold, pred) == 1.0


def test_none_argument_counts_as_absent() -> None:
    gold = [_tool(GetRefundStatus())]
    pred: list[TriageOutput | None] = [_tool(GetRefundStatus(args=OrderArgs(order_id=None)))]
    assert tool_call_exact_match(gold, pred) == 1.0


Metric = Callable[[Sequence[TriageOutput], Predictions], float]
METRICS: list[Metric] = [json_validity, intent_macro_f1, entity_f1, tool_call_exact_match]


@pytest.mark.parametrize("metric", METRICS)
def test_metrics_reject_unequal_or_empty_input(metric: Metric) -> None:
    with pytest.raises(MetricError, match="same length"):
        metric(_intents(ORDER), [])
    with pytest.raises(MetricError, match="no items"):
        metric([], [])
