"""Run diagnostics: invalid reasons, call costs and system info (T1.3c1, ADR-0008)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.chat_fakes import (
    ScriptedTransport,
    chat_completion,
    make_chat_config,
    make_chat_model,
)
from tests.fakes import (
    FakeTriageModel,
    make_output,
    make_record,
    make_snippet,
)
from triagelm.config import EvalConfig, RunSettings
from triagelm.evaluation.harness import prompted_system, run_eval
from triagelm.evaluation.report import (
    CallSummary,
    CodeVersion,
    ItemResult,
    RunMetadata,
    RunOrigin,
    RunReport,
    SystemInfo,
)
from triagelm.evaluation.summaries import invalid_counts, summarise_calls
from triagelm.inference.http import HttpResponse
from triagelm.inference.prompt import PROMPT_VERSION, few_shot_sha256, prompt_sha256
from triagelm.schemas import (
    CallDiagnostics,
    InvalidReason,
    TokenUsage,
    TrainingExample,
    TriagePrediction,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
ORIGIN = RunOrigin(
    code=CodeVersion(git_sha="b" * 40, dirty=False),
    started_at=datetime(2026, 12, 18, 12, 0, tzinfo=UTC),
)


def _prediction(
    *, valid: bool = True, reason: InvalidReason | None = None, call: CallDiagnostics | None = None
) -> TriagePrediction:
    return TriagePrediction(
        output=make_output() if valid else None,
        raw_text="x",
        confidence=1.0 if valid else 0.0,
        latency_ms=10.0,
        invalid_reason=reason,
        call=call,
    )


def _call(attempts: int = 1, wall_ms: float = 100.0, tokens: int | None = 10) -> CallDiagnostics:
    usage = None if tokens is None else TokenUsage(prompt_tokens=tokens, completion_tokens=1)
    return CallDiagnostics(attempts=attempts, wall_ms=wall_ms, usage=usage)


def test_every_invalid_output_is_counted_by_reason() -> None:
    predictions = [
        _prediction(),
        _prediction(valid=False, reason="hedge"),
        _prediction(valid=False, reason="hedge"),
        _prediction(valid=False, reason="cut_off"),
        _prediction(valid=False),
    ]
    assert invalid_counts(predictions) == {"cut_off": 1, "hedge": 2, "unknown": 1}
    assert invalid_counts([_prediction()]) == {}


def test_calls_are_summarised_only_for_remote_systems() -> None:
    assert summarise_calls([_prediction(), _prediction()]) is None
    calls = [
        _call(wall_ms=100.0).model_copy(update={"served_model": "m-2", "system_fingerprint": "fp"}),
        _call(attempts=3, wall_ms=900.0).model_copy(update={"served_model": "m-1"}),
        _call(wall_ms=200.0).model_copy(update={"served_model": "m-2"}),
    ]
    summary = summarise_calls([_prediction(call=c) for c in calls] + [_prediction()])
    assert summary is not None
    assert summary.wall_p95 == pytest.approx(830.0)  # linear interpolation, as for latency
    assert summary.model_copy(update={"wall_p95": 830.0}) == CallSummary(
        items=3,
        retried_items=1,
        wall_p50=200.0,
        wall_p95=830.0,
        tokens=TokenUsage(prompt_tokens=30, completion_tokens=3),
        served_models=["m-1", "m-2"],
        system_fingerprints=["fp"],
    )


def test_token_totals_are_never_partial() -> None:
    summary = summarise_calls([_prediction(call=_call()), _prediction(call=_call(tokens=None))])
    assert summary is not None
    assert summary.tokens is None


def test_a_reason_on_a_valid_output_is_refused() -> None:
    with pytest.raises(ValidationError, match="valid output has no invalid_reason"):
        _prediction(reason="schema")


def test_prompted_system_info_is_read_from_the_model() -> None:
    shot = TrainingExample(record=make_record(), context=(make_snippet(),))
    model, _ = make_chat_model(ScriptedTransport(), few_shots=[shot])
    info = prompted_system("qwen-base", model, retriever="bm25")
    assert info.settings == RunSettings.of(make_chat_config())
    assert (info.prompt_version, info.prompt_sha256) == (PROMPT_VERSION, prompt_sha256())
    assert info.few_shot_sha256 == few_shot_sha256([shot])
    assert (info.prompt_uses_test_derived_rules, info.retriever) == (True, "bm25")
    zero_shot, _ = make_chat_model(ScriptedTransport())
    assert prompted_system("zero-shot", zero_shot).few_shot_sha256 is None


def test_metadata_refuses_system_info_that_contradicts_the_run() -> None:
    raw = {
        "run_id": "r",
        "system": "a",
        "code": ORIGIN.code,
        "dataset": "d",
        "dataset_sha256": "0" * 64,
        "n": 1,
        "kb_fingerprint": "k",
        "retrieval_k": None,
        "seed": 1,
        "n_resamples": 1,
        "confidence": 0.9,
        "started_at": ORIGIN.started_at,
    }
    with pytest.raises(ValidationError, match="system_info names 'b'"):
        RunMetadata.model_validate(raw | {"system_info": SystemInfo(name="b")})
    with pytest.raises(ValidationError, match="retriever must be set exactly when"):
        RunMetadata.model_validate(raw | {"system_info": SystemInfo(name="a", retriever="bm25")})
    with pytest.raises(ValidationError, match="retriever must be set exactly when"):
        RunMetadata.model_validate(raw | {"retrieval_k": 5, "system_info": SystemInfo(name="a")})
    assert RunMetadata.model_validate(
        raw | {"retrieval_k": 5, "system_info": SystemInfo(name="a", retriever="bm25")}
    ).system_info


def _eval_config(tmp_path: Path) -> EvalConfig:
    return EvalConfig(
        n_resamples=20,
        confidence=0.9,
        seed=3,
        retrieval_k=2,
        kb_dir=FIXTURES / "kb",
        reports_dir=tmp_path / "reports",
    )


def _dataset(tmp_path: Path) -> Path:
    records = [make_record(split="test_frozen", record_id=f"t{i}") for i in range(3)]
    path = tmp_path / "set.jsonl"
    path.write_text("".join(f"{r.model_dump_json()}\n" for r in records), encoding="utf-8")
    return path


def test_a_chat_run_records_system_reasons_and_calls(tmp_path: Path) -> None:
    valid = make_output().model_dump_json()
    usage = {"usage": {"prompt_tokens": 50, "completion_tokens": 5}, "model": "x-2026"}
    transport = ScriptedTransport(
        chat_completion(valid, top=usage),
        HttpResponse(status=429, body=b""),
        chat_completion("I think {maybe", top=usage),
        chat_completion(None, refusal="no", top=usage),
    )
    model, _ = make_chat_model(transport)
    system = prompted_system("frontier-x", model)
    run_dir = run_eval(
        model,
        system=system,
        dataset=_dataset(tmp_path),
        config=_eval_config(tmp_path),
        origin=ORIGIN,
    )
    report = RunReport.model_validate_json((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report.metadata.system_info == system
    assert report.invalid_reasons == {"not_json": 1, "refusal": 1}
    assert report.calls is not None
    assert (report.calls.items, report.calls.retried_items) == (3, 1)
    assert report.calls.tokens == TokenUsage(prompt_tokens=150, completion_tokens=15)
    assert (report.calls.served_models, report.calls.system_fingerprints) == (["x-2026"], [])


def test_a_report_written_before_diagnostics_still_loads(tmp_path: Path) -> None:
    system = SystemInfo(name="echo")
    run_dir = run_eval(
        FakeTriageModel(),
        system=system,
        dataset=_dataset(tmp_path),
        config=_eval_config(tmp_path),
        origin=ORIGIN,
    )
    raw = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for key in ("invalid_reasons", "calls"):
        del raw[key]
    del raw["metadata"]["system_info"]
    old = RunReport.model_validate(raw)
    assert (old.invalid_reasons, old.calls, old.metadata.system_info) == ({}, None, None)


def test_a_prediction_line_written_before_diagnostics_still_loads() -> None:
    old_line = (
        '{"id": "t0", "gold": '
        + make_output().model_dump_json()
        + ', "prediction": {"output": null,'
        ' "raw_text": "oops", "confidence": 0.0, "route": "student", "latency_ms": 12.5}}'
    )
    item = ItemResult.model_validate_json(old_line)
    assert (item.prediction.invalid_reason, item.prediction.call) == (None, None)
