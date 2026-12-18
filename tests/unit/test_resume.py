"""Resume, manifest check and end-to-end timing in the harness (T1.3c2)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.chat_fakes import ScriptedTransport, chat_completion, make_chat_config, make_chat_model
from tests.fakes import FakeRetriever, ScriptedTriageModel, make_output, make_record
from triagelm.config import EvalConfig
from triagelm.data.test_set import DatasetError
from triagelm.evaluation.checkpoint import CHECKPOINT_DIR
from triagelm.evaluation.harness import HarnessError, predict, prompted_system, run_eval
from triagelm.evaluation.report import CodeVersion, RunOrigin, RunReport, SystemInfo
from triagelm.inference.chat import ChatModel
from triagelm.schemas import (
    EvalRecord,
    GetOrderStatus,
    Intent,
    OrderArgs,
    PolicySnippet,
    SupportMessage,
    TriageOutput,
    TriagePrediction,
)

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = RunOrigin(
    code=CodeVersion(git_sha="e" * 40, dirty=False),
    started_at=datetime(2026, 12, 18, 15, tzinfo=UTC),
)
LATER = ORIGIN.model_copy(update={"started_at": datetime(2026, 12, 18, 16, tzinfo=UTC)})
SYSTEM = SystemInfo(name="flaky")
N_ITEMS, FAIL_AT = 5, 3


def _config(tmp_path: Path) -> EvalConfig:
    return EvalConfig(
        n_resamples=50,
        confidence=0.9,
        seed=7,
        retrieval_k=2,
        kb_dir=ROOT / "tests" / "fixtures" / "kb",
        reports_dir=tmp_path / "reports",
    )


def _records() -> list[EvalRecord]:
    return [make_record(split="test_frozen", record_id=f"t{i}") for i in range(N_ITEMS)]


def _write(path: Path, records: list[EvalRecord]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{r.model_dump_json()}\n" for r in records), encoding="utf-8")
    return path


class _Flaky(ScriptedTriageModel):
    """Answers like the scripted model, but raises on one id until `healed`. A `None` output
    comes back invalid with reason `not_json`."""

    def __init__(self, outputs: dict[str, TriageOutput | None] | None = None) -> None:
        super().__init__(outputs or {f"t{i}": make_output() for i in range(N_ITEMS)})
        self.calls: list[str] = []
        self.healed = False

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction:
        if msg.id == f"t{FAIL_AT}" and not self.healed:
            raise ConnectionError("rate limited for the day")
        self.calls.append(msg.id)
        prediction = super().triage(msg, context)
        if prediction.output is None:
            return prediction.model_copy(update={"invalid_reason": "not_json"})
        return prediction


def _mixed_outputs() -> dict[str, TriageOutput | None]:
    """Differs per item, on both sides of FAIL_AT: a dropped, repeated or reordered item shows."""
    wrong = make_output(Intent.ORDER_STATUS, GetOrderStatus(args=OrderArgs(order_id="4521")))
    return {"t0": make_output(), "t1": wrong, "t2": None, "t3": wrong, "t4": None}


def test_a_rerun_resumes_where_the_failed_run_stopped(tmp_path: Path) -> None:
    dataset, config, model = _write(tmp_path / "set.jsonl", _records()), _config(tmp_path), _Flaky()
    with pytest.raises(ConnectionError):
        run_eval(model, system=SYSTEM, dataset=dataset, config=config, origin=ORIGIN)
    assert model.calls == ["t0", "t1", "t2"]
    model.healed = True
    run_dir = run_eval(model, system=SYSTEM, dataset=dataset, config=config, origin=LATER)
    assert model.calls == ["t0", "t1", "t2", "t3", "t4"]  # no item was asked twice
    report = RunReport.model_validate_json((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert (report.metadata.resumed_items, report.metadata.n) == (FAIL_AT, N_ITEMS)
    assert report.metrics.json_validity.value == 1.0
    lines = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines] == [f"t{i}" for i in range(N_ITEMS)]
    assert list((config.reports_dir / CHECKPOINT_DIR).iterdir()) == []


def test_another_system_does_not_resume_from_the_checkpoint(tmp_path: Path) -> None:
    dataset, config, model = _write(tmp_path / "set.jsonl", _records()), _config(tmp_path), _Flaky()
    with pytest.raises(ConnectionError):
        run_eval(model, system=SYSTEM, dataset=dataset, config=config, origin=ORIGIN)
    other, other_model = SystemInfo(name="other"), _Flaky()
    other_model.healed = True
    run_dir = run_eval(other_model, system=other, dataset=dataset, config=config, origin=LATER)
    report = RunReport.model_validate_json((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report.metadata.resumed_items == 0
    assert len(other_model.calls) == N_ITEMS


def test_items_are_timed_end_to_end_including_retrieval() -> None:
    ticks = iter([0.0, 0.25, 1.0, 1.5])
    items = predict(
        ScriptedTriageModel({"t0": make_output(), "t1": None}),
        _records()[:2],
        FakeRetriever(),
        2,
        clock=lambda: next(ticks),
    )
    assert [item.end_to_end_ms for item in items] == [250.0, 500.0]


def _manifest(dataset: Path, **overrides: object) -> None:
    payload = dataset.read_bytes()
    manifest = {"sha256": hashlib.sha256(payload).hexdigest(), "records": N_ITEMS} | overrides
    dataset.with_name(f"{dataset.stem}.manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )


def test_a_matching_manifest_is_recorded(tmp_path: Path) -> None:
    dataset = _write(tmp_path / "frozen" / "test_v9.jsonl", _records())
    _manifest(dataset)
    model = _Flaky()
    model.healed = True
    run_dir = run_eval(
        model, system=SYSTEM, dataset=dataset, config=_config(tmp_path), origin=ORIGIN
    )
    report = RunReport.model_validate_json((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert report.metadata.manifest_verified is True
    assert report.latency_ms.end_to_end_p95 is not None


@pytest.mark.parametrize("overrides", [{"sha256": "0" * 64}, {"records": N_ITEMS + 1}])
def test_a_changed_frozen_set_is_refused_before_any_call(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    dataset = _write(tmp_path / "frozen" / "test_v9.jsonl", _records())
    _manifest(dataset, **overrides)
    model = _Flaky()
    with pytest.raises(DatasetError, match=r"does not match test_v9\.manifest\.json"):
        run_eval(model, system=SYSTEM, dataset=dataset, config=_config(tmp_path), origin=ORIGIN)
    assert model.calls == []


def test_a_frozen_set_without_a_manifest_is_refused(tmp_path: Path) -> None:
    dataset = _write(tmp_path / "frozen" / "test_v9.jsonl", _records())
    with pytest.raises(DatasetError, match="has no manifest"):
        run_eval(_Flaky(), system=SYSTEM, dataset=dataset, config=_config(tmp_path), origin=ORIGIN)


def test_an_unreadable_manifest_is_refused(tmp_path: Path) -> None:
    dataset = _write(tmp_path / "set.jsonl", _records())
    dataset.with_name("set.manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError, match="not valid JSON"):
        run_eval(_Flaky(), system=SYSTEM, dataset=dataset, config=_config(tmp_path), origin=ORIGIN)


@pytest.mark.parametrize(
    ("system", "retriever"),
    [(SystemInfo(name="flaky", retriever="bm25"), None), (SYSTEM, FakeRetriever())],
)
def test_the_recorded_retriever_must_match_the_one_passed(
    tmp_path: Path, system: SystemInfo, retriever: FakeRetriever | None
) -> None:
    dataset = _write(tmp_path / "set.jsonl", _records())
    with pytest.raises(HarnessError, match="must name the retriever passed in"):
        run_eval(
            _Flaky(),
            system=system,
            dataset=dataset,
            config=_config(tmp_path),
            origin=ORIGIN,
            retriever=retriever,
        )


def test_a_resumed_run_scores_exactly_like_an_uninterrupted_one(tmp_path: Path) -> None:
    dataset = _write(tmp_path / "set.jsonl", _records())
    straight, broken = _Flaky(_mixed_outputs()), _Flaky(_mixed_outputs())
    straight.healed = True
    first = run_eval(
        straight, system=SYSTEM, dataset=dataset, config=_config(tmp_path / "a"), origin=ORIGIN
    )
    with pytest.raises(ConnectionError):
        run_eval(
            broken, system=SYSTEM, dataset=dataset, config=_config(tmp_path / "b"), origin=ORIGIN
        )
    broken.healed = True
    second = run_eval(
        broken, system=SYSTEM, dataset=dataset, config=_config(tmp_path / "b"), origin=LATER
    )
    reports = [
        RunReport.model_validate_json((d / "metrics.json").read_text(encoding="utf-8"))
        for d in (first, second)
    ]
    assert reports[0].metrics.intent_macro_f1.value < 1.0  # the outputs really differ
    assert reports[0].metrics == reports[1].metrics
    assert reports[0].invalid_reasons == reports[1].invalid_reasons == {"not_json": 2}
    orders = [
        [
            json.loads(line)["id"]
            for line in (d / "predictions.jsonl").read_text("utf-8").splitlines()
        ]
        for d in (first, second)
    ]
    assert orders[0] == orders[1] == [f"t{i}" for i in range(N_ITEMS)]


def test_uncommitted_code_is_never_checkpointed(tmp_path: Path) -> None:
    dataset, config, model = _write(tmp_path / "set.jsonl", _records()), _config(tmp_path), _Flaky()
    dirty = ORIGIN.model_copy(update={"code": CodeVersion(git_sha="e" * 40, dirty=True)})
    with pytest.raises(ConnectionError):
        run_eval(model, system=SYSTEM, dataset=dataset, config=config, origin=dirty)
    assert not (config.reports_dir / CHECKPOINT_DIR).exists()


def _chat_system(revision: str | None) -> tuple[ChatModel, SystemInfo, ScriptedTransport]:
    replies = [chat_completion(make_output().model_dump_json()) for _ in range(N_ITEMS)]
    transport = ScriptedTransport(*replies)
    config = make_chat_config(route="student", revision=revision)
    model, _ = make_chat_model(transport, config)
    return model, prompted_system("qwen", model), transport


def test_a_self_hosted_model_needs_pinned_weights_on_a_frozen_set(tmp_path: Path) -> None:
    dataset = _write(tmp_path / "frozen" / "test_v9.jsonl", _records())
    _manifest(dataset)
    model, system, transport = _chat_system(revision=None)
    with pytest.raises(HarnessError, match="set `revision`"):
        run_eval(model, system=system, dataset=dataset, config=_config(tmp_path), origin=ORIGIN)
    assert transport.calls == []
    model, system, _ = _chat_system(revision="a1b2c3")
    run_eval(model, system=system, dataset=dataset, config=_config(tmp_path), origin=ORIGIN)


def test_a_server_that_swaps_models_mid_run_is_refused(tmp_path: Path) -> None:
    dataset = _write(tmp_path / "set.jsonl", _records())
    served = ["qwen-a", "qwen-a", "qwen-b", "qwen-a", "qwen-a"]
    replies = [
        chat_completion(make_output().model_dump_json(), top={"model": name}) for name in served
    ]
    model, _ = make_chat_model(ScriptedTransport(*replies))
    system = prompted_system("frontier-x", model)
    with pytest.raises(HarnessError, match=r"answered as \['qwen-a', 'qwen-b'\]"):
        run_eval(model, system=system, dataset=dataset, config=_config(tmp_path), origin=ORIGIN)
    assert not (tmp_path / "reports" / "20261218T150000Z-frontier-x").exists()


def test_differing_fingerprints_only_warn(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    dataset = _write(tmp_path / "set.jsonl", _records())
    replies = [
        chat_completion(make_output().model_dump_json(), top={"system_fingerprint": f"fp{i % 2}"})
        for i in range(N_ITEMS)
    ]
    model, _ = make_chat_model(ScriptedTransport(*replies))
    run_eval(
        model,
        system=prompted_system("x", model),
        dataset=dataset,
        config=_config(tmp_path),
        origin=ORIGIN,
    )
    assert "several system fingerprints" in caplog.text


def test_a_manifest_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    dataset = _write(tmp_path / "set.jsonl", _records())
    dataset.with_name("set.manifest.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(DatasetError, match="not a manifest object"):
        run_eval(_Flaky(), system=SYSTEM, dataset=dataset, config=_config(tmp_path), origin=ORIGIN)
