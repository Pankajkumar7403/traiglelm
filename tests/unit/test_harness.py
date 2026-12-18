"""Eval harness (T1.2): run any TriageModel over an EvalRecord file and write the run."""

import hashlib
import subprocess
import typing
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.fakes import (
    FakeRetriever,
    FakeTriageModel,
    ScriptedTriageModel,
    make_output,
    make_record,
)
from triagelm.config import EvalConfig
from triagelm.data.test_set import DatasetError, load_records
from triagelm.evaluation.harness import HarnessError, code_version, run_eval, write_run
from triagelm.evaluation.report import (
    CodeVersion,
    HeadlineMetrics,
    ItemResult,
    MetricName,
    RunOrigin,
    RunReport,
    SystemInfo,
)
from triagelm.retrieval.kb import kb_fingerprint
from triagelm.schemas import (
    EvalRecord,
    Intent,
    NoTool,
    PolicySnippet,
    SupportMessage,
    TriageModel,
    TriagePrediction,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
GOLDEN = FIXTURES / "golden_v0.jsonl"
NOW = datetime(2026, 12, 18, 9, 30, 5, tzinfo=UTC)
CODE = CodeVersion(git_sha="a" * 40, dirty=False)
ORIGIN = RunOrigin(code=CODE, started_at=NOW)
RESAMPLES = 200
K = 3


def _config(tmp_path: Path) -> EvalConfig:
    return EvalConfig(
        n_resamples=RESAMPLES,
        confidence=0.95,
        seed=11,
        retrieval_k=K,
        kb_dir=FIXTURES / "kb",
        reports_dir=tmp_path / "reports",
    )


def _run(
    tmp_path: Path,
    model: TriageModel,
    system: str = "echo",
    dataset: Path = GOLDEN,
    **kwargs: typing.Any,
) -> Path:
    options = {"config": _config(tmp_path), "origin": ORIGIN} | kwargs
    retriever = "fake" if options.get("retriever") is not None else None
    info = SystemInfo(name=system, retriever=retriever)
    return run_eval(model, system=info, dataset=dataset, **options)


def _echo() -> ScriptedTriageModel:
    """A perfect system on the golden fixture: answers each message with its own label."""
    return ScriptedTriageModel({r.message.id: r.label for r in load_records(GOLDEN)})


def _dataset(tmp_path: Path, records: list[EvalRecord]) -> Path:
    path = tmp_path / "set.jsonl"
    path.write_text("".join(f"{r.model_dump_json()}\n" for r in records), encoding="utf-8")
    return path


def _read(run_dir: Path) -> tuple[RunReport, list[ItemResult]]:
    report = RunReport.model_validate_json((run_dir / "metrics.json").read_text(encoding="utf-8"))
    lines = (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    return report, [ItemResult.model_validate_json(line) for line in lines]


def test_perfect_system_on_the_golden_fixture(tmp_path: Path) -> None:
    run_dir = _run(tmp_path, _echo())
    assert run_dir == tmp_path / "reports" / "20261218T093005Z-echo"
    report, items = _read(run_dir)
    assert {name: m.value for name, m in report.metrics} == dict.fromkeys(
        typing.get_args(MetricName), 1.0
    )
    assert [i.id for i in items] == [r.message.id for r in load_records(GOLDEN)]


def test_fake_triage_model_runs_end_to_end(tmp_path: Path) -> None:
    report, items = _read(_run(tmp_path, FakeTriageModel()))
    assert report.metadata.n == len(items) == len(load_records(GOLDEN))
    assert report.metrics.json_validity.value == 1.0


def test_hand_computed_metrics_and_latency(tmp_path: Path) -> None:
    records = [make_record(split="test_frozen", record_id=f"r{i}") for i in range(1, 5)]
    wrong = make_output(intent=Intent.OTHER, tool_call=NoTool())
    outputs = {"r1": make_output(), "r2": None, "r3": wrong, "r4": make_output()}
    latencies = {"r1": 10.0, "r2": 20.0, "r3": 30.0, "r4": 40.0}
    run_dir = _run(
        tmp_path,
        ScriptedTriageModel(outputs, latencies),
        system="mixed",
        dataset=_dataset(tmp_path, records),
    )
    report, items = _read(run_dir)
    # validity 3/4. Intent: refund TP2 FN2 -> 2/3, other FP1 -> 0, macro 1/3.
    # Entities: gold 4, predicted 3 (r1, r3, r4 carry order_id 4521), all shared -> 6/7.
    # Tool EM 2/4.
    assert {name: m.value for name, m in report.metrics} == pytest.approx(
        {
            "json_validity": 0.75,
            "intent_macro_f1": 1 / 3,
            "entity_f1": 6 / 7,
            "tool_call_exact_match": 0.5,
        }
    )
    # sorted [10, 20, 30, 40]: p50 at 1.5 -> 25; p95 at 2.85 -> 38.5
    assert report.latency_ms.p50 == pytest.approx(25.0)
    assert report.latency_ms.p95 == pytest.approx(38.5)
    assert [i.id for i in items] == ["r1", "r2", "r3", "r4"]
    assert items[1].prediction.output is None
    assert all(m.low <= m.value <= m.high for _, m in report.metrics)


def test_metadata_records_what_reproduces_the_run(tmp_path: Path) -> None:
    m = _read(_run(tmp_path, _echo()))[0].metadata
    assert m.run_id == "20261218T093005Z-echo"
    assert (m.system, m.code) == ("echo", CODE)
    assert m.dataset_sha256 == hashlib.sha256(GOLDEN.read_bytes()).hexdigest()
    assert m.n == len(load_records(GOLDEN))
    assert m.kb_fingerprint == kb_fingerprint(FIXTURES / "kb")
    assert (m.retrieval_k, m.seed, m.n_resamples, m.confidence) == (None, 11, RESAMPLES, 0.95)
    assert m.ci_method == "percentile"
    assert m.started_at == NOW


def test_retriever_is_queried_with_the_message_text(tmp_path: Path) -> None:
    model, retriever = _echo(), FakeRetriever()
    run_dir = _run(tmp_path, model, system="rag", retriever=retriever)
    texts = [r.message.text for r in load_records(GOLDEN)]
    assert retriever.queries == [(text, K) for text in texts]
    assert all(len(ctx) == K for ctx in model.contexts.values())
    assert _read(run_dir)[0].metadata.retrieval_k == K


def test_without_retriever_the_model_gets_no_context(tmp_path: Path) -> None:
    model = _echo()
    _run(tmp_path, model, system="plain")
    assert all(ctx == [] for ctx in model.contexts.values())


class _LabelSniffer:
    """Fails if anything from a gold label reaches the model."""

    def __init__(self) -> None:
        self.labels = [r.label for r in load_records(GOLDEN)]

    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction:
        seen = msg.model_dump_json() + "".join(s.model_dump_json() for s in context)
        assert not any(label.reply in seen for label in self.labels)
        return FakeTriageModel().triage(msg, context)


def test_gold_labels_never_reach_the_model(tmp_path: Path) -> None:
    _run(tmp_path, _LabelSniffer(), retriever=FakeRetriever())


class _Crash:
    def triage(self, msg: SupportMessage, context: list[PolicySnippet]) -> TriagePrediction:
        raise RuntimeError("model down")


def test_model_exception_propagates_and_writes_no_run(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="model down"):
        _run(tmp_path, _Crash())
    # Only the (empty) checkpoint is left, for the rerun to resume from (T1.3c2).
    assert [p.name for p in (tmp_path / "reports").iterdir()] == [".checkpoints"]


def test_empty_dataset_is_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetError, match="no records"):
        _run(tmp_path, _echo(), dataset=empty)


def test_a_run_is_never_overwritten(tmp_path: Path) -> None:
    _run(tmp_path, _echo())
    with pytest.raises(HarnessError, match="already exists"):
        _run(tmp_path, _echo())


def test_write_run_refuses_an_existing_directory(tmp_path: Path) -> None:
    run_dir = _run(tmp_path, _echo())
    report, items = _read(run_dir)
    with pytest.raises(HarnessError, match="already exists"):
        write_run(run_dir, report, items)


@pytest.mark.parametrize("system", ["../escape", "a/b", "", "Upper", ".hidden"])
def test_system_name_must_be_a_slug(tmp_path: Path, system: str) -> None:
    with pytest.raises(HarnessError, match="system name"):
        _run(tmp_path, ScriptedTriageModel({}), system=system)


def test_naive_clock_is_rejected() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        RunOrigin(code=CODE, started_at=NOW.replace(tzinfo=None))


def test_report_requires_every_headline_metric() -> None:
    assert set(HeadlineMetrics.model_fields) == set(typing.get_args(MetricName))


def test_code_version_reads_this_repository() -> None:
    version = code_version(ROOT)
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    assert version.git_sha == head.stdout.strip()


def test_code_version_outside_a_repository_raises(tmp_path: Path) -> None:
    with pytest.raises(HarnessError, match="cannot read the git commit"):
        code_version(tmp_path)


def test_code_version_reports_uncommitted_changes(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(
            ["git", "-C", str(tmp_path), *identity, *args], check=True, capture_output=True
        )

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")
    assert code_version(tmp_path).dirty is False
    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    assert code_version(tmp_path).dirty is True
