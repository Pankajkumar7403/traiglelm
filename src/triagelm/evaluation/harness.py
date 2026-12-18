"""Run any `TriageModel` over an `EvalRecord` file and write the run (T1.2).

`reports/<run_id>/metrics.json` holds a `RunReport`; `predictions.jsonl` holds one `ItemResult` per
record. Model calls and file I/O stay in `predict` and `write_run`; `score` is pure.
"""

from __future__ import annotations

import hashlib
import logging
import re
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from triagelm.config import EvalConfig
from triagelm.data.test_set import load_records
from triagelm.evaluation.bootstrap import paired_ci, percentile
from triagelm.evaluation.metrics import (
    Metric,
    entity_f1,
    intent_macro_f1,
    json_validity,
    tool_call_exact_match,
)
from triagelm.evaluation.report import (
    CodeVersion,
    HeadlineMetrics,
    ItemResult,
    LatencySummary,
    MetricName,
    RunMetadata,
    RunOrigin,
    RunReport,
)
from triagelm.retrieval.kb import kb_fingerprint
from triagelm.schemas import EvalRecord, Retriever, TriageModel

logger = logging.getLogger(__name__)

METRICS: dict[MetricName, Metric] = {
    "json_validity": json_validity,
    "intent_macro_f1": intent_macro_f1,
    "entity_f1": entity_f1,
    "tool_call_exact_match": tool_call_exact_match,
}
P50, P95 = 0.5, 0.95
_SYSTEM_SLUG = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class HarnessError(ValueError):
    """An eval run that cannot start or be written."""


def predict(
    model: TriageModel, records: Sequence[EvalRecord], retriever: Retriever | None, k: int
) -> list[ItemResult]:
    """Call the model on every record, with retrieved context when a retriever is given."""
    items = []
    for record in records:
        context = retriever.search(record.message.text, k) if retriever is not None else []
        prediction = model.triage(record.message, context)
        items.append(ItemResult(id=record.message.id, gold=record.label, prediction=prediction))
    return items


def score(
    items: Sequence[ItemResult], config: EvalConfig
) -> tuple[HeadlineMetrics, LatencySummary]:
    """Every headline metric with its paired bootstrap interval, plus latency percentiles."""
    gold = [item.gold for item in items]
    pred = [item.prediction.output for item in items]
    estimates = {
        name: paired_ci(
            gold,
            pred,
            metric,
            n_resamples=config.n_resamples,
            confidence=config.confidence,
            seed=config.seed,
        )
        for name, metric in METRICS.items()
    }
    latencies = [item.prediction.latency_ms for item in items]
    latency = LatencySummary(p50=percentile(latencies, P50), p95=percentile(latencies, P95))
    return HeadlineMetrics(**estimates), latency


def _refuse_existing(run_dir: Path) -> HarnessError:
    return HarnessError(f"{run_dir} already exists; runs are never overwritten")


def write_run(run_dir: Path, report: RunReport, items: Sequence[ItemResult]) -> None:
    """Write both files into a new run directory; an existing one is never touched."""
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise _refuse_existing(run_dir) from exc
    lines = "".join(f"{item.model_dump_json()}\n" for item in items)
    (run_dir / "predictions.jsonl").write_text(lines, encoding="utf-8", newline="\n")
    (run_dir / "metrics.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def _run_id(system: str, started_at: datetime) -> str:
    if not _SYSTEM_SLUG.fullmatch(system):
        raise HarnessError(f"system name {system!r} must match {_SYSTEM_SLUG.pattern}")
    return f"{started_at.astimezone(UTC):%Y%m%dT%H%M%SZ}-{system}"


def run_eval(
    model: TriageModel,
    *,
    system: str,
    dataset: Path,
    config: EvalConfig,
    origin: RunOrigin,
    retriever: Retriever | None = None,
) -> Path:
    """Evaluate `model` on `dataset` and return the new run directory.

    Paths in `config` resolve against the working directory (run from the repo root). Model
    exceptions propagate and leave no run directory behind.
    """
    run_id = _run_id(system, origin.started_at)
    run_dir = config.reports_dir / run_id
    if run_dir.exists():  # fail before any model call
        raise _refuse_existing(run_dir)
    records = load_records(dataset)
    metadata = RunMetadata(
        run_id=run_id,
        system=system,
        code=origin.code,
        dataset=dataset.as_posix(),
        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        n=len(records),
        kb_fingerprint=kb_fingerprint(config.kb_dir),
        retrieval_k=config.retrieval_k if retriever is not None else None,
        seed=config.seed,
        n_resamples=config.n_resamples,
        confidence=config.confidence,
        started_at=origin.started_at,
    )
    items = predict(model, records, retriever, config.retrieval_k)
    metrics, latency = score(items, config)
    write_run(run_dir, RunReport(metadata=metadata, metrics=metrics, latency_ms=latency), items)
    logger.info("eval run %s: %s", run_id, {n: round(m.value, 4) for n, m in metrics})
    return run_dir


def code_version(repo: Path) -> CodeVersion:
    """The HEAD commit of `repo` and whether its working tree has uncommitted changes."""
    try:
        sha = _git(repo, "rev-parse", "HEAD").strip()
        dirty = bool(_git(repo, "status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError) as err:
        raise HarnessError(f"{repo}: cannot read the git commit ({err})") from err
    return CodeVersion(git_sha=sha, dirty=dirty)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return result.stdout
