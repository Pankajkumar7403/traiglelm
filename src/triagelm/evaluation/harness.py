"""Run any `TriageModel` over an `EvalRecord` file and write the run (T1.2).

`reports/<run_id>/metrics.json` holds a `RunReport`; `predictions.jsonl` holds one `ItemResult` per
record. Model calls and file I/O stay in `predict` and `write_run`; `score` is pure.
"""

from __future__ import annotations

import hashlib
import logging
import re
import subprocess
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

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
    CallSummary,
    CodeVersion,
    HeadlineMetrics,
    ItemResult,
    LatencySummary,
    MetricName,
    ReasonCount,
    RunMetadata,
    RunOrigin,
    RunReport,
    SystemInfo,
)
from triagelm.inference.chat import ChatModel
from triagelm.inference.prompt import (
    PROMPT_USES_TEST_DERIVED_RULES,
    PROMPT_VERSION,
    few_shot_sha256,
    prompt_sha256,
)
from triagelm.retrieval.kb import kb_fingerprint
from triagelm.schemas import (
    EvalRecord,
    Retriever,
    TokenUsage,
    TriageModel,
    TriagePrediction,
)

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


def prompted_system(name: str, model: ChatModel, retriever: str | None = None) -> SystemInfo:
    """`SystemInfo` read from the model that runs: its settings, prompt and few-shot hashes."""
    return SystemInfo(
        name=name,
        settings=model.run_settings(),
        prompt_version=PROMPT_VERSION,
        prompt_sha256=prompt_sha256(),
        few_shot_sha256=few_shot_sha256(model.few_shots),
        prompt_uses_test_derived_rules=PROMPT_USES_TEST_DERIVED_RULES,
        retriever=retriever,
    )


class Scores(NamedTuple):
    metrics: HeadlineMetrics
    latency: LatencySummary
    invalid_reasons: ReasonCount
    calls: CallSummary | None


def score(items: Sequence[ItemResult], config: EvalConfig) -> Scores:
    """Every headline metric with its paired bootstrap interval, plus the run's diagnostics."""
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
    predictions = [item.prediction for item in items]
    return Scores(
        HeadlineMetrics(**estimates),
        latency,
        invalid_counts(predictions),
        summarise_calls(predictions),
    )


def invalid_counts(predictions: Sequence[TriagePrediction]) -> ReasonCount:
    """How many outputs were invalid, by reason (`unknown` when the system gave none)."""
    counts: ReasonCount = Counter(
        p.invalid_reason or "unknown" for p in predictions if p.output is None
    )
    return dict(sorted(counts.items()))


def summarise_calls(predictions: Sequence[TriagePrediction]) -> CallSummary | None:
    """Retries, wall time and tokens over the predictions that came from remote calls."""
    calls = [p.call for p in predictions if p.call is not None]
    if not calls:
        return None
    walls = [call.wall_ms for call in calls]
    usages = [call.usage for call in calls if call.usage is not None]
    tokens = None
    if len(usages) == len(calls):
        tokens = TokenUsage(
            prompt_tokens=sum(u.prompt_tokens for u in usages),
            completion_tokens=sum(u.completion_tokens for u in usages),
        )
    return CallSummary(
        items=len(calls),
        served_models=sorted({c.served_model for c in calls if c.served_model is not None}),
        system_fingerprints=sorted(
            {c.system_fingerprint for c in calls if c.system_fingerprint is not None}
        ),
        retried_items=sum(call.attempts > 1 for call in calls),
        wall_p50=percentile(walls, P50),
        wall_p95=percentile(walls, P95),
        tokens=tokens,
    )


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
    system: SystemInfo,
    dataset: Path,
    config: EvalConfig,
    origin: RunOrigin,
    retriever: Retriever | None = None,
) -> Path:
    """Evaluate `model` on `dataset` and return the new run directory.

    Paths in `config` resolve against the working directory (run from the repo root). Model
    exceptions propagate and leave no run directory behind.
    """
    run_id = _run_id(system.name, origin.started_at)
    run_dir = config.reports_dir / run_id
    if run_dir.exists():  # fail before any model call
        raise _refuse_existing(run_dir)
    records = load_records(dataset)
    metadata = RunMetadata(
        run_id=run_id,
        system=system.name,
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
        system_info=system,
    )
    items = predict(model, records, retriever, config.retrieval_k)
    scores = score(items, config)
    report = RunReport(
        metadata=metadata,
        metrics=scores.metrics,
        latency_ms=scores.latency,
        invalid_reasons=scores.invalid_reasons,
        calls=scores.calls,
    )
    write_run(run_dir, report, items)
    logger.info("eval run %s: %s", run_id, {n: round(m.value, 4) for n, m in scores.metrics})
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
