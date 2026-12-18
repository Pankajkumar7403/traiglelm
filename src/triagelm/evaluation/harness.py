"""Run any `TriageModel` over an `EvalRecord` file and write the run (T1.2).

`reports/<run_id>/metrics.json` holds a `RunReport`; `predictions.jsonl` holds one `ItemResult` per
record. Model calls and file I/O stay in `predict` and `write_run`; `score` is pure.
"""

from __future__ import annotations

import hashlib
import logging
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from triagelm.config import EvalConfig
from triagelm.data.test_set import check_manifest, load_records
from triagelm.evaluation.bootstrap import paired_ci
from triagelm.evaluation.checkpoint import CHECKPOINT_DIR, Checkpoint, checkpoint_key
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
from triagelm.evaluation.summaries import invalid_counts, summarise_calls, summarise_latency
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
    TriageModel,
)

logger = logging.getLogger(__name__)

METRICS: dict[MetricName, Metric] = {
    "json_validity": json_validity,
    "intent_macro_f1": intent_macro_f1,
    "entity_f1": entity_f1,
    "tool_call_exact_match": tool_call_exact_match,
}
_SYSTEM_SLUG = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class HarnessError(ValueError):
    """An eval run that cannot start or be written."""


def predict(
    model: TriageModel,
    records: Sequence[EvalRecord],
    retriever: Retriever | None,
    k: int,
    *,
    checkpoint: Checkpoint | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> list[ItemResult]:
    """Call the model on every record not already checkpointed, timing retrieval plus triage."""
    done = checkpoint.done if checkpoint is not None else {}
    items = []
    for record in records:
        item = done.get(record.message.id)
        if item is None:
            start = clock()
            context = retriever.search(record.message.text, k) if retriever is not None else []
            prediction = model.triage(record.message, context)
            elapsed_ms = (clock() - start) * 1000.0
            item = ItemResult(
                id=record.message.id,
                gold=record.label,
                prediction=prediction,
                end_to_end_ms=elapsed_ms,
            )
            if checkpoint is not None:
                checkpoint.append(item)
        items.append(item)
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
    predictions = [item.prediction for item in items]
    return Scores(
        HeadlineMetrics(**estimates),
        summarise_latency(items),
        invalid_counts(predictions),
        summarise_calls(predictions),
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

    Paths in `config` resolve against the working directory (run from the repo root). Every check
    (run id, dataset, manifest, system info, pinned weights) runs before the first model call. On
    committed code, finished items are checkpointed, so after a model exception the same call
    resumes where it stopped; uncommitted code is never checkpointed (it can't be matched later).
    """
    run_id = _run_id(system.name, origin.started_at)
    run_dir = config.reports_dir / run_id
    if run_dir.exists():
        raise _refuse_existing(run_dir)
    if (retriever is None) != (system.retriever is None):
        raise HarnessError("system.retriever must name the retriever passed in, and only then")
    records = load_records(dataset)
    metadata = _metadata(
        run_id=run_id, system=system, dataset=dataset, records=records, config=config, origin=origin
    )
    _require_pinned_weights(metadata)
    checkpoint = _open_checkpoint(metadata, config, records)
    if checkpoint is not None:
        metadata = metadata.model_copy(update={"resumed_items": len(checkpoint.done)})
    items = predict(model, records, retriever, config.retrieval_k, checkpoint=checkpoint)
    scores = score(items, config)
    _require_one_served_model(scores.calls)
    report = RunReport(
        metadata=metadata,
        metrics=scores.metrics,
        latency_ms=scores.latency,
        invalid_reasons=scores.invalid_reasons,
        calls=scores.calls,
    )
    write_run(run_dir, report, items)
    if checkpoint is not None:
        checkpoint.remove()
    logger.info("eval run %s: %s", run_id, {n: round(m.value, 4) for n, m in scores.metrics})
    return run_dir


def _require_pinned_weights(metadata: RunMetadata) -> None:
    """A self-hosted model on a frozen set must name its weights, or a server relaunched with
    other weights under the same name would be indistinguishable (and resumable into)."""
    settings = metadata.system_info.settings if metadata.system_info is not None else None
    if not metadata.manifest_verified or settings is None or settings.route != "student":
        return
    if settings.revision is None:
        raise HarnessError("set `revision` in the model config before running on a frozen set")


def _open_checkpoint(
    metadata: RunMetadata, config: EvalConfig, records: Sequence[EvalRecord]
) -> Checkpoint | None:
    if metadata.code.dirty:
        logger.warning("uncommitted changes: no checkpoint, so a failure loses finished calls")
        return None
    ids = [record.message.id for record in records]
    return Checkpoint.open(config.reports_dir, checkpoint_key(metadata), ids)


def _require_one_served_model(calls: CallSummary | None) -> None:
    """Refuse to report a run whose server answered as more than one model (a silent swap)."""
    if calls is None:
        return
    if len(calls.served_models) > 1:
        raise HarnessError(
            f"the server answered as {calls.served_models} within one run; delete its checkpoint"
            f" under {CHECKPOINT_DIR}/ and rerun on one model"
        )
    if len(calls.system_fingerprints) > 1:
        logger.warning("several system fingerprints in one run: %s", calls.system_fingerprints)


def _metadata(
    *,
    run_id: str,
    system: SystemInfo,
    dataset: Path,
    records: Sequence[EvalRecord],
    config: EvalConfig,
    origin: RunOrigin,
) -> RunMetadata:
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    return RunMetadata(
        run_id=run_id,
        system=system.name,
        code=origin.code,
        dataset=dataset.as_posix(),
        dataset_sha256=digest,
        n=len(records),
        kb_fingerprint=kb_fingerprint(config.kb_dir),
        retrieval_k=config.retrieval_k if system.retriever is not None else None,
        seed=config.seed,
        n_resamples=config.n_resamples,
        confidence=config.confidence,
        started_at=origin.started_at,
        system_info=system,
        environment=origin.environment,
        manifest_verified=check_manifest(dataset, digest, len(records)),
    )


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
