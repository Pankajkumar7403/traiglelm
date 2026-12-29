"""Build `train` and `dev` from the generated messages (T2.2, ADR-0014).

`python -m triagelm.data.build` drops leaking and repeated messages, splits the rest by scenario and
writes `data/processed/<name>/`. The same inputs and config always give the same two files.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple, get_args

import yaml
from pydantic import BaseModel, ConfigDict

from triagelm.config import DatasetConfig, load_dataset_config, load_eval_gate
from triagelm.data.call_records import file_sha256, sha256_text
from triagelm.data.code_version import CodeVersion, GitError, read_code_version
from triagelm.data.files import replace_atomically
from triagelm.data.leakage import Reference, Shingles, closest, leaks, shingles
from triagelm.data.messages import GeneratedMessage, load_message_set
from triagelm.data.splits import TrainOrDev, split_groups
from triagelm.data.test_set import check_manifest, load_records
from triagelm.retrieval.kb import kb_fingerprint, load_kb_docs
from triagelm.schemas import EvalRecord

logger = logging.getLogger(__name__)

SOURCE = "teacher_v1"
MANIFEST = "MANIFEST.json"
SPLITS: tuple[TrainOrDev, ...] = get_args(TrainOrDev)


class Dataset(NamedTuple):
    records: dict[TrainOrDev, tuple[EvalRecord, ...]]  # by message id
    groups: dict[TrainOrDev, tuple[str, ...]]
    dropped: dict[str, tuple[str, ...]]  # message id -> why


class SplitRecord(BaseModel):
    """One written file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: str
    records: int
    groups: tuple[str, ...]
    intents: dict[str, int]
    languages: dict[str, int]
    urgencies: dict[str, int]
    provenance: dict[str, int]


class DatasetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    config: DatasetConfig
    max_leakage_jaccard: float
    inputs: dict[str, str]  # file -> sha256
    kb_v0_fingerprint: str
    git_sha: str
    git_dirty: bool
    created_at: datetime
    teachers: tuple[str, ...]  # weights that wrote the messages (ADR-0002)
    messages: int  # before anything was dropped
    dropped: dict[str, tuple[str, ...]]
    splits: dict[TrainOrDev, SplitRecord]


def build_dataset(
    messages: Sequence[GeneratedMessage],
    reference: Reference,
    config: DatasetConfig,
    max_leakage: float,
) -> Dataset:
    """Drop, then split what is left. Pure, and independent of the messages' order."""
    dropped: dict[str, tuple[str, ...]] = {}
    kept: list[GeneratedMessage] = []
    seen: list[Shingles] = []
    for made in sorted(messages, key=lambda m: m.message.id):
        why = leaks(_record(made, "train"), reference, max_leakage)
        text = shingles(made.message.text)
        if closest(text, seen) >= config.max_similarity:
            why.append("repeats an earlier message")
        if why:
            dropped[made.message.id] = tuple(why)
            continue
        seen.append(text)
        kept.append(made)
    split_of = split_groups(kept, config.dev_share, config.seed)
    return Dataset(
        records={
            s: tuple(_record(m, s) for m in kept if split_of[m.group_id] == s) for s in SPLITS
        },
        groups={s: tuple(sorted(g for g, its in split_of.items() if its == s)) for s in SPLITS},
        dropped=dropped,
    )


def _record(made: GeneratedMessage, split: TrainOrDev) -> EvalRecord:
    return EvalRecord(
        message=made.message, label=made.label, source=SOURCE, split=split, provenance="open_weight"
    )


def load_reference(
    frozen_dir: Path, golden: Path, kb_v0: Path, drafted: Sequence[Path]
) -> Reference:
    """The frozen sets as promoted, the golden fixture, the frontier-drafted KB and other drafted
    files. Those are compared as raw text, whatever their format."""
    tests = load_records(golden)
    frozen = sorted(frozen_dir.glob("*.jsonl"))
    if not frozen:
        raise ValueError(f"{frozen_dir}: no frozen set to check against")
    for path in frozen:
        records = load_records(path)
        check_manifest(path, file_sha256(path), len(records))
        tests += records
    docs = [f"{doc.title}\n{doc.body}" for doc in load_kb_docs(kb_v0)]
    return Reference.of(tests, [*docs, *(path.read_text(encoding="utf-8") for path in drafted)])


def drafted_files(candidates: Path, taxonomy: Path) -> list[Path]:
    """The drafts and annotation records of the test sets, and the taxonomy with its examples."""
    return [*sorted(path for path in candidates.iterdir() if path.is_file()), taxonomy]


def to_jsonl(records: Sequence[EvalRecord]) -> str:
    return "".join(f"{record.model_dump_json()}\n" for record in records)


def _split_record(records: Sequence[EvalRecord], groups: tuple[str, ...]) -> SplitRecord:
    labels = [record.label for record in records]
    return SplitRecord(
        sha256=sha256_text(to_jsonl(records)),
        records=len(records),
        groups=groups,
        intents=_counts(label.intent.value for label in labels),
        languages=_counts(label.language.value for label in labels),
        urgencies=_counts(label.urgency.value for label in labels),
        provenance=_counts(record.provenance for record in records),
    )


def _counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build train and dev from generated messages.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--gate", type=Path, default=Path("configs/eval_gate.yaml"))
    parser.add_argument("--messages", type=Path, default=Path("data/messages.json"))
    parser.add_argument("--frozen", type=Path, default=Path("data/eval/frozen"))
    parser.add_argument("--candidates", type=Path, default=Path("data/eval/candidates"))
    parser.add_argument("--taxonomy", type=Path, default=Path("docs/TAXONOMY.md"))
    parser.add_argument("--kb-v0", type=Path, default=Path("data/kb"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    return parser.parse_args(argv)


def _write(out: Path, dataset: Dataset, manifest: DatasetManifest) -> None:
    """The manifest goes last, so an interrupted build is one whose manifest doesn't match."""
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        replace_atomically(out / f"{split}.jsonl", to_jsonl(dataset.records[split]))
    replace_atomically(out / MANIFEST, manifest.model_dump_json(indent=2) + "\n")


def _build(args: argparse.Namespace, version: CodeVersion) -> tuple[Dataset, DatasetManifest]:
    config, gate = load_dataset_config(args.config), load_eval_gate(args.gate)
    recorded = load_message_set(args.messages)
    messages = recorded.messages()
    if not messages:
        raise ValueError(f"{args.messages}: no messages")
    drafted = drafted_files(args.candidates, args.taxonomy)
    reference = load_reference(args.frozen, gate.golden_set, args.kb_v0, drafted)
    dataset = build_dataset(messages, reference, config, gate.max_leakage_jaccard)
    inputs = [args.messages, gate.golden_set, *sorted(args.frozen.glob("*.jsonl")), *drafted]
    return dataset, DatasetManifest(
        config=config,
        max_leakage_jaccard=gate.max_leakage_jaccard,
        inputs={path.as_posix(): file_sha256(path) for path in inputs},
        kb_v0_fingerprint=kb_fingerprint(args.kb_v0),
        git_sha=version.git_sha,
        git_dirty=version.dirty,
        created_at=datetime.now(UTC),
        teachers=tuple(sorted({batch.weights for batch in recorded.batches.values()})),
        messages=len(messages),
        dropped=dataset.dropped,
        splits={s: _split_record(dataset.records[s], dataset.groups[s]) for s in SPLITS},
    )


def main(argv: Sequence[str] | None = None, *, repo: Path = Path()) -> None:
    args = _parse_args(argv)
    try:
        dataset, manifest = _build(args, read_code_version(repo))
    except (OSError, ValueError, yaml.YAMLError, GitError) as err:
        raise SystemExit(f"error: {err}") from err
    out = args.out / manifest.config.name
    _write(out, dataset, manifest)
    for split, written in manifest.splits.items():
        logger.info("%s: %d records, %d groups", split, written.records, len(written.groups))
    logger.info("dropped %d of %d; wrote %s", len(manifest.dropped), manifest.messages, out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
