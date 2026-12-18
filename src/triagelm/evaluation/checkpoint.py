"""Per-item checkpoint, so an interrupted eval run resumes without repeating calls (T1.3c2, D4).

`<reports_dir>/.checkpoints/<key>.jsonl`: a header line holding the key, then one `ItemResult` per
finished item, appended as it completes. The key hashes everything two sessions must share to be
one run, so a checkpoint is only ever reused by the same system on the same data, code and
environment.

Limits, by design: one writer per key (two concurrent sessions would interleave lines, and the
next load refuses the repeated ids); appends survive a process crash, not a power loss (no fsync).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Collection
from pathlib import Path

from pydantic import ValidationError

from triagelm.evaluation.report import ItemResult, RunMetadata

logger = logging.getLogger(__name__)

CHECKPOINT_DIR = ".checkpoints"
_KEY_CHARS = 24


class CheckpointError(ValueError):
    """A checkpoint that can't be trusted: wrong key, a corrupt line, or an id not in the run."""


def checkpoint_key(metadata: RunMetadata) -> str:
    """What must match for two sessions to be one run (system, data, KB, code, environment)."""
    info, env = metadata.system_info, metadata.environment
    parts = {
        "system": metadata.system,
        "system_info": info.model_dump(mode="json") if info is not None else None,
        "dataset_sha256": metadata.dataset_sha256,
        "n": metadata.n,
        "kb_fingerprint": metadata.kb_fingerprint,
        "retrieval_k": metadata.retrieval_k,
        "code": metadata.code.model_dump(mode="json"),
        # Packages or server flags changing mid-run would mix two systems in one report.
        "environment": env.model_dump(mode="json") if env is not None else None,
    }
    canonical = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _replace_atomically(path: Path, text: str) -> None:
    """Write `text` to `path` so a crash leaves either the old file or the new one, never half."""
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


class Checkpoint:
    """The items one run has finished so far. Use `Checkpoint.open`, which reads and repairs."""

    def __init__(self, path: Path, header: str) -> None:
        self.path, self._header = path, header
        self.done: dict[str, ItemResult] = {}

    @classmethod
    def open(cls, reports_dir: Path, key: str, ids: Collection[str]) -> Checkpoint:
        """Load the run's checkpoint (dropping a torn last line), or start an empty one."""
        path = reports_dir / CHECKPOINT_DIR / f"{key[:_KEY_CHARS]}.jsonl"
        checkpoint = cls(path, json.dumps({"key": key}))
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = path.read_text(encoding="utf-8").split("\n") if path.exists() else []
        torn = lines.pop() if lines else ""  # "" when the file ends with a newline
        if not lines:  # new, or only a torn header: nothing was finished yet
            _replace_atomically(path, f"{checkpoint._header}\n")
            return checkpoint
        if lines[0] != checkpoint._header:
            raise CheckpointError(f"{path}: belongs to another run (key mismatch)")
        known = set(ids)
        for number, line in enumerate(lines[1:], start=2):
            checkpoint._add(number, line, known)
        if torn:
            logger.warning("%s: dropping a torn last line (interrupted write)", path)
            _replace_atomically(path, "".join(f"{line}\n" for line in lines))
        logger.info("resuming from %s: %d items done", path, len(checkpoint.done))
        return checkpoint

    def _add(self, number: int, line: str, ids: set[str]) -> None:
        try:
            item = ItemResult.model_validate_json(line)
        except ValidationError as err:
            raise CheckpointError(f"{self.path}: line {number} is not an item result") from err
        if item.id not in ids or item.id in self.done:
            raise CheckpointError(f"{self.path}: line {number} has an unknown or repeated id")
        self.done[item.id] = item

    def append(self, item: ItemResult) -> None:
        """Record a finished item at once, so a crash loses at most the call in flight."""
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"{item.model_dump_json()}\n")
        self.done[item.id] = item

    def remove(self) -> None:
        """Called once the run is written. A crash just before leaves a full checkpoint: the
        rerun makes no calls and writes an identical run with `resumed_items == n`."""
        self.path.unlink(missing_ok=True)
