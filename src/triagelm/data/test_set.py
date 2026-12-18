"""Load labelled JSONL sets and promote a test set into `data/eval/frozen/` (write-once).

Promotion is the human's step (CLAUDE.md hard rules, ADR-0006). The command asks the human to type
the set name back and refuses without a terminal. That stops accidental runs from scripts; it is not
a security boundary (calling `promote_to_frozen` directly skips it). From the repo root:
    uv run python -m triagelm.data.test_set promote <candidates.jsonl> --name test_v0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from triagelm.schemas import EvalRecord

logger = logging.getLogger(__name__)

FROZEN_DIR = Path("data/eval/frozen")
_FROZEN_NAME = re.compile(r"test_v[0-9]+")  # used with fullmatch: ASCII digits, nothing after


class DatasetError(ValueError):
    """A dataset file breaks the format. The message names the file and, if known, the line."""


def load_records(path: Path) -> list[EvalRecord]:
    """Parse one `EvalRecord` per line. Rejects blank lines, invalid records and duplicate ids."""
    try:
        lines = path.read_text(encoding="utf-8-sig").split("\n")  # -sig drops a BOM
    except (OSError, UnicodeDecodeError) as err:
        raise DatasetError(f"{path}: cannot read ({err})") from err
    if lines[-1] == "":
        lines.pop()  # the file's final newline
    records: list[EvalRecord] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        where = f"{path.name}:{number}"
        if not line.strip():
            raise DatasetError(f"{where}: blank line")
        try:
            record = EvalRecord.model_validate_json(line)
        except ValidationError as err:
            raise DatasetError(f"{where}: invalid record\n{err}") from err
        if record.message.id in seen:
            raise DatasetError(f"{where}: duplicate id {record.message.id!r}")
        seen.add(record.message.id)
        records.append(record)
    if not records:
        raise DatasetError(f"{path}: no records")
    return records


def normalise_text(text: str) -> str:
    """Case-folded, whitespace-collapsed text: the form duplicate and overlap checks compare."""
    return " ".join(text.casefold().split())


def _check_promotable(records: Sequence[EvalRecord], candidates: Path) -> None:
    wrong = [r.message.id for r in records if r.split != "test_frozen"]
    if wrong:
        raise DatasetError(f"{candidates}: records {wrong} are not in split 'test_frozen'")
    first_with_text: dict[str, str] = {}
    for record in records:
        text = normalise_text(record.message.text)
        if text in first_with_text:
            raise DatasetError(
                f"{candidates}: {record.message.id!r} repeats the text of {first_with_text[text]!r}"
            )
        first_with_text[text] = record.message.id


def _manifest(
    records: Sequence[EvalRecord], name: str, source: Path, digest: str
) -> dict[str, Any]:
    return {
        "file": f"{name}.jsonl",
        "sha256": digest,
        "records": len(records),
        "source": source.name,
        "provenance": dict(Counter(r.provenance for r in records)),
        "language": dict(Counter(r.label.language.value for r in records)),
        "intents": len({r.label.intent for r in records}),
    }


def check_manifest(dataset: Path, digest: str, n_records: int) -> bool:
    """True when the manifest beside `dataset` matches it; False when there is none.

    A file in a `frozen/` directory must have one: a frozen set is only ever read as promoted.
    """
    manifest = dataset.with_name(f"{dataset.stem}.manifest.json")
    if not manifest.exists():
        if dataset.resolve().parent.name == FROZEN_DIR.name:
            raise DatasetError(f"{dataset} is in {FROZEN_DIR.name}/ but has no manifest")
        return False
    try:
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise DatasetError(f"{manifest} is not valid JSON") from err
    if not isinstance(recorded, dict):
        raise DatasetError(f"{manifest} is not a manifest object")
    if recorded.get("sha256") != digest or recorded.get("records") != n_records:
        raise DatasetError(f"{dataset} does not match {manifest.name} (changed since promotion)")
    return True


def _write_once(target: Path, payload: bytes) -> None:
    """Write fully to a temp file, then hard-link it into place: no partial or replaced target."""
    temp = target.with_name(f".{target.name}.partial")
    try:
        temp.write_bytes(payload)
        os.link(temp, target)  # fails if target exists, on NTFS and POSIX alike
    except FileExistsError as err:
        raise DatasetError(f"{target} already exists; frozen sets are write-once") from err
    except OSError as err:
        raise DatasetError(f"cannot write {target} ({err})") from err
    finally:
        temp.unlink(missing_ok=True)


def promote_to_frozen(candidates: Path, frozen_dir: Path, name: str) -> str:
    """Write validated `test_frozen` records to `<frozen_dir>/<name>.jsonl` once, plus a manifest.

    Returns the SHA-256 of the written bytes, which eval runs record (ADR-0003).
    """
    if not _FROZEN_NAME.fullmatch(name):
        raise DatasetError(f"name must look like 'test_v0', got {name!r}")
    if not frozen_dir.is_dir():
        raise DatasetError(f"{frozen_dir} does not exist; run from the repo root")
    records = load_records(candidates)
    _check_promotable(records, candidates)
    target, manifest_path = frozen_dir / f"{name}.jsonl", frozen_dir / f"{name}.manifest.json"
    for path in (target, manifest_path):
        if path.exists():
            raise DatasetError(f"{path} already exists; frozen sets are write-once")
    payload = "".join(f"{r.model_dump_json()}\n" for r in records).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    manifest = json.dumps(
        _manifest(records, name, candidates, digest), indent=2, ensure_ascii=False
    )
    _write_once(target, payload)
    try:
        _write_once(manifest_path, f"{manifest}\n".encode())
    except DatasetError:
        target.unlink()  # we just created it: leave neither file, so a retry can succeed
        raise
    logger.info("promoted %s: %d records, sha256 %s", target, len(records), digest)
    return digest


def _interactive() -> bool:
    # Heuristic against runs from scripts and pipes. Not proof of a human: on Windows, NUL reports
    # as a TTY on both ends. The typed confirmation in `main` is the actual stop.
    return sys.stdin.isatty() and sys.stdout.isatty()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m triagelm.data.test_set")
    commands = parser.add_subparsers(dest="command", required=True)
    promote = commands.add_parser("promote", help="validate candidates and freeze them, once")
    promote.add_argument("candidates", type=Path)
    promote.add_argument("--name", required=True, help="e.g. test_v0")
    promote.add_argument("--frozen-dir", type=Path, default=FROZEN_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not _interactive():
        parser.exit(2, "error: promotion must be run by a human in an interactive terminal\n")
    prompt = f"Type {args.name} to freeze {args.candidates} into {args.frozen_dir}: "
    try:
        confirmed = input(prompt) == args.name
    except (EOFError, KeyboardInterrupt):
        confirmed = False
    if not confirmed:
        raise SystemExit("promotion not confirmed; nothing written")
    try:
        promote_to_frozen(args.candidates, args.frozen_dir, args.name)
    except DatasetError as err:
        parser.exit(1, f"error: {err}\n")


if __name__ == "__main__":
    main()
