"""Per-item checkpoint for resumable eval runs (T1.3c2, D4)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from tests.fakes import make_output
from triagelm.evaluation.checkpoint import Checkpoint, CheckpointError, checkpoint_key
from triagelm.evaluation.report import (
    CodeVersion,
    Environment,
    ItemResult,
    RunMetadata,
    SystemInfo,
)
from triagelm.schemas import TriagePrediction

IDS = ("a", "b", "c")


def _metadata(**overrides: object) -> RunMetadata:
    raw: dict[str, object] = {
        "run_id": "20261218T120000Z-x",
        "system": "x",
        "code": CodeVersion(git_sha="c" * 40, dirty=False),
        "dataset": "d.jsonl",
        "dataset_sha256": "0" * 64,
        "n": 3,
        "kb_fingerprint": "kb",
        "retrieval_k": None,
        "seed": 1,
        "n_resamples": 10,
        "confidence": 0.9,
        "started_at": datetime(2026, 12, 18, 12, tzinfo=UTC),
        "system_info": SystemInfo(name="x"),
    }
    return RunMetadata.model_validate(raw | overrides)


def _item(item_id: str) -> ItemResult:
    prediction = TriagePrediction(
        output=make_output(), raw_text="{}", confidence=1.0, latency_ms=5.0
    )
    return ItemResult(id=item_id, gold=make_output(), prediction=prediction, end_to_end_ms=6.0)


def test_items_survive_into_the_next_session(tmp_path: Path) -> None:
    key = checkpoint_key(_metadata())
    first = Checkpoint.open(tmp_path, key, IDS)
    assert first.done == {}
    first.append(_item("a"))
    first.append(_item("b"))
    assert Checkpoint.open(tmp_path, key, IDS).done == {"a": _item("a"), "b": _item("b")}


def test_remove_deletes_the_file(tmp_path: Path) -> None:
    checkpoint = Checkpoint.open(tmp_path, checkpoint_key(_metadata()), IDS)
    checkpoint.remove()
    assert not checkpoint.path.exists()


def test_a_torn_last_line_is_dropped_and_repaired(tmp_path: Path) -> None:
    key = checkpoint_key(_metadata())
    checkpoint = Checkpoint.open(tmp_path, key, IDS)
    checkpoint.append(_item("a"))
    with checkpoint.path.open("a", encoding="utf-8") as f:
        f.write(_item("b").model_dump_json()[:30])  # the process died mid-write
    resumed = Checkpoint.open(tmp_path, key, IDS)
    assert set(resumed.done) == {"a"}
    resumed.append(_item("b"))
    assert set(Checkpoint.open(tmp_path, key, IDS).done) == {"a", "b"}


@pytest.mark.parametrize(
    "corrupt",
    [
        "not json\n",
        _item("zzz").model_dump_json() + "\n",  # an id not in this run
        _item("a").model_dump_json() + "\n",  # a repeated id
    ],
)
def test_a_bad_line_is_refused(tmp_path: Path, corrupt: str) -> None:
    key = checkpoint_key(_metadata())
    checkpoint = Checkpoint.open(tmp_path, key, IDS)
    checkpoint.append(_item("a"))
    with checkpoint.path.open("a", encoding="utf-8") as f:
        f.write(corrupt)
    with pytest.raises(CheckpointError, match="line 3"):
        Checkpoint.open(tmp_path, key, IDS)


def test_a_file_with_another_key_is_refused(tmp_path: Path) -> None:
    key = checkpoint_key(_metadata())
    checkpoint = Checkpoint.open(tmp_path, key, IDS)
    checkpoint.path.write_text('{"key": "something else"}\n', encoding="utf-8")
    with pytest.raises(CheckpointError, match="another run"):
        Checkpoint.open(tmp_path, key, IDS)


@pytest.mark.parametrize(
    "change",
    [
        {"dataset_sha256": "1" * 64},
        {"kb_fingerprint": "kb2"},
        {"code": CodeVersion(git_sha="d" * 40, dirty=False)},
        {"system": "y", "system_info": SystemInfo(name="y")},
        {"system_info": SystemInfo(name="x", prompt_sha256="p")},
        {"environment": Environment(python="3.11.9", platform="linux", packages={})},
    ],
)
def test_the_key_changes_with_anything_that_makes_a_different_run(
    change: dict[str, object],
) -> None:
    assert checkpoint_key(_metadata(**change)) != checkpoint_key(_metadata())


def test_the_key_ignores_the_start_time() -> None:
    later = {"started_at": datetime(2026, 12, 19, tzinfo=UTC), "run_id": "other"}
    assert checkpoint_key(_metadata(**later)) == checkpoint_key(_metadata())


def test_a_torn_header_starts_an_empty_checkpoint(tmp_path: Path) -> None:
    key = checkpoint_key(_metadata())
    path = Checkpoint.open(tmp_path, key, IDS).path
    path.write_text('{"key": "', encoding="utf-8")  # the process died creating the file
    checkpoint = Checkpoint.open(tmp_path, key, IDS)
    assert checkpoint.done == {}
    checkpoint.append(_item("a"))
    assert set(Checkpoint.open(tmp_path, key, IDS).done) == {"a"}


def test_repair_leaves_no_temp_file(tmp_path: Path) -> None:
    key = checkpoint_key(_metadata())
    checkpoint = Checkpoint.open(tmp_path, key, IDS)
    checkpoint.append(_item("a"))
    with checkpoint.path.open("a", encoding="utf-8") as f:
        f.write("{torn")
    Checkpoint.open(tmp_path, key, IDS)
    assert sorted(p.name for p in checkpoint.path.parent.iterdir()) == [checkpoint.path.name]


def test_a_run_without_system_info_still_has_a_key() -> None:
    assert checkpoint_key(_metadata(system_info=None)) != checkpoint_key(_metadata())
