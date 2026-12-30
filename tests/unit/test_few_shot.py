"""Choosing the few-shot examples (T2.4)."""

from collections import Counter
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from tests.fakes import few_shot_record
from triagelm.config import FewShotConfig
from triagelm.data.call_records import file_sha256
from triagelm.data.few_shot import load_few_shots, select_few_shots
from triagelm.data.test_set import DatasetError
from triagelm.schemas import (
    EvalRecord,
    Language,
    Split,
    ToolName,
)

TOOLS = get_args(ToolName)


def _records(split: Split = "train") -> list[EvalRecord]:
    return [
        few_shot_record(t, lang, n, split) for t in TOOLS for lang in Language for n in range(3)
    ]


def test_one_example_per_tool_and_the_languages_are_balanced() -> None:
    labels = [shot.record.label for shot in select_few_shots(_records(), seed=1)]

    assert sorted(label.tool_call.name for label in labels) == sorted(TOOLS)
    assert Counter(label.language for label in labels) == dict.fromkeys(Language, 3)


def test_the_choice_depends_on_the_seed_and_not_on_the_file_order() -> None:
    records = _records()
    chosen = select_few_shots(records, seed=1)

    assert select_few_shots(records[::-1], seed=1) == chosen
    assert select_few_shots(records, seed=2) != chosen


def test_only_training_records_can_be_examples() -> None:
    with pytest.raises(ValidationError, match="only 'train' can be trained on"):
        select_few_shots(_records("dev"), seed=1)


def test_a_missing_tool_is_an_error() -> None:
    records = [r for r in _records() if r.label.tool_call.name != "cancel_order"]
    with pytest.raises(DatasetError, match="calls 'cancel_order'"):
        select_few_shots(records, seed=1)


def test_only_the_pinned_file_is_used(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text("".join(f"{r.model_dump_json()}\n" for r in _records()), encoding="utf-8")
    config = FewShotConfig(train=path, train_sha256=file_sha256(path), seed=1)

    assert load_few_shots(config) == select_few_shots(_records(), seed=1)
    with pytest.raises(DatasetError, match="not the pinned file"):
        load_few_shots(config.model_copy(update={"train_sha256": "0" * 64}))


def test_a_changed_file_is_refused_before_it_is_parsed(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="not the pinned file"):
        load_few_shots(FewShotConfig(train=path, train_sha256="0" * 64, seed=1))
