"""Pick the few-shot examples from the training split (T2.4): one per tool, languages balanced."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import get_args

from triagelm.config import FewShotConfig
from triagelm.data.call_records import file_sha256
from triagelm.data.test_set import DatasetError, load_records
from triagelm.schemas import EvalRecord, Language, ToolName, TrainingExample


def select_few_shots(records: Sequence[EvalRecord], seed: int) -> tuple[TrainingExample, ...]:
    """One example per tool, in seeded order. Independent of the order of `records`."""
    rng = random.Random(seed)
    tools: list[ToolName] = list(get_args(ToolName))
    rng.shuffle(tools)
    languages = list(Language)
    pool = sorted(records, key=lambda r: r.message.id)
    shots = []
    for number, tool in enumerate(tools):
        language = languages[number % len(languages)]
        fits = [r for r in pool if r.label.tool_call.name == tool and r.label.language == language]
        if not fits:
            raise DatasetError(f"no {language.value} example calls {tool!r}")
        shots.append(TrainingExample(record=rng.choice(fits)))
    return tuple(shots)


def load_few_shots(config: FewShotConfig) -> tuple[TrainingExample, ...]:
    """The configured examples. Refuses any other train file than the pinned one."""
    if file_sha256(config.train) != config.train_sha256:
        raise DatasetError(f"{config.train}: not the pinned file; rebuild it")
    return select_few_shots(load_records(config.train), config.seed)
