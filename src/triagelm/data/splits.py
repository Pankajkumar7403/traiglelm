"""Which split each scenario's messages go to (ADR-0014)."""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Literal

from triagelm.data.messages import GeneratedMessage
from triagelm.schemas import Intent

TrainOrDev = Literal["train", "dev"]


def split_groups(
    messages: Iterable[GeneratedMessage], dev_share: float, seed: int
) -> dict[str, TrainOrDev]:
    """Each group's split. Whole groups only, so messages of one scenario never cross splits."""
    intent_of: dict[str, Intent] = {}
    for made in messages:
        if intent_of.setdefault(made.group_id, made.label.intent) != made.label.intent:
            raise ValueError(f"group {made.group_id!r} has messages of several intents")
    splits: dict[str, TrainOrDev] = {}
    for intent in sorted(set(intent_of.values())):
        groups = sorted(group for group, its in intent_of.items() if its == intent)
        # One generator per intent, so a change in one doesn't move the others.
        random.Random(f"{seed}:{intent.value}").shuffle(groups)
        dev = 0 if len(groups) == 1 else max(1, round(len(groups) * dev_share))
        splits |= {group: "dev" if place < dev else "train" for place, group in enumerate(groups)}
    return splits
