"""Reading the teacher's `{"items": [...]}` replies, shared by the scenario and message writers."""

from __future__ import annotations

from collections import Counter
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from triagelm.inference.client import Completion


class Numbered(BaseModel):
    """An answer about item `n` of a numbered list. Fields nobody asked for are ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    n: int


_Answer = TypeVar("_Answer", bound=Numbered)


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    items: list[dict[str, Any]]


def reply_items(completion: Completion) -> list[dict[str, Any]] | None:
    """The reply's items, or None if it is not one JSON object holding exactly `items`."""
    try:
        return _Reply.model_validate_json(completion.content or "").items
    except ValidationError:
        return None


def by_number(completion: Completion, answer: type[_Answer]) -> dict[int, _Answer]:
    """Valid answers by item number. Two with the same number count for neither."""
    found = []
    for item in reply_items(completion) or []:
        try:
            found.append(answer.model_validate(item))
        except ValidationError:
            continue
    counts = Counter(a.n for a in found)
    return {a.n: a for a in found if counts[a.n] == 1}
