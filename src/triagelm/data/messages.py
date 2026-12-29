"""Generated messages with their labels, before they have a split, and the recorded set of them."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from triagelm.data.call_records import (
    CallRecord,
    ManifestError,
    load_recorded,
    models_sha256,
)
from triagelm.schemas import SupportMessage, TriageOutput


class GeneratedMessage(BaseModel):
    """T2.2 filters these, splits them by `group_id` and writes `EvalRecord`s."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: SupportMessage
    label: TriageOutput
    group_id: str  # the scenario: all its messages go to one split
    doc_ids: tuple[str, ...]  # KB docs the reply was written from


class BatchRecord(CallRecord):
    """One batch's messages, how they were made and what was refused on the way."""

    sha256: str  # of the messages, so an edited or removed one is noticed
    missing: tuple[str, ...]  # planned ids that failed every attempt
    rejected: dict[str, int]  # "<intent>: <kind of problem>" over every attempt
    messages: tuple[GeneratedMessage, ...]


class MessageSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batches: dict[str, BatchRecord] = Field(default_factory=dict)

    def messages(self) -> tuple[GeneratedMessage, ...]:
        return tuple(m for record in self.batches.values() for m in record.messages)


def load_message_set(path: Path) -> MessageSet:
    """The recorded set, or an empty one if there is no file. Raises `ManifestError`."""
    done = load_recorded(path, MessageSet, "message set")
    edited = sorted(b for b, r in done.batches.items() if models_sha256(r.messages) != r.sha256)
    if edited:
        raise ManifestError(f"{path}: messages of {edited} do not match their record")
    return done
