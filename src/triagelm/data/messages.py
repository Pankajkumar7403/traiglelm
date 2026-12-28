"""A generated message with its label, before it has a split (T2.1d3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from triagelm.schemas import SupportMessage, TriageOutput


class GeneratedMessage(BaseModel):
    """T2.2 filters these, splits them by `group_id` and writes `EvalRecord`s."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    message: SupportMessage
    label: TriageOutput
    group_id: str  # the scenario: all its messages go to one split
    doc_ids: tuple[str, ...]  # KB docs the reply was written from
