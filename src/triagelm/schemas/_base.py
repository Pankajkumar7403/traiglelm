"""Base model config shared by every contract."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field

NonEmptyStr = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    # Defaulted fields are still required in the serialization schema: see output_json_schema.
    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )

    def model_copy(self, *, update: Mapping[str, Any] | None = None, deep: bool = False) -> Self:
        """Re-validates: pydantic's `model_copy(update=...)` would skip every validator."""
        copied = super().model_copy(update=update, deep=deep)
        return self.model_validate(dict(copied))
