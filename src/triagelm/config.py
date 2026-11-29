"""Typed config loading. All tunable values live in configs/*.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class EvalGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    golden_set: Path
    min_json_validity: float = Field(ge=0.0, le=1.0)
    min_intent_macro_f1: float = Field(ge=0.0, le=1.0)
    min_tool_call_exact_match: float = Field(ge=0.0, le=1.0)
    max_leakage_jaccard: float = Field(ge=0.0, le=1.0)


def load_eval_gate(path: Path) -> EvalGateConfig:
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return EvalGateConfig.model_validate(raw)
