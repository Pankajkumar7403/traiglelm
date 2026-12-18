"""Typed config loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from triagelm.config import EvalConfig, load_eval_config

ROOT = Path(__file__).resolve().parents[2]
EVAL_SPEC_RESAMPLES = 1000
EVAL_SPEC_CONFIDENCE = 0.95


def test_eval_config_matches_eval_spec() -> None:
    config = load_eval_config(ROOT / "configs" / "eval.yaml")
    assert (config.n_resamples, config.confidence) == (EVAL_SPEC_RESAMPLES, EVAL_SPEC_CONFIDENCE)
    assert (ROOT / config.kb_dir).is_dir()


@pytest.mark.parametrize(
    "bad", [{"n_resamples": 0}, {"confidence": 1.0}, {"confidence": 0.0}, {"retrieval_k": 0}]
)
def test_eval_config_rejects_bad_values(bad: dict[str, float]) -> None:
    good = {
        "n_resamples": 10,
        "confidence": 0.9,
        "seed": 0,
        "retrieval_k": 1,
        "kb_dir": "data/kb",
        "reports_dir": "reports",
    }
    with pytest.raises(ValidationError):
        EvalConfig.model_validate(good | bad)
