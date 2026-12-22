"""The teacher config is where ADR-0002 is enforced: open-weight models only."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from triagelm.config import TeacherConfig, load_teacher_config

ROOT = Path(__file__).resolve().parents[2]


def _teacher(**changes: Any) -> TeacherConfig:
    base = load_teacher_config(ROOT / "configs" / "teacher.yaml").model_dump()
    return TeacherConfig.model_validate(base | changes)


def test_the_committed_teacher_is_an_apache_licensed_qwen_with_no_key_in_it() -> None:
    teacher = _teacher()

    assert (teacher.model, teacher.weights) == ("qwen-3.8-27b", "Qwen/Qwen3.8-27B")
    assert teacher.licence == "apache-2.0"
    assert teacher.api_key_env == "CEREBRAS_API_KEY"


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "gpt-4o"},
        {"model": "qwen-max"},
        {"model": "qwen-long"},
        {"model": "qwen_max"},
        {"model": "someone/Qwen3-Claude-Distilled"},
        {"weights": "Qwen/Qwen2.5-72B-Instruct"},
        {"licence": "mit"},
        {"licence": "llama3"},
        {"base_url": "https://api.openai.com./v1"},
        {"base_url": "https://x.openai.azure.com/v1"},
        {"base_url": "https://api.cerebras.ai.evil.example/v1"},
        {"max_drafts": 0},
    ],
)
def test_anything_but_an_approved_teacher_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _teacher(**changes)
