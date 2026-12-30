"""The model configs and the notebook behind the baseline runs (T1.3d)."""

import json
import re
from pathlib import Path

import pytest

from triagelm.config import load_chat_model_config

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "configs" / "models"
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
REPO_PATH = re.compile(r"(?:configs|data|tests|notebooks)/[\w./-]+\.(?:yaml|jsonl|txt)")
ENTRY_POINTS = {"triagelm.data.build", "triagelm.evaluation.cli"}
READ_ONLY = {"triagelm.config", "triagelm.evaluation.report"}


def _code(notebook: Path) -> list[str]:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]


@pytest.mark.parametrize("path", sorted(MODELS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_self_hosted_model_is_pinned_to_a_commit(path: Path) -> None:
    config = load_chat_model_config(path)
    if config.route == "student":
        assert re.fullmatch(r"[0-9a-f]{40}", config.revision or "")


def test_the_json_schema_run_differs_only_in_the_output_format() -> None:
    text = load_chat_model_config(MODELS / "qwen3-1.7b-vllm.yaml")
    forced = load_chat_model_config(MODELS / "qwen3-1.7b-vllm-json-schema.yaml")

    assert forced.decoding.response_format == "json_schema"
    same = forced.decoding.model_copy(update={"response_format": "text"})
    assert forced.model_copy(update={"decoding": same}) == text


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebooks_call_entry_points_only_and_name_real_files(notebook: Path) -> None:
    for cell in _code(notebook):
        assert cell.startswith("%%bash\nset -euo pipefail\n")
        assert not re.search(r"^\s*(def|class) ", cell, re.MULTILINE)
        assert set(re.findall(r"python -m (\S+)", cell)) <= ENTRY_POINTS
        # Short `python -c` snippets may only read a config or a report.
        assert set(re.findall(r"\b(?:from|import) (triagelm\S*)", cell)) <= READ_ONLY
        for path in REPO_PATH.findall(cell):
            assert (ROOT / path).is_file(), path


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebooks_are_committed_without_outputs(notebook: Path) -> None:
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    assert not [c for c in cells if c.get("outputs") or c.get("execution_count")]


def test_every_server_package_is_pinned() -> None:
    lines = (ROOT / "notebooks" / "vllm-requirements.txt").read_text(encoding="utf-8").splitlines()
    packages = [line for line in lines if not line.startswith("#")]

    assert "vllm==0.11.0" in packages
    assert [line for line in packages if not re.match(r"[\w.\[\],-]+==\S+", line)] == []
