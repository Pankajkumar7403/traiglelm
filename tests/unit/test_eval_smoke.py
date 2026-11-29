from pathlib import Path

from triagelm.config import load_eval_gate
from triagelm.schemas import EvalRecord

ROOT = Path(__file__).resolve().parents[2]


def test_eval_smoke_gate_config_loads() -> None:
    gate = load_eval_gate(ROOT / "configs" / "eval_gate.yaml")
    assert 0.0 <= gate.min_json_validity <= 1.0


def test_eval_smoke_golden_fixture_parses() -> None:
    gate = load_eval_gate(ROOT / "configs" / "eval_gate.yaml")
    lines = (ROOT / gate.golden_set).read_text(encoding="utf-8").splitlines()
    records = [EvalRecord.model_validate_json(line) for line in lines if line.strip()]
    assert records, "golden set is empty"
