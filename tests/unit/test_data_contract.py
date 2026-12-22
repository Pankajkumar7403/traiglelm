"""The ADR-0010 import contract lists `data` modules by hand, so nothing may be left out."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_data_module_is_barred_from_importing_generation() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    (contract,) = [
        c
        for c in project["tool"]["importlinter"]["contracts"]
        if c.get("forbidden_modules") == ["triagelm.data.generation"]
    ]
    modules = {
        f"triagelm.data.{p.stem}"
        for p in (ROOT / "src" / "triagelm" / "data").glob("*.py")
        if p.stem != "__init__"
    }

    assert set(contract["source_modules"]) == modules
