"""Shared helpers for hook scripts. Standard library only."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path(__file__).resolve().parents[2]))


def read_event() -> dict:
    try:
        return json.load(sys.stdin)
    except json.JSONDecodeError:
        return {}


def edited_path(event: dict) -> str:
    return str(event.get("tool_input", {}).get("file_path", "")).replace("\\", "/")


def run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    return proc.returncode, (proc.stdout + proc.stderr)


def block(message: str) -> None:
    """Exit 2: Claude Code blocks/continues and shows this message to Claude."""
    print(message, file=sys.stderr)
    sys.exit(2)
