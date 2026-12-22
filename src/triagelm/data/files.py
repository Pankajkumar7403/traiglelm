"""File writing shared by everything that must survive a crash."""

from __future__ import annotations

import os
from pathlib import Path


def replace_atomically(path: Path, text: str) -> None:
    """Write `text` to `path` so a crash leaves either the old file or the new one, never half."""
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)
