"""PostToolUse(Edit|Write): format the edited Python file, then report remaining lint errors."""

from pathlib import Path

from _common import block, edited_path, read_event, run

path = edited_path(read_event())
if path.endswith(".py") and Path(path).is_file():
    run(["uv", "run", "--quiet", "ruff", "format", path])
    run(["uv", "run", "--quiet", "ruff", "check", "--fix", "--quiet", path])
    code, out = run(["uv", "run", "--quiet", "ruff", "check", path])
    if code != 0:
        block(f"Lint errors in {path} (fix before continuing):\n" + "\n".join(out.splitlines()[:40]))
