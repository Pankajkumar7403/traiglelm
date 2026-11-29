"""PreToolUse(Edit|Write): block edits to files the agent must never touch."""

from _common import block, edited_path, read_event

PROTECTED = {
    "data/eval/frozen/": "human test set is read-only and never used for training",
    ".env": "secrets",
    ".git/": "git internals",
    "uv.lock": "dependencies change only after asking the human",
    "configs/eval_gate.yaml": "lowering CI thresholds needs an ADR and a human edit",
}

path = edited_path(read_event())
for pattern, reason in PROTECTED.items():
    if pattern in path:
        block(f"Blocked: {path} is protected ({reason}). Ask the human; see CLAUDE.md 'Hard rules'.")
