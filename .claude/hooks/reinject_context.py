"""SessionStart(compact): re-inject the current task and rules after context compaction."""

from _common import ROOT, run

progress = (ROOT / "docs" / "PROGRESS.md").read_text(encoding="utf-8")
focus = progress.split("## Current focus", 1)[-1].split("## Log", 1)[0].strip()
plans = sorted((ROOT / "docs" / "plans").glob("T*.md"), key=lambda p: p.stat().st_mtime)
_, log = run(["git", "log", "--oneline", "-5"])

print("Context was compacted. Re-read CLAUDE.md rules and docs/ARCHITECTURE.md boundaries.")
print("Current focus:\n" + focus)
if plans:
    print(f"Active plan: {plans[-1].relative_to(ROOT)} (re-read it before editing code).")
print("Recent commits:\n" + log.strip())
