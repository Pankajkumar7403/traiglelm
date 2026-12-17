# Progress log

Newest first. Each entry: date, task ID, what changed, what's next, open questions.
Claude reads the top of this file after context compaction (SessionStart hook).

## Current focus
Task: T0.2 Schemas v1
Next step: write `docs/plans/T0.2-schemas-v1.md`; human approves intent/tool taxonomy before code
Blockers: T0.1 CI half needs a GitHub remote + first push (human); default branch is `master` but CI triggers on `main`

## Log
- 2026-12-17 T0.1: `make setup`, `make check`, `make eval-smoke` green locally (7 tests, 100% cov, 5/5 import contracts); all 4 hooks verified on Windows.
  Next: push to GitHub and confirm CI green. Open: local runs Python 3.12.3 vs project target 3.11 (no `.python-version` pin).
- YYYY-MM-DD T0.1: scaffold created from starter kit.
