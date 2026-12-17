# Progress log

Newest first. Each entry: date, task ID, what changed, what's next, open questions.
Claude reads the top of this file after context compaction (SessionStart hook).

## Current focus
Task: T0.3 Policy KB v0 (next branch `t0-3-policy-kb`)
Next step: `/plan-task T0.3` and human approval
Blockers: T0.1 CI half needs a GitHub remote + first push (human); default branch is `master` but CI triggers on `main`

## Log
- 2026-12-17 T0.2: schemas v1 per ADR-0004: 33 intents, 8 tools + `none` as a discriminated union, 11 entity keys,
  `ALLOWED_TOOLS` enforced on labels, `output_json_schema()` for constrained decoding; `docs/TAXONOMY.md` labelling guide.
  37 tests, 100% branch coverage on `schemas.py`; architecture review fixes applied. Open: golden set has 2 of 30 records;
  `schemas.py` is 322 lines; check `propertyNames` support per decoding backend (ADR-0004).
- 2026-12-17 T0.1: `make setup`, `make check`, `make eval-smoke` green locally (7 tests, 100% cov, 5/5 import contracts); all 4 hooks verified on Windows.
  Next: push to GitHub and confirm CI green. Open: local runs Python 3.12.3 vs project target 3.11 (no `.python-version` pin).
- YYYY-MM-DD T0.1: scaffold created from starter kit.
