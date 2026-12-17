# Progress log

Newest first. Each entry: date, task ID, what changed, what's next, open questions.
Claude reads the top of this file after context compaction (SessionStart hook).

## Current focus
Task: T0.3b Policy KB content (branch `t0-3-policy-kb`)
Next step: ADR-0005 (KB provenance), `provenance` front-matter field, ~50 docs, content tests
Blockers: T0.1 CI half needs a GitHub remote + first push (human); default branch is `master` but CI triggers on `main`

## Log
- 2026-12-17 T0.3a: `retrieval/kb.py` loads `data/kb/<domain>/<id>.md` (YAML front matter) into `PolicySnippet`s; typed `KBError`
  for every rule (dup ids/keys/intents, id/stem, domain, title, date, `.md` case, symlinks, UTF-8, empty dir); BOM/CRLF safe,
  NFC text. 32 tests, 100% branch cov. Format in DATA_SPEC.md. D1/D2 delegated to Claude by the human; content is T0.3b.
- 2026-12-17 T0.2: schemas v1 per ADR-0004: 33 intents, 8 tools + `none` as a discriminated union, 11 entity keys,
  `ALLOWED_TOOLS` enforced on labels, `output_json_schema()` for constrained decoding; `docs/TAXONOMY.md` labelling guide.
  37 tests, 100% branch coverage on `schemas.py`; architecture review fixes applied. Open: golden set has 2 of 30 records;
  `schemas.py` is 322 lines; check `propertyNames` support per decoding backend (ADR-0004).
- 2026-12-17 T0.1: `make setup`, `make check`, `make eval-smoke` green locally (7 tests, 100% cov, 5/5 import contracts); all 4 hooks verified on Windows.
  Next: push to GitHub and confirm CI green. Open: local runs Python 3.12.3 vs project target 3.11 (no `.python-version` pin).
- YYYY-MM-DD T0.1: scaffold created from starter kit.
