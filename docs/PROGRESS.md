# Progress log

Newest first. Each entry: date, task ID, what changed, what's next, open questions.
Claude reads the top of this file after context compaction (SessionStart hook).

## Current focus
Task: T0.4b Test set v0 content (branch `t0-4-test-set`)
Next step: ADR-0006 on test-set authorship first: specs say human-written, the human delegated the work (open decision)
Blockers: T0.1 CI half needs a GitHub remote + first push (human). Default branch renamed `master` -> `main`.

## Log
- 2026-12-17 T0.4a: `data/test_set.py` (strict JSONL loader with file:line errors; write-once `promote_to_frozen` that
  requires `test_frozen` records and unique texts, writes canonical lines + manifest atomically, returns SHA-256;
  `python -m` command refuses without an interactive terminal + typed confirmation) and `data/agreement.py`
  (`cohen_kappa`, hand-computed tests). Review fixes applied. 140 tests, 100% cov. Next: ADR-0006, then content.
- 2026-12-17 T0.3c: `TrainingExample` gate (train split + trainable record and context provenance; re-validates on
  `model_copy`); required `EvalRecord.provenance` (golden fixtures `frontier_draft`); `schemas.py` split into a package
  (<300 lines each); 4 new import contracts (9 total), each shown to break on a probe import. 97 tests, 100% cov.
- 2026-12-17 T0.3b: ADR-0005 provenance (`human`/`open_weight`/`frontier_draft`), required on `PolicySnippet` and KB docs.
  50 KB docs (one fictional super-app), all intents but `other`, all `frontier_draft`; content tests (count, coverage,
  length, contact details, real brand/regulator names). Review fixes: 12 contradictory passages aligned; ADR-0005 narrowed
  to what is enforced today, with T0.3c/T1.2/T2.1/T2.2/T4.1 obligations added to the roadmap.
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
