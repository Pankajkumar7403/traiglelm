# Progress log

Newest first. Each entry: date, task ID, what changed, what's next, open questions.
Claude reads the top of this file after context compaction (SessionStart hook).

## Current focus
Task: T2.4 few-shot baselines (docs/plans/T2.4-few-shot.md) with the rest of T1.3d3. Code ready; `docs/BASELINES.md` has the first row.
Next step: the human pushes `main` and runs `notebooks/baseline_qwen3.ipynb` again; then fill the table. Meanwhile T1.4b.
  To run a baseline: `uv run python -m triagelm.evaluation.cli --model configs/models/<m>.yaml --dataset <jsonl> --system <name>`.
Blockers: each paid run needs the human's yes.

## Log
- 2026-12-30 T2.4a: nine worked examples from `triage_v1` train, one per tool, three per language, seeded (`data/few_shot.py`,
  CLI `--few-shots`). The notebook builds the dataset and runs few-shot, both `json_schema` runs and a zero-shot repeat.
- 2026-12-30 T1.3d3 (part): first Kaggle run. Zero-shot Qwen3-1.7B on `test_v0`: 1 of 150 answers valid (audited as genuine:
  mostly `tool_call` as a bare string). The `json_schema` run failed; `decoding_json_schema()` drops `propertyNames`. Rerun pending.
- 2026-12-29 T1.3d1: Kaggle notebook for the zero-shot Qwen3-1.7B baseline, revision and 142 server packages pinned. Untested on a GPU.
- 2026-12-29 Licences, chosen by the human: Apache-2.0 for the code, CC BY 4.0 for `data/`. README status updated.
- 2026-12-29 T2.3: `docs/DATA_CARD.md` (contents, making, licences, known gaps); a test keeps its counts equal to the built set.
- 2026-12-29 T2.2: `data/{leakage,splits,build}.py` and ADR-0014 (exact Jaccard, 8-word runs, 15% of scenarios to dev). `triage_v1`:
  476 train, 84 dev, 6 dropped; both files pinned by hash. Record models moved to `data/call_records.py` and `messages.py`.
- 2026-12-29 T2.1d4 done: `data/messages.json`, 566 of 660 planned messages by qwen-3.8-27b for USD 6.31, in two sittings from
  one clean commit. Every intent and reason covered; `damaged_item` is thin (6). `test_message_content.py` checks the set.
- 2026-12-28 T2.1d4 message trial (USD 0.29, discarded): `other` kept 8 of 8; batches of 8 mixed intents likely ran out of tokens,
  batches of 4 kept 11 of 12. `batch_size` is now 4. About USD 0.011 per planned message (plan D30-D34).
- 2026-12-28 T2.1d3: `message_writer` (teacher writes message and reply, code checks, blind label, reply check against KB
  v1), `GeneratedMessage` with `group_id`. Shared `replies.py`, `load_recorded`, `unfinished`. 1078 tests; no paid call made.
- 2026-12-28 T2.1d4: the human wrote `other` situations, five used (`data/scenarios_human.json`, `load_human_scenarios`) and
  agreed their labels (low, no tool), closing the gap without a rerun. d3 plans from both files.
- 2026-12-24 T2.1d4 scenarios: `data/scenarios.json`, 228 by qwen-3.8-27b for USD 0.89; `other` kept none (open decision).
  `test_scenario_content.py` checks records, coverage, teacher and recipe.
- 2026-12-24 ADR-0013: the human adopted the TAXONOMY urgency notes as product rules (`schemas.URGENCY_RULES`, given to
  the teacher). All `test_v0` results of models trained on this data are optimistic.
- 2026-12-23 T2.1d2 trial (5 jobs, discarded, USD 0.11, 28 of 30 kept). Fix: prompts show the JSON shape and say when a
  reason applies. Open question for the human before the kept run: adopt the TAXONOMY urgency notes as product rules?
- 2026-12-22 T2.1d2: `data/generation/scenario_{prompts,drafting,writer}.py`: 39 jobs (33 intents, 6 escalation reasons),
  teacher proposes labelled situations, code checks and a mixed blind batch accept; `CallRecord` shared with the KB writer.
- 2026-12-22 T2.1d1: ADR-0012 (teacher proposes situations and labels; a Claude-written scenario file failed the audit
  and was discarded). `data/scenarios.py` contract, `data/message_plan.py` seeded plan, `configs/message_plan.yaml`.
- 2026-12-22 T2.1c2 done: KB v1 (`data/kb_v1/`), 49 `open_weight` docs by qwen-3.8-27b with a MANIFEST; `card-declined`
  failed every draft and is left out. `test_kb_v1_content.py` checks ids, hashes, recipe and every code check.
- 2026-12-22 T2.1c2 second run 45/50, discarded: retries could not help (fixed seed, no hint which wording overlapped).
  Fix: overlaps quoted from the draft, a nudge after an empty reply, logs name problem kinds only. 797 tests.
- 2026-12-22 T2.1c2 first run incomplete (33/50; replies cut off while reasoning at the provider's default effort).
  Fix: optional `reasoning_effort` decoding setting, teacher at `low`, `max_tokens` 8000. The set is to be rewritten whole.
- 2026-12-22 T2.1c1: `TeacherConfig` + `configs/teacher.yaml` (qwen-3.8-27b, Apache-2.0); `data/generation/kb_writer.py`
  (facts-only prompt, code + teacher checks, per-doc MANIFEST; ADR-0011); `data/kb_checks.py`; 2-doc real trial, discarded.
- 2026-12-22 T2.1b: `data/kb_facts/*.yaml` (50 docs: quantities, flags, slugs of at most 6 words, so no v0 prose)
  and `data/kb_facts.load_kb_facts`; tests keep ids, metadata and numbers equal to v0; `retrieval.kb.load_yaml_unique`.
- 2026-12-22 T0.4 done: the human promoted test_v0 (150 records); a test pins frozen bytes to the manifest and the
  reviewed candidates. T0.1 done: first push, CI green on 23cf26a.
- 2026-12-18 T2.1a (ADR-0010): `inference/client.py` `ChatClient.complete -> Completion` extracted from `ChatModel` (transport,
  key, retries, diagnostics in one place); `EndpointConfig` split from `ChatModelConfig`; T2.1 split a-d. Generation will call
  models only via this client from `data.generation` (contract exception lands in T2.1c). 494 tests.
- 2026-12-18 T1.4a (ADR-0009): `evaluation/slices.py` + `configs/slices.yaml`: script and code-mix bucket (CMI 2014, frozen
  206-word lexicon) computed from text. test_v0 draft: 115 Roman / 33 Devanagari / 2 mixed; bucket mostly repeats gold language
  (en/hi all mono; Hinglish 48 heavy / 9 light); lexicon coverage 0.48. Typo rate -> test_v1 annotation; intent frequency after T2.1.
- 2026-12-18 T1.3c2: `evaluation/cli.py` (one command per baseline; setup vs run errors, resume hint), per-item checkpoint
  + resume on committed code (key: system/data/KB/code/env; atomic repair), frozen-manifest check and pinned weights before
  any call, one served model per run, end-to-end timing, `Environment`; summaries moved to `evaluation/summaries.py`. 448 tests.
- 2026-12-18 T1.3c1: T1.3c split c1/c2. ADR-0008: `TriagePrediction.invalid_reason` + `CallDiagnostics`; `parse` returns the
  reason (decode errors never escape). `RunReport` gains invalid counts by reason, `CallSummary` (retries, wall p50/p95,
  tokens, served models) and `SystemInfo` (prompt hashes via `harness.prompted_system`). 406 tests. Open: a malformed
  optional field (negative usage, non-string `model`) still fails the call; harden if a real server does it.
- 2026-12-18 T1.3b: `inference/chat.py` `ChatModel` (OpenAI-compatible; prompt + parser from T1.3a; bounded retries on
  408/429/5xx/OSError; latency of the successful attempt; thinking-aware parsing; key from env, never logged).
  `inference/http.py` stdlib transport (no redirects, Retry-After; loopback-tested). `config.ChatModelConfig`/`RunSettings` +
  `configs/models/qwen3-1.7b-vllm.yaml`; key never in logs/errors (redacted), https-only off loopback. 371 tests.
- 2026-12-18 T1.3a: T1.3 split a-d (+T2.4 few-shot baselines). `schemas` mirrors every TAXONOMY definition table
  (intents, urgency, language, entities, escalation; drift test). `inference/prompt.py` (`triage-v1` generated from them,
  hash pinned per version and covering the user-turn layout, `few_shot_sha256`, few-shots typed `TrainingExample`, never
  `message.id`, ADR-0006 disclosure). `inference/parse.py`: exactly one JSON object (ADR-0007 amendment). 293 tests.
- 2026-12-18 T1.2: `evaluation/harness.py` (`predict` -> pure `score` -> write-once `write_run`; `run_eval` wires them),
  `report.py` Pydantic contracts (`RunReport`, `RunMetadata` with dataset sha256 + KB fingerprint, `ItemResult`),
  `bootstrap.paired_ci` (pairs resampled together; same seed = same indices across metrics), `retrieval.kb.kb_fingerprint`,
  `configs/eval.yaml` + `EvalConfig`; `RunOrigin` (git SHA + dirty, clock) required; `HeadlineMetrics` makes all four
  metrics mandatory. T1.3/T3.3/T4.1 obligations from the audit added to the roadmap. 249 tests, 100% cov.
- 2026-12-18 T1.1: ADR-0007 pins metric edge cases (invalid outputs, intent set, empty entities, None args,
  normalisation, percentile method). `evaluation/metrics.py` (validity, intent macro-F1, entity micro-F1, tool EM),
  `normalise.py`, `bootstrap.py` (seeded percentile CI -> `Estimate`), pure Python. Hand-computed tests; review fixes (Devanagari digits,
  hedged amounts, q range, invalid-vs-wrong and macro-F1 CI skew recorded in ADR). 217 tests, 100% cov.
- 2026-12-17 T0.4b: ADR-0006 (test_v0 is Claude-drafted, model cross-labelled, `frontier_draft`; human `test_v1` later).
  150 candidates; two blind model-to-model rounds (r1 kappa intent 0.98 / urgency 0.91 / lang 0.99 / tool 0.99, 22 adjudicated;
  review found TAXONOMY-example leakage -> 30 rewrites + overlap test; r2 1.00 / 0.93 / 1.00 / 0.96, 14 adjudicated).
  Raw labels committed, figures re-derived by tests; TAXONOMY rules 6-7 + urgency notes. 163 tests.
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
