# Roadmap

One task = one branch = one PR = one Claude Code session (or a few).
Each task has acceptance criteria. Don't start a task until the previous milestone's tasks are done.
Status: `[ ]` todo, `[~]` in progress, `[x]` done.

## M0: Foundations (week 1)
- [x] **T0.1 Repo scaffold green.** AC: `make setup && make check` pass locally and in CI.
- [x] **T0.2 Schemas v1.** Intent enum (30-35), tool specs (6-8), `TriageOutput` validation rules. AC: 100% branch coverage on `schemas.py`.
- [x] **T0.3 Policy KB v0.** 40-80 markdown docs in `data/kb/`. AC: loader returns `PolicySnippet`s; test checks IDs are unique.
  - [x] **T0.3a Format + loader.** AC: loader and validation tested on fixtures; duplicate IDs raise.
  - [x] **T0.3b Content.** AC: 40-80 docs with provenance (ADR-0005); content tests green.
  - [x] **T0.3c Provenance enforcement** (ADR-0005). `TrainingExample` rejects non-trainable snippets/records and non-`train` splits; `EvalRecord.provenance`; import-linter contracts for `data` and `training`. AC: tests for each rejection; `make imports` enforces the new boundaries.
- [x] **T0.4 Test set v0** (ADR-0006: Claude-drafted, model cross-labelled; a human-written `test_v1` supersedes it). 150 labelled messages in `data/eval/frozen/test_v0.jsonl`. AC: all parse as `EvalRecord`.
  - [x] **T0.4a Test-set tooling.** `data/test_set.py`: strict JSONL loader, write-once promotion into `frozen/` (human runs it), Cohen's kappa. AC: tests with hand-computed kappa; promotion refuses overwrite and non-`test_frozen` records.
  - [x] **T0.4b Content.** ADR-0006 on authorship (specs say human-written; the human delegated it); 150 candidates; independent blind second labelling; adjudication log. AC: all parse as `EvalRecord`; kappa reported.

## M1: Baselines and eval harness (week 2)
- [x] **T1.1 Metrics module.** (ADR-0007) Intent F1, entity F1, tool-call EM, JSON validity, bootstrap CI. AC: unit tests with hand-computed expected values.
- [x] **T1.2 Eval harness.** Runs any `TriageModel` over a dataset; writes `reports/<run_id>/metrics.json` + per-item predictions. AC: works with `FakeTriageModel`; run metadata includes a KB content fingerprint (ADR-0005).
- [~] **T1.3 Prompted baselines.** Base Qwen3 and frontier `TriageModel` implementations. AC: baseline table in `docs/` (from runs under `reports/`); few-shot examples drawn only from `train` records through one checked helper (test). Split:
  - [x] **T1.3a Prompt + output parsing.** `inference/prompt.py` builds versioned chat messages from the schemas (all label definitions single-sourced in `schemas`, checked against TAXONOMY.md); few-shots typed as `TrainingExample` (the checked helper); never includes `message.id`. `inference/parse.py` turns raw text into `TriageOutput | None` (Qwen3 think blocks, code fences). AC: tests, no network.
  - [x] **T1.3b Chat-completions client.** One OpenAI-compatible `TriageModel` (vLLM for Qwen3; OpenAI/Gemini/DeepSeek for the frontier baseline), stdlib HTTP behind an injected transport, timeouts and bounded retries, measured latency; exposes its decoding settings (thinking on/off -> `parse_output(expect_reasoning=)`, JSON/constrained mode) so runs record them. AC: tests with a fake transport.
  - [x] **T1.3c1 Call diagnostics and system metadata.** `parse` reports why an output is invalid (cut off, empty, no object, not JSON, duplicate key, hedge, schema; refusal from the API); `TriagePrediction` gains optional `invalid_reason` and `CallDiagnostics` (finish_reason, refusal, token usage, attempts, wall time incl. retries, server-echoed `model`/`system_fingerprint`) (ADR-0008); `RunReport` gains per-reason invalid counts, wall-time percentiles and retried-item count beside model latency, and an optional `SystemInfo` (`config.RunSettings`, prompt version/hashes, `PROMPT_USES_TEST_DERIVED_RULES`, retriever kind). AC: tests with the fake transport; old reports still load.
  - [x] **T1.3c2 Harness CLI.** `python -m triagelm.evaluation.cli` passing `code_version()`; environment record (Python and package versions, platform, GPU, server version and launch flags as given); per-item checkpoint + resume before any paid run; time retrieval + triage in `predict`; check the dataset hash against the frozen manifest. AC: resume test.
  - [ ] **T1.3d Baseline runs (human: GPU, non-Anthropic API key, spend).** Zero-shot Qwen3 base and frontier on `test_v0`, same prompt and decoding conditions (or the difference reported). Pin the Qwen3 `revision` (the harness refuses a self-hosted model without one on a frozen set). Headline rows only from runs with `manifest_verified` true. Headline comparison in `text` mode; a `json_schema` row only with each provider's enforcement stated (vLLM: grammar; others: best effort or unsupported). AC: baseline table in `docs/` with CIs and the ADR-0006 disclosure.
    - [x] **T1.3d1 Kaggle notebook.** `notebooks/baseline_qwen3.ipynb`, pinned model revision and server packages. AC: configs pinned; notebook calls entry points only (tests).
    - [ ] **T1.3d2 Frontier config and run** (paid or free-tier API: human's yes).
    - [ ] **T1.3d3 Kaggle run (human) and the baseline table.**
- [~] **T1.4 Error analysis.** Read ~100 outputs; write `docs/failure_modes.md`. Slice tags for the test set (EVAL_SPEC slices). AC: taxonomy with counts. Split:
  - [x] **T1.4a Slice tags.** Computed from text (no stored sidecar): script and code-mix bucket (CMI over a versioned romanised-Hindi lexicon). Typo rate becomes a `test_v1` annotator tag (T5.3); intent frequency needs train counts (T2.1, reported in T6.2). AC: hand-computed CMI tests; slice counts for `test_v0`.
  - [ ] **T1.4b Error analysis (after T1.3d).** Read ~100 baseline outputs, by slice and invalid reason; write `docs/failure_modes.md`. AC: taxonomy with counts.

## M2: Data pipeline (week 3)
- [x] **T2.1 Teacher generation** (open-weight teacher, ADR-0002). AC: deterministic with seed; writes MANIFEST; seeds and few-shots come only from `train` records with trainable provenance (test).
  First step: KB v1 written by the teacher from a structured facts table (not v0 prose), `provenance: open_weight` (ADR-0005). AC: no generation step takes `frontier_draft` text (facts-only input, ADR-0011); v1 shares no 8-word sequence with v0. Split:
  - [x] **T2.1a Generic chat client** (ADR-0010). `inference.client.ChatClient.complete(messages) -> Completion` (transport, key, retries, envelope) extracted from `ChatModel`, which keeps triage on top; `EndpointConfig` split from `ChatModelConfig`. ADR-0010: generation calls models only through `inference.client`, from `data.generation`; training still never reaches inference. AC: chat tests unchanged and green; client tests.
  - [x] **T2.1b KB facts table.** Structured facts (numbers, windows, conditions; no prose) for each v0 doc, typed and loaded; every v0 doc covered. AC: loader tests; coverage test.
  - [x] **T2.1c1 KB v1 writer.** `TeacherConfig` (open-weight model, licence, frontier hosts refused); writer builds prompts from facts only, retries failed checks (numbers, length, contacts, 8-word overlap with v0); per-doc MANIFEST. AC: fake-teacher tests.
  - [x] **T2.1c2 KB v1 run.** 49 of 50 docs written and accepted by code and teacher only (ADR-0011), committed with their MANIFEST. `card-declined` failed every draft and is left out; its intents are covered by other docs. AC: docs, manifest and facts agree, hashes match, `draft_problems` empty (tests).
  - [x] **T2.1d1 Message plan** (ADR-0012). `Scenario` contract and a seeded, deterministic plan of (scenario, language, style, identifiers) with its config. AC: determinism, balance and valid-label tests.
  - [x] **T2.1d2 Scenario writer.** Teacher proposes situations with labels; code checks and a blind call by the same teacher accept them. AC: fake-teacher tests; recipe and record per job; no few-shots.
  - [x] **T2.1d3 Message writer.** Several messages and replies per call; slots verbatim, no undeclared identifiers, blind label including language, reply checked against the KB. AC: fake-teacher tests; MANIFEST; `group_id` kept; few-shots, if any, only from trainable `train` records.
  - [x] **T2.1d4 Runs** (human: paid teacher run). Trial, then kept scenarios and messages. AC: content tests; every reason and intent covered.
- [x] **T2.2 Filters + dedupe + splits.** Needs a template/seed group id on records first (DATA_SPEC splits). AC: frozen-record id and text-hash denylist; MinHash leakage check passes against the frozen set and against all `frontier_draft` text; split-by-template test. (Exact Jaccard instead of MinHash: ADR-0014.)
  - [x] **T2.2a Record models in `data/`.** `call_records.py`, `MessageSet` and its loader moved out of `data.generation`. AC: recipe of the kept set unchanged.
  - [x] **T2.2b Dataset builder.** `leakage.py`, `splits.py`, `build.py`; `triage_v1` with 476 train and 84 dev records. AC: the T2.2 checks, run on the committed messages.
- [x] **T2.3 Data card.** AC: `docs/DATA_CARD.md` with counts, sources, licences, provenance counts.
- [~] **T2.4 Few-shot baselines.** Few-shot rows for the T1.3 baselines, examples drawn from T2.1 `train` through `TrainingExample` (snippets must be trainable too, ADR-0005: KB v1). AC: rows added with CIs; few-shot hash recorded. Split:
  - [x] **T2.4a Example selection, CLI flag and notebook.** `data/few_shot.py`, `configs/few_shot.yaml`, `--few-shots`. AC: only `TrainingExample`s; hash pinned (tests).
  - [ ] **T2.4b Kaggle run (human) and the table rows.** The frontier few-shot row needs T1.3d2.

## M3: Fine-tuning (week 4)
- [ ] **T3.1 SFT formatting** (chat template + JSON target). Takes only `TrainingExample`; any few-shots must be `TrainingExample`s too; decide where prompt rendering lives (T0.3c plan D5). AC: round-trip test.
- [ ] **T3.2 QLoRA training script** (Unsloth/TRL, config-driven). AC: 20-step smoke run on CPU-tiny model in CI is skipped; on Colab, logs to tracker.
- [ ] **T3.3 Student eval.** AC: student row added to the comparison table with CIs; paired bootstrap of the difference over (gold, pred_A, pred_B) joined by id in one process, refusing runs with different KB fingerprints or dataset hashes.

## M4: Retrieval (week 5)
- [ ] **T4.1 BM25 + embedder + hybrid retriever.** AC: Recall@5/MRR on 100 pairs, split dev/test; queries written without reading doc text; gold ids labelled per query (ADR-0005). Retrievers expose the fingerprint of the KB they index; the harness checks it equals the run's.
- [ ] **T4.2 Retrieval in prompts.** AC: ablation with vs without retrieval.

## M5: Judge (week 6)
- [ ] **T5.1 Label 150 replies.** **T5.2 Binary judge + calibration.** AC: TPR/TNR on held-out labels.
- [ ] **T5.3 Grow frozen test set to 300-500.** Human-written `test_v1` (ADR-0006), 100 items double-labelled by people; supersedes `test_v0` as the headline set.

## M6: Ablations and stats (week 7)
- [ ] **T6.1 4B ablation**, optional DPO. **T6.2 Slices + significance tests.** AC: `RunReport` records the slicer version and per-slice metrics (language x code-mix cells with n; cells under 30 not read); lexicon recall checked on hand-tagged non-eval text first (ADR-0009).

## M7: Serving and cascade (week 8)
- [ ] **T7.1 Export** (merge LoRA → AWQ for vLLM, GGUF for llama.cpp).
- [ ] **T7.2 Cascade** with threshold chosen on dev; confidence from a real scorer (T1.3b's `ChatModel` confidence is a 1.0/0.0 validity placeholder: refuse to calibrate or threshold on it). **T7.3 FastAPI + Docker.**
- [ ] **T7.4 Latency/cost benchmark.** AC: p50/p95 (from runs with `resumed_items == 0`: resumed runs pool sessions), $/1k, Pareto chart.

## M8: MLOps (week 9)
- [ ] **T8.1 CI eval gate** blocks a deliberately bad PR. **T8.2 Request logging + drift dashboard.** **T8.3 HF Space demo.**

## M9: Ship (week 10)
- [ ] **T9.1 Model card, dataset card, eval report.** **T9.2 Blog post + demo video.** **T9.3 README polish.**
