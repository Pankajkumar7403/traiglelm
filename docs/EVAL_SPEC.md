# Eval spec

## Systems compared (all implement `TriageModel`)
1. Base Qwen3 prompted (zero-shot, few-shot)
2. Base + retrieval
3. Frontier API, few-shot (baseline and ceiling)
4. Fine-tuned student, with and without retrieval
5. Student + cascade

## Metrics
Exact definitions, edge cases and normalisation: ADR-0007 (`src/triagelm/evaluation/`).

| Layer | Metric | Definition |
|---|---|---|
| Intent | macro-F1 | mean per-intent F1 over intents in gold or valid predictions (= the enum on a full-coverage set) |
| Entities | field-level F1 | micro F1 over (item, field, normalised value) triples |
| Tool call | exact match | valid output, same name, and arg dicts equal after dropping nulls and normalising |
| Format | JSON validity | output parses into `TriageOutput` |
| Retrieval | Recall@5, MRR | over 100 labelled policy-question pairs |
| Reply | judge pass rate | binary "policy-correct and grounded" judge |
| Efficiency | p50/p95 latency, tok/s, $ / 1k req | measured, not estimated |

## Statistics
- 95% bootstrap CIs (1,000 resamples) on every headline number.
- Paired bootstrap or McNemar for student vs frontier on the same items.
- Slices: script (Roman/Devanagari), code-mix bucket, typo rate, intent frequency.
  - Definitions: ADR-0009. Script and code-mix bucket are computed from the text
    (`evaluation/slices.py`, `configs/slices.yaml`; CMI with a frozen romanised-Hindi lexicon).
    Runs that report slices record the slicer version; the bucket is read within gold language.
  - Typo rate is an annotator tag on the human-written `test_v1` (romanised Hindi has no standard
    spelling to check against). Intent frequency uses `train` counts (after T2.1).

## LLM judge protocol
1. Hand-label 150 replies pass/fail (at least 30 labelled before writing the judge).
2. Split labels train/dev/test. Tune the judge prompt on train+dev only.
3. Report TPR and TNR on test, not raw agreement.
4. Freeze the judge prompt + model version. Changing them needs an ADR.

## CI gate
`make eval-smoke` runs on every PR: schema tests, metric unit tests, leakage check, and a
30-example golden set scored from recorded model outputs (no GPU, no API).
Thresholds live in `configs/eval_gate.yaml`. Lowering a threshold needs an ADR.
