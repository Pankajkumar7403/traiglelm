# Data spec

## Sources and licences
| Source | Use | Licence / note |
|---|---|---|
| Bitext customer-support (27 intents) | Intent taxonomy seed | CDLA-Sharing-1.0: derivatives share-alike, attribution |
| Amazon MASSIVE hi-IN | Hindi/code-mix style seeds | CC BY 4.0: attribution |
| Hinglish-TOP (Google Research) | Code-mix style seeds | Check repo LICENSE before release |
| Synthetic (open-weight teacher, ADR-0002) | Training data | Teacher licence must allow training on outputs |
| Hand-written human set | **Test only** | Yours; frozen in `data/eval/frozen/` |

## Splits
- Split by **template/seed source**, not by row, so near-duplicates can't cross splits.
- `train` / `dev` (synthetic + some human) / `test_frozen` (human only, 300-500 examples).
- Double-label 100 test examples; report inter-annotator agreement.

## Leakage checks (part of `make eval-smoke`)
- MinHash Jaccard >= 0.8 between any train item and any frozen test item → fail.
- The teacher generation pipeline must never read `data/eval/frozen/`.
- Few-shot examples come only from `train`.

## Record format
JSONL, one `EvalRecord` per line (see `triagelm.schemas`). `provenance` is required and one-way: a
record is `frontier_draft` if a frontier model wrote, edited, labelled or selected any part of it;
human editing never makes it more trainable (ADR-0005). `source` is a free-text origin tag.
Training code takes only `TrainingExample`, which refuses non-`train` splits and non-trainable
record or context provenance (ADR-0005).

## Policy KB
Loaded by `triagelm.retrieval.kb.load_kb(kb_dir)` into `PolicySnippet`s (one per doc, text =
title, blank line, body), sorted by id. Any rule break raises `KBError` naming the file.
- Layout: `data/kb/<domain>/<id>.md`; `domain` is one of `orders`, `payments`, `telecom`,
  `account`, `general`. Every `.md` file under `data/kb/` must be a policy doc.
- Front matter (YAML between `---` lines), exactly these keys:
  `id` (lower kebab-case, equals the file name), `title`, `intents` (non-empty list of `Intent`
  values), `effective_date` (`YYYY-MM-DD`), `provenance` (`human`, `open_weight` or
  `frontier_draft`, ADR-0005). `domain` and `body` come from the folder and the text.
- Title: one non-blank line. Body: plain policy text, 50-200 words, UTF-8 (BOM allowed);
  text is NFC-normalised on load. Fictional companies only; no real brands or customer data.
- Files use a lowercase `.md` extension; symlinks and duplicate YAML keys are rejected.
- Ids are unique across all domains.
- Premise: one fictional, unnamed super-app (marketplace, payments, wallet, pay later, telecom) in
  a "we" voice. Cards "issued by us" are its own; other banks' cards are handled by those banks.
- Authorship: KB v0 (50 docs) is Claude-drafted, `provenance: frontier_draft`. It may be used for
  inference, baselines, retrieval experiments and demos; it is never read by data generation or
  training (ADR-0002, ADR-0005). In T2.1 the open-weight teacher writes KB v1 from a structured
  facts table, not from v0 prose.

## Versioning
Every dataset build writes `data/processed/<name>/MANIFEST.json`: git SHA, config hash,
source counts, filter stats, dedupe stats, created_at.
