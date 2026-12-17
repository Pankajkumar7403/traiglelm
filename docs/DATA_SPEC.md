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
JSONL, one `EvalRecord` per line (see `schemas.py`).

## Policy KB
Loaded by `triagelm.retrieval.kb.load_kb(kb_dir)` into `PolicySnippet`s (one per doc, text =
title, blank line, body), sorted by id. Any rule break raises `KBError` naming the file.
- Layout: `data/kb/<domain>/<id>.md`; `domain` is one of `orders`, `payments`, `telecom`,
  `account`, `general`. Every `.md` file under `data/kb/` must be a policy doc.
- Front matter (YAML between `---` lines), exactly these keys:
  `id` (lower kebab-case, equals the file name), `title`, `intents` (non-empty list of `Intent`
  values), `effective_date` (`YYYY-MM-DD`). `domain` and `body` come from the folder and the text.
- Title: one non-blank line. Body: plain policy text, 50-200 words, UTF-8 (BOM allowed);
  text is NFC-normalised on load. Fictional companies only; no real brands or customer data.
- Files use a lowercase `.md` extension; symlinks and duplicate YAML keys are rejected.
- Ids are unique across all domains.
- Authorship: KB text reaches training prompts once retrieval is used in SFT, so under ADR-0002 it
  must not be written by a frontier API (OpenAI/Anthropic/Gemini). See `docs/plans/T0.3-policy-kb.md` D1.

## Versioning
Every dataset build writes `data/processed/<name>/MANIFEST.json`: git SHA, config hash,
source counts, filter stats, dedupe stats, created_at.
