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

## Versioning
Every dataset build writes `data/processed/<name>/MANIFEST.json`: git SHA, config hash,
source counts, filter stats, dedupe stats, created_at.
