# Data spec

## Sources and licences
| Source | Use | Licence / note |
|---|---|---|
| Bitext customer-support (27 intents) | Intent taxonomy seed | CDLA-Sharing-1.0: derivatives share-alike, attribution |
| Amazon MASSIVE hi-IN | Hindi/code-mix style seeds | CC BY 4.0: attribution |
| Hinglish-TOP (Google Research) | Code-mix style seeds | Check repo LICENSE before release |
| Synthetic (open-weight teacher, ADR-0002) | Training data | Teacher licence must allow training on outputs |
| Hand-written human set (`test_v1`+) | **Test only** | Yours; frozen in `data/eval/frozen/` |
| Claude-drafted set `test_v0` | **Test only** (interim, ADR-0006) | `frontier_draft`; reported as synthetic |

The first three were candidates for seeds; `triage_v1` uses none of them. Its data card: docs/DATA_CARD.md.

## Splits
- Split by **template/seed source** (the scenario, `group_id`), not by row, so near-duplicates can't
  cross splits. `dev` gets 15% of each intent's scenarios (ADR-0014).
- `train` / `dev` (synthetic + some human) / `test_frozen` (human only, 300-500 examples).
  Exception (ADR-0006): `test_v0` is 150 Claude-drafted items, cross-labelled by a second model
  annotator, until a human-written `test_v1` exists.
- Double-label 100 test examples; report inter-annotator agreement (for `test_v0`: model-to-model
  agreement, `data/eval/candidates/test_v0.adjudication.md`, never presented as human).

## Leakage checks (part of `make eval-smoke`, ADR-0014)
- No train or dev item may have a frozen id or text, a Jaccard similarity >= 0.8 (exact, character
  5-grams) to a frozen or golden message, or 8 words in a row, in message or reply, in common with any
  `frontier_draft` text (ADR-0014 lists them). `triagelm.data.build` drops such items; the tests fail if one gets through.
- The teacher generation pipeline must never read `data/eval/frozen/`, `data/eval/candidates/`
  (drafts and copies of test sets) or `reports/` (eval runs hold copies of gold labels and, later,
  frontier outputs).
- Few-shot examples come only from `train`.

## Record format
JSONL, one `EvalRecord` per line (see `triagelm.schemas`). `provenance` is required and one-way: a
record is `frontier_draft` if a frontier model wrote, edited, labelled or selected any part of it;
human editing never makes it more trainable (ADR-0005). `source` is a free-text origin tag.
Training code takes only `TrainingExample`, which refuses non-`train` splits and non-trainable
record or context provenance (ADR-0005).

## Freezing a test set
`triagelm.data.test_set.load_records` is the strict loader for any labelled JSONL set. It errors
on blank lines, invalid records and duplicate ids, naming the file and line.
A test set enters `data/eval/frozen/` only through promotion, which **the human runs** (CLAUDE.md):
`uv run python -m triagelm.data.test_set promote <candidates.jsonl> --name test_vN`.
The command asks the human to type the name back and refuses without a terminal. That only
stops accidental runs; the rule that Claude never writes to `frozen/` is what keeps it out. Promotion does the following:
- requires every record to be `split: test_frozen`, with no duplicate texts;
- writes canonical JSON lines plus `test_vN.manifest.json` (sha256, record count, source file,
  counts by provenance and language, number of intents);
- refuses to overwrite: frozen sets are write-once, and a new version gets a new name;
- logs the SHA-256 that eval runs record.

Agreement between two annotators is measured per categorical field (intent, urgency, language,
tool) with `triagelm.data.agreement.cohen_kappa`; entities and tool args use exact match.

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

The facts table is `data/kb_facts/<domain>.yaml` (`triagelm.data.kb_facts`): per doc, the id,
intents, effective date, a topic slug and facts that are quantities, flags or slugs of at most
6 words. A test keeps its ids, metadata and numbers equal to v0.

KB v1 is written to `data/kb_v1/` by `python -m triagelm.data.generation.kb_writer` with the teacher
in `configs/teacher.yaml`. Its `MANIFEST.json` records, per doc, the file and recipe hashes, the
teacher model, weights, licence, decoding, commit, drafts and token counts. v1 has 49 docs: every
draft of `card-declined` failed the checks, so it is left out. v1 therefore says nothing about why
card payments are declined; don't assume v0 and v1 cover the same topics (T4.1).

## Training scenarios
`data/scenarios.json` (T2.1d2, ADR-0012) is written by
`python -m triagelm.data.generation.scenario_writer`: one job per intent and per escalation reason,
each with the scenarios it kept, their hash, and the same teacher, recipe and token record as a KB v1
doc. Load it with `load_scenario_set`, which refuses edited scenarios. A scenario's `id` is the split
group of every message made from it. The kept set has 228 scenarios: the `other` job kept none (the
blind label accepted no proposal). The human wrote five for it instead: `data/scenarios_human.json`
(provenance `human`, ADR-0012), read with `load_human_scenarios`. Their ids start `other-human-`.

## Generated messages
`data/messages.json` (T2.1d4) holds 566 messages of 660 planned, written by qwen-3.8-27b through
`python -m triagelm.data.generation.message_writer`:
one record per batch of planned messages, with the messages it kept, the planned ids it is missing,
how often each kind of problem was refused per intent, and the same teacher, recipe and token record
as above. Load it with `load_message_set`, which refuses edited messages. A `GeneratedMessage`
(`triagelm.data.messages`) is a message, its `TriageOutput` label, its `group_id` (the scenario) and the KB
docs its reply was written from. It has no split yet: see "Dataset `triage_v1`".

The 94 missing ones failed every attempt, so the kept set leans towards messages that the teacher
labels easily and whose reply passed. Hindi lost most, often because the teacher left Devanagari: 87
of 127 planned were kept (69%), against 312 of 348 Hinglish and 167 of 185 English (90% each).
`damaged_item` has only 6 (the blind label kept reading another urgency); every other intent has 11
to 20. `test_message_content.py` checks the committed set.

## Dataset `triage_v1`
`python -m triagelm.data.build` turns the messages into `EvalRecord`s (`source: teacher_v1`, provenance
`open_weight`) in `data/processed/triage_v1/{train,dev}.jsonl`: 476 train records from 193 scenarios and
84 dev records from 33. Six of 566 messages were dropped for sharing 8 words with a frontier-drafted
text, none as a repeat. Every intent is in both splits, but `dev` has only 1 to 4 records per intent, so
it is only good for rough overall comparisons (ADR-0014). `test_dataset_content.py` rebuilds the set and pins the hash of both files.

## Versioning
Every dataset build writes `data/processed/<name>/MANIFEST.json`: git SHA, config, input hashes, the
dropped ids with reasons, and per split the file hash, groups and counts, teacher weights, created_at. Changing a rule,
the seed or an input needs a new name.
