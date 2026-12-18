# ADR-0006: Test set v0 is Claude-drafted and agent cross-labelled; a human-written set supersedes it

- Status: accepted (decision delegated to Claude by the human, 2026-12-17)
- Date: 2026-12-17

## Context
The PRD, DATA_SPEC and ROADMAP call the frozen test set "human", "hand-written" and "human only".
That set is the PRD's main defence against synthetic-data bias ("lead with the human test set").
The human delegated T0.4 rather than write 150 messages. Nobody has labelled any data yet.
M1 (metrics, harness, baselines) needs some frozen set to run on.

## Options considered
1. Wait for the human to write the set. This is honest, but it blocks M1, and the human has
   delegated the work.
2. Claude drafts and labels the set and calls it the human test set. Rejected: an overclaim that
   anyone reading the git history can catch.
3. Claude drafts `test_v0`, an independent agent labels it blind, disagreements are adjudicated
   and logged, and the set is named and reported for what it is. A human-written `test_v1`
   supersedes it as the headline set when one exists.

## Decision
Option 3.
- `test_v0` has 150 messages covering all 33 intents (3-6 each; `policy_query` 12 after
  adjudication): 57 Roman Hinglish, 60 English and 33 Devanagari Hindi. Every record is `provenance: frontier_draft` and `source: claude_drafted`,
  so it can never be trained on (ADR-0005).
- Second annotation: a separate agent labels the set blind (intent, urgency, language, tool, tool
  args, entities). It sees only the ids and texts, `docs/TAXONOMY.md` and the schema value sets,
  never the draft labels. Cohen's kappa is computed per field. The drafter (annotator A) resolves
  each disagreement against TAXONOMY.md and logs it in `data/eval/candidates/test_v0.adjudication.md`.
  A adjudicating its own labels is a conflict of interest; the log states it and counts who won.
  If a disagreement shows the taxonomy is ambiguous, TAXONOMY.md is clarified in the same commit.
- Result: two rounds, both annotators' raw labels committed, figures recomputed by a test.
  - Round 1 kappa: intent 0.98, urgency 0.91, language 0.99, tool 0.99; entities matched exactly
    on 92% of items; 22 items adjudicated.
  - Review then found 27 messages copying TAXONOMY.md examples. They and the examples were
    rewritten, a test now blocks such overlap, and a fresh blind agent labelled round 2.
  - Round 2 kappa: intent 1.00, urgency 0.93, language 1.00, tool 0.96; entities 98%; 14 items
    adjudicated.
  - Agreement this high between two instances of one model family is expected and is weak
    evidence of label quality.
- Reporting: results on `test_v0` are labelled "synthetic test set v0 (Claude-drafted,
  model cross-labelled)". The agreement score is model-to-model agreement, not human
  inter-annotator agreement, and is never presented as the latter.
- The human runs the promotion into `data/eval/frozen/` (CLAUDE.md hard rule; T0.4a tooling).

## Consequences
- Self-preference risk: messages written by Claude may favour Claude. The frontier baseline (T1.3)
  and the LLM judge (T5) should come from a different vendor, and the model used is reported.
- The headline success claims in the PRD ("frozen human test set") wait for `test_v1`. Until then
  the README and reports must not use the word "human" for this set.
- Spec wording changes: ROADMAP T0.4 and DATA_SPEC "Splits" now describe v0 honestly and keep
  the human-only rule for `test_v1`. The PRD keeps its target and gains a note pointing here.
- Prompt fitting: TAXONOMY rules 6-7 and the urgency notes came from disagreements on this set. A
  zero- or few-shot prompt built from TAXONOMY.md is partly fitted to `test_v0`; reports that use
  such a prompt say so, and `test_v1` is the clean check.
- Limitations: short messages, no `order_context`, few multi-ask items, and 3 items for several
  intents, so macro-F1 and slice confidence intervals are wide. EVAL_SPEC slice tags (script,
  code-mix, typos) come from a sidecar file in T1.4. Amended 2026-12-18: ADR-0009 computes script
  and code-mix from the text instead (no sidecar), and typo rate moves to `test_v1` annotation.
- Follow-up (T5.3 or earlier, if the human or volunteers can help): a human-written `test_v1`,
  100 of it double-labelled by people, with human inter-annotator agreement reported as
  DATA_SPEC requires.
