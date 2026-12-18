# ADR-0009: Slice definitions

- Status: accepted
- Date: 2026-12-18

## Context
EVAL_SPEC names four slices (script, code-mix bucket, typo rate, intent frequency) without
defining them. ADR-0006 said their tags would come from a sidecar file in T1.4. Defining a slice
decides which items a per-slice number is computed on, so the definitions need a record before
any run reports slices (CLAUDE.md: eval definitions change via ADR).

## Options considered
1. A hand-labelled sidecar per test set. Labels drift from the data when a set changes, and for
   `test_v0` they would be one more Claude judgement on a Claude-drafted set (ADR-0006).
2. Tags computed from the text with a versioned config. They are reproducible and need no
   storage next to `frozen/`. Code-mix needs a word list, and its coverage limits accuracy.
3. A language-ID model per token. Better accuracy, but it adds a dependency and a model download.

## Decision
Option 2, in `evaluation/slices.py` with `configs/slices.yaml`:
- **Script** comes from the Unicode letters after NFKC; digits, punctuation and emoji are ignored.
  The values are `roman`, `devanagari`, `mixed`, `other` (letters, but neither script) and `none`
  (no letters).
- **Code-mix bucket** uses the utterance-level Code-Mixing Index of Das and Gambäck (2014):
  CMI = 100 x (1 - max(w_i) / (n - u)), and 0 when n = u. It is not the 2016 variant with switch
  points.
  - Tokens are taken after NFKC and keep Devanagari vowel signs and ZWJ/ZWNJ inside.
  - A token is Hindi if it contains Devanagari, so English loanwords in Devanagari count as Hindi.
  - A token is also Hindi if it is a Roman word in the romanised-Hindi lexicon. Any other all-Latin
    word of 2+ letters counts as English. Numbers, ids and one-letter tokens are neutral.
  - The buckets are `mono` (CMI 0), `light` (0 < CMI < 30) and `heavy` (CMI >= 30).
- **The lexicon** (slices-v1, 206 words) was written from general knowledge of Hinglish, and
  English homographs were left out.
  - slices-v1 is frozen: its coverage was measured on the `test_v0` draft. Any later lexicon must
    be built from `train` or candidate data only, never from eval texts.
  - The slicer version is `<version>+<hash of algorithm id and config>`. A run that reports
    slices records it.
- **Typo rate is not computed.** Romanised Hindi has no standard spelling, so no dictionary can
  tell a typo from a variant. It becomes an annotator tag on the human-written `test_v1` (T5.3).
- **Intent frequency** is measured on `train` counts, after T2.1, and reported in T6.2.

## Consequences
- On the `test_v0` draft, the bucket mostly repeats the gold language: every `en` and `hi` item is
  `mono`, and all Hinglish items are `light` (9) or `heavy` (48). Slice reports therefore cross the
  bucket with gold language and give n per cell. Cells under 30 items are shown but not read.
- Lexicon coverage on Hinglish Roman tokens is 0.48. This is a coverage ratio, not recall: real
  English words are in the denominator too. Out-of-lexicon Hindi counts as English and pushes CMI
  toward 50, so heavy vs light partly measures lexicon gaps.
  - Before slice results are claimed (T6.2), check token-level recall and precision on a
    hand-tagged sample of non-eval text.
- No tags are stored, so a set change can't leave stale tags. `RunReport` gains the slicer version
  and per-slice metrics in T6.2.
