# ADR-0007: Exact metric definitions for intent, entities, tool calls, validity and bootstrap CIs

- Status: accepted (decision delegated to Claude by the human, 2026-12-17)
- Date: 2026-12-18

## Context
EVAL_SPEC names the headline metrics in one line each but leaves open the cases that decide the
numbers. Every system, from a prompted base model to the cascade, is scored by the same code, and
CI gates compare those scores to thresholds. So the open cases must be settled once, before any
baseline exists:
- invalid outputs
- intents absent from a sample
- empty entity sets
- `None` tool args
- value formatting such as `#4521` vs `4521`
- how the CI is computed

## Options considered
1. Use scikit-learn and its defaults.
   - Pro: familiar.
   - Cons: it is a new runtime dependency of `evaluation`. Its defaults also warn and score 0 when
     both entity sets are empty, and it has no notion of an invalid prediction.
2. Pure Python with every edge case pinned here and tested by hand.
   - Pro: no dependency, and every number can be traced.
   - Con: we own the code (about 150 lines).

## Decision
Option 2. Inputs are `gold: Sequence[TriageOutput]` and `pred: Sequence[TriageOutput | None]` of
equal, non-zero length. `None` means the raw output did not validate as `TriageOutput`.

- **JSON validity**: the share of predictions that are not `None`.
- **Intent macro-F1**:
  - Per-intent F1 (zero division gives 0), averaged over the intents that appear in gold or in a
    valid prediction.
  - On a test set that covers all 33 intents, as `test_v0` does, this equals EVAL_SPEC's "over the
    intent enum". On smaller sets (golden, slices) it does not score intents nobody used as 0.
  - An invalid prediction counts as a miss for its gold intent, not as a class of its own.
- **Entity F1**:
  - Micro F1 over (item, key, normalised value) triples. Invalid predictions add no triples.
  - If no item has a gold or a predicted entity, F1 is 1.0.
- **Tool-call exact match**:
  - The prediction is valid, the tool names are equal, and the argument dicts are equal after
    normalisation.
  - An argument set to `None` counts as absent.
- **Normalisation** (one function, shared by entity F1 and tool EM):
  - all values: NFKC, casefold, collapse whitespace, then Unicode decimal digits (Devanagari `१२९९`)
    to ASCII; NFKC does not fold those
  - `order_id`, `transaction_id`: drop a leading `#`
  - `amount`: the one number in the value, without separators or a zero fraction
    (`₹1,299.00` → `1299`, `Rs. 1299.50` → `1299.5`, `₹ 1,29,999` → `129999`). A value with no
    number or with several (`1299 + 500 delivery`) keeps the common form, so a hedge can't match.
  - `phone_number`: digits only, keeping the last 10
  - `pincode`, `card_last4`: digits only
  - a phone, pincode or card value with no digits keeps the common form
  - all other values: only the common rule above
- **Bootstrap CI** (`bootstrap_ci` returns the point value and the interval):
  - Percentile bootstrap over items, with replacement.
  - Resample count and confidence level are parameters (EVAL_SPEC: 1,000 and 95%).
  - Seeded `random.Random`.
  - Percentiles use linear interpolation, numpy's default.
- Paired tests (paired bootstrap or McNemar, student vs frontier) are added in T3.3, when there are
  two systems to compare.

### Amendment (2026-12-18, T1.3a): what counts as a valid output
Prompted systems return raw text, so validity also depends on how that text is parsed
(`inference.parse.parse_output`). The answer must be exactly one JSON object:
- Prose around the object is tolerated.
- Everything up to the last `</think>` is reasoning and is ignored. A `<think>` that never closes
  makes the output invalid; with thinking mode on, so does a missing `</think>`.
- Code-fence markers at the start of a line are removed (text inside JSON strings is never
  altered). The rest of the answer text is then checked as a whole.
- The object starts at the first `{`. These are invalid:
  - any `[` before the object (a list wrapper; this also catches a citation such as `[doc-id]`
    in prose before the answer, which the prompt forbids)
  - a first `{` that doesn't start a valid object (a brace before the answer)
  - any `{` after the object (a second answer, i.e. a hedge, which includes a second fence)
  - a repeated key inside the object (`"intent"` twice is also a hedge)

A system can't raise its validity, F1 or tool EM by emitting several candidates.

## Consequences
- An invalid prediction costs intent and entity F1 a false negative only. A wrong valid answer
  costs a false negative plus a false positive, so a system that breaks its JSON when unsure can
  look better on F1 than one that guesses. This matches sklearn. Because of it, intent and entity
  F1 are never reported without JSON validity next to them (T1.2 harness, CI gate).
- Entity F1 on a slice or resample with no gold and no predicted entities is 1.0, which can lift
  intervals on entity-sparse slices; slice reports give the entity count with the score.
- Macro-F1 is not a mean, and with few items per intent its bootstrap distribution sits below the
  point estimate (on a test_v0-shaped run the interval was about 0.10 below and 0.05 above). The
  percentile interval is kept and that skew is reported; T1.2 decides whether macro-F1 also gets a
  BCa interval. Means (validity, tool EM) are not affected.

- Every reported number can be recomputed by hand from the item-level predictions.
- Changing any rule above changes reported numbers, so it needs a new ADR (CLAUDE.md).
- The CI gate thresholds in `configs/eval_gate.yaml` refer to these definitions.
