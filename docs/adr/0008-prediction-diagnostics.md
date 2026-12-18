# ADR-0008: Prediction diagnostics on `TriagePrediction`

- Status: accepted
- Date: 2026-12-18

## Context
`TriagePrediction` carries the output, raw text, confidence, route and latency. The audits of T1.3a
and T1.3b showed this is not enough to read an eval run:
- An invalid output can't be traced to a cause. A cut-off, a refusal, a hedge and a schema slip
  all look like `output=None`, so a validity gap between the base model and the frontier can't be
  explained.
- Retries and backoff are invisible. Model latency leaves them out on purpose (T1.3b D5), so a
  rate-limited API looks faster than a user would see.
- Token usage is dropped, and the PRD's cost-per-1k metric needs it.

`TriagePrediction` is a `schemas` contract that serving and the cascade use too, so a change needs
a record.

## Options considered
1. Return diagnostics beside the prediction, from a second method on `ChatModel`. This keeps
   `TriagePrediction` small, but the `TriageModel` protocol has one method, and the harness would
   need to know which systems are remote.
2. Add optional fields to `TriagePrediction`. This is backward compatible: old predictions and
   in-process systems leave them unset. Every system reports through the same contract.

## Decision
Option 2. `TriagePrediction` gains:
- `invalid_reason: InvalidReason | None`, which must be None when `output` is set
- `call: CallDiagnostics | None`, set by remote systems only: `finish_reason`, `refusal`,
  `usage` (prompt and completion tokens), `attempts`, `wall_ms` (all attempts plus backoff), and
  the server-echoed `served_model` and `system_fingerprint`

`InvalidReason` is one of: `empty`, `cut_off`, `refusal`, `no_object`, `not_json`,
`duplicate_key`, `hedge`, `schema`.

## Consequences
- Reports can count invalid outputs by reason, and show wall-time percentiles and token totals
  beside model latency.
- Existing `predictions.jsonl` files and fakes still validate.
- The reason labels are diagnostics, not metrics: they never change a score (ADR-0007 still
  decides validity).
- Reason counts explain one system's failures; they are not comparable across systems. Only an
  API that sends a `refusal` field or `finish_reason: content_filter` can produce `refusal`;
  elsewhere a refusal shows up as `empty` or `no_object`, and a system without diagnostics counts
  as `unknown`. The counts are raw; the run's `n` gives the rate.
- Usage is best effort: a server that omits a token count yields `usage: None` for that call, and
  the run's token total is then None rather than a partial sum.
- Serving may log them; it must not return `refusal` or `served_model` to API callers without a
  separate decision.
