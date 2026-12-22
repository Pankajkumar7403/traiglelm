# ADR-0011: KB v1 docs are accepted by code and the open-weight teacher, never by a frontier model

- Status: accepted (decision delegated to Claude by the human, 2026-12-17)
- Date: 2026-12-22

## Context
ADR-0005 makes a text `frontier_draft` if a frontier model wrote, edited, labelled, judged or
selected any part of it. T2.1c2 had planned a review of the 50 KB v1 docs by Claude, which would
have made them untrainable. The human does not review.

## Decision
- A draft is accepted only by `data.kb_checks` and by a second call to the same open-weight teacher
  that compares the draft with the facts. No frontier model reads drafts to accept, reject, edit or
  regenerate them.
- Each doc records a recipe hash: the whole facts table, the source of the prompt and check modules,
  the teacher config and the reference docs. The writer only adds missing docs. If the recipe or any
  written doc changed or disappeared, it stops, and the whole set has to be written again. So no
  single doc can be resampled until it reads well, which would be selection.
- Inputs may be fixed from trial runs whose outputs are thrown away. Once the kept set is started,
  Claude does not change inputs because of what a kept doc says.
- A set is discarded only because it is incomplete or a code or config fault was found, never because
  of what its docs say. Logs name problem kinds and never quote drafts.
- When a draft repeats 8 or more words of a reference, those words are quoted back from the draft.
  The teacher learns that they match, but sees no other reference text.
- Teachers are an explicit list of (model, weights, licence, host) in `config`. This replaces name
  patterns, which accepted closed and frontier-distilled models.
- ADR-0005's "the generator raises on `frontier_draft` input" is met by the input type: the writer
  takes `DocFacts`, which holds no prose.

- Deleting a doc together with its record would make the writer sample it again. Nobody does that.
  The one exception is a doc with no record, left by a run killed between two writes: it was never
  accepted, so that file alone may be deleted.

## Consequences
- Errors neither the code nor the teacher notices (for example swapped amounts) can stay in v1.
  The data card says so.
- Periods in words ("a week") are left to the teacher's check.
- A person may later review, edit or remove docs once the set is complete. The writer then refuses
  that directory, so it can't undo their work.
