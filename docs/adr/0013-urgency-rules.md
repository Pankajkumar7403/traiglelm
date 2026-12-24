# ADR-0013: The TAXONOMY urgency notes are product rules

- Status: accepted (the human's decision)
- Date: 2026-12-24

## Context
The seven urgency notes under the TAXONOMY table came from the `test_v0` adjudication, so ADR-0012
kept them from the teacher. Without them it labelled every blocked-card trial case `low`, where the
note says `medium`, and a human-written `test_v1` will be labelled by these notes.

## Decision
The notes are product rules, unchanged. They live in `schemas.URGENCY_RULES` (a test keeps them equal
to the TAXONOMY list) and go to the teacher when it proposes and labels situations.

## Consequences
- The rules name concrete cases, and they also go to the propose call, so they can shape which
  situations get written. All `test_v0` results of models trained on this data (intent, tool and
  entities too) are therefore optimistic by an unmeasured amount, urgency most of all. Headline claims
  wait for `test_v1`.
- The d3 blind message label gets the same rules, or it would disagree with the scenario labels.
- The baseline triage prompt (`inference/prompt.py`, `triage-v1`) still leaves them out, so urgency is
  not compared between prompted systems and the student. Changing that needs a new prompt version.
