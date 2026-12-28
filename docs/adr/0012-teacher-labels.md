# ADR-0012: The open-weight teacher proposes training situations and their labels

- Status: accepted (decision delegated to Claude by the human, 2026-12-17)
- Date: 2026-12-22

## Context
T2.1d first planned messages from a scenario file written by Claude, with intent, urgency, tool and
entity keys per situation. Those choices become the training target, so ADR-0005 ("labelled ... any
part of it") makes every such record `frontier_draft`. The audit also found that many situations
matched `test_v0`, which Claude drafted too. The file was discarded before any model call.

## Decision
- The teacher proposes each situation with its label parts (urgency, tool, escalation reason,
  instrument, entity keys, fitting product and plan names). It sees the taxonomy definitions and
  labelling rules, never a test set, the example messages in TAXONOMY (table or rules) or the discarded file.
- Acceptance is by code (valid label, distinct, instrument named consistently) and by a second,
  blind call to the same teacher. That call sees only the situation, and must give the same intent,
  urgency, tool, reason and instrument. Entity keys can't be read off a situation without identifiers,
  so they are compared exactly when each message is labelled blind instead. The number of proposals kept per job, the
  checks, prompts and retry limit are fixed and hashed before the run; the first that pass are kept.
  A job that yields fewer keeps what it has. No job is topped up or rerun alone: only whole sets are. No frontier model reads situations or messages
  to accept, reject, edit or relabel them.
- Code draws language, tone, length, typos and identifiers from seeded weights in
  `configs/message_plan.yaml`, and builds entities and tool args from what it drew.
- ADR-0011's rules on recipes, discarding sets and logs apply to scenarios and messages as well.

## Human situations for `other` (2026-12-28)
The teacher's `other` job kept nothing, so the human wrote situations, in
`data/scenarios_human.json`, with their spelling unchanged. Provenance is `human`.

- Labels: one rule for the whole class, not a per-record choice. `none` is the only tool `other`
  allows besides escalation, and nothing in such a message is urgent. Claude suggested the rule and
  the human agreed to it.
- Selection: Claude said one of the six read as a return request, and the human replaced it. That
  made Claude part of choosing a record, which ADR-0005 does not allow, so the replacement is left
  out. Five are used.
- Influence before writing: the human had seen Claude's description of the shape (with a library
  example that was not off-topic) and had first sent six AI-written situations. Those were not used,
  but some of the five share their themes.

## Interpretation of ADR-0005
ADR-0005 says "any part of it". This ADR reads that as text, labels and per-record choices. It does not
count instructions, checks and sampling code, without which no pipeline built with Claude could
produce trainable data. The human was told of this reading.

## Limits
- Claude wrote the taxonomy definitions (with short examples inside `ENTITY_CONVENTIONS`), the prompts,
  the checks and the sampling weights, and small fixed spellings in code (amount forms, `+91`,
  instrument names). They shape the data.
- Labelling rules 6-7 and the TAXONOMY urgency notes came from the test_v0 adjudication (ADR-0006).
  The teacher gets rules 6-7, because it can't label correctly without them, and since ADR-0013
  the urgency notes too. Results on `test_v0` keep that disclosure.
- Without the urgency notes the teacher can label urgency differently from TAXONOMY: in the first
  trial every blocked-card case was `low`, where the note says `medium`. Urgency has no headline metric
  but is a product output. The human then adopted the notes as product rules: ADR-0013.
- Claude drafted `test_v0` and saw an audit list of overlapping situations. So the prompts carry no
  example situations, topic lists or diversity hints beyond the cases named in rules 6-7 and the
  urgency rules (ADR-0013).
- Common support situations will still coincide with `test_v0`. MinHash can't see that. Headline
  claims wait for `test_v1`.
- The blind call sees situations in batches. Others are mixed in, but for the first jobs there are few,
  so agreement there is somewhat flattered.
- One model proposes and checks, so its systematic labelling errors survive. The data card says so.
