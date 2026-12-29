# ADR-0014: How the training set is checked for leakage and split

- Status: accepted (decision delegated to Claude by the human, 2026-12-17)
- Date: 2026-12-29

## Context
T2.2 turns the generated messages into `train` and `dev`. DATA_SPEC asks for a split by template, a
MinHash check against the frozen set and, since ADR-0005, a check against all `frontier_draft` text.
The rules were fixed after looking at counts of overlaps, not at any text, and before any model was
trained. Those counts: the closest message to a frozen one scores 0.29; no two messages of the set reach
0.6; of 566 replies, 103 share 5 words in a row with a frozen reply, 46 share 6 and 2 share 8.

## Options considered
1. MinHash (`datasketch`): scales to millions of rows, but only estimates the Jaccard similarity, and
   needs a new test dependency.
2. Exact Jaccard: compares every pair. With 566 messages and 150 frozen ones that is under a second.

## Decision
Exact Jaccard, with the 0.8 limit of `configs/eval_gate.yaml` unchanged. It is the number MinHash estimates.
- **Comparison form**: NFC, case-folded, letters, marks and digits only, every number made `0`. So two
  messages that differ only in an order number count as copies, in either script.
- **Similarity** is over character 5-grams, because short messages with free spelling share few word n-grams.
- **Dropped as leakage**: a frozen id; the same text as a frozen message; similarity of 0.8 or more to a
  frozen or golden message; or a message or reply that shares 8 words in a row (the length ADR-0005 set for the
  KB) with any `frontier_draft` text: KB v0, the frozen sets and the golden fixture with their replies, the
  drafts and annotation records in `data/eval/candidates/`, and `docs/TAXONOMY.md`.
- **Not compared**: `data/kb_facts/`. Claude extracted it, but it holds quantities, flags and slugs that
  ADR-0005 allows as the teacher's input, so replies are meant to repeat it (two do, over 8 words).
- **Dropped as a repeat**: similarity of 0.8 or more to an earlier message of the set.
- **Split** by scenario (`group_id`), within each intent: a seeded draw of 15% of its scenarios, at least
  one, goes to `dev` and the rest to `train`. An intent with one scenario has none in `dev`.
- The builder reads the frozen set only to compare. It is not part of generation, which still may not
  (import contract).

## Consequences
- `dev` has every intent but about one scenario each: 84 records from 33 scenarios, 16 of them Hindi. It
  can show that training works and rule out much worse settings on overall scores. It can't tell apart
  checkpoints within about 10 points, its macro-F1 over 33 intents is mostly noise, and it is too small
  to set a cascade threshold. It is never read per intent or used for a headline claim.
- `dev` comes from the same teacher as `train`, so its scores are optimistic about real messages.
- Replies follow the same policy docs, so 45 of the 84 dev replies share 8 words in a row with a train
  reply (no dev message does). Reply scores on `dev` are optimistic for that reason too.
- Not caught: paraphrases below these limits, and the same message in the other script.
- Changing a rule, the seed or the share makes a new dataset name.
- A set too large for all pairs needs MinHash again, and a new decision.
