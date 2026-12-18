# test_v0 adjudication log (ADR-0006)

- **Annotator A** is the drafting session (Claude). It wrote the messages and their labels, and it
  also adjudicated. That is a conflict of interest, recorded here so readers can weigh it. The
  per-field outcomes below show where A's label lost.
- **Annotator B** is a separate Claude agent, run fresh for each round. Each round it saw only:
  - the message ids and texts
  - `docs/TAXONOMY.md` as it stood at that round
  - the value sets and the allowed-tools map in `src/triagelm/schemas/` (`taxonomy.py`, `tools.py`)

  It never saw A's labels. B labelled intent, urgency, language, tool, tool args and entities.
- B labelled with TAXONOMY.md open, so its agreement with A partly reflects the guide's wording.

**This is model-to-model agreement between two instances of the same model family, not human
inter-annotator agreement.** It finds unclear guidelines and careless labels. It does not show that
people would choose the same labels.

## Files (all reproducible)
| File | What it holds |
|---|---|
| `test_v0.round1.labels_a.jsonl`, `test_v0.round1.labels_b.jsonl` | Round 1: A's draft labels and B's blind labels, before any adjudication |
| `test_v0.round2.labels_a.jsonl`, `test_v0.round2.labels_b.jsonl` | Round 2: A's labels after the round-1 fixes, and a new blind B on the rewritten texts |
| `test_v0.annotator_b_prompts.md` | The exact instructions B received in each round |
| `test_v0.agreement.json` | The figures below. `tests/unit/test_test_set_content.py` recomputes every one of them from the label files (kappa with `triagelm.data.agreement.cohen_kappa`) |

Entities and tool args are compared by exact match after the values are trimmed and case-folded.

## Agreement before each round's adjudication (n = 150)
| Field | Round 1: raw / kappa | Round 2: raw / kappa |
|---|---|---|
| intent | 0.980 / 0.979 | 1.000 / 1.000 |
| urgency | 0.940 / 0.906 | 0.953 / 0.926 |
| language | 0.993 / 0.990 | 1.000 / 1.000 |
| tool | 0.993 / 0.992 | 0.967 / 0.958 |
| tool args (exact) | 1.000 | 0.993 |
| entities (exact) | 0.920 | 0.980 |

Round 1 found 22 differing items; round 2 found 14.

Round 2 is not a clean replication of round 1:
- its texts were rewritten (see below)
- its guide had gained the round-1 rules

Read it as a check that the fixes hold, not as independent evidence.

## Round 1 decisions
Each decision cites the TAXONOMY.md rule it follows. Where the guide was ambiguous, A added a rule
and applied it. On three items (marked *) A changed a label that both annotators had agreed on in
this round; six more such changes came between rounds (see below), nine in all.

| Ids | Field | A | B | Final | Reason |
|---|---|---|---|---|---|
| t0-018, t0-021, t0-025 | intent | return/exchange_request | policy_query | policy_query | New rule 6: a general "how does it work" question about no problem of the customer's own |
| t0-079*, t0-083*, t0-128* | intent | cashback_missing, wallet_issue, close_account | same as A | policy_query | Rule 6, applied consistently |
| t0-028, t0-029, t0-030 | urgency | high | medium | medium | Urgency note: a refund is high only when the customer says it is late |
| t0-064, t0-065, t0-066 | urgency | high | medium | medium | Urgency note: a blocked card with no fraud and no lost money is medium |
| t0-082 | urgency | high | medium | medium | Urgency note: a failed transfer with no debit mentioned |
| t0-104 | urgency | medium | high | high | Rubric "service fully down": the new SIM has no service |
| t0-132 | urgency | low | medium | low | Urgency note: a policy question prompted by a suspicious call, with no loss reported |
| t0-148 | language | hinglish | en | en | Language note: no Hindi words. Reply changed to English (rule 5) |
| t0-107 | tool | none | check_service_status | none | New rule 7: the policy alone answers it (SMS is paused for 24 h after a replacement) |
| t0-039 | entities | {} | product_name=bottle | product_name=bottle | Rule 4: extract every identifier present |
| t0-064..067, t0-076, t0-080..084, t0-128 | entities | payment_method set | omitted | payment_method kept | Entity convention, written by A after seeing the disagreement: record the instrument the message names |

Outcome counts:
- B won intent 3 of 3, urgency 8 of 9, language 1 of 1, and t0-039.
- A won t0-107, t0-132 and the 11 payment_method items.

## Changes between rounds (from the review of round 1)
**Leakage.** The review found 27 messages that contained a TAXONOMY.md intent example almost word for word, and two were
near copies of the golden fixture. Fixes:
- The TAXONOMY examples and the golden fixture texts were replaced.
- t0-068 still shares "kyc 5 din se" with the removed example "KYC 5 din se pending hai". It was
  rewritten but kept that phrase; the example is gone from TAXONOMY.md, so nothing a prompt or
  generator can read contains it. Round 2 labelled this wording, so it was not changed again.
- 30 messages were rewritten (26 for leakage; t0-070, 100, 102 and 134 to fix a label or a reply),
  with more typos, mixed script and informal phrasing.
- `tests/unit/test_test_set_content.py` now fails if any message shares a 4-word sequence with a
  TAXONOMY example or a golden fixture message.

**Rules applied to items they had missed.** In round 1 both annotators had agreed on every one of
these labels; A changed them by applying its own new rules. On t0-019 and t0-047 both blind B runs
chose `get_order_status`, and A's rule 7 overrode them twice.
- t0-019 and t0-047: tool changed to `none` (rule 7)
- t0-070: reworded as the customer's own case
- t0-073, t0-074, t0-075: `payment_method=emi` added
- t0-106: urgency changed to `high`
- The refund urgency note now covers repeat contact, which explains t0-031.

**Replies fixed to match the KB:** t0-020, 021, 057, 068, 100, 102, 133, 134; after round 2, t0-019
(damage within 48 h, defects within 7 days) and t0-086 (the congestion check needs two slow days).

**After round 2:** following the final review, conventions were added to TAXONOMY.md. Neither
changed a label, because both annotators already followed them:
- `date` only for explicit calendar dates; relative times are not entities.
- `product_name` is never a category, which is why t0-129 records no "electronics".

Three TAXONOMY examples that translated test items (t0-042, t0-110, t0-141/142) were replaced. The
PRD example's order id was changed so it no longer matches t0-007 and t0-026.

## Round 2 decisions
| Ids | Field | A | B | Final | Reason |
|---|---|---|---|---|---|
| t0-004 | urgency | low | medium | medium | New urgency note: "not shipped yet" plus an empty tracking page is degraded |
| t0-122 | urgency | low | medium | medium | New urgency note: a lost registered number puts account access at risk |
| t0-017, 019, 022, 024, 123 | urgency | low | medium | low | New urgency note: a routine request with no delay, deadline or money at risk is low |
| t0-041, t0-044 | entities | missing part | ordered product | ordered product | New entity convention: product_name is the product ordered |
| t0-076 | entities | card | emi | emi | payment_method convention: an EMI conversion names EMI |
| t0-019, t0-047 | tool | none | get_order_status | none | Rule 7: the KB answers it (change-of-mind appliance return; inter-city address change) |
| t0-023 | tool | get_order_status | none | get_order_status | Rule 7: whether this order can be exchanged depends on the order |
| t0-107 | tool | none | check_service_status | none | Rule 7, as in round 1 |
| t0-116 | tool | escalate_to_human (fraud) | none | escalate_to_human (fraud) | Repeated logins by someone else are a takeover attempt; fraud always escalates |

Outcome counts:
- B won 5 items (004, 122, 041, 044, 076).
- A won 9 (017, 019, 022, 023, 024, 047, 107, 116, 123).
- 8 of A's 9 wins rest on rule 7 or the new routine-request urgency note, both written by A. That
  is the main sign of bias in this log.

## Known limitations
- Messages are short (median about 9 words); none uses `order_context`; few have two asks.
- The EVAL_SPEC slices (script, code-mix bucket, typo rate) are not recorded per item. A sidecar
  file is planned (ROADMAP T1.4).
- Hindi has few high-urgency items, and several intents have only 3 items, so per-slice and
  macro-F1 confidence intervals will be wide.
- TAXONOMY rules 6-7 and the urgency notes came out of disagreements on this set. A prompt built
  from TAXONOMY.md is therefore partly fitted to `test_v0` (ADR-0006).
