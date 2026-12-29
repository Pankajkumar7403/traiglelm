# Data card: `triage_v1`

Customer-support messages in Hinglish, English and Hindi, each with a triage label: intent, entities,
urgency, language, next tool call and a reply. It is meant for training and tuning the TriageLM student model.
**All of it is synthetic.** No real customer wrote any message, and no person has reviewed the set.

## Contents
| Split | Records | Scenarios | Hinglish | English | Hindi | High | Medium | Low |
|---|---|---|---|---|---|---|---|---|
| train | 476 | 193 | 269 | 136 | 71 | 94 | 174 | 208 |
| dev | 84 | 33 | 42 | 26 | 16 | 17 | 26 | 41 |

- Format: JSONL, one `EvalRecord` per line (docs/DATA_SPEC.md). All 560 records have provenance `open_weight`.
- A scenario is a one-line situation; its messages are all in one split.
- Test sets are separate. Today there is one, the interim `test_v0`, which Claude drafted; a human-written one is planned.
- Identifiers (order ids, phone numbers, card digits) are random draws, not taken from anyone. A random
  phone number can still exist by chance.

<details><summary>Records per intent</summary>

| Intent | train | dev |
|---|---|---|
| bill_query | 14 | 1 |
| cancel_order | 15 | 3 |
| card_blocked | 16 | 2 |
| cashback_missing | 12 | 3 |
| change_delivery_address | 18 | 1 |
| close_account | 12 | 3 |
| complaint | 14 | 2 |
| damaged_item | 4 | 2 |
| data_balance | 16 | 4 |
| delivery_delayed | 15 | 3 |
| double_charged | 14 | 3 |
| emi_query | 15 | 2 |
| exchange_request | 14 | 2 |
| feedback | 14 | 4 |
| kyc_issue | 16 | 3 |
| login_issue | 15 | 2 |
| missing_item | 13 | 2 |
| network_issue | 17 | 3 |
| order_status | 17 | 3 |
| other | 14 | 4 |
| otp_not_received | 15 | 3 |
| payment_failed | 15 | 3 |
| plan_change | 15 | 2 |
| policy_query | 14 | 3 |
| recharge_not_credited | 10 | 1 |
| refund_status | 13 | 2 |
| request_human | 15 | 3 |
| return_request | 17 | 2 |
| sim_issue | 16 | 2 |
| unauthorized_transaction | 17 | 2 |
| update_account_details | 16 | 3 |
| wallet_issue | 14 | 3 |
| wrong_item | 14 | 3 |

</details>

## How it was made
1. Code plans each message: scenario, language, tone, length, typos and identifiers, from a fixed seed.
2. The teacher, `Qwen/Qwen3.8-27B` on Cerebras, had already proposed the scenarios and their labels. It writes the
   message and a reply based on policy documents. It wrote those too, from a table of facts that Claude had extracted
   from its own first drafts. The 18 `other` messages have no policy document behind their reply.
3. Code checks each message. Then the teacher labels it again without seeing the plan, and the label must
   match. It also checks each reply against the policies.
4. Of 660 planned messages, 566 passed within four attempts. Six more were dropped because they shared 8
   words in a row with text drafted by Claude ([ADR-0014](adr/0014-dataset-v1-build.md)).

The commands, prompts, seeds and hashes are in the repository; `python -m triagelm.data.build` rebuilds both files.

## Sources and licences
| Source | Part in this dataset | Licence |
|---|---|---|
| `Qwen/Qwen3.8-27B` | Wrote the policies, the messages, the replies and all scenarios but five | Apache-2.0 |
| The project owner | Wrote five situations for the intent `other`; 18 messages are based on them | Own work, see below |
| Claude (Anthropic) | Wrote the code, prompts, label definitions and policy facts. It chose no message, but see below | Not included as text, except for fixed spellings |

- No text from Bitext, MASSIVE or Hinglish-TOP, or from any other public dataset, is included.
- No message or reply was written, labelled or chosen by an OpenAI, Anthropic or Google model
  ([ADR-0002](adr/0002-teacher-and-licensing.md), [ADR-0005](adr/0005-kb-provenance.md)). Claude's part still shapes the data, and [ADR-0012](adr/0012-teacher-labels.md) explains where the line was drawn:
  - Small fixed spellings from Claude's code appear word for word: ways to write an amount, `+91`, names of payment
    methods.
  - For `other`, Claude suggested one label rule (low urgency, no tool) and the owner agreed.
  - Before writing the `other` situations, the owner had seen Claude's description of what they should look like and
    had first sent six AI-written ones. Those were not used, but some of the five share their themes. A
    sixth was left out because a remark by Claude had led to its replacement.
- The dataset is licensed under [CC BY 4.0](../data/LICENSE): credit "TriageLM by Pankaj Kumar".

## Known gaps
- **One model did everything.** The teacher wrote, labelled and checked, so mistakes it makes consistently are
  still in the labels, replies and policies. Nobody has measured the label error rate.
- **Easy cases are over-represented.** The 94 messages that failed every attempt are missing. Hindi lost most:
  87 of 127 planned were kept, against 90% of Hinglish and English.
- **Thin topics.** `damaged_item` has 6 records in all. No policy document explains why a card
  payment is declined. `other` rests on five situations by one person, one of them in `dev`.
- **Not real language.** Spelling, slang and tone are what the teacher thinks customers write.
  Tone and spelling were asked for but not checked. Results on this set say little about real messages.
- **Unlabelled details.** Code doesn't notice an amount spelled in words or given without a currency, or a brand name
  in Devanagari. Only the teacher's own check could, so some may be left in.
- **`dev` is small.** It shows whether training works. It can't separate checkpoints within about 10 points, its
  macro-F1 is mostly noise, it says nothing about one intent, and it is too small to set a cascade threshold. 45
  of its 84 replies share 8 words in a row with a `train` reply ([ADR-0014](adr/0014-dataset-v1-build.md)).
- **Overlap with `test_v0`.** Some label rules came from reviewing it, and common support situations will be
  in both, which the leakage check can't see. Results on `test_v0` are therefore optimistic ([ADR-0012](adr/0012-teacher-labels.md), [ADR-0013](adr/0013-urgency-rules.md)).
- The policies describe a fictional company. Its rules and time limits are invented.

## Use
For training and tuning support-triage models in this project. Not for measuring quality on real
customers, and not as a source of policy or legal facts.
