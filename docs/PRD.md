# PRD: TriageLM

## Problem
Indian support teams (fintech, e-commerce, telecom) receive messages like
"refund abhi tak nahi aaya, order 6650, bahut late ho gaya". Agents must work out the intent,
entities, urgency and next action. Frontier APIs do this well but are costly at volume, add
latency, and send customer data abroad.

## Goal
A small, self-hostable model that matches most of a frontier model's triage quality on
Hinglish/English support messages, at a fraction of the cost and latency, with a cascade for
hard cases.

## Users
1. Support-ops engineer integrating the API.
2. Hiring manager/interviewer reading the repo (portfolio goal).

## In scope (v1)
- Input: one message (+ optional order context). Roman-script Hinglish, Devanagari Hindi, English.
- Output: `TriageOutput` JSON (see `src/triagelm/schemas/`): intent, entities, urgency, language, tool_call, reply.
- ~30-35 intents, 6-8 tools (e.g. `get_refund_status`, `escalate_to_human`).
- Policy KB of 40-80 short docs; retrieval feeds policy snippets to the model.
- Cascade: low confidence or invalid schema → frontier API.
- Serving: FastAPI + vLLM (GPU) or llama.cpp GGUF (CPU demo).
- Eval suite, LLM judge calibrated against human labels, CI regression gate.

## Out of scope (v1)
Voice, multi-turn conversations, real customer data, billing/auth/multi-tenant SaaS, a frontend beyond a demo page.

## Success metrics (fill in targets after week-2 baselines)
| Metric | Target |
|---|---|
| Tool-call exact match (frozen human test set) | >= ___% of frontier baseline |
| Intent macro-F1 | >= ___ |
| JSON validity | >= 99% after constrained decoding |
| p95 latency (T4, vLLM) | <= ___ ms |
| Cost per 1k requests (student + cascade) | <= ___% of frontier-only |

## Constraints
Free Colab/Kaggle T4, about $50-100 total budget, solo, 10 weeks at 15-20 hrs/week.

## Risks
Synthetic-data bias → lead with the human test set (interim `test_v0` is Claude-drafted, see
ADR-0006; human claims wait for `test_v1`). Leakage → MinHash checks in CI.
Licence issues → ADR-0002.
