# ADR-0005: Track text provenance; frontier-drafted KB v0 never reaches training

- Status: accepted (decision delegated to Claude by the human, 2026-12-17)
- Date: 2026-12-17

## Context
The policy KB (T0.3) is needed now: prompted baselines (T1.3) and retrieval (T4) use it. Later,
KB content can reach training data two ways: as retrieved context in SFT prompts (T4.2), and through
policy-grounded `reply` targets written by the teacher (T2.1). ADR-0002 and CLAUDE.md forbid
frontier-model output (OpenAI/Anthropic/Gemini) in training data. No open-weight teacher pipeline
exists yet, and the human chose not to hand-write the KB.

## Options considered
1. Human writes the KB: licence-clean, but blocks M1 on hours of writing.
2. Wait for the open-weight teacher (T2.1): licence-clean, but blocks M1 on M2.
3. Claude drafts KB v0 now, labelled as such, used only where frontier text is allowed; before any
   generation step, an open-weight teacher writes KB v1 from a structured facts table, not from v0 prose.

## Decision
Option 3.
- `schemas.Provenance = Literal["human", "open_weight", "frontier_draft"]` records who produced a
  text, one-way: any frontier contribution makes it `frontier_draft` (see "Enforcement").
  `TRAINABLE_PROVENANCE = {"human", "open_weight"}`.
- `PolicySnippet.provenance` is required (no default) and every KB doc declares it. KB v0 (50 docs)
  is `frontier_draft`: allowed for inference, prompted baselines, retrieval experiments and demos;
  never read by data generation or training.
- KB v1 (T2.1, first step): Claude extracts each doc's facts into a structured table (numbers,
  windows, conditions, no prose); the open-weight teacher writes new prose from that table only.
  T2.1 adds a check that fails if any v1 doc shares an 8-word sequence with v0. v1 docs are `open_weight`.

## Enforcement (what is true today, and what is planned)
- Done (T0.3b): the field is required and typed; the loader rejects missing or unknown values; a
  content test pins every v0 doc as `frontier_draft`.
- Done (T0.3c): `TrainingExample` refuses non-`train` splits, non-trainable records and
  non-trainable context snippets; every contract re-validates on `model_copy(update=...)`;
  `EvalRecord.provenance` is required; import-linter contracts: `training` can't reach
  `retrieval`, `inference` or `routing`, even indirectly; `data` may import `retrieval`
  (docs/ARCHITECTURE.md updated) but not models.
- Limits: the gate trusts the `split` and `provenance` a record declares. It catches honest
  mislabelling, not deliberate relabelling: rebuilding or `model_copy`-ing a record with new
  values, `model_construct`, reading `data/eval/frozen/` or `data/kb/*.md` as raw files, or a
  training entry point that takes something other than `TrainingExample` all get around it.
  Leakage protection proper comes from T2.2: MinHash/n-gram checks of training data against the
  frozen set and all `frontier_draft` text, plus an id and text-hash denylist of frozen records.
- Provenance is one-way: a record is `frontier_draft` if a frontier model wrote, edited,
  paraphrased, labelled (intent, entities, urgency, tool) or selected any part of it (filtering,
  judging, DPO pairs). Human editing never makes a record more trainable.
- T2.1: the generator raises on any `frontier_draft` snippet; the v1-vs-v0 8-word overlap check.
- T2.2: leakage check extended to n-gram overlap of training data against all `frontier_draft` text.
- T1.2: every eval run logs a KB content fingerprint; paired comparisons require equal fingerprints.

## Consequences
- Policies describe one fictional, unnamed super-app (marketplace, payments, telecom) in a "we"
  voice. Some values are deliberately unusual (e.g. a 5 working day fraud-report window), so a
  model can't pass "grounded" checks from memorised real-world rules.
- The frontier baseline (T1.3) and the LLM judge (T5) should come from a different model family
  than the KB author (not Anthropic), and get the same retriever, k and KB fingerprint as the
  student, so the comparison isn't biased toward the author's phrasing.
- Retrieval eval (T4.1): queries are written without looking at the docs' text, gold doc ids are
  labelled per query (not taken from front-matter `intents`), the pairs are split dev/test, and
  v0 and v1 results are reported separately.
- `PolicySnippet` gained a required field, an interface change; its only constructor today is
  `retrieval.kb.load_kb`.
