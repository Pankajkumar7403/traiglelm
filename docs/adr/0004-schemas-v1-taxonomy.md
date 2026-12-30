# ADR-0004: Schemas v1, closed taxonomies and typed tool calls

- Status: accepted
- Date: 2026-12-17

## Context
The starter `schemas.py` had 7 intents, free-form tool args (`dict[str, str]`) and free-form
snake_case entity keys. The PRD needs 30-35 intents and 6-8 tools, JSON validity >= 99% after
constrained decoding, and entity F1 that isn't inflated or deflated by naming drift
(`order_id` vs `order_number`). Every later task (labelling, data generation, metrics, decoding,
cascade) builds on these contracts, so they must settle before T0.3/T0.4.

## Options considered
1. **Tool args: discriminated union of per-tool models** (one model per tool, `name` discriminates).
   Pros: the JSON schema lets constrained decoding enforce the right args per tool; typed access.
   Cons: `ToolCall` becomes a type alias, so calls are built as `GetRefundStatus(args=...)`.
2. **Tool args: `dict[str, str]` + a registry validator.** Pros: simple constructor.
   Cons: the schema allows any args, so wrong args are caught only after generation.
3. **Missing identifiers: optional args** vs **required args + a `request_info` tool**. Optional
   args match authenticated support chats (the backend knows the customer); `request_info` would
   collapse many labels into one tool and weaken the tool-call signal.
4. **Intent -> tool consistency: enforce on labels only** vs **on every prediction**. Enforcing on
   predictions would turn a wrong-tool answer into a format failure and blur the JSON-validity metric.

## Decision
Options 1, optional identifier args, and label-only consistency. Closed sets: 33 intents, 8 tools
plus `none`, 11 entity keys, 6 escalation reasons (values in `schemas.py`; definitions in
`docs/TAXONOMY.md`). `ALLOWED_TOOLS` maps each intent to its acceptable tools and always includes
`escalate_to_human`; `EvalRecord` enforces it. Constrained decoding must use
`decoding_json_schema()` (serialization-mode schema), which marks defaulted fields such as the tool
`name` as required so a decoder can't emit an undiscriminated tool call. (Amended 2026-12-30, T1.3d3: until
then it was `output_json_schema()`.) `retry_payment` is replaced
by `get_transaction_status` (an agent can't retry a customer's payment) and `start_kyc` by
`get_kyc_status`. `reply`, entity values and tool arg values must be non-empty: when a value is
absent, omit the key (labels) or emit `null` (decoder output).

## Consequences
- Adding or renaming an intent, tool, entity key or escalation reason needs a new ADR, a
  `docs/TAXONOMY.md` update and relabelling of affected records.
- Labelled data that pairs an intent with a disallowed tool fails to load; fix the label or the map.
- The decoding schema requires every arg, as a value or `null`, while hand-written labels may omit
  empty args. SFT targets (T3.1) must therefore be rendered with `model_dump_json()` from the parsed
  label, never copied from raw label text, or the student learns a shape the grammar forbids.
- Open risk for the inference task: the closed entity-key set reaches the schema only as
  `propertyNames: {enum: [...]}`. Some JSON-schema-to-grammar converters (llama.cpp's, possibly
  vLLM backends) may ignore `propertyNames`, letting a decoder emit an unknown key that then fails
  validation. Check each backend; if one ignores it, changing `entities` to an object with one
  optional property per key is an interface change and needs a new ADR.
  T1.3d3: vLLM 0.11.0 refuses `propertyNames` (read from its source, not confirmed on a server). `TriageOutput` is unchanged;
  `decoding_json_schema()` sends an equivalent schema with one optional property per key.
- `schemas.py` is ~320 lines, mostly declarative taxonomy. If it grows, split tool models into
  their own module with a matching import-linter contract.
- Files changed: `src/triagelm/schemas.py`, `tests/unit/test_schemas.py`, `tests/fakes.py`,
  `tests/fixtures/golden_v0.jsonl` (g2 tool), `pyproject.toml` (branch coverage), `docs/TAXONOMY.md`.
