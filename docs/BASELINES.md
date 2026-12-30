# Baselines on `test_v0`

Systems before any fine-tuning, on the synthetic test set v0 (Claude-drafted, model cross-labelled). 150 messages, 95% bootstrap intervals (1,000 resamples), metrics as in ADR-0007.

| System | Output format | JSON validity | Intent macro-F1 | Entity F1 | Tool call exact match |
|---|---|---|---|---|---|
| Qwen3-1.7B, zero-shot | free text | 0.007 [0.000, 0.020] | 0.015 [0.000, 0.031] | 0.044 [0.000, 0.133] | 0.000 [0.000, 0.000] |
| Qwen3-1.7B, few-shot | free text | not run yet | | | |
| Qwen3-1.7B, zero-shot | schema enforced | not run yet | | | |
| Qwen3-1.7B, few-shot | schema enforced | not run yet | | | |
| Frontier API, zero-shot | free text | not run yet | | | |
| Frontier API, few-shot | free text | not run yet | | | |

Headline comparisons use the free-text rows, zero-shot against zero-shot and few-shot against few-shot.

## How to read this
- **No human labelled this test set** (ADR-0006). Claude drafted and labelled it, and a second Claude instance labelled
  it blind, so any agreement figure is between two instances of one model family, not between people. The prompt
  also contains rules that came from the set's review, so these numbers say nothing yet about real customers. A human-written `test_v1` is planned.
- **The zero-shot row mostly measures format, not understanding.** An answer that breaks the output schema counts as
  wrong in every metric. The prompt gives the format only as a JSON schema. A model trained on the format will beat this
  row by a lot for that reason alone; compare it with the few-shot and schema-enforced rows.
- **The few-shot rule was written after the zero-shot result was known**: one example per tool, because most answers
  got the shape of `tool_call` wrong. The examples come from our training data, were drawn once with a fixed seed, and
  were not tuned on `test_v0`.
- An interval of [0, 0] is not certainty: with 0 of 150 correct, the true rate could still be about 2%.
- Urgency is not compared (ADR-0013). Latency is not reported here: the server caches the shared prompt.

## Diagnostics of the zero-shot run (not metrics)
Counted after seeing the outputs. Apart from the few-shot rule above, they must not steer the prompt, the
training data or a gate.
- All 150 answers were one well-formed JSON object; 149 broke the schema.
- `tool_call` was a plain string in 120 answers and null in 2; it should be an object with `name` and `args`.
- Ignoring the schema, the `intent` field equalled the label in 106 of 150 answers and `language` in 88.

## Runs
Model `Qwen/Qwen3-1.7B` (instruction-tuned) at `70d244cc`, thinking off, temperature 0; vLLM 0.11.0, float16, one Tesla T4.
`reports/` is not in git, so the hashes identify the files.

| Run | Code | `predictions.jsonl` SHA-256 |
|---|---|---|
| `20261230T055133Z-qwen3-1.7b-zero-shot` | `099e931` | `887dec6cc6cb1591ba5783510c18c0eb8ee9e2c20a3093b64edf681dc2d8883f` |
