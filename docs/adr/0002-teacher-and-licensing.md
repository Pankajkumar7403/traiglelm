# ADR-0002: Synthetic data comes only from an open-weight teacher

- Status: accepted
- Date: YYYY-MM-DD

## Context
OpenAI, Anthropic and Google API terms restrict using outputs to train competing models.
We want to publish the fine-tuned model and dataset.

## Decision
Generate training data only with an open-weight teacher whose licence permits it (e.g. DeepSeek-V3
MIT, Qwen3 Apache-2.0; re-check the licence of the exact version used). Frontier APIs are used only as
baselines, cascade fallback and judges, and their outputs never enter `data/processed/`.

## Consequences
Every dataset MANIFEST records the teacher model ID. Bitext derivatives stay CDLA-Sharing-1.0.
