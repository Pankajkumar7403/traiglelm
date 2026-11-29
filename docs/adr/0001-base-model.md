# ADR-0001: Student base model is Qwen3-1.7B (4B as ablation)

- Status: accepted
- Date: YYYY-MM-DD

## Context
Need a small open model that fine-tunes with QLoRA on a free 16 GB T4, handles Hindi/Hinglish
reasonably, and has a licence that allows redistribution of fine-tunes.

## Options considered
1. Qwen3-1.7B / 4B: Apache-2.0, multilingual, strong Unsloth support.
2. Llama 3.x 1B/3B: community licence with extra conditions.
3. Sarvam-1: Indic-focused but non-commercial licence that extends to derivatives; base model only.

## Decision
Qwen3-1.7B primary, Qwen3-4B ablation. fp16 on T4 (no bf16).

## Consequences
Cheap iteration; must verify Hinglish quality in week-2 baselines. Re-open if baselines are poor.
