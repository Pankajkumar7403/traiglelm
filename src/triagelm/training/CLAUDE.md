# training/ rules (loaded when working in this folder)
- Read `.claude/skills/ml-experiment/SKILL.md` conventions before changing anything here.
- Training code may import `schemas`, `config`, `data` only. Never `evaluation`.
- Keep GPU-only imports (unsloth, trl, peft, torch) inside functions or behind `if TYPE_CHECKING`, so `make test` runs on CPU without them.
- Tests here use a tiny fake tokenizer/model; never download weights in tests.
- Training consumes only `schemas.TrainingExample` (T0.3c), which refuses non-trainable provenance
  and non-`train` splits. Never render prompts from raw strings or read `data/kb/` directly (ADR-0005).
