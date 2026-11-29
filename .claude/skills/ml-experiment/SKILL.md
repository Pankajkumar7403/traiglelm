---
name: ml-experiment
description: Conventions for adding or running a training or evaluation experiment in TriageLM (configs, seeds, tracking, result reporting). Use when creating training scripts, eval runs, ablations, or writing results tables.
---
# Experiment conventions

- Every experiment is a YAML file in `configs/experiments/<id>.yaml`; code reads it via `triagelm.config`. No hyperparameters in code or CLI-only flags.
- Entry points: `uv run python -m triagelm.training.sft --config <file>` and `uv run python -m triagelm.evaluation.run --config <file>`. Add new entry points only through a plan.
- Log to the tracker (ADR-0003): git SHA, config, dataset MANIFEST hash, seed, hardware, wall time, metrics.
- Results go to `reports/<run_id>/` (metrics.json, predictions.jsonl, config copy). Never edit reports by hand.
- Colab/Kaggle: notebooks only `pip install` the repo and call entry points. Save checkpoints to HF Hub every N steps (sessions disconnect).
- T4 has no bf16: use `fp16=True`. Use Unsloth 4-bit loading for QLoRA.
- Ablations change one variable at a time. Name runs `<task>-<model>-<variable>-<value>-s<seed>`.
- Report every comparison on the frozen test set with 95% bootstrap CIs, plus a dev-set number. Pick thresholds and checkpoints on dev only.
- If a result looks surprisingly good, ask the `eval-auditor` subagent to check for leakage before reporting it.
