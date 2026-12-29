# TriageLM

Fine-tuned small model (Qwen3-1.7B, QLoRA) for Hinglish/English customer-support triage:
message → validated JSON (intent, entities, urgency, tool call). Includes retrieval over a policy
knowledge base, a confidence cascade to a frontier API, and an eval suite with CI regression gates.

> Status: the evaluation harness and the training data (`triage_v1`, [data card](docs/DATA_CARD.md)) are done. Baselines and
> fine-tuning are next. Results table, demo link, and model card will appear here.

## Quickstart
```bash
make setup   # uv sync + pre-commit
make check   # format, lint, mypy --strict, import boundaries, tests
```

## Repo map
| Path | What |
|---|---|
| `CLAUDE.md` | Rules for the coding agent (always loaded by Claude Code) |
| `docs/PRD.md` | Problem, scope, success metrics |
| `docs/ARCHITECTURE.md` | Packages, data flow, allowed imports, key interfaces |
| `docs/DATA_CARD.md` | What the training data holds, how it was made, its known gaps |
| `docs/DATA_SPEC.md`, `docs/EVAL_SPEC.md` | Data sources/licences/splits; metric definitions and stats |
| `docs/ROADMAP.md` | Tasks with acceptance criteria |
| `docs/WORKFLOW.md` | How to build this with Claude Code without spaghetti |
| `docs/adr/` | Architecture decision records |
| `docs/plans/` | One approved plan per task |
| `.claude/` | Claude Code settings, hooks, subagents, skills |
| `notebooks/` | Kaggle notebooks: they only call the entry points |
| `src/triagelm/` | Code (`schemas/` holds the contracts) |

## Results
_Coming in week 8: quality vs cost Pareto chart, comparison table with 95% CIs._

## Licence
Copyright 2026 Pankaj Kumar. Everything under `data/`: [CC BY 4.0](data/LICENSE), credit "TriageLM by Pankaj
Kumar". Everything else: [Apache-2.0](LICENSE). The first policy documents (`data/kb/`) and the interim test
set (`test_v0`) were drafted by Claude, and their text is never used for training here (ADR-0005, ADR-0006).
