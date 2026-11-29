# TriageLM

Fine-tuned small model (Qwen3-1.7B, QLoRA) for Hinglish/English customer-support triage:
message → validated JSON (intent, entities, urgency, tool call). Includes retrieval over a policy
knowledge base, a confidence cascade to a frontier API, and an eval suite with CI regression gates.

> Status: scaffold. Results table, demo link, and model card will appear here.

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
| `docs/DATA_SPEC.md`, `docs/EVAL_SPEC.md` | Data sources/licences/splits; metric definitions and stats |
| `docs/ROADMAP.md` | Tasks with acceptance criteria |
| `docs/WORKFLOW.md` | How to build this with Claude Code without spaghetti |
| `docs/adr/` | Architecture decision records |
| `docs/plans/` | One approved plan per task |
| `.claude/` | Claude Code settings, hooks, subagents, skills |
| `src/triagelm/` | Code (`schemas.py` holds the contracts) |

## Results
_Coming in week 8: quality vs cost Pareto chart, comparison table with 95% CIs._
