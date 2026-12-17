# TriageLM

Fine-tuned small model (Qwen3-1.7B/4B, QLoRA) that turns Hinglish/English customer-support
messages into validated JSON (intent, entities, urgency, tool_call). Retrieval over a policy
knowledge base, a confidence cascade to a frontier API, and an eval suite with CI gates.
Product and scope: @docs/PRD.md

## Architecture (read before writing code)
@docs/ARCHITECTURE.md

## Commands (always use these; never invent new ones)
- Setup: `make setup`
- Format + lint: `make lint`
- Type check: `make typecheck`
- Architecture boundaries: `make imports`
- Unit tests: `make test`
- Everything fast (run before saying "done"): `make check`
- Eval smoke test (no GPU, no paid API): `make eval-smoke`

## How we work (non-negotiable)
1. One roadmap task at a time (`docs/ROADMAP.md`), in order. If a task is bigger than ~300 lines, split it in the roadmap first.
2. Plan before code. For anything touching more than 2 files, write a plan in `docs/plans/` first.
   The human has delegated plan approval and review (2026-12-17): Claude decides and records each
   decision and its reason in the plan or an ADR; sub-agent reviewers (rule 6) review; the human only
   pushes. Stop and ask only for things Claude cannot do or get: credentials, GPU runs, paid API
   spend, new dependencies.
3. Tests first for new logic in `src/triagelm/`. A bug fix starts with a failing test.
4. Small diffs. Target under ~300 changed lines per task. One local commit per task, made once the task is green and done. Never push; the human pushes.
5. Finish with `make check` passing, then update `docs/PROGRESS.md`.
6. Every task gets an `architecture-reviewer` pass (plus `eval-auditor` for data/eval/training) before `/verify` and the commit.

## Hard rules
- Never edit `data/eval/frozen/`. Never use it for training, prompt few-shots, or tuning. (Enforced by hook.)
- Never add a dependency, a new top-level package, or a new config system without asking first.
- Never call paid APIs or download models in tests. Use the fakes in `tests/fakes.py`.
- All model inputs/outputs go through the Pydantic contracts in `src/triagelm/schemas.py`. No raw dicts across module boundaries.
- No notebook-only logic. Notebooks may only import from `src/triagelm/` and call it.
- Don't leave TODOs, commented-out code, print-debugging, or duplicate helpers. Search for an existing helper (`rg`) before writing one.
- Don't silently change metric definitions, data splits, or eval thresholds. Those need an ADR (`/adr`).
- Training outputs from OpenAI/Anthropic/Gemini must never enter training data (see ADR-0002).

## Code style
- Python 3.11, type hints everywhere, `mypy --strict` clean.
- Functions under ~40 lines; modules under ~300 lines. Split by responsibility, not by "utils".
- Pure functions for transforms and metrics; side effects (I/O, network, GPU) at the edges.
- Config via `configs/*.yaml` loaded into Pydantic settings. No magic numbers in code.
- Logging via `logging`, never `print`. Seeds set explicitly for anything random.

## Definition of done
`make check` green, tests cover the new behavior, docs updated if an interface changed,
`docs/PROGRESS.md` has a 3-line entry, and the change matches the plan (or the plan was updated).
