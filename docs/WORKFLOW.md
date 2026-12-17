# Working with Claude Code on TriageLM

Why agents make spaghetti mid-project: the context fills up and gets compacted, the agent forgets
earlier decisions, and nothing stops it from taking shortcuts. It then writes a new helper instead
of finding the existing one, puts logic in the wrong layer, and "fixes" failing tests by weakening them.
This repo counters each cause:

| Cause | Countermeasure in this repo |
|---|---|
| Agent doesn't know the design | `CLAUDE.md` (always loaded) imports `docs/ARCHITECTURE.md`; nested `CLAUDE.md` in `training/`, `evaluation/` |
| Big vague requests | `docs/ROADMAP.md` tasks with acceptance criteria; `/plan-task` writes a plan you approve first |
| Logic in the wrong layer | import-linter contracts (`make imports`) fail the build on boundary violations |
| Sloppy code | PostToolUse hook formats + lints every edited file and feeds errors back immediately |
| "Done" when it isn't | Stop hook runs `make check` and makes Claude keep going until it passes |
| Forgetting after compaction | SessionStart(compact) hook re-injects current task, plan and recent commits |
| Weakening tests/thresholds, touching the test set | PreToolUse hook blocks protected files; CLAUDE.md hard rules; `/verify` forbids skips/ignores |
| Long sessions drifting | One task per session; `/handoff` writes state to `docs/PROGRESS.md`, then `/clear` |
| No second opinion | `architecture-reviewer` and `eval-auditor` subagents review in a clean context |

## One-time setup
1. Install Claude Code using the official instructions: https://code.claude.com/docs (Overview / Quickstart).
2. Install `uv` (https://docs.astral.sh/uv/) and `git`.
3. Unzip this kit, then: `git init && make setup && make check`. It should be green.
4. `git add -A && git commit -m "chore: scaffold"` and push to a private GitHub repo (CI runs on PRs).
5. Start Claude Code in the repo root: `claude`. Check that everything loaded:
   - `/memory` shows CLAUDE.md (and the imported ARCHITECTURE.md)
   - `/hooks` lists PreToolUse, PostToolUse, Stop, SessionStart
   - Type `/` and confirm `plan-task`, `verify`, `adr`, `handoff` appear
6. Optional: install a Python code-intelligence plugin (see "Discover plugins" in the docs) so Claude
   navigates symbols instead of grepping.

## The loop for every roadmap task
```
git switch -c t1-2-eval-harness
/plan-task T1.2            → Claude writes docs/plans/T1.2-*.md. (Approval and review delegated
                             since 2026-12-17: sub-agents review; the human only pushes.)
"Implement the plan. Tests first."   (use plan mode for anything unclear)
   hooks lint each edit; Stop hook runs make check
"Ask architecture-reviewer to review the diff"   (+ eval-auditor if data/eval/training changed)
fix "Must fix" and "Should fix" items; re-review until no Must fix remains
/verify                    → full check, compares diff vs plan
/handoff                   → updates PROGRESS.md and ROADMAP.md, proposes commit message
git commit; open PR; CI green; merge
/clear                     → fresh context for the next task
```

## Rules of thumb
- **You are the architect, Claude is the implementer.** Write or edit the plan's interfaces yourself. Agents drift most when they choose structure.
- **One task per session.** If a session passes ~60% context (`/context`), finish the current step, `/handoff`, `/clear`.
- **One commit per task, on the task's branch.** Commit locally once the task is green and done; the human pushes. Small, task-sized diffs keep a bad direction cheap to drop with `git reset`.
- **When Claude gets something wrong twice, add a rule.** Put project-wide rules in CLAUDE.md (keep it under ~200 lines), folder-specific rules in that folder's CLAUDE.md, repeated workflows in a skill, and anything that must always happen in a hook.
- **Read every diff.** You must be able to explain every line in an interview. If you can't, ask Claude to explain it, or rewrite it yourself.
- **Notebooks are clients, not code.** Colab notebooks `pip install` this repo and call entry points. Never copy logic into a notebook.
- **Decisions go in ADRs** (`/adr`). Interviewers love "here's why I chose X over Y", and it stops the agent relitigating choices.
- **Don't let Claude add dependencies.** `uv add` is denied in settings; you add deps yourself after deciding.

## Files Claude must never change without you
`data/eval/frozen/`, `configs/eval_gate.yaml`, `uv.lock`, `.env` (blocked by hook / permissions),
plus the interfaces in `schemas.py` (needs an ADR).
