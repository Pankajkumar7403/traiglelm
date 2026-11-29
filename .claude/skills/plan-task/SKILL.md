---
name: plan-task
description: Turn one roadmap task into a written, reviewable implementation plan before any code is written.
disable-model-invocation: true
---
Plan roadmap task $ARGUMENTS. Do not write or edit any code in this step.

1. Read `docs/ROADMAP.md` (the task and its acceptance criteria), `docs/ARCHITECTURE.md`, and any spec the task touches (`docs/EVAL_SPEC.md`, `docs/DATA_SPEC.md`).
2. Explore the existing code with the Explore subagent: what already exists that this task should reuse?
3. If the task is bigger than ~300 changed lines or touches more than one package's public interface, propose a split into smaller tasks and stop.
4. Write `docs/plans/<task-id>-<short-name>.md` with these sections:
   - Goal (1-2 sentences) and acceptance criteria copied from the roadmap
   - Files to create / modify (and why each)
   - Public interfaces: function/class signatures with types
   - Test plan: test names and what each asserts (write these first)
   - Out of scope (explicitly)
   - Risks and open questions for the human
5. Update "Current focus" in `docs/PROGRESS.md`.
6. Show the plan summary and ask the human to approve or edit it. Wait.
