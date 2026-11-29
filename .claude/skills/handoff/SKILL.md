---
name: handoff
description: End-of-session handoff. Update progress log and roadmap so the next session (or a fresh context) can resume cleanly.
disable-model-invocation: true
---
1. Run `git status` and `git log --oneline -10`.
2. In `docs/PROGRESS.md`: update "Current focus" (task, next concrete step, blockers) and add a dated log entry (3-5 lines: what changed, decisions made, what's next, open questions).
3. Tick finished items in `docs/ROADMAP.md` (only if their acceptance criteria are met; say which).
4. If anything is uncommitted, propose a commit message in Conventional Commits format (`feat(eval): ...`). Don't push.
5. Suggest whether the next session should start with `/clear`.
