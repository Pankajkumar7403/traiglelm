---
name: verify
description: Run the project's full fast verification (format, lint, types, import boundaries, unit tests, eval smoke) and fix failures. Use before every commit and before saying a task is done.
---
1. Run `make check`. If it passes, run `make eval-smoke`.
2. For each failure: read the error, fix the root cause in source code, and rerun.
   - Never delete or skip tests, add `# type: ignore` / `# noqa`, or loosen thresholds to make checks pass. If you believe a test is wrong, stop and explain why to the human.
3. Compare the diff with the active plan in `docs/plans/`. Report anything done that the plan didn't include.
4. Report: checks run, pass/fail, and what you changed to fix failures.
