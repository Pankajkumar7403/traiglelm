# evaluation/ rules (loaded when working in this folder)
- `docs/EVAL_SPEC.md` is the source of truth for metric definitions. Change the spec (via ADR) before the code.
- Metrics are pure functions with hand-computed unit tests.
- Every system is evaluated through the `TriageModel` protocol, never with special-case code paths.
- Ask the `eval-auditor` subagent to review changes here before committing.
