---
name: adr
description: Record an architecture or methodology decision as a new ADR.
disable-model-invocation: true
---
Create an ADR for: $ARGUMENTS

1. List `docs/adr/` and pick the next number (4 digits).
2. Copy the structure of `docs/adr/0000-template.md`. Fill in Context, at least two Options with pros/cons, Decision, Consequences. Status: proposed.
3. If it supersedes an existing ADR, update that ADR's status line.
4. If the decision changes an interface, metric, split, or threshold, list the files that must change, but do not change them yet.
5. Show the ADR to the human for approval.
