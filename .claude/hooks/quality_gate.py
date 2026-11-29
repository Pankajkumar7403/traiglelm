"""Stop: if Python files changed, run `make check`; on failure keep Claude working on it."""

from _common import block, read_event, run

event = read_event()
if not event.get("stop_hook_active"):  # already blocked once in this chain -> let Claude stop
    _, changed = run(["git", "status", "--porcelain", "--", "src", "tests"])
    if any(line.rstrip().endswith(".py") for line in changed.splitlines()):
        code, out = run(["make", "check"])
        if code != 0:
            tail = "\n".join(out.splitlines()[-60:])
            block(
                "make check failed. Fix the root cause before finishing "
                "(don't skip tests, add ignores, or loosen thresholds):\n" + tail
            )
