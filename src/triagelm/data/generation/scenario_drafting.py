"""One job: the teacher proposes situations with labels, then labels them again blind (ADR-0012)."""

from __future__ import annotations

import logging
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, ValidationError

from triagelm.config import ScenarioConfig
from triagelm.data.generation.drafting import EMPTY_REPLY_NUDGE
from triagelm.data.generation.scenario_prompts import Job, label_prompt, propose_messages
from triagelm.data.kb_checks import REAL_NAMES
from triagelm.data.scenarios import Scenario
from triagelm.inference.client import ChatClient, ChatMessage, Completion

logger = logging.getLogger(__name__)

# Words most situations share, so they say nothing about whether two are alike.
_FILLER = frozenset({
    "a", "an", "and", "app", "are", "asks", "at", "because", "but", "buyer", "by", "customer",
    "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "person", "says",
    "shopper", "that", "the", "their", "them", "they", "this", "to", "user", "want", "wants", "was",
    "were", "with",
})  # fmt: skip


class JobResult(NamedTuple):
    scenarios: tuple[Scenario, ...]  # fewer than asked for, or none, if too few passed
    drafts: int
    completions: tuple[Completion, ...]


class _Label(BaseModel):
    """A blind label. Every field is required: a missing null is not agreement."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    n: int
    intent: str
    urgency: str
    tool: str
    reason: str | None
    payment_method: str | None


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    items: list[dict[str, Any]]


def _items(completion: Completion) -> list[dict[str, Any]] | None:
    try:
        return _Reply.model_validate_json(completion.content or "").items
    except ValidationError:
        return None


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z]+", text.lower())) - _FILLER


def similarity(a: str, b: str) -> float:
    """Jaccard overlap of the two texts' content words."""
    first, second = _words(a), _words(b)
    return len(first & second) / len(first | second) if first | second else 1.0


def _candidate(job: Job, raw: Mapping[str, Any], number: int) -> Scenario | str:
    """The proposal as a scenario, or what is wrong with it. Never quotes the situation."""
    try:
        scenario = Scenario.model_validate({**raw, "id": f"{job.id}-{number:02d}"})
    except ValidationError as err:
        first = err.errors(include_input=False, include_url=False)[0]
        if first["type"] == "extra_forbidden":
            return "unknown field"  # its name is the teacher's own text
        return ": ".join([*(str(part) for part in first["loc"][:1]), first["msg"]])
    if job.intent not in (None, scenario.intent) or job.reason not in (None, scenario.reason):
        return "the intent or reason is not the one asked for"
    if scenario.tool not in job.tools:
        return "the tool is not one of the allowed tools here"
    if REAL_NAMES.search(" | ".join([scenario.situation, *scenario.products, *scenario.plans])):
        return "it names a real company or brand"
    return scenario


def _disagreement(scenario: Scenario, label: _Label | None) -> str | None:
    if label is None:
        return "a second labeller gave no usable label"
    theirs = label.model_dump(exclude={"n"})
    ours = scenario.model_dump(mode="json", include=set(theirs))
    differs = [field for field, value in theirs.items() if value != ours[field]]
    return f"a second labeller chose another {' and '.join(differs)}" if differs else None


def _blind_labels(
    client: ChatClient, found: Sequence[Scenario], taken: Sequence[str], rng: random.Random
) -> tuple[Completion, list[_Label | None]]:
    """The teacher's labels for the bare situations of `found`, in order; None where it gave none.

    As many situations of earlier jobs are mixed in, so the batch doesn't give the job away.
    """
    texts = [s.situation for s in found]
    decoys = rng.sample(list(taken), min(len(taken), len(found)))
    order = list(range(len(found) + len(decoys)))
    if decoys:
        rng.shuffle(order)
    listed = "\n".join(f"{n}. {[*texts, *decoys][i]}" for n, i in enumerate(order, start=1))
    completion = client.complete(
        [
            ChatMessage(role="system", content=label_prompt()),
            ChatMessage(role="user", content=listed),
        ]
    )
    labels = [label for item in _items(completion) or [] if (label := _label(item)) is not None]
    counts = Counter(label.n for label in labels)
    by_number = {label.n: label for label in labels if counts[label.n] == 1}
    return completion, [by_number.get(order.index(i) + 1) for i in range(len(found))]


def _label(item: Mapping[str, Any]) -> _Label | None:
    try:
        return _Label.model_validate(item)
    except ValidationError:
        return None


def write_job(
    client: ChatClient, job: Job, taken: Sequence[str], settings: ScenarioConfig, max_drafts: int
) -> JobResult:
    """Ask until `settings.keep` situations pass, at most `max_drafts` times.

    `taken` are situations of earlier jobs: not to be repeated, and mixed into the blind batches.
    """
    messages = propose_messages(job, settings.proposals)
    kept: list[Scenario] = []
    calls: list[Completion] = []
    for attempt in range(1, max_drafts + 1):
        calls.append(client.complete(messages))
        content = calls[-1].content
        if not content:
            reason = calls[-1].call.finish_reason
            logger.warning("%s: reply %d is empty (finish: %s)", job.id, attempt, reason)
            messages = [*messages, ChatMessage(role="user", content=EMPTY_REPLY_NUDGE)]
            continue
        problems = _accept(client, job, calls, kept, taken, settings)
        if len(kept) >= settings.keep or attempt == max_drafts:
            break
        counts = "; ".join(f"{problem} (x{n})" for problem, n in problems.items())
        logger.warning("%s: reply %d, %d kept, rejected: %s", job.id, attempt, len(kept), counts)
        retry = (
            f"{len(kept)} situations are accepted so far. Problems with the others: {counts}. "
            f"Propose {settings.proposals} more in the same format, different from all above."
        )
        messages = [
            *messages,
            ChatMessage(role="assistant", content=content),
            ChatMessage(role="user", content=retry),
        ]
    return JobResult(tuple(kept), attempt, tuple(calls))


def _accept(
    client: ChatClient,
    job: Job,
    calls: list[Completion],
    kept: list[Scenario],
    taken: Sequence[str],
    settings: ScenarioConfig,
) -> Counter[str]:
    """Add the last reply's good proposals to `kept`, in order; return the problems found."""
    items = _items(calls[-1])
    if items is None:
        return Counter(['reply with one JSON object holding exactly "items"'])
    problems: Counter[str] = Counter()
    found: list[Scenario] = []
    for raw in items:
        candidate = _candidate(job, raw, len(kept) + len(found))
        if isinstance(candidate, str):
            problems[candidate] += 1
            continue
        others = [*taken, *(s.situation for s in (*kept, *found))]
        if any(similarity(candidate.situation, o) > settings.max_similarity for o in others):
            problems["too similar to another situation"] += 1
            continue
        found.append(candidate)
    if not found:
        return problems
    completion, labels = _blind_labels(
        client, found, taken, random.Random(f"{job.id}:{len(calls)}")
    )
    calls.append(completion)
    for scenario, label in zip(found, labels, strict=True):
        problem = _disagreement(scenario, label)
        if problem is not None:
            problems[problem] += 1
        elif len(kept) < settings.keep:
            kept.append(scenario.model_copy(update={"id": f"{job.id}-{len(kept):02d}"}))
    return problems
