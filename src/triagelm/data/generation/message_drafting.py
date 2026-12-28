"""One batch: the teacher writes messages with replies, labels them blind and checks the replies."""

from __future__ import annotations

import logging
import random
import unicodedata
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple, get_args

from triagelm.data.generation.message_prompts import (
    Ask,
    Policies,
    check_messages,
    label_messages,
    write_messages,
)
from triagelm.data.generation.replies import Numbered, by_number
from triagelm.data.message_checks import message_problems, reply_problems
from triagelm.data.message_plan import MessageSpec
from triagelm.data.messages import GeneratedMessage
from triagelm.data.text import normalise_text
from triagelm.inference.client import ChatClient, Completion
from triagelm.schemas import EntityKey, SupportMessage, TriageOutput

logger = logging.getLogger(__name__)

_LOWER_CASED = frozenset({"product_name", "plan_name"})  # ENTITY_CONVENTIONS


class BatchResult(NamedTuple):
    messages: tuple[GeneratedMessage, ...]  # in batch order; fewer than asked for if some failed
    rejected: dict[str, int]  # "<intent>: <kind of problem>" over every attempt
    drafts: int
    completions: tuple[Completion, ...]


class _Draft(Numbered):
    message: str
    reply: str


class _Label(Numbered):
    """A blind label. Every field is required: a missing null is not agreement."""

    intent: str
    urgency: str
    language: str
    tool: str
    reason: str | None
    payment_method: str | None
    entities: dict[str, Any]


class _Verdict(Numbered):
    problems: tuple[str, ...]


class _Pair(NamedTuple):
    ask: Ask
    message: str
    reply: str

    @property
    def spec(self) -> MessageSpec:
        return self.ask.spec


class _Rejected(NamedTuple):
    pair: _Pair | None  # None when there is no text to improve
    spec: MessageSpec
    problems: tuple[str, ...]  # for the teacher; may quote its own reply
    kinds: tuple[str, ...]  # for the record and the log; never quote anything


def _refuse(pair: _Pair, problems: Sequence[str], kinds: Sequence[str] | None = None) -> _Rejected:
    return _Rejected(pair, pair.spec, tuple(problems), tuple(problems if kinds is None else kinds))


def write_batch(
    client: ChatClient,
    specs: Sequence[MessageSpec],
    policies: Policies,
    taken: Collection[str],
    max_drafts: int,
) -> BatchResult:
    """Ask for the specs' messages, then again for those refused, at most `max_drafts` times.

    `taken` holds the normalised texts of earlier batches, which may not be repeated.
    """
    asks = [Ask(spec) for spec in specs]
    kept: dict[str, GeneratedMessage] = {}
    tally: Counter[str] = Counter()
    calls: list[Completion] = []
    for attempt in range(1, max_drafts + 1):
        calls.append(client.complete(write_messages(asks, policies, attempt)))
        seen = {*taken, *(normalise_text(m.message.text) for m in kept.values())}
        pairs, refused = _drafts(calls[-1], asks, policies, seen)
        for judge in (_labelled_alike, _reply_holds):
            pairs, more = judge(client, pairs, policies, calls) if pairs else ([], [])
            refused += more
        kept |= {pair.spec.id: _generated(pair, policies) for pair in pairs}
        tally.update(f"{r.spec.scenario.intent.value}: {kind}" for r in refused for kind in r.kinds)
        asks = [_again(r) for r in sorted(refused, key=lambda r: r.spec.id)]
        logger.info("attempt %d: kept %d of %d", attempt, len(kept), len(specs))
        if not asks:
            break
    ordered = tuple(kept[spec.id] for spec in specs if spec.id in kept)
    return BatchResult(ordered, dict(sorted(tally.items())), attempt, tuple(calls))


def _again(refused: _Rejected) -> Ask:
    pair = refused.pair
    last = {"message": pair.message, "reply": pair.reply} if pair is not None else None
    return Ask(refused.spec, refused.problems, last)


def _drafts(
    completion: Completion, asks: Sequence[Ask], policies: Policies, seen: Collection[str]
) -> tuple[list[_Pair], list[_Rejected]]:
    """The drafts that pass every check in code."""
    drafts = by_number(completion, _Draft)
    texts = set(seen)
    passed: list[_Pair] = []
    refused: list[_Rejected] = []
    for n, ask in enumerate(asks, start=1):
        if (draft := drafts.get(n)) is None:
            missing = ("no usable item with this number",)
            refused.append(_Rejected(None, ask.spec, missing, missing))
            continue
        # NFC, so Devanagari letters compare equal however they were typed.
        message = unicodedata.normalize("NFC", draft.message).strip()
        pair = _Pair(ask, message, unicodedata.normalize("NFC", draft.reply).strip())
        docs = [d.text for d in policies.get(ask.spec.scenario.intent, ())]
        problems = [f"message: {p}" for p in message_problems(ask.spec, message)]
        problems += [f"reply: {p}" for p in reply_problems(ask.spec, message, pair.reply, docs)]
        if normalise_text(message) in texts:
            problems.append("message: repeats another one")
        if problems:
            refused.append(_refuse(pair, problems))
            continue
        texts.add(normalise_text(message))
        passed.append(pair)
    return passed, refused


def _labelled_alike(
    client: ChatClient, pairs: Sequence[_Pair], policies: Policies, calls: list[Completion]
) -> tuple[list[_Pair], list[_Rejected]]:
    """The pairs whose message alone gets the planned label (D8).

    Shuffled, so a message's place says nothing about its label.
    """
    order = list(range(len(pairs)))
    random.Random("|".join(pair.message for pair in pairs)).shuffle(order)
    calls.append(client.complete(label_messages([pairs[i].message for i in order])))
    labels = by_number(calls[-1], _Label)
    passed, refused = [], []
    for i, pair in enumerate(pairs):
        problem = _disagreement(pair.spec, labels.get(order.index(i) + 1))
        if problem is None:
            passed.append(pair)
        else:
            refused.append(_refuse(pair, [f"message: {problem}"]))
    return passed, refused


def _disagreement(spec: MessageSpec, label: _Label | None) -> str | None:
    if label is None:
        return "a second labeller gave no usable label"
    theirs = label.model_dump(exclude={"n", "entities"})
    ours = spec.scenario.model_dump(mode="json", include=set(theirs))
    ours["language"] = spec.language.value
    differs = [field for field, value in theirs.items() if value != ours[field]]
    wanted: dict[str, str] = {k: v for k, v in spec.entities.items() if k != "payment_method"}
    differs += _entity_differences(wanted, label.entities)
    return f"a second labeller read another {', '.join(differs)}" if differs else None


def _entity_differences(wanted: Mapping[str, str], found: dict[str, Any]) -> list[str]:
    """The keys whose value differs. A null is no value; a key nobody defined is not quoted.

    `payment_method` is compared by its own field.
    """
    given = {k: v for k, v in found.items() if v is not None and k != "payment_method"}
    theirs = {k: str(v).strip() for k, v in given.items()}
    theirs = {k: v.lower() if k in _LOWER_CASED else v for k, v in theirs.items()}
    keys = get_args(EntityKey)
    differs = [key for key in keys if theirs.get(key) != wanted.get(key)]
    return [*differs, "unknown entity"] if theirs.keys() - set(keys) else differs


def _reply_holds(
    client: ChatClient, pairs: Sequence[_Pair], policies: Policies, calls: list[Completion]
) -> tuple[list[_Pair], list[_Rejected]]:
    """The pairs whose reply the teacher finds nothing wrong with (D9)."""
    written = [(pair.spec, pair.message, pair.reply) for pair in pairs]
    calls.append(client.complete(check_messages(written, policies)))
    verdicts = by_number(calls[-1], _Verdict)
    passed, refused = [], []
    for n, pair in enumerate(pairs, start=1):
        verdict = verdicts.get(n)
        if verdict is None:
            refused.append(_refuse(pair, ["reply: it could not be checked; write it plainly"]))
        elif verdict.problems:
            problems = [f"reply: {p}" for p in verdict.problems]
            refused.append(_refuse(pair, problems, ["reply: the teacher found problems"]))
        else:
            passed.append(pair)
    return passed, refused


def _generated(pair: _Pair, policies: Policies) -> GeneratedMessage:
    spec = pair.spec
    label = TriageOutput(
        intent=spec.scenario.intent,
        entities=spec.entities,
        urgency=spec.scenario.urgency,
        language=spec.language,
        tool_call=spec.tool_call(),
        reply=pair.reply,
    )
    return GeneratedMessage(
        message=SupportMessage(id=spec.id, text=pair.message),
        label=label,
        group_id=spec.group_id,
        doc_ids=tuple(d.doc_id for d in policies.get(spec.scenario.intent, ())),
    )
