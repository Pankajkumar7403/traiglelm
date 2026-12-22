"""One policy doc from its facts: write, check in code, have the teacher verify (ADR-0011).

The prompts are built from `DocFacts` alone, so no v0 prose can reach the teacher. v0 bodies are
read only to reject drafts that happen to repeat them.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, ValidationError

from triagelm.data.kb_checks import draft_problems
from triagelm.data.kb_facts import DocFacts
from triagelm.inference.client import ChatClient, ChatMessage, Completion

logger = logging.getLogger(__name__)

WRITE_PROMPT = """You write internal support-policy documents for a fictional, unnamed super-app \
(shopping, payments, mobile). Write as the company, using "we". Use plain, natural English of your \
own, in one or two paragraphs of 80 to 150 words.
State every fact you are given and add nothing: no other numbers, rules, names, phone numbers or \
email addresses. Write numbers as digits. The facts are terse keys and values: turn them into full \
sentences, never copy the key names.
Reply with one JSON object: {"title": "...", "body": "..."}."""

VERIFY_PROMPT = """You check a policy document against its facts. List every fact that the \
document omits or gets wrong (swapped amounts, wrong unit, reversed yes/no, wrong condition) and \
every rule or claim it adds that the facts do not support. Ignore style and wording.
Reply with one JSON object: {"problems": ["..."]}. Use an empty list if the document is faithful."""


EMPTY_REPLY_NUDGE = "Your last reply was empty. Think briefly, then reply with the JSON object."


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    body: str


class _Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    problems: tuple[str, ...]


class Result(NamedTuple):
    draft: Draft | None  # None when every draft was rejected
    drafts: int
    completions: tuple[Completion, ...]  # every call made, for tokens and the served model


def brief(facts: DocFacts) -> str:
    """The facts as the teacher sees them."""
    shown = facts.model_dump(mode="json", include={"topic", "domain", "intents"})
    shown["facts"] = facts.model_dump(mode="json", exclude_none=True)["facts"]
    return json.dumps(shown, ensure_ascii=False)


def write_doc(
    client: ChatClient, facts: DocFacts, references: Sequence[str], max_drafts: int
) -> Result:
    """Ask for drafts until one passes every check, at most `max_drafts` times."""
    messages = [
        ChatMessage(role="system", content=WRITE_PROMPT),
        ChatMessage(role="user", content=brief(facts)),
    ]
    calls: list[Completion] = []
    for attempt in range(1, max_drafts + 1):
        calls.append(client.complete(messages))
        content = calls[-1].content
        if not content:  # refused, or cut off while reasoning
            reason = calls[-1].call.finish_reason
            logger.warning("%s: draft %d is empty (finish: %s)", facts.id, attempt, reason)
            # The seed is fixed, so the same messages would get the same empty reply.
            messages = [*messages, ChatMessage(role="user", content=EMPTY_REPLY_NUDGE)]
            continue
        draft, problems, kinds = _check(client, facts, content, references, calls)
        if draft is not None:
            return Result(draft, attempt, tuple(calls))
        # Kinds only: problems can quote the draft, and nobody may judge drafts from a log.
        logger.warning("%s: draft %d rejected: %s", facts.id, attempt, kinds)
        messages = [
            *messages,
            ChatMessage(role="assistant", content=content),
            ChatMessage(role="user", content=f"That draft was rejected: {'; '.join(problems)}."),
        ]
    return Result(None, max_drafts, tuple(calls))


class _Checked(NamedTuple):
    draft: Draft | None  # set when code and teacher both accept it
    problems: Sequence[str] = ()  # for the teacher; may quote the draft
    kinds: str = ""  # for the log; never quotes it


def _check(
    client: ChatClient,
    facts: DocFacts,
    content: str,
    references: Sequence[str],
    calls: list[Completion],
) -> _Checked:
    """Code checks, then the teacher's own check. The verify call joins `calls`."""
    try:
        draft = Draft.model_validate_json(content)
    except ValidationError:
        return _Checked(
            None, ["reply with one JSON object holding exactly title and body"], "format"
        )
    problems = draft_problems(facts, draft.title, draft.body, references)
    if problems:
        return _Checked(None, problems, "; ".join(p.split(":")[0] for p in problems))
    question = f"Facts:\n{brief(facts)}\n\nDocument:\n{draft.title}\n{draft.body}"
    calls.append(
        client.complete(
            [
                ChatMessage(role="system", content=VERIFY_PROMPT),
                ChatMessage(role="user", content=question),
            ]
        )
    )
    try:
        verdict = _Verdict.model_validate_json(calls[-1].content or "")
    except ValidationError:
        problem = "the draft could not be verified; write it again, stating each fact plainly"
        return _Checked(None, [problem], "no usable verdict")
    if verdict.problems:
        return _Checked(None, verdict.problems, f"teacher found {len(verdict.problems)} problems")
    return _Checked(draft)
