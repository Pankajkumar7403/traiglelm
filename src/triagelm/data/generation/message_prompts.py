"""What the teacher is asked for each batch of messages (T2.1d3).

The prompts hold definitions and rules only: no example messages or replies (D12).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from triagelm.config import Tone, Typos
from triagelm.data.generation.scenario_prompts import bullets, intent_list, label_guide
from triagelm.data.message_checks import MAX_REPLY_WORDS, WORD_RANGE
from triagelm.data.message_plan import MessageSpec
from triagelm.inference.client import ChatMessage
from triagelm.schemas import (
    ENTITY_CONVENTIONS,
    ESCALATION_REASON_DEFINITIONS,
    INTENT_DEFINITIONS,
    LANGUAGE_DEFINITIONS,
    URGENCY_DEFINITIONS,
    URGENCY_RULES,
    Intent,
    PolicySnippet,
    ToolName,
)

Policies = Mapping[Intent, Sequence[PolicySnippet]]

_APP = "an unnamed Indian app that offers shopping, payments, a wallet and mobile service"
_TYPOS: Mapping[Typos, str] = {
    "none": "no spelling mistakes",
    "few": "one or two small typing mistakes",
    "many": "several typing mistakes and chat abbreviations",
}
_TONES: Mapping[Tone, str] = {
    "calm": "calm",
    "polite": "polite",
    "annoyed": "annoyed",
    "worried": "worried",
    "confused": "confused",
    "rushed": "in a hurry",
}
# What the system does while the reply is shown. The reply can't know the result.
_ACTIONS: Mapping[ToolName, str] = {
    "get_order_status": "the order is being looked up",
    "cancel_order": "the cancellation is being requested",
    "get_refund_status": "the refund is being looked up",
    "get_transaction_status": "the payment is being looked up",
    "get_kyc_status": "the KYC status is being looked up",
    "check_service_status": "the network service is being checked",
    "get_bill_details": "the bill or usage is being looked up",
    "escalate_to_human": "the chat is being handed to a human agent",
    "none": "nothing is looked up; the reply itself is the answer",
}

_URGENCY_RULES = "\n".join(f"- {rule}" for rule in URGENCY_RULES)

WRITE_PROMPT = f"""You write realistic training data for customer support of {_APP}. For each \
numbered item write the one message the customer sends in chat, and the reply the support \
assistant gives.

The message:
- is what this customer would really type, in the first person, about the situation. Don't copy \
the wording of the situation.
- uses the language of the item, as listed at the end. Hinglish is everyday chat, spelled in Roman \
as people type it.
- has the tone, length and spelling given. Typing mistakes never touch the values in "include".
- makes the intent, urgency and any escalation reason plain to someone who sees only the message, \
without naming those labels.
- contains every value in "include" exactly as given, in Roman script and digits even in a Hindi \
message, and says or implies what each one is.
- names the "instrument" if there is one, and no other payment instrument.
- has no other amount, date, month, long number, product, plan, link, or name of a person or \
company.

The reply:
- is in the same language and script as the message, polite, and at most {MAX_REPLY_WORDS} words.
- says only what the listed policies support. If they don't answer it, say what happens next \
without inventing a rule, a time limit, an amount, a phone number, a link or a menu.
- fits "action", which has just started: its result is not known yet, so never state one.
- promises no refund, cashback, date or outcome that the policies don't promise.
- never asks for a password, PIN, OTP, CVV or full card number.
- for an off-topic or unclear message with no policy, says briefly what support can help with.
- writes numbers as digits.

Languages:
{bullets(LANGUAGE_DEFINITIONS)}

How urgency is judged, so that the message shows the right one:
{bullets(URGENCY_DEFINITIONS)}
{_URGENCY_RULES}

Reply with one JSON object: {{"items": [{{"n": 1, "message": "...", "reply": "..."}}]}}, with one \
item per number."""

LABEL_PROMPT = f"""You label messages that customers sent to the support chat of {_APP}. Label \
each numbered message on its own. In the rules, "the situation" means what the message says.

Intents:
{intent_list()}

{label_guide()}

Language:
{bullets(LANGUAGE_DEFINITIONS)}

Entities: record every one the message contains, and nothing it does not contain. \
payment_method has its own field.
{bullets({k: v for k, v in ENTITY_CONVENTIONS.items() if k != "payment_method"})}

Reply with one JSON object: {{"items": [{{"n": 1, "intent": "...", "urgency": "...", "language": \
"...", "tool": "...", "reason": null, "payment_method": null, "entities": {{}}}}]}}, with one item \
per message."""

CHECK_PROMPT = f"""You check replies that a support assistant of {_APP} wrote to customers. For \
each numbered item list every real problem of the reply:
- it states a rule, time limit, amount, step or contact that the listed policies don't support, \
or gets one wrong;
- it promises an outcome the policies don't promise;
- it states a result of the action, which has only just started, or doesn't fit that action;
- it is not in the language of the message, or doesn't respond to it;
- it asks for a password, PIN, OTP, CVV or full card number.
Polite phrases and saying that the action has started are fine. Ignore style.
Reply with one JSON object: {{"items": [{{"n": 1, "problems": []}}]}}, with one item per number."""


class Ask(NamedTuple):
    """One message to write, with what was wrong with the last try."""

    spec: MessageSpec
    problems: tuple[str, ...] = ()
    last: Mapping[str, str] | None = None


def _policy_text(specs: Sequence[MessageSpec], policies: Policies) -> str:
    """Every policy the items list, once each."""
    docs = {d.doc_id: d.text for s in specs for d in policies.get(s.scenario.intent, ())}
    return "\n\n".join(f"[{doc_id}] {text}" for doc_id, text in docs.items())


def _listed(items: Sequence[Mapping[str, Any]]) -> str:
    numbered = ({"n": n} | dict(item) for n, item in enumerate(items, start=1))
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in numbered)


def _action(spec: MessageSpec, policies: Policies) -> dict[str, Any]:
    return {
        "action": _ACTIONS[spec.scenario.tool],
        "policies": [d.doc_id for d in policies.get(spec.scenario.intent, ())],
    }


def _brief(ask: Ask, policies: Policies) -> dict[str, Any]:
    spec, scenario = ask.spec, ask.spec.scenario
    fewest, most = WORD_RANGE[spec.length]
    instrument = [s.written for s in spec.slots if s.key == "payment_method"]
    brief: dict[str, Any] = {
        "situation": scenario.situation,
        "intent": f"{scenario.intent.value}: customer {INTENT_DEFINITIONS[scenario.intent]}",
        "urgency": scenario.urgency.value,
        "language": spec.language.value,
        "tone": _TONES[spec.tone],
        "length": f"{fewest} to {most} words besides the included values",
        "spelling": _TYPOS[spec.typos],
        "include": {s.key: s.written for s in spec.slots if s.key != "payment_method"},
        "instrument": instrument[0] if instrument else None,
    } | _action(spec, policies)
    if scenario.reason is not None:
        brief["escalation_reason"] = ESCALATION_REASON_DEFINITIONS[scenario.reason]
    if ask.last is not None:
        brief["your_last_try"] = dict(ask.last)
    if ask.problems:
        brief["fix"] = list(ask.problems)
    return brief


def _chat(system: str, user: str) -> list[ChatMessage]:
    return [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)]


def write_messages(asks: Sequence[Ask], policies: Policies, attempt: int) -> list[ChatMessage]:
    """`attempt` is part of the text: the seed is fixed, so equal prompts get equal replies."""
    text = _policy_text([a.spec for a in asks], policies)
    items = _listed([_brief(a, policies) for a in asks])
    return _chat(WRITE_PROMPT, f"Attempt {attempt}.\n\nPolicies:\n{text}\n\nItems:\n{items}")


def label_messages(texts: Sequence[str]) -> list[ChatMessage]:
    """The bare messages: nothing of their specs."""
    return _chat(LABEL_PROMPT, _listed([{"message": text} for text in texts]))


def check_messages(
    written: Sequence[tuple[MessageSpec, str, str]], policies: Policies
) -> list[ChatMessage]:
    text = _policy_text([spec for spec, _, _ in written], policies)
    items = [
        {"message": message, "reply": reply} | _action(spec, policies)
        for spec, message, reply in written
    ]
    return _chat(CHECK_PROMPT, f"Policies:\n{text}\n\nItems:\n{_listed(items)}")
