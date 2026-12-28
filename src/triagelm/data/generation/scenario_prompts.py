"""What the teacher is asked for each scenario job (T2.1d2, ADR-0012).

The prompts hold definitions and rules only: no example situations, topics or TAXONOMY messages.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple, get_args

from triagelm.data.scenarios import PaymentMethod
from triagelm.inference.client import ChatMessage
from triagelm.schemas import (
    ALLOWED_TOOLS,
    ESCALATION_REASON_DEFINITIONS,
    INTENT_DEFINITIONS,
    URGENCY_DEFINITIONS,
    URGENCY_RULES,
    EntityKey,
    EscalationReason,
    Intent,
    ToolName,
)

_ESCALATE: ToolName = "escalate_to_human"
_KEYS = ", ".join(k for k in get_args(EntityKey) if k != "payment_method")
_METHODS = ", ".join(get_args(PaymentMethod))

_RULES = f"""Labelling rules:
- intent: the customer's main ask. A specific intent beats complaint.
- A general question about how something works, with no problem or request of the customer's own, \
is policy_query, except for emi_query, plan_change, bill_query and data_balance, which \
cover questions.
- tool: when a lookup tool and none are both allowed, use the lookup tool if the answer depends on \
the customer's own order, payment or number, and none if the policy alone answers it.
- {_ESCALATE} is only for one of the escalation reasons, and only it has a reason. Otherwise \
reason is null.
- payment_method: one of {_METHODS} if the situation names or is about that instrument, else null. \
emi_query is always emi, card_blocked always card, wallet_issue always wallet. A card or wallet \
nobody pays with (a memory card, a leather wallet) does not count.
- fraud, legal and abuse are always high urgency. unauthorized_transaction always has reason \
fraud, and request_human always customer_request."""

_PROPOSE = f"""You plan realistic customer-support cases for an Indian app that offers shopping, \
payments, a wallet and mobile service. You are given one kind of case and propose situations of \
that kind that differ clearly from each other.
{{rules}}

Fields of each item:
- situation: one plain English sentence of 5 to 25 words, in the third person, saying what \
happened and what the customer wants. Name at most one payment instrument. No digits \
(4G and 5G are fine), amounts (not even in words), dates, month names, or \
names of people or companies.
- intent, urgency, tool, reason, payment_method: the labels.
- needs: identifiers the customer always gives in this situation. may: ones they might also give. \
Both are lists from: {_KEYS}. Never put the same key in both. Use [] for none.
- products: if product_name is in needs or may, 4 products that fit the situation, in lower case, \
at most 4 words each, without brands; otherwise []. plans: the same for plan_name and made-up \
mobile plan names that contain a letter.

Reply with one JSON object holding exactly these fields for every item:
{{{{"items": [{{{{"situation": "...", "intent": "...", "urgency": "...", "tool": "...", \
"reason": null, "payment_method": null, "needs": [], "may": [], "products": [], \
"plans": []}}}}]}}}}"""

_LABEL = """You label customer-support situations for an Indian app that offers shopping, \
payments, a wallet and mobile service. Label each numbered situation on its own.
{rules}

Reply with one JSON object: {{"items": [{{"n": 1, "intent": "...", "urgency": "...", "tool": \
"...", "reason": null, "payment_method": null}}]}}, with one item per situation."""


class Job(NamedTuple):
    """Situations of one intent, or of one escalation reason with any intent that fits."""

    intent: Intent | None
    reason: EscalationReason | None

    @property
    def id(self) -> str:
        return self.intent.value if self.intent else f"escalate-{self.reason}"

    @property
    def tools(self) -> frozenset[ToolName]:
        """An intent's own tools; escalation only if it has no other, as reasons have own jobs."""
        if self.intent is None:
            return frozenset({_ESCALATE})
        return ALLOWED_TOOLS[self.intent] - {_ESCALATE} or frozenset({_ESCALATE})


JOBS = (
    *(Job(intent, None) for intent in Intent),
    *(Job(None, reason) for reason in get_args(EscalationReason)),
)


def bullets(definitions: Mapping[Any, str]) -> str:
    return "\n".join(f"- {value}: {text}" for value, text in definitions.items())


def intent_list() -> str:
    """Every intent with its definition and allowed tools."""
    return "\n".join(
        f"- {intent.value}: customer {text} (tools: {', '.join(sorted(ALLOWED_TOOLS[intent]))})"
        for intent, text in INTENT_DEFINITIONS.items()
    )


def label_guide() -> str:
    """Urgency levels and rules, escalation reasons and labelling rules."""
    return (
        f"Urgency:\n{bullets(URGENCY_DEFINITIONS)}\n"
        + "".join(f"- {rule}\n" for rule in URGENCY_RULES)
        + "\n"
        f"Escalation reasons:\n{bullets(ESCALATION_REASON_DEFINITIONS)}\n\n{_RULES}"
    )


def label_prompt() -> str:
    return _LABEL.format(rules=f"\nIntents:\n{intent_list()}\n\n{label_guide()}")


def propose_messages(job: Job, count: int) -> list[ChatMessage]:
    """The opening conversation of a job."""
    if job.intent is not None:
        tools = ", ".join(sorted(job.tools))
        kind = (
            f"Every situation has intent {job.intent.value}: the customer "
            f"{INTENT_DEFINITIONS[job.intent]}. Allowed tools here: {tools}."
        )
        if _ESCALATE not in job.tools:
            kind += " Reason is always null: propose nothing that calls for an escalation reason."
    else:
        assert job.reason is not None  # a job has one or the other
        kind = (
            f"Every situation uses tool {_ESCALATE} with reason {job.reason}: "
            f"{ESCALATION_REASON_DEFINITIONS[job.reason]}. The sentence itself must "
            "make that reason plain to someone who sees nothing else. Pick the intent that fits, "
            f"and use different intents where you can.\nIntents:\n{intent_list()}"
        )
    ask = f"{kind}\nPropose {count} situations."
    return [
        ChatMessage(role="system", content=_PROPOSE.format(rules=f"\n{label_guide()}")),
        ChatMessage(role="user", content=ask),
    ]
