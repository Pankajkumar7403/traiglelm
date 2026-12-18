"""The versioned chat prompt shared by every prompted system (T1.3a).

Label values and their definitions come from `triagelm.schemas`; this module adds only the
instruction text and the layout. `prompt_sha256()` covers a full rendered conversation (system
prompt, few-shot and user turns, turn order), and a test pins it per `PROMPT_VERSION`, so any edit
must bump the version.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict

from triagelm.schemas import (
    ALLOWED_TOOLS,
    ENTITY_CONVENTIONS,
    ESCALATION_REASON_DEFINITIONS,
    INTENT_DEFINITIONS,
    LANGUAGE_DEFINITIONS,
    URGENCY_DEFINITIONS,
    EvalRecord,
    Intent,
    Language,
    NoTool,
    PolicySnippet,
    SupportMessage,
    TrainingExample,
    TriageOutput,
    Urgency,
    output_json_schema,
)

PROMPT_VERSION = "triage-v1"
# Partly fitted to test_v0 (ADR-0006): rules 6-7 and the `payment_method`, `date` and
# `product_name` conventions came from its adjudication, so results with this prompt carry the
# disclosure. The adjudication's urgency notes are left out: urgency is not a scored metric.
PROMPT_USES_TEST_DERIVED_RULES = True

Role = Literal["system", "user", "assistant"]
_Value = TypeVar("_Value", bound=str)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Role
    content: str


_INSTRUCTIONS = """\
You triage customer-support messages for an Indian marketplace, payments and telecom app.
Messages are in English, Hindi (Devanagari script) or Hinglish (Hindi in Roman script).
Answer with one JSON object that matches the schema at the end, and nothing else.

Rules:
1. One intent per message: the customer's main ask. If two asks carry equal weight, pick the one
   that needs action (money, account access) over the one that needs information.
2. Specific beats general: use `complaint` only when no specific intent fits.
3. Use a tool allowed for the intent. `escalate_to_human` is always allowed, but only for one of
   the escalation reasons below.
4. Put every identifier in the message into `entities`, and copy it into the tool's args when the
   tool takes that arg. Leave out entity keys with no value; set tool args with no value to null.
   Never write an empty string.
5. `reply`: short, in the same language as the message, using only facts from the policy
   snippets. Promise nothing the snippets don't support.
6. A general question about how something works, with no problem or request of the customer's
   own, is `policy_query`, except for intents whose definition covers questions (`emi_query`,
   `plan_change`, `bill_query`, `data_balance`).
7. When both a lookup tool and `none` are allowed, use the lookup tool if the answer depends on the
   customer's own order, payment or number, and `none` if the policy alone answers it.
"""


def build_system_prompt() -> str:
    """Instructions plus every label value, generated from the schemas."""
    intents = "\n".join(
        f"- {intent.value}: {definition} (tools: {', '.join(sorted(ALLOWED_TOOLS[intent]))})"
        for intent, definition in INTENT_DEFINITIONS.items()
    )
    sections = {
        "Urgency": _bullets(URGENCY_DEFINITIONS),
        "Language": _bullets(LANGUAGE_DEFINITIONS),
        "Entities": _bullets(ENTITY_CONVENTIONS),
        "Escalation reasons": _bullets(ESCALATION_REASON_DEFINITIONS),
        "JSON schema": json.dumps(output_json_schema(), sort_keys=True),
    }
    body = "".join(f"\n\n{title}:\n{text}" for title, text in sections.items())
    return f"{_INSTRUCTIONS}\nIntents:\n{intents}{body}\n"


def _bullets(definitions: Mapping[_Value, str]) -> str:
    return "\n".join(f"- `{value}`: {text}" for value, text in definitions.items())


def _layout_probe() -> list[ChatMessage]:
    """A full conversation with placeholder values: two context keys, two snippets, a few-shot."""
    snippets = [
        PolicySnippet(doc_id=f"<doc-{i}>", text=f"<snippet-{i}>", provenance="human")
        for i in (1, 2)
    ]
    message = SupportMessage(
        id="probe", text="<text>", order_context={"<k1>": "<v1>", "<k2>": "<v2>"}
    )
    label = TriageOutput(
        intent=Intent.OTHER,
        urgency=Urgency.LOW,
        language=Language.ENGLISH,
        tool_call=NoTool(),
        reply="<reply>",
    )
    record = EvalRecord(
        message=message, label=label, source="probe", split="train", provenance="human"
    )
    shot = TrainingExample(record=record, context=tuple(snippets))
    return build_messages(message, snippets, few_shots=[shot])


def prompt_sha256() -> str:
    """Hash of a full rendered conversation with placeholder values (instructions and layout)."""
    return _sha256("\n".join(m.model_dump_json() for m in _layout_probe()))


def few_shot_sha256(few_shots: Sequence[TrainingExample]) -> str | None:
    """Hash of the rendered few-shot turns (content, not just ids); None without few-shots."""
    if not few_shots:
        return None
    turns = [m.model_dump_json() for shot in few_shots for m in _few_shot_turns(shot)]
    return _sha256("\n".join(turns))


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _user_turn(msg: SupportMessage, snippets: Sequence[PolicySnippet]) -> ChatMessage:
    """The message text, order context and snippets. Never the message id: it can leak the label."""
    parts = [f"Message:\n{msg.text}"]
    if msg.order_context:
        lines = "\n".join(
            f"{key}: {' '.join(value.split())}" for key, value in msg.order_context.items()
        )  # one line per key, so a value can't inject lines
        parts.append(f"Order context:\n{lines}")
    if snippets:
        blocks = "\n\n".join(f"[{s.doc_id}]\n{s.text}" for s in snippets)
        parts.append(f"Policy snippets:\n{blocks}")
    return ChatMessage(role="user", content="\n\n".join(parts))


def build_messages(
    msg: SupportMessage,
    snippets: Sequence[PolicySnippet],
    few_shots: Sequence[TrainingExample] = (),
) -> list[ChatMessage]:
    """System prompt, then each few-shot as a user/assistant pair, then the message.

    Few-shots must be `TrainingExample`s, which only `train` records of trainable provenance can
    become (ADR-0005): no test or frozen record can be used as an example.
    """
    messages = [ChatMessage(role="system", content=build_system_prompt())]
    for shot in few_shots:
        messages.extend(_few_shot_turns(shot))
    messages.append(_user_turn(msg, snippets))
    return messages


def _few_shot_turns(shot: TrainingExample) -> tuple[ChatMessage, ChatMessage]:
    answer = ChatMessage(role="assistant", content=shot.record.label.model_dump_json())
    return _user_turn(shot.record.message, shot.context), answer
