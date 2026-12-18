"""Raw model text -> TriageOutput or None (T1.3a, D6): exactly one JSON object counts."""

import pytest

from tests.fakes import make_output
from triagelm.inference.parse import ParseResult, parse, parse_output
from triagelm.schemas import Intent, InvalidReason, NoTool

VALID = make_output().model_dump_json()
DRAFT = make_output(intent=Intent.OTHER, tool_call=NoTool()).model_dump_json()


@pytest.mark.parametrize(
    "raw",
    [
        VALID,
        f"  {VALID}\n",
        f"```json\n{VALID}\n```",
        f"```JSON\n{VALID}\n```",
        f"```\n{VALID}\n```",
        f"<think>The customer asks about a refund {{not json}}.</think>\n{VALID}",
        f"<think>draft {DRAFT}</think>\n{VALID}",
        f"reasoning with a draft {DRAFT}\n</think>\n{VALID}",  # <think> was in the prompt
        f"Here is the triage:\n{VALID}\nHope this helps.",
        f"```python\nprint('x')\n```\n{VALID}",  # two fences: the whole text is used
    ],
)
def test_valid_output_is_parsed(raw: str) -> None:
    assert parse_output(raw) == make_output()


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "no json here",
        f"<think>still thinking about {VALID}",
        f"<think>{VALID}</think>",  # the answer is only inside the reasoning
        '{"intent": "refund_status", ',
        VALID.replace('"refund_status"', '"made_up_intent"'),
        VALID.replace('{"intent"', '{"extra": 1, "intent"', 1),
        "[1, 2, 3]",
        f"[{VALID}]",
        f"{VALID} or maybe {DRAFT}",  # a hedge
        f"Draft: {{intent?}}\n{VALID}",  # a brace before the answer
        f"```json\n{DRAFT}\n```\n```json\n{VALID}\n```",  # two fenced answers
        f"```json\n{VALID}\n```\nOr maybe: {DRAFT}",  # a hedge outside the fence
        f"Draft {{x}}\n```json\n{VALID}\n```",  # a brace before the fenced answer
        f"Per policy [refund-timelines]: {VALID}",  # a bracket before the object (ADR-0007)
        f'["answer", {VALID}]',  # a list wrapper with a leading element
        f"```json\n{VALID}\n```\nI left entities as {{}} since none.",  # a brace after the fence
        VALID.replace('{"intent":', '{"intent":"other","intent":', 1),  # a duplicate-key hedge
    ],
)
def test_invalid_output_is_none(raw: str) -> None:
    assert parse_output(raw) is None
    assert parse(raw).reason is not None


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (" \n", "empty"),
        (f"<think>still thinking about {VALID}", "cut_off"),
        ("no json here", "no_object"),
        (f"[{VALID}]", "no_object"),
        ('{"intent": "refund_status", ', "not_json"),
        ('{"intent": ' + "1" * 5000 + "}", "not_json"),  # past Python's int-digit limit
        ('{"intent": ' + "[" * 100_000, "not_json"),  # nesting past the recursion limit
        (VALID.replace('{"intent":', '{"intent":"other","intent":', 1), "duplicate_key"),
        (VALID.replace('"refund_status"', '"made_up_intent"'), "schema"),
        (f"{VALID} or maybe {DRAFT}", "hedge"),
    ],
)
def test_each_invalid_output_says_why(raw: str, reason: InvalidReason) -> None:
    assert parse(raw) == ParseResult(None, reason)


def test_a_valid_output_has_no_reason() -> None:
    assert parse(VALID) == ParseResult(make_output(), None)


def test_thinking_mode_requires_the_reasoning_to_close() -> None:
    cut_off = f"I think the answer is {VALID} but let me check"  # <think> opened in the prompt
    assert parse_output(cut_off) == make_output()  # without the flag, indistinguishable
    assert parse_output(cut_off, expect_reasoning=True) is None
    assert parse_output(f"reasoning\n</think>\n{VALID}", expect_reasoning=True) == make_output()


def test_fence_markers_inside_the_reply_are_kept() -> None:
    output = make_output().model_copy(update={"reply": "Paste the ```json block``` here"})
    raw = f"```json\n{output.model_dump_json()}\n```"
    assert parse_output(raw) == output
