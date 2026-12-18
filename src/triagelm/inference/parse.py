"""Raw model text -> `TriageOutput`, or None when the output is invalid (T1.3a, ADR-0007).

The answer (the text after the last `</think>`, code-fence markers removed) must hold exactly one
JSON object. Prose around it is tolerated. These count as invalid, so no system can raise its
scores by emitting several candidates: a second object or a repeated key (a hedge), a `[` before
the object (a list wrapper), and reasoning that never closes.
"""

from __future__ import annotations

import json
import logging
import re
from typing import NamedTuple

from pydantic import ValidationError

from triagelm.schemas import InvalidReason, TriageOutput

logger = logging.getLogger(__name__)

_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"
# Only at a line start: a JSON string can't hold a raw newline, so a reply mentioning ``` survives.
_FENCE_MARKER = re.compile(r"^[ \t]*```[A-Za-z]*", re.MULTILINE)


class _DuplicateKeyError(ValueError):
    pass


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject a repeated key: `{"intent": "a", "intent": "b"}` is a hedge, not an answer."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise _DuplicateKeyError(f"duplicate keys in {keys}")
    return dict(pairs)


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_keys)


class ParseResult(NamedTuple):
    """The validated output, or None and the reason it is invalid (ADR-0008)."""

    output: TriageOutput | None
    reason: InvalidReason | None


def _answer_text(raw: str, *, expect_reasoning: bool) -> str | None:
    """Text after the last `</think>`, without fence markers; None if the reasoning never closed."""
    if expect_reasoning and _THINK_CLOSE not in raw:
        return None  # thinking mode, but the reasoning never ended: cut off mid-thought
    text = raw.rsplit(_THINK_CLOSE, 1)[-1]  # reasoning may open in the prompt, so drop up to close
    if _THINK_OPEN in text:
        return None  # reasoning opened again and never closed: the output was cut off
    return _FENCE_MARKER.sub("", text)


def _invalid(reason: InvalidReason, detail: object = "") -> ParseResult:
    logger.debug("invalid output (%s) %s", reason, detail)
    return ParseResult(None, reason)


def parse(raw: str, *, expect_reasoning: bool = False) -> ParseResult:
    """The single JSON object in the answer, validated as `TriageOutput`, or why there is none.

    `expect_reasoning` is set when the model runs in thinking mode (the caller knows its decoding
    settings): the answer must then follow a `</think>`, even if `<think>` was in the prompt.
    """
    located = _locate_object(raw, expect_reasoning=expect_reasoning)
    if isinstance(located, str):
        return _invalid(located)
    return _decode(*located)


def _locate_object(raw: str, *, expect_reasoning: bool) -> tuple[str, int] | InvalidReason:
    """The answer text and where its object starts, or why there is no object to decode."""
    if not raw.strip():
        return "empty"
    text = _answer_text(raw, expect_reasoning=expect_reasoning)
    if text is None:
        return "cut_off"
    start = text.find("{")
    if start < 0 or "[" in text[:start]:
        return "no_object"
    return text, start


def _decode(text: str, start: int) -> ParseResult:
    try:
        _, end = _DECODER.raw_decode(text, start)
    except _DuplicateKeyError as err:
        return _invalid("duplicate_key", err)
    except (ValueError, RecursionError) as err:  # bad JSON, a >4300-digit int, deep nesting
        return _invalid("not_json", err)
    try:
        output = TriageOutput.model_validate_json(text[start:end])
    except ValidationError as err:
        return _invalid("schema", err)
    if "{" in text[end:]:
        return _invalid("hedge")
    return ParseResult(output, None)


def parse_output(raw: str, *, expect_reasoning: bool = False) -> TriageOutput | None:
    """`parse(...).output`: the validated output, or None when it is invalid."""
    return parse(raw, expect_reasoning=expect_reasoning).output
