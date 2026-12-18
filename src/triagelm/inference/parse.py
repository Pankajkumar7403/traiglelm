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

from pydantic import ValidationError

from triagelm.schemas import TriageOutput

logger = logging.getLogger(__name__)

_THINK_OPEN, _THINK_CLOSE = "<think>", "</think>"
# Only at a line start: a JSON string can't hold a raw newline, so a reply mentioning ``` survives.
_FENCE_MARKER = re.compile(r"^[ \t]*```[A-Za-z]*", re.MULTILINE)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject a repeated key: `{"intent": "a", "intent": "b"}` is a hedge, not an answer."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate keys in {keys}")
    return dict(pairs)


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_keys)


def _answer_text(raw: str, *, expect_reasoning: bool) -> str | None:
    """Text after the last `</think>`, without fence markers; None if the reasoning never closed."""
    if expect_reasoning and _THINK_CLOSE not in raw:
        return None  # thinking mode, but the reasoning never ended: cut off mid-thought
    text = raw.rsplit(_THINK_CLOSE, 1)[-1]  # reasoning may open in the prompt, so drop up to close
    if _THINK_OPEN in text:
        return None  # reasoning opened again and never closed: the output was cut off
    return _FENCE_MARKER.sub("", text)


def parse_output(raw: str, *, expect_reasoning: bool = False) -> TriageOutput | None:
    """The single JSON object in the answer, validated as `TriageOutput`; None if invalid.

    `expect_reasoning` is set when the model runs in thinking mode (the caller knows its decoding
    settings): the answer must then follow a `</think>`, even if `<think>` was in the prompt.
    """
    text = _answer_text(raw, expect_reasoning=expect_reasoning)
    if text is None:
        logger.debug("invalid output: reasoning never closed")
        return None
    start = text.find("{")
    if start < 0 or "[" in text[:start]:
        logger.debug("invalid output: no single top-level JSON object")
        return None
    try:
        _, end = _DECODER.raw_decode(text, start)
        output = TriageOutput.model_validate_json(text[start:end])
    except (ValueError, ValidationError) as err:  # JSONDecodeError and duplicate keys
        logger.debug("invalid output: %s", err)
        return None
    if "{" in text[end:]:
        logger.debug("invalid output: more than one JSON object")
        return None
    return output
