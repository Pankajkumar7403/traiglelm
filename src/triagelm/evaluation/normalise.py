"""Value normalisation shared by entity F1 and tool-call exact match (ADR-0007)."""

from __future__ import annotations

import re
import unicodedata

from triagelm.data.test_set import normalise_text

PHONE_DIGITS = 10
_ID_KEYS = frozenset({"order_id", "transaction_id"})
_DIGIT_KEYS = frozenset({"pincode", "card_last4"})
_NON_DIGIT = re.compile(r"[^0-9]")
_NUMBER = re.compile(r"[0-9][0-9,]*(?:\.[0-9]+)?")


def normalise_value(key: str, value: str) -> str:
    """The form in which a gold and a predicted value for `key` are compared."""
    text = _ascii_digits(normalise_text(unicodedata.normalize("NFKC", value)))
    if key in _ID_KEYS:
        return text.removeprefix("#").strip()
    if key == "amount":
        return _amount(text)
    digits = _NON_DIGIT.sub("", text)
    if key == "phone_number" and digits:
        return digits[-PHONE_DIGITS:]
    if key in _DIGIT_KEYS and digits:
        return digits
    return text


def _ascii_digits(text: str) -> str:
    """Any Unicode decimal digit (e.g. Devanagari '१२') as its ASCII digit; NFKC leaves them."""
    return "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)


def _amount(text: str) -> str:
    """The one number in the text, without separators or a zero fraction: '1,299.50' -> '1299.5'.

    Text with no number, or with several (a hedge such as '1299 + 500'), keeps its common form.
    """
    numbers = _NUMBER.findall(text)
    if len(numbers) != 1:
        return text
    whole, _, fraction = numbers[0].replace(",", "").partition(".")
    fraction = fraction.rstrip("0")
    return f"{whole}.{fraction}" if fraction else whole
