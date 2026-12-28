"""Text comparison shared by the data modules."""

from __future__ import annotations


def normalise_text(text: str) -> str:
    """Case-folded, whitespace-collapsed text: the form duplicate and overlap checks compare."""
    return " ".join(text.casefold().split())
