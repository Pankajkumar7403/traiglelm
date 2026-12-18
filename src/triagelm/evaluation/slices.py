"""EVAL_SPEC slice tags computed from message text (T1.4a): script and code-mix bucket.

Pure functions of the text and `configs/slices.yaml`, so tags never drift from the dataset and
need no stored sidecar. `python -m triagelm.evaluation.slices <jsonl>` logs per-slice counts.
Definitions: ADR-0009. Typo rate and intent frequency are not computed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from triagelm.config import SliceConfig, load_slice_config
from triagelm.data.test_set import DatasetError, load_records
from triagelm.schemas import EvalRecord, Language

logger = logging.getLogger(__name__)

Script = Literal["roman", "devanagari", "mixed", "other", "none"]
CodeMix = Literal["mono", "light", "heavy"]
DEFAULT_SLICE_CONFIG = Path("configs/slices.yaml")
# Bump when the code's rules change (tokens, normalisation, CMI); it is part of the version.
ALGORITHM = "cmi2014-nfkc-tok1"

_DEVANAGARI = range(0x0900, 0x0980)
# Word characters, Devanagari vowel signs (not `\w`) and ZWNJ/ZWJ, without the danda (U+0964-5).
_TOKEN = re.compile(r"[\w\u0900-\u0963\u0971-\u097F\u200c\u200d]+")
_TokenLanguage = Literal["hindi", "english", "neutral"]


class SliceTags(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    script: Script
    code_mix: CodeMix
    cmi: float


def _is_devanagari(char: str) -> bool:
    return ord(char) in _DEVANAGARI


def _is_latin(char: str) -> bool:
    return char.isalpha() and unicodedata.name(char, "").startswith("LATIN")


def _tokens(text: str) -> list[str]:
    """NFKC first, as metric normalisation is (ADR-0007): fullwidth and split letters fold."""
    return _TOKEN.findall(unicodedata.normalize("NFKC", text))


def script_of(text: str) -> Script:
    """Which scripts the letters use; digits, punctuation and emoji don't count. `other`: letters,
    but none Latin or Devanagari; `none`: no letters."""
    letters = [c for c in unicodedata.normalize("NFKC", text) if c.isalpha()]
    devanagari = any(_is_devanagari(c) for c in letters)
    roman = any(_is_latin(c) for c in letters)
    if devanagari and roman:
        return "mixed"
    if devanagari or roman:
        return "devanagari" if devanagari else "roman"
    return "other" if letters else "none"


def _token_language(token: str, lexicon: frozenset[str]) -> _TokenLanguage:
    if any(c.isdecimal() for c in token):
        return "neutral"  # numbers and ids
    if any(_is_devanagari(c) for c in token):
        return "hindi"
    if len(token) < 2 or not all(_is_latin(c) for c in token):
        return "neutral"
    return "hindi" if token.lower() in lexicon else "english"


def code_mix_index(text: str, lexicon: frozenset[str]) -> float:
    """CMI (Das and Gambäck 2014): 100 x (1 - dominant / language tokens), 0 with none."""
    counts = Counter(_token_language(token, lexicon) for token in _tokens(text))
    hindi, english = counts["hindi"], counts["english"]
    if hindi + english == 0:
        return 0.0
    return 100.0 * (1.0 - max(hindi, english) / (hindi + english))


def code_mix_bucket(cmi: float, heavy_from: float) -> CodeMix:
    if cmi == 0.0:
        return "mono"
    return "heavy" if cmi >= heavy_from else "light"


def slice_tags(text: str, lexicon: frozenset[str], heavy_from: float) -> SliceTags:
    cmi = code_mix_index(text, lexicon)
    return SliceTags(script=script_of(text), code_mix=code_mix_bucket(cmi, heavy_from), cmi=cmi)


def slicer_version(config: SliceConfig) -> str:
    """`<version>+<sha256 prefix>` over the algorithm id and the config (lexicon as a set), so
    any change that can change a tag is a new slicer."""
    parts = {**config.model_dump(mode="json"), "lexicon": sorted(config.lexicon)}
    canonical = json.dumps({"algorithm": ALGORITHM, "config": parts}, sort_keys=True)
    return f"{config.version}+{hashlib.sha256(canonical.encode('utf-8')).hexdigest()[:12]}"


def slice_counts(records: Sequence[EvalRecord], config: SliceConfig) -> dict[str, dict[str, int]]:
    """Counts per script, per code-mix bucket, and per gold language x bucket: the bucket only
    reads well within a language (ADR-0009)."""
    lexicon = frozenset(config.lexicon)
    tags = [slice_tags(r.message.text, lexicon, config.heavy_from) for r in records]
    return {
        "script": dict(Counter(t.script for t in tags)),
        "code_mix": dict(Counter(t.code_mix for t in tags)),
        "language_x_code_mix": dict(
            Counter(
                f"{r.label.language.value}/{t.code_mix}" for r, t in zip(records, tags, strict=True)
            )
        ),
    }


def lexicon_coverage(records: Sequence[EvalRecord], config: SliceConfig) -> float | None:
    """Share of all-Latin word tokens in `hinglish`-labelled records found in the lexicon. A
    coverage ratio, not recall: real English words (`refund`) are in the denominator too."""
    lexicon = frozenset(config.lexicon)
    roman = [
        token.lower()
        for record in records
        if record.label.language == Language.HINGLISH
        for token in _tokens(record.message.text)
        if _token_language(token, lexicon) != "neutral" and all(_is_latin(c) for c in token)
    ]
    return sum(token in lexicon for token in roman) / len(roman) if roman else None


def main(argv: Sequence[str] | None = None) -> dict[str, dict[str, int]]:
    parser = argparse.ArgumentParser(prog="python -m triagelm.evaluation.slices")
    parser.add_argument("dataset", type=Path, help="EvalRecord JSONL")
    parser.add_argument("--config", type=Path, default=DEFAULT_SLICE_CONFIG)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = load_slice_config(args.config)
        records = load_records(args.dataset)
    except (OSError, ValidationError, DatasetError) as err:
        raise SystemExit(f"error: {err}") from None
    counts = slice_counts(records, config)
    logger.info("%s: %d records, slicer %s", args.dataset, len(records), slicer_version(config))
    for name, buckets in counts.items():
        logger.info("  %s: %s", name, dict(sorted(buckets.items())))
    coverage = lexicon_coverage(records, config)
    shown = "n/a" if coverage is None else f"{coverage:.2f}"
    logger.info("  lexicon coverage (hinglish, Roman tokens): %s", shown)
    return counts


if __name__ == "__main__":
    main()
