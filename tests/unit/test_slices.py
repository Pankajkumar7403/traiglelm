"""Slice tags computed from message text (T1.4a). Expected values are computed by hand."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.fakes import make_record
from triagelm.config import SliceConfig, load_slice_config
from triagelm.evaluation.slices import (
    code_mix_bucket,
    code_mix_index,
    lexicon_coverage,
    main,
    script_of,
    slice_counts,
    slice_tags,
    slicer_version,
)
from triagelm.schemas import EvalRecord, SupportMessage

ROOT = Path(__file__).resolve().parents[2]
LEXICON = ("mera", "kab", "nahi", "hai", "aaya")
CONFIG = SliceConfig(version="slices-v1", heavy_from=30.0, lexicon=LEXICON)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("where is my order", "roman"),
        ("मेरा ऑर्डर कहाँ है", "devanagari"),
        ("refund अभी तक नहीं आया", "mixed"),
        ("12345 !! 🙂", "none"),
        ("আমার অর্ডার", "other"),  # Bengali: letters, but neither script
        ("\uff4f\uff52\uff44\uff45\uff52", "roman"),  # fullwidth Latin folds under NFKC
        ("order 8812 kab aayega?? 😡", "roman"),
        ("ऑर्डर ८८१२ कब आएगा।", "devanagari"),
    ],
)
def test_script_counts_letters_only(text: str, expected: str) -> None:
    assert script_of(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("where is my order", 0.0),  # 4 English, 0 Hindi
        ("मेरा ऑर्डर कहाँ है", 0.0),  # 4 Hindi (Devanagari), 0 English
        ("mera order kab late", 50.0),  # 2 Hindi, 2 English: 100 * (1 - 2/4)
        ("refund nahi aaya hai", 25.0),  # 3 Hindi, 1 English: 100 * (1 - 3/4)
        ("MERA order #A77310 8812 a", 50.0),  # ids, numbers, one letter are neutral; case folded
        ("refund नहीं aaya", 100 * (1 - 2 / 3)),  # Devanagari word counts Hindi
        ("12345 🙂", 0.0),  # no language tokens
        ("na\u0308ive mera", 50.0),  # a decomposed letter stays one English word
        ("क्\u200dष refund", 50.0),  # a ZWJ inside a Devanagari word stays one Hindi word
    ],
)
def test_code_mix_index_by_hand(text: str, expected: float) -> None:
    assert code_mix_index(text, frozenset(LEXICON)) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.0, "mono"), (100 / 6, "light"), (25.0, "light"), (30.0, "heavy"), (50.0, "heavy")],
)
def test_bucket_edges(value: float, expected: str) -> None:
    assert code_mix_bucket(value, heavy_from=30.0) == expected


def test_slice_tags_combine_script_and_code_mix() -> None:
    tags = slice_tags("refund nahi aaya hai", frozenset(LEXICON), heavy_from=30.0)
    assert tags.script == "roman"
    assert tags.code_mix == "light"
    assert tags.cmi == pytest.approx(25.0)


@pytest.mark.parametrize(
    "lexicon",
    [("mera", "mera"), ("Mera",), ("mera kab",), ("m",), ("मेरा",), ("mera2",)],
)
def test_the_lexicon_holds_distinct_lowercase_roman_words(lexicon: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError):
        SliceConfig(version="v", heavy_from=30.0, lexicon=lexicon)


@pytest.mark.parametrize("heavy_from", [0.0, 50.1])
def test_heavy_from_lies_where_cmi_can_reach(heavy_from: float) -> None:
    with pytest.raises(ValidationError):
        SliceConfig(version="v", heavy_from=heavy_from, lexicon=LEXICON)


def test_the_version_changes_with_the_lexicon_not_its_order() -> None:
    other = CONFIG.model_copy(update={"lexicon": (*LEXICON, "kya")})
    reordered = CONFIG.model_copy(update={"lexicon": tuple(reversed(LEXICON))})
    assert slicer_version(CONFIG).startswith("slices-v1+")
    assert slicer_version(CONFIG) != slicer_version(other)
    assert slicer_version(CONFIG) == slicer_version(reordered)


def test_the_version_changes_with_the_algorithm(monkeypatch: pytest.MonkeyPatch) -> None:
    before = slicer_version(CONFIG)
    monkeypatch.setattr("triagelm.evaluation.slices.ALGORITHM", "next")
    assert slicer_version(CONFIG) != before


def test_the_shipped_config_loads() -> None:
    config = load_slice_config(ROOT / "configs" / "slices.yaml")
    assert len(config.lexicon) >= 100
    assert "main" not in config.lexicon  # an English homograph


def _records(*texts: str) -> list[EvalRecord]:
    records = [make_record(split="test_frozen", record_id=f"t{i}") for i in range(len(texts))]
    return [
        r.model_copy(update={"message": SupportMessage(id=r.message.id, text=text)})
        for r, text in zip(records, texts, strict=True)
    ]


def test_counts_per_slice() -> None:
    records = _records("where is my order", "mera order kab late", "मेरा ऑर्डर")
    counts = slice_counts(records, CONFIG)
    assert counts == {
        "script": {"roman": 2, "devanagari": 1},
        "code_mix": {"mono": 2, "heavy": 1},
        "language_x_code_mix": {"hinglish/mono": 2, "hinglish/heavy": 1},
    }


def test_lexicon_coverage_on_hinglish_records() -> None:
    hinglish = _records("mera order kab aayega", "where is my order refundनहीं")
    assert hinglish[0].label.language == hinglish[1].label.language == "hinglish"
    # all-Latin tokens of 2+ letters: mera order kab aayega / where is my order = 8 (the fused
    # `refundनहीं` is not all Latin); hits: mera, kab
    assert lexicon_coverage(hinglish, CONFIG) == pytest.approx(2 / 8)
    assert lexicon_coverage([], CONFIG) is None


def test_the_cli_reports_counts(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    dataset = tmp_path / "set.jsonl"
    records = _records("where is my order", "mera order kab late")
    dataset.write_text("".join(f"{r.model_dump_json()}\n" for r in records), encoding="utf-8")
    config = tmp_path / "slices.yaml"
    config.write_text(
        "version: slices-v1\nheavy_from: 30\nlexicon: [mera, kab]\n", encoding="utf-8"
    )
    caplog.set_level("INFO")
    counts = main([str(dataset), "--config", str(config)])
    assert counts["code_mix"] == {"mono": 1, "heavy": 1}
    assert "slices-v1+" in caplog.text
    assert "lexicon coverage (hinglish, Roman tokens): 0.25" in caplog.text


def test_the_cli_exits_cleanly_on_a_bad_config(tmp_path: Path) -> None:
    config = tmp_path / "slices.yaml"
    config.write_text("version: v\nheavy_from: 30\nlexicon: [Mera]\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"(?s)^error: .*lowercase Roman words"):
        main([str(tmp_path / "set.jsonl"), "--config", str(config)])


def test_the_cli_exits_with_one_line_on_a_bad_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"error: .*missing\.jsonl"):
        main([str(tmp_path / "missing.jsonl")])
