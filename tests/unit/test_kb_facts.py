"""Loader for the KB facts table (T2.1b): strict types, so no prose can get in."""

from datetime import date
from pathlib import Path

import pytest

from triagelm.data.kb_facts import Quantity, load_kb_facts
from triagelm.retrieval.kb import KBError
from triagelm.schemas import Intent

DOC = """\
- id: {id}
  intents: [wallet_issue]
  effective_date: 2026-01-01
  topic: wallet_limits
  facts:
    balance_cap: {{max: 10000, unit: rupees}}
    transferable: false
    usable_for: purchases_only
    blocked_by: [low_kyc, closed_account]
"""


def _write(root: Path, name: str, text: str) -> Path:
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_docs_sorted_by_id_with_domain_from_file_name(tmp_path: Path) -> None:
    _write(tmp_path, "telecom.yaml", DOC.format(id="b-doc"))
    _write(tmp_path, "payments.yaml", DOC.format(id="a-doc"))

    docs = load_kb_facts(tmp_path)

    assert [(d.id, d.domain) for d in docs] == [("a-doc", "payments"), ("b-doc", "telecom")]
    first = docs[0]
    assert first.intents == (Intent.WALLET_ISSUE,)
    assert first.effective_date == date(2026, 1, 1)
    assert first.facts["balance_cap"] == Quantity(max=10000, unit="rupees")
    assert first.facts["transferable"] is False
    assert first.facts["usable_for"] == "purchases_only"
    assert first.facts["blocked_by"] == ("low_kyc", "closed_account")


@pytest.mark.parametrize(
    "fact",
    [
        "note: The wallet is limited.",
        "note: one_two_three_four_five_six_seven",
        "note: [fine_token, Not A Token]",
        "note: []",
        "note: 5",
        "note: 1",
        "note: 0.0",
        "A Long Key: true",
        "cap: {unit: rupees}",
        "cap: {max: 5}",
        "cap: {max: 5, unit: furlongs}",
        "cap: {max: -1, unit: rupees}",
        "cap: {min: 9, max: 3, unit: days}",
        "cap: {exact: 3, max: 5, unit: days}",
        "cap: {exact: '3', unit: days}",
        "cap: {exact: 3, unit: days, note: extra}",
    ],
)
def test_prose_and_malformed_facts_are_rejected(tmp_path: Path, fact: str) -> None:
    text = DOC.format(id="a-doc") + f"    {fact}\n"
    _write(tmp_path, "payments.yaml", text)

    with pytest.raises(KBError, match=r"payments\.yaml"):
        load_kb_facts(tmp_path)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("payments.yaml", "- id: a-doc\n  id: b-doc\n"),
        ("payments.yaml", "not_a_list: true\n"),
        ("payments.yaml", "[]\n"),
        ("payments.yaml", "- just_a_string\n"),
        ("payments.yaml", "- id: [unclosed\n"),
        ("billing.yaml", DOC.format(id="a-doc")),
        ("payments.yaml", DOC.format(id="a-doc").replace("2026-01-01", "2026-13-01")),
        (
            "payments.yaml",
            DOC.format(id="a-doc").replace("[wallet_issue]", "[wallet_issue, wallet_issue]"),
        ),
        ("payments.yaml", DOC.format(id="a-doc") + "  title: Wallet limits\n"),
        ("payments.yaml", DOC.format(id="a-doc") * 2),
    ],
)
def test_bad_files_raise_naming_the_file(tmp_path: Path, name: str, text: str) -> None:
    _write(tmp_path, name, text)

    with pytest.raises(KBError, match=name.replace(".", r"\.")):
        load_kb_facts(tmp_path)


def test_undecodable_file_raises(tmp_path: Path) -> None:
    (tmp_path / "payments.yaml").write_bytes(b"\xff\xfe\x00")

    with pytest.raises(KBError, match=r"payments\.yaml"):
        load_kb_facts(tmp_path)


def test_a_misnamed_yml_file_is_not_silently_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "payments.yaml", DOC.format(id="a-doc"))
    _write(tmp_path, "orders.yml", DOC.format(id="b-doc"))

    with pytest.raises(KBError, match=r"orders\.yml"):
        load_kb_facts(tmp_path)


@pytest.mark.parametrize("make", [False, True])
def test_missing_or_empty_directory_raises(tmp_path: Path, make: bool) -> None:
    target = tmp_path / "facts"
    if make:
        target.mkdir()

    with pytest.raises(KBError, match="facts"):
        load_kb_facts(target)
