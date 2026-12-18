import unicodedata
from pathlib import Path

import pytest

from triagelm.retrieval.kb import KBError, kb_fingerprint, load_kb, load_kb_docs
from triagelm.schemas import Intent, PolicySnippet

FIXTURE_KB = Path(__file__).resolve().parents[1] / "fixtures" / "kb"
VALID_FRONT = (
    "id: {id}\ntitle: A title\nintents: [refund_status]\neffective_date: 2026-01-01\n"
    "provenance: human\n"
)
A_DOC = VALID_FRONT.format(id="a-doc")
SHA256_HEX_LEN = 64


def _write(root: Path, rel: str, front: str | None = None, body: str = "Policy text.") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    head = VALID_FRONT.format(id=path.stem) if front is None else front
    path.write_text(f"---\n{head}---\n{body}\n", encoding="utf-8")
    return path


def test_load_kb_returns_policy_snippets_sorted_by_id() -> None:
    snippets = load_kb(FIXTURE_KB)
    assert all(isinstance(s, PolicySnippet) for s in snippets)
    assert [s.doc_id for s in snippets] == ["kyc-documents", "refund-timeline", "upi-reversal"]


def test_snippet_text_is_title_then_body() -> None:
    snippet = next(s for s in load_kb(FIXTURE_KB) if s.doc_id == "upi-reversal")
    title, body = snippet.text.split("\n\n", 1)
    assert title == "Failed UPI payment reversal (test fixture)"
    assert body.startswith("Test fixture only.")
    assert snippet.score == 0.0


def test_snippet_carries_doc_provenance() -> None:
    provenance = {s.doc_id: s.provenance for s in load_kb(FIXTURE_KB)}
    assert provenance == {
        "kyc-documents": "human",
        "refund-timeline": "frontier_draft",
        "upi-reversal": "open_weight",
    }


def test_load_kb_docs_reads_domain_from_folder_and_metadata() -> None:
    doc = next(d for d in load_kb_docs(FIXTURE_KB) if d.id == "refund-timeline")
    assert doc.domain == "orders"
    assert doc.intents == (Intent.REFUND_STATUS, Intent.RETURN_REQUEST)
    assert doc.effective_date.isoformat() == "2026-01-01"


def test_duplicate_ids_across_domains_raise_naming_id_and_files(tmp_path: Path) -> None:
    _write(tmp_path, "orders/same-id.md")
    _write(tmp_path, "payments/same-id.md")
    with pytest.raises(KBError, match="duplicate doc ids") as exc:
        load_kb(tmp_path)
    message = str(exc.value)
    assert "same-id" in message
    assert "orders" in message
    assert "payments" in message


def test_bom_file_loads(tmp_path: Path) -> None:
    path = tmp_path / "general" / "bom-doc.md"
    path.parent.mkdir()
    text = "---\n" + VALID_FRONT.format(id="bom-doc") + "---\nBody.\n"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert load_kb(tmp_path)[0].text == "A title\n\nBody."


def test_crlf_file_loads(tmp_path: Path) -> None:
    path = tmp_path / "general" / "crlf-doc.md"
    path.parent.mkdir()
    text = "---\n" + VALID_FRONT.format(id="crlf-doc") + "---\nLine one.\nLine two.\n"
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    assert load_kb(tmp_path)[0].text == "A title\n\nLine one.\nLine two."


def test_text_is_unicode_nfc_normalised(tmp_path: Path) -> None:
    decomposed = unicodedata.normalize("NFD", "café रिफंड")
    _write(tmp_path, "general/nfc-doc.md", body=decomposed)
    text = load_kb(tmp_path)[0].text
    assert text.endswith(unicodedata.normalize("NFC", "café रिफंड"))
    assert unicodedata.is_normalized("NFC", text)


@pytest.mark.parametrize(
    ("rel", "front", "body", "match"),
    [
        ("orders/a-doc.md", VALID_FRONT.format(id="b-doc"), "x", "must equal the file name"),
        ("orders/Bad_Id.md", VALID_FRONT.format(id="Bad_Id"), "x", r"\nid\n  String should match"),
        ("shipping/a-doc.md", None, "x", "Input should be 'orders'"),
        ("a-doc.md", None, "x", "must live at <domain>/<id>.md"),
        ("orders/x/a-doc.md", None, "x", "must live at <domain>/<id>.md"),
        ("orders/a-doc.md", A_DOC.replace("refund_status", "nope"), "x", r"intents\.0"),
        ("orders/a-doc.md", A_DOC.replace("[refund_status]", "[]"), "x", "at least 1 item"),
        (
            "orders/a-doc.md",
            A_DOC.replace("[refund_status]", "[refund_status, refund_status]"),
            "x",
            "duplicate intents",
        ),
        ("orders/a-doc.md", A_DOC.replace("A title", "'   '"), "x", r"\ntitle\n  String should"),
        (
            "orders/a-doc.md",
            A_DOC.replace("title: A title", "title: |\n  Line one\n\n  Line two"),
            "x",
            r"\ntitle\n  String should match",
        ),
        (
            "orders/a-doc.md",
            A_DOC.replace("2026-01-01", "0"),
            "x",
            r"\neffective_date\n  Input should be a valid date",
        ),
        ("orders/a-doc.md", A_DOC.replace("human", "gpt"), "x", r"\nprovenance\n  Input should"),
        (
            "orders/a-doc.md",
            A_DOC.replace("provenance: human\n", ""),
            "x",
            r"\nprovenance\n  Field",
        ),
        ("orders/a-doc.md", A_DOC + "owner: me\n", "x", "Extra inputs"),
        ("orders/a-doc.md", A_DOC + "domain: orders\n", "x", "not front-matter keys"),
        ("orders/a-doc.md", A_DOC + "id: z-doc\n", "x", r"duplicate keys \['id'\]"),
        ("orders/a-doc.md", "id: [unclosed\n", "x", "invalid YAML"),
        ("orders/a-doc.md", "- just\n- a list\n", "x", "must be a mapping"),
        ("orders/a-doc.md", None, "   ", r"\nbody\n  String should have at least 1 character"),
        ("orders/a-doc.MD", None, "x", r"extension must be lowercase '\.md'"),
    ],
    ids=[
        "id-not-stem",
        "id-not-kebab",
        "unknown-domain",
        "no-domain-folder",
        "nested-folder",
        "unknown-intent",
        "empty-intents",
        "duplicate-intents",
        "blank-title",
        "multiline-title",
        "date-not-iso",
        "unknown-provenance",
        "missing-provenance",
        "unknown-key",
        "reserved-key",
        "duplicate-yaml-key",
        "bad-yaml",
        "non-mapping",
        "blank-body",
        "uppercase-extension",
    ],
)
def test_invalid_doc_raises(
    tmp_path: Path, rel: str, front: str | None, body: str, match: str
) -> None:
    _write(tmp_path, rel, front, body)
    with pytest.raises(KBError, match=match):
        load_kb(tmp_path)


def test_missing_front_matter_raises(tmp_path: Path) -> None:
    path = tmp_path / "orders" / "a-doc.md"
    path.parent.mkdir()
    path.write_text("Just a body.\n", encoding="utf-8")
    with pytest.raises(KBError, match="missing front matter"):
        load_kb(tmp_path)


def test_unclosed_front_matter_raises(tmp_path: Path) -> None:
    path = tmp_path / "orders" / "a-doc.md"
    path.parent.mkdir()
    path.write_text("---\n" + A_DOC + "Body.\n", encoding="utf-8")
    with pytest.raises(KBError, match="not closed"):
        load_kb(tmp_path)


def test_non_utf8_file_raises_kb_error_naming_the_file(tmp_path: Path) -> None:
    path = tmp_path / "orders" / "a-doc.md"
    path.parent.mkdir()
    path.write_bytes(b"---\nid: a-doc\ntitle: caf\xe9\n---\nBody.\n")
    with pytest.raises(KBError, match=r"a-doc\.md: not valid UTF-8"):
        load_kb(tmp_path)


def test_unreadable_file_raises_kb_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, "orders/a-doc.md")

    def deny(self: Path, *args: object, **kwargs: object) -> str:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_text", deny)
    with pytest.raises(KBError, match=r"a-doc\.md: cannot read"):
        load_kb(tmp_path)


def test_symlink_in_kb_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Creating real symlinks needs admin rights on Windows, so the check is driven directly.
    linked = _write(tmp_path, "orders/a-doc.md").parent
    real_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == linked or real_is_symlink(self))
    with pytest.raises(KBError, match="symlinks are not allowed"):
        load_kb(tmp_path)


def test_missing_kb_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(KBError, match="not found"):
        load_kb(tmp_path / "nope")


def test_empty_kb_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(KBError, match="no policy docs"):
        load_kb(tmp_path)


def test_kb_fingerprint_is_stable_and_tracks_content(tmp_path: Path) -> None:
    _write(tmp_path, "orders/a-doc.md")
    _write(tmp_path, "orders/b-doc.md")
    first = kb_fingerprint(tmp_path)
    assert first == kb_fingerprint(tmp_path)
    assert len(first) == SHA256_HEX_LEN
    _write(tmp_path, "orders/b-doc.md", body="Policy text, edited.")
    assert kb_fingerprint(tmp_path) != first


def test_kb_fingerprint_tracks_metadata(tmp_path: Path) -> None:
    _write(tmp_path, "orders/a-doc.md")
    before = kb_fingerprint(tmp_path)
    _write(
        tmp_path,
        "orders/a-doc.md",
        front=A_DOC.replace("provenance: human", "provenance: frontier_draft"),
    )
    assert kb_fingerprint(tmp_path) != before


def test_kb_fingerprint_ignores_bom_and_line_endings(tmp_path: Path) -> None:
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    _write(lf, "orders/a-doc.md", body="Line one.\nLine two.")
    doc = crlf / "orders" / "a-doc.md"
    doc.parent.mkdir(parents=True)
    text = (lf / "orders" / "a-doc.md").read_text(encoding="utf-8").replace("\n", "\r\n")
    doc.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert kb_fingerprint(crlf) == kb_fingerprint(lf)
