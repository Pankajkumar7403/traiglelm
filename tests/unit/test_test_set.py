import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fakes import make_record
from triagelm.data import test_set
from triagelm.data.test_set import DatasetError, load_records, main, promote_to_frozen
from triagelm.schemas import Split, SupportMessage


def _write(path: Path, *lines: str) -> Path:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _line(record_id: str = "t1", split: Split = "test_frozen") -> str:
    return make_record(
        split=split, provenance="frontier_draft", record_id=record_id
    ).model_dump_json()


def test_loads_records_in_order(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.jsonl", _line("t1"), _line("t2"))
    assert [r.message.id for r in load_records(path)] == ["t1", "t2"]


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="cannot read"):
        load_records(tmp_path / "nope.jsonl")


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        ((_line("t1"), "", _line("t2")), r"c\.jsonl:2: blank line"),
        ((_line("t1"), "{not json"), r"c\.jsonl:2: invalid record"),
        (('{"message": {"id": "t1", "text": "hi"}}',), r"c\.jsonl:1: invalid record"),
        ((_line("t1"), _line("t1")), r"c\.jsonl:2: duplicate id 't1'"),
    ],
    ids=["blank-line", "bad-json", "invalid-record", "duplicate-id"],
)
def test_bad_lines_raise_with_line_number(
    tmp_path: Path, lines: tuple[str, ...], match: str
) -> None:
    with pytest.raises(DatasetError, match=match):
        load_records(_write(tmp_path / "c.jsonl", *lines))


def test_empty_file_raises(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="no records"):
        load_records(_write(tmp_path / "c.jsonl"))


def test_promotion_writes_canonical_file_and_returns_its_digest(tmp_path: Path) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"), _line("t2"))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    digest = promote_to_frozen(candidates, frozen, "test_v0")
    written = (frozen / "test_v0.jsonl").read_bytes()
    assert digest == hashlib.sha256(written).hexdigest()
    assert written.decode("utf-8") == f"{_line('t1')}\n{_line('t2')}\n"
    assert sorted(f.name for f in frozen.iterdir()) == ["test_v0.jsonl", "test_v0.manifest.json"]


def test_promotion_never_overwrites(tmp_path: Path) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    existing = _write(frozen / "test_v0.jsonl", "original")
    with pytest.raises(DatasetError, match="already exists"):
        promote_to_frozen(candidates, frozen, "test_v0")
    assert existing.read_text(encoding="utf-8") == "original\n"


def test_promotion_refuses_records_outside_test_split(tmp_path: Path) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"), _line("t2", split="dev"))
    with pytest.raises(DatasetError, match=r"\['t2'\] are not in split 'test_frozen'"):
        promote_to_frozen(candidates, tmp_path, "test_v0")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.jsonl"]


@pytest.mark.parametrize(
    "name", ["test", "test_v0.jsonl", "../test_v0", "train_v1", "test_v0\n", "test_v\u0663"]
)
def test_promotion_refuses_bad_names(tmp_path: Path, name: str) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    with pytest.raises(DatasetError, match="name must look like"):
        promote_to_frozen(candidates, tmp_path, name)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.jsonl"]


def test_cli_promotes_and_logs_digest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    monkeypatch.setattr(test_set, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "test_v1")
    with caplog.at_level(logging.INFO, logger="triagelm.data.test_set"):
        main(["promote", str(candidates), "--name", "test_v1", "--frozen-dir", str(frozen)])
    digest = hashlib.sha256((frozen / "test_v1.jsonl").read_bytes()).hexdigest()
    assert f"1 records, sha256 {digest}" in caplog.text


def test_file_without_final_newline_loads(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    path.write_text(f"{_line('t1')}\n{_line('t2')}", encoding="utf-8")
    assert [r.message.id for r in load_records(path)] == ["t1", "t2"]


def test_command_refuses_without_an_interactive_terminal(tmp_path: Path) -> None:
    # The agent's shell is not a TTY: promotion is the human's step (CLAUDE.md, ADR-0006).
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    command = [sys.executable, "-m", "triagelm.data.test_set", "promote", str(candidates)]
    command += ["--name", "test_v2", "--frozen-dir", str(tmp_path)]
    result = subprocess.run(
        command, capture_output=True, text=True, check=False, stdin=subprocess.DEVNULL
    )
    assert result.returncode != 0
    assert "interactive terminal" in result.stderr
    assert not (tmp_path / "test_v2.jsonl").exists()


def test_cli_refuses_when_confirmation_does_not_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    monkeypatch.setattr(test_set, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    with pytest.raises(SystemExit, match="not confirmed"):
        main(["promote", str(candidates), "--name", "test_v3", "--frozen-dir", str(tmp_path)])
    assert not (tmp_path / "test_v3.jsonl").exists()


def test_promotion_writes_a_manifest(tmp_path: Path) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"), _line("t2"))
    digest = promote_to_frozen(candidates, tmp_path, "test_v0")
    manifest = json.loads((tmp_path / "test_v0.manifest.json").read_text(encoding="utf-8"))
    assert manifest == {
        "file": "test_v0.jsonl",
        "sha256": digest,
        "records": 2,
        "source": "c.jsonl",
        "provenance": {"frontier_draft": 2},
        "language": {"hinglish": 2},
        "intents": 1,
    }


def test_promotion_refuses_duplicate_texts(tmp_path: Path) -> None:
    first = make_record(split="test_frozen", record_id="t1")
    second = make_record(split="test_frozen", record_id="t2")
    same_text = f"  {first.message.text.upper()}  "
    copy = second.model_copy(update={"message": SupportMessage(id="t2", text=same_text)})
    candidates = _write(tmp_path / "c.jsonl", first.model_dump_json(), copy.model_dump_json())
    with pytest.raises(DatasetError, match=r"'t2' repeats the text of 't1'"):
        promote_to_frozen(candidates, tmp_path, "test_v0")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.jsonl"]


def test_write_once_refuses_a_target_created_meanwhile(tmp_path: Path) -> None:
    target = _write(tmp_path / "test_v0.jsonl", "original")
    with pytest.raises(DatasetError, match="already exists"):
        test_set._write_once(target, b"new")
    assert target.read_text(encoding="utf-8") == "original\n"
    assert sorted(f.name for f in tmp_path.iterdir()) == ["test_v0.jsonl"]


def test_promotion_needs_an_existing_frozen_dir(tmp_path: Path) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    with pytest.raises(DatasetError, match="does not exist"):
        promote_to_frozen(candidates, tmp_path / "missing", "test_v0")


def test_crlf_and_bom_files_load(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    path.write_bytes(("\ufeff" + f"{_line('t1')}\r\n{_line('t2')}\r\n").encode("utf-8"))
    assert [r.message.id for r in load_records(path)] == ["t1", "t2"]


def test_cli_reports_dataset_errors_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1", split="dev"))
    monkeypatch.setattr(test_set, "_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "test_v4")
    with pytest.raises(SystemExit) as exc:
        main(["promote", str(candidates), "--name", "test_v4", "--frozen-dir", str(tmp_path)])
    assert exc.value.code == 1
    assert "not in split 'test_frozen'" in capsys.readouterr().err
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.jsonl"]


def test_cli_refuses_in_process_without_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    monkeypatch.setattr(test_set, "_interactive", lambda: False)
    with pytest.raises(SystemExit) as exc:
        main(["promote", str(candidates), "--name", "test_v5", "--frozen-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.jsonl"]


@pytest.mark.parametrize(("stdin", "stdout"), [(True, True), (True, False), (False, True)])
def test_interactive_needs_both_ends_to_be_terminals(
    monkeypatch: pytest.MonkeyPatch, stdin: bool, stdout: bool
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: stdin)
    monkeypatch.setattr("sys.stdout.isatty", lambda: stdout)
    assert test_set._interactive() is (stdin and stdout)


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_cli_treats_an_aborted_prompt_as_not_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    monkeypatch.setattr(test_set, "_interactive", lambda: True)

    def aborted(_prompt: str) -> str:
        raise error

    monkeypatch.setattr("builtins.input", aborted)
    with pytest.raises(SystemExit, match="not confirmed"):
        main(["promote", str(candidates), "--name", "test_v6", "--frozen-dir", str(tmp_path)])
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.jsonl"]


def test_write_errors_become_dataset_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(_src: Path, _dst: Path) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(test_set.os, "link", no_links)
    with pytest.raises(DatasetError, match="cannot write"):
        test_set._write_once(tmp_path / "test_v0.jsonl", b"x")
    assert list(tmp_path.iterdir()) == []


def test_failed_manifest_removes_the_data_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates = _write(tmp_path / "c.jsonl", _line("t1"))
    real_write_once = test_set._write_once

    def fail_on_manifest(target: Path, payload: bytes) -> None:
        if target.name.endswith(".manifest.json"):
            raise DatasetError("disk full")
        real_write_once(target, payload)

    monkeypatch.setattr(test_set, "_write_once", fail_on_manifest)
    with pytest.raises(DatasetError, match="disk full"):
        promote_to_frozen(candidates, tmp_path, "test_v0")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["c.jsonl"]
