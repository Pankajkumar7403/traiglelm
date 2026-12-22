"""KB v1 writer against a fake teacher (T2.1c)."""

import inspect
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.chat_fakes import ScriptedTransport, chat_completion
from tests.fakes import make_git_repo
from triagelm.data.generation.kb_writer import main
from triagelm.inference.http import HttpResponse
from triagelm.retrieval.kb import load_kb_docs

FACT = """\
- id: {id}
  intents: [wallet_issue]
  effective_date: 2026-01-01
  topic: {topic}
  facts:
    cap: {{max: 10000, unit: rupees}}
"""
FACTS = FACT.format(id="wallet-caps", topic="wallet_caps")
TWO = FACTS + FACT.format(id="wallet-top-ups", topic="wallet_top_ups")
V0_DOC = """\
---
id: wallet-limits
title: Wallet balance limits
intents: [wallet_issue]
effective_date: 2026-01-01
provenance: frontier_draft
---
Secretive original wording that the teacher must never be shown by anybody at all.
"""
BODY = "We let a wallet hold up to 10,000 rupees. " + " ".join(["plain"] * 50)
DRAFT = json.dumps({"title": "Wallet caps: what to know", "body": BODY})
USAGE = {"usage": {"prompt_tokens": 100, "completion_tokens": 40}, "model": "served-qwen"}
ROOT = Path(__file__).resolve().parents[2]


def _draft(content: str = DRAFT) -> HttpResponse:
    return chat_completion(content, top=USAGE)


def _verdict(*problems: str) -> HttpResponse:
    return chat_completion(json.dumps({"problems": list(problems)}), top=USAGE)


GOOD = (_draft(), _verdict())


class Run:
    def __init__(self, tmp_path: Path, facts: str = FACTS) -> None:
        self.facts, v0 = tmp_path / "facts" / "payments.yaml", tmp_path / "kb" / "payments"
        self.facts.parent.mkdir()
        v0.mkdir(parents=True)
        self.facts.write_text(facts, encoding="utf-8")
        (v0 / "wallet-limits.md").write_text(V0_DOC, encoding="utf-8")
        self.out = tmp_path / "kb_v1"
        self.repo = make_git_repo(tmp_path / "repo")
        self.config = tmp_path / "teacher.yaml"
        source = (ROOT / "configs" / "teacher.yaml").read_text(encoding="utf-8")
        self.config.write_text(source, encoding="utf-8")
        self.argv = ["--config", str(self.config), "--facts", str(self.facts.parent)]
        self.argv += ["--reference-kb", str(tmp_path / "kb"), "--out", str(self.out)]

    def __call__(self, transport: ScriptedTransport, *extra: str) -> int:
        env = {"CEREBRAS_API_KEY": "secret-key"}
        return main([*self.argv, *extra], transport=transport, env=env, repo=self.repo)

    def manifest(self) -> dict[str, Any]:
        return json.loads((self.out / "MANIFEST.json").read_text(encoding="utf-8"))["docs"]

    def written(self) -> list[str]:
        return sorted(p.stem for p in self.out.rglob("*.md"))


def _sent(transport: ScriptedTransport, call: int) -> str:
    return json.dumps(transport.calls[call][2])


def test_writes_a_verified_open_weight_doc_and_its_record(tmp_path: Path) -> None:
    run, transport = Run(tmp_path), ScriptedTransport(*GOOD)

    assert run(transport) == 0

    (doc,) = load_kb_docs(run.out)
    assert (doc.id, doc.domain, doc.provenance) == ("wallet-caps", "payments", "open_weight")
    assert (doc.title, doc.body) == ("Wallet caps: what to know", BODY)
    assert "Secretive" not in _sent(transport, 0) + _sent(transport, 1)
    record = run.manifest()["wallet-caps"]
    assert (record["model"], record["weights"]) == ("qwen-3.8-27b", "Qwen/Qwen3.8-27B")
    assert (record["licence"], record["drafts"]) == ("apache-2.0", 1)
    assert (record["prompt_tokens"], record["completion_tokens"]) == (200, 80)
    assert record["decoding"]["temperature"] == 0.7
    assert record["served_models"] == ["served-qwen"]
    assert len(record["recipe_sha256"]) == 64
    assert "secret-key" not in (run.out / "MANIFEST.json").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("first", "problem"),
    [
        ([_draft("not json")], "exactly title and body"),
        ([_draft(json.dumps({"title": "Caps", "body": "Too short."}))], "50 to 200 words"),
        ([_draft(), _verdict("the cap is per month")], "the cap is per month"),
        ([_draft(), chat_completion("looks fine")], "could not be verified"),
    ],
)
def test_a_rejected_draft_is_retried_with_the_problem_named(
    tmp_path: Path, first: list[HttpResponse], problem: str
) -> None:
    run, transport = Run(tmp_path), ScriptedTransport(*first, *GOOD)

    assert run(transport) == 0
    assert problem in _sent(transport, len(first))
    assert run.manifest()["wallet-caps"]["drafts"] == 2


def test_the_log_names_problem_kinds_but_never_quotes_a_draft(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    copied = "Secretive original wording that the teacher must never be shown"
    overlap = _draft(json.dumps({"title": "Caps", "body": f"{BODY} {copied}."}))
    run, transport = Run(tmp_path), ScriptedTransport(overlap, _draft(), _verdict("bad cap"), *GOOD)

    assert run(transport) == 0
    assert "secretive original wording" in _sent(transport, 1)  # the draft's own words, to fix
    assert "too close to an existing document" in caplog.text
    assert "teacher found 1 problems" in caplog.text
    assert "secretive" not in caplog.text.lower()
    assert "bad cap" not in caplog.text


def test_an_empty_reply_is_not_asked_again_word_for_word(tmp_path: Path) -> None:
    run, transport = Run(tmp_path), ScriptedTransport(chat_completion(None), *GOOD)

    assert run(transport) == 0
    first, second = (transport.calls[i][2]["messages"] for i in (0, 1))
    assert second[:-1] == first
    assert second[-1]["role"] == "user"
    assert run.manifest()["wallet-caps"]["prompt_tokens"] is None


def test_one_doc_failing_every_draft_does_not_stop_the_others(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = Run(tmp_path, TWO)
    transport = ScriptedTransport(*[_draft("nope")] * 4, *GOOD)

    assert run(transport) == 1
    assert run.written() == ["wallet-top-ups"]
    assert list(run.manifest()) == ["wallet-top-ups"]
    assert "wallet-caps passed (400 prompt + 160 completion tokens)" in caplog.text  # still paid


def test_an_endpoint_failure_keeps_finished_docs(tmp_path: Path) -> None:
    run = Run(tmp_path, TWO)

    with pytest.raises(SystemExit, match="rerun"):
        run(ScriptedTransport(*GOOD, HttpResponse(401, b"bad key")))

    assert run.written() == list(run.manifest()) == ["wallet-caps"]


def test_limit_writes_only_that_many_and_a_rerun_spends_nothing_on_them(tmp_path: Path) -> None:
    run = Run(tmp_path, TWO)

    assert run(ScriptedTransport(*GOOD), "--limit", "1") == 0
    assert run.written() == ["wallet-caps"]
    rest = ScriptedTransport(*GOOD)
    assert run(rest) == 0
    assert len(rest.calls) == 2
    idle = ScriptedTransport()
    assert run(idle) == 0
    assert idle.calls == []


def _change(run: Run, change: str) -> None:
    doc = run.out / "payments" / "wallet-caps.md"
    if change == "edited_doc":
        doc.write_text(doc.read_text(encoding="utf-8") + "edited\n", encoding="utf-8")
    elif change == "removed_doc":
        doc.unlink()
    elif change == "new_facts":
        run.facts.write_text(TWO.replace("wallet_top_ups", "adding_money"), encoding="utf-8")
    elif change == "fewer_facts":
        run.facts.write_text(TWO.replace("id: wallet-caps", "id: other"), encoding="utf-8")
    elif change == "new_teacher_settings":
        text = run.config.read_text(encoding="utf-8").replace(
            "temperature: 0.7", "temperature: 0.5"
        )
        run.config.write_text(text, encoding="utf-8")
    else:
        (run.out / "MANIFEST.json").write_text('{"docs": {}}', encoding="utf-8")


CHANGES = ["edited_doc", "removed_doc", "new_facts", "fewer_facts"]


@pytest.mark.parametrize("change", [*CHANGES, "new_teacher_settings", "lost_record"])
def test_any_change_stops_the_run_and_deletes_nothing(tmp_path: Path, change: str) -> None:
    run, idle = Run(tmp_path, TWO), ScriptedTransport()
    run(ScriptedTransport(*GOOD), "--limit", "1")
    _change(run, change)
    before = run.written()

    with pytest.raises(SystemExit, match="write the whole set again"):
        run(idle)
    assert idle.calls == []
    assert run.written() == before


@pytest.mark.parametrize("module", ["drafting", "kb_checks"])
def test_editing_the_prompts_or_checks_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    run, idle = Run(tmp_path, TWO), ScriptedTransport()
    run(ScriptedTransport(*GOOD), "--limit", "1")
    original = inspect.getsource

    def edited(target: ModuleType) -> str:
        suffix = "# edited" if target.__name__.endswith(module) else ""
        return original(target) + suffix

    monkeypatch.setattr(inspect, "getsource", edited)

    with pytest.raises(SystemExit, match="write the whole set again"):
        run(idle)
    assert idle.calls == []


@pytest.mark.parametrize(
    "breakage", ["no_key", "no_facts", "foreign_file", "broken_manifest", "bad_yaml"]
)
def test_setup_errors_exit_before_any_call(tmp_path: Path, breakage: str) -> None:
    run, idle = Run(tmp_path), ScriptedTransport()
    env = {} if breakage == "no_key" else {"CEREBRAS_API_KEY": "k"}
    if breakage == "no_facts":
        run.facts.unlink()
    elif breakage == "bad_yaml":
        run.config.write_text("model: [", encoding="utf-8")
    elif breakage in ("foreign_file", "broken_manifest"):
        run.out.mkdir()
        name = "notes.md" if breakage == "foreign_file" else "MANIFEST.json"
        (run.out / name).write_text("{", encoding="utf-8")

    with pytest.raises(SystemExit, match="error:"):
        main(run.argv, transport=idle, env=env, repo=run.repo)
    assert idle.calls == []


@pytest.mark.parametrize("extra", [["--limit", "-1"], ["--out", "REFERENCE"]])
def test_unsafe_arguments_are_refused(tmp_path: Path, extra: list[str]) -> None:
    run = Run(tmp_path)
    extra = [str(tmp_path / "kb") if a == "REFERENCE" else a for a in extra]

    with pytest.raises(SystemExit):
        run(ScriptedTransport(), *extra)
    assert (tmp_path / "kb" / "payments" / "wallet-limits.md").exists()
