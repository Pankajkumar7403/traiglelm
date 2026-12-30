"""The eval CLI end to end on a fake transport (T1.3c2). No network, no paid API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import pytest
import yaml

from tests.chat_fakes import FAKE_API_KEY, ScriptedTransport, chat_completion, make_chat_config
from tests.fakes import few_shot_record, make_git_repo, make_output, make_record
from triagelm.data.call_records import file_sha256
from triagelm.data.few_shot import select_few_shots
from triagelm.evaluation.cli import RECORDED_PACKAGES, environment, main
from triagelm.evaluation.report import RunReport
from triagelm.inference.http import HttpResponse
from triagelm.inference.prompt import PROMPT_VERSION, few_shot_sha256
from triagelm.schemas import Language, ToolName

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 18, 18, tzinfo=UTC)
ENV = {"EXAMPLE_API_KEY": FAKE_API_KEY}
N_ITEMS = 2


def _files(tmp_path: Path) -> list[str]:
    """Writes a model config, an eval config and a dataset; returns the matching CLI flags."""
    model = tmp_path / "model.yaml"
    model.write_text(yaml.safe_dump(make_chat_config().model_dump(mode="json")), encoding="utf-8")
    config = tmp_path / "eval.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "n_resamples": 20,
                "confidence": 0.9,
                "seed": 1,
                "retrieval_k": 2,
                "kb_dir": str(ROOT / "tests" / "fixtures" / "kb"),
                "reports_dir": str(tmp_path / "reports"),
            }
        ),
        encoding="utf-8",
    )
    dataset = tmp_path / "set.jsonl"
    records = [make_record(split="test_frozen", record_id=f"t{i}") for i in range(N_ITEMS)]
    dataset.write_text("".join(f"{r.model_dump_json()}\n" for r in records), encoding="utf-8")
    return ["--model", str(model), "--config", str(config), "--dataset", str(dataset)]


def _valid() -> HttpResponse:
    return chat_completion(make_output().model_dump_json())


def test_a_run_writes_a_report_with_system_and_environment(tmp_path: Path) -> None:
    flags = [*_files(tmp_path), "--system", "frontier-x", "--server-info", "vLLM 0.11, 1xT4"]
    transport = ScriptedTransport(*[_valid()] * N_ITEMS)
    run_dir = main(flags, transport=transport, env=ENV, now=lambda: NOW, repo=ROOT)
    report = RunReport.model_validate_json((run_dir / "metrics.json").read_text(encoding="utf-8"))
    metadata = report.metadata
    assert run_dir.name == "20261218T180000Z-frontier-x"
    assert metadata.system_info is not None
    assert metadata.system_info.prompt_version == PROMPT_VERSION
    assert metadata.environment == environment("vLLM 0.11, 1xT4")
    assert report.metrics.json_validity.value == 1.0


def test_the_environment_records_python_platform_and_packages() -> None:
    env = environment(None)
    assert set(env.packages) == set(RECORDED_PACKAGES)
    assert env.packages["pydantic"] != "not installed"
    assert env.python.count(".") == 2


def test_a_missing_package_is_recorded_not_fatal() -> None:
    assert environment(None, ["no-such-package-x"]).packages == {
        "no-such-package-x": "not installed"
    }


def _outage() -> ScriptedTransport:
    return ScriptedTransport(_valid(), *[HttpResponse(status=503, body=b"down")] * 3)


def test_an_outage_on_committed_code_exits_with_a_resume_hint(tmp_path: Path) -> None:
    flags, repo = [*_files(tmp_path), "--system", "frontier-x"], make_git_repo(tmp_path / "repo")
    with pytest.raises(SystemExit) as info:
        main(flags, transport=_outage(), env=ENV, now=lambda: NOW, repo=repo)
    message = str(info.value.code)
    assert message.startswith("error: gave up after 3 attempts")
    assert message.endswith("rerun the same command to resume")
    assert "\n" not in message
    assert FAKE_API_KEY not in message
    resumed = main(
        flags, transport=ScriptedTransport(_valid()), env=ENV, now=lambda: NOW, repo=repo
    )
    report = RunReport.model_validate_json((resumed / "metrics.json").read_text(encoding="utf-8"))
    assert report.metadata.resumed_items == 1


def test_an_outage_on_uncommitted_code_says_nothing_was_kept(tmp_path: Path) -> None:
    repo = make_git_repo(tmp_path / "repo")
    (repo / "edit.txt").write_text("uncommitted", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"nothing was checkpointed \(uncommitted changes\)"):
        main([*_files(tmp_path), "--system", "x"], transport=_outage(), env=ENV, repo=repo)
    assert not (tmp_path / "reports" / ".checkpoints").exists()


def test_a_missing_key_fails_before_any_call(tmp_path: Path) -> None:
    transport = ScriptedTransport()
    with pytest.raises(SystemExit, match="EXAMPLE_API_KEY is not set") as info:
        main([*_files(tmp_path), "--system", "x"], transport=transport, env={}, repo=ROOT)
    assert "resume" not in str(info.value.code)
    assert transport.calls == []


def test_a_missing_dataset_exits_with_one_line(tmp_path: Path) -> None:
    flags = [*_files(tmp_path)[:-1], str(tmp_path / "missing.jsonl"), "--system", "x"]
    with pytest.raises(SystemExit, match=r"missing\.jsonl"):
        main(flags, transport=ScriptedTransport(), env=ENV, repo=ROOT)


def test_a_missing_model_config_exits_with_one_line(tmp_path: Path) -> None:
    flags = ["--model", str(tmp_path / "nope.yaml"), *_files(tmp_path)[2:], "--system", "x"]
    with pytest.raises(SystemExit, match=r"nope\.yaml"):
        main(flags, transport=ScriptedTransport(), env=ENV, repo=ROOT)


def test_outside_a_git_repo_the_run_refuses_to_start(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="cannot read the git commit"):
        main(
            [*_files(tmp_path), "--system", "x"],
            transport=ScriptedTransport(),
            env=ENV,
            repo=tmp_path,
        )


def test_few_shots_are_sent_and_their_hash_is_recorded(tmp_path: Path) -> None:
    train = tmp_path / "train.jsonl"
    records = [few_shot_record(t, lang) for t in get_args(ToolName) for lang in Language]
    train.write_text("".join(f"{r.model_dump_json()}\n" for r in records), encoding="utf-8")
    settings = {"train": str(train), "train_sha256": file_sha256(train), "seed": 1}
    config = tmp_path / "few_shot.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    flags = [*_files(tmp_path), "--system", "few-shot-x", "--few-shots", str(config)]
    transport = ScriptedTransport(*[_valid()] * N_ITEMS)
    run_dir = main(flags, transport=transport, env=ENV, now=lambda: NOW, repo=ROOT)

    report = RunReport.model_validate_json((run_dir / "metrics.json").read_text(encoding="utf-8"))
    info = report.metadata.system_info
    assert info is not None
    assert info.few_shot_sha256 == few_shot_sha256(select_few_shots(records, seed=1))
    roles = [m["role"] for m in transport.calls[0][2]["messages"]]
    assert roles == ["system", *["user", "assistant"] * 9, "user"]


def test_a_missing_few_shot_file_is_one_line_before_any_call(tmp_path: Path) -> None:
    config = tmp_path / "few_shot.yaml"
    settings = {"train": str(tmp_path / "none.jsonl"), "train_sha256": "0" * 64, "seed": 1}
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    flags = [*_files(tmp_path), "--system", "few-shot-x", "--few-shots", str(config)]
    transport = ScriptedTransport()
    with pytest.raises(SystemExit, match=r"error: .*none\.jsonl"):
        main(flags, transport=transport, env=ENV, now=lambda: NOW, repo=ROOT)
    assert transport.calls == []


@pytest.mark.parametrize("text", ["train: [", "seed: 1"], ids=["not yaml", "missing keys"])
def test_a_bad_few_shot_config_is_one_line(tmp_path: Path, text: str) -> None:
    config = tmp_path / "few_shot.yaml"
    config.write_text(text, encoding="utf-8")
    flags = [*_files(tmp_path), "--system", "few-shot-x", "--few-shots", str(config)]
    with pytest.raises(SystemExit) as info:
        main(flags, transport=ScriptedTransport(), env=ENV, now=lambda: NOW, repo=ROOT)
    assert str(info.value.code).startswith("error: ")
    assert "\n" not in str(info.value.code)
