"""Splitting by scenario and the dataset builder (T2.2, ADR-0014)."""

import json
from pathlib import Path

import pytest

from tests.fakes import make_git_repo, make_output, make_record
from triagelm.config import DatasetConfig
from triagelm.data.build import build_dataset, load_reference, main
from triagelm.data.call_records import file_sha256
from triagelm.data.leakage import Reference
from triagelm.data.messages import GeneratedMessage
from triagelm.data.splits import split_groups
from triagelm.data.test_set import DatasetError, load_records
from triagelm.schemas import Intent, NoTool, SupportMessage

ROOT = Path(__file__).resolve().parents[2]
CONFIG = DatasetConfig(name="tiny_v1", seed=7, dev_share=0.25, max_similarity=0.8)
NOTHING = Reference.of([], [])
WORDS = (
    "sim",
    "bijli",
    "khana",
    "gaadi",
    "kitaab",
    "paani",
    "mausam",
    "chaabi",
    "tasveer",
    "sadak",
)


def _message(n: int, group: str, intent: Intent = Intent.OTHER) -> GeneratedMessage:
    text = f"{WORDS[n % 10]} {WORDS[n // 10 % 10]} {WORDS[(3 * n + 1) % 10]} wala sawal"
    return GeneratedMessage(
        message=SupportMessage(id=f"gen-{n:03d}", text=text),
        label=make_output(intent, NoTool()),
        group_id=group,
        doc_ids=(),
    )


def _messages(groups: int, each: int = 2, intent: Intent = Intent.OTHER) -> list[GeneratedMessage]:
    return [_message(n, f"{intent.value}-{n % groups}", intent) for n in range(groups * each)]


@pytest.mark.parametrize(("groups", "dev"), [(1, 0), (2, 1), (3, 1), (8, 2)])
def test_each_intent_gives_dev_its_share_of_groups(groups: int, dev: int) -> None:
    splits = split_groups(_messages(groups), CONFIG.dev_share, CONFIG.seed)
    assert len(splits) == groups
    assert list(splits.values()).count("dev") == dev


def test_the_draw_depends_on_the_seed_and_not_on_other_intents() -> None:
    mine, other = _messages(8), _messages(8, intent=Intent.FEEDBACK)
    alone = split_groups(mine, 0.25, 7)

    assert split_groups([*other, *reversed(mine)], 0.25, 7).items() >= alone.items()
    assert any(split_groups(mine, 0.25, seed) != alone for seed in range(5))


def test_a_group_with_several_intents_is_refused() -> None:
    mixed = [_message(1, "g"), _message(2, "g", Intent.FEEDBACK)]
    with pytest.raises(ValueError, match="several intents"):
        split_groups(mixed, 0.25, 7)


def test_no_group_crosses_splits_and_order_does_not_matter() -> None:
    messages = _messages(8)
    built = build_dataset(messages, NOTHING, CONFIG, 0.8)
    group_of = {m.message.id: m.group_id for m in messages}

    for split, records in built.records.items():
        assert {r.split for r in records} == {split}
        assert {group_of[r.message.id] for r in records} == set(built.groups[split])
    assert not set(built.groups["train"]) & set(built.groups["dev"])
    assert build_dataset(messages[::-1], NOTHING, CONFIG, 0.8) == built


def test_leaking_and_repeated_messages_are_dropped_with_the_reason() -> None:
    first, second, third = _message(1, "a"), _message(2, "b"), _message(3, "c")
    same = SupportMessage(id="gen-900", text=first.message.text.upper())
    repeat = second.model_copy(update={"message": same})
    test = make_record(record_id="gen-003")

    built = build_dataset([repeat, first, second, third], Reference.of([test], []), CONFIG, 0.8)

    assert built.dropped == {"gen-003": ("test id",), "gen-900": ("repeats an earlier message",)}
    kept = [r.message.id for records in built.records.values() for r in records]
    assert sorted(kept) == ["gen-001", "gen-002"]


def _run(tmp_path: Path, *extra: str) -> Path:
    repo = tmp_path / "repo"
    if not repo.exists():
        make_git_repo(repo)
    config = tmp_path / "dataset.yaml"
    config.write_text(CONFIG.model_dump_json(), encoding="utf-8")
    main(["--config", str(config), "--out", str(tmp_path / "out"), *extra], repo=repo)
    return tmp_path / "out" / CONFIG.name


def test_the_command_writes_loadable_files_that_match_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(ROOT)
    out = _run(tmp_path)
    manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    before = (out / "train.jsonl").read_bytes()

    total = len(manifest["dropped"])
    for split, written in manifest["splits"].items():
        records = load_records(out / f"{split}.jsonl")
        assert file_sha256(out / f"{split}.jsonl") == written["sha256"]
        assert len(records) == written["records"] == sum(written["intents"].values())
        total += len(records)
    assert total == manifest["messages"]
    assert manifest["config"]["name"] == CONFIG.name
    assert manifest["teachers"] == ["Qwen/Qwen3.8-27B"]
    _run(tmp_path)
    assert (out / "train.jsonl").read_bytes() == before


def test_missing_messages_stop_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    with pytest.raises(SystemExit, match="no messages"):
        _run(tmp_path, "--messages", str(tmp_path / "none.json"))


def test_the_reference_needs_a_promoted_frozen_set(tmp_path: Path) -> None:
    golden = ROOT / "tests" / "fixtures" / "golden_v0.jsonl"
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    with pytest.raises(ValueError, match="no frozen set"):
        load_reference(frozen, golden, ROOT / "data" / "kb", [])

    (frozen / "test_v9.jsonl").write_bytes(golden.read_bytes())
    with pytest.raises(DatasetError, match="no manifest"):
        load_reference(frozen, golden, ROOT / "data" / "kb", [])
