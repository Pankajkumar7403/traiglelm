"""The dataset built from the committed messages (ADR-0014). Failures name ids and kinds only.

`data/processed/` is not in git, so the set is built here. `make eval-smoke` runs the leakage tests.
"""

import hashlib
from functools import cache
from pathlib import Path

from triagelm.config import load_dataset_config, load_eval_gate
from triagelm.data.build import Dataset, build_dataset, drafted_files, load_reference, to_jsonl
from triagelm.data.leakage import Reference, closest, leaks, shingles
from triagelm.data.messages import load_message_set
from triagelm.schemas import Intent, Language, TrainingExample

ROOT = Path(__file__).resolve().parents[2]
# A change of rule, seed or input changes these, and needs a new dataset name (ADR-0014).
NAME = "triage_v1"
SHA256 = {
    "train": "19f983087af0ee8bb09e837f3ec4ab962e62bf5bb28ae5a349b31fcc3892182b",
    "dev": "fdaa395d4017cb02c18c867fda6f9124286373bc7e076084d1717febc5426bb3",
}


def _max_leakage() -> float:
    return load_eval_gate(ROOT / "configs" / "eval_gate.yaml").max_leakage_jaccard


@cache
def _reference() -> Reference:
    golden = ROOT / load_eval_gate(ROOT / "configs" / "eval_gate.yaml").golden_set
    evals = ROOT / "data" / "eval"
    drafted = drafted_files(evals / "candidates", ROOT / "docs" / "TAXONOMY.md")
    return load_reference(evals / "frozen", golden, ROOT / "data" / "kb", drafted)


@cache
def _dataset() -> Dataset:
    messages = load_message_set(ROOT / "data" / "messages.json").messages()
    config = load_dataset_config(ROOT / "configs" / "dataset.yaml")
    return build_dataset(messages, _reference(), config, _max_leakage())


def test_the_files_are_the_reviewed_ones() -> None:
    built = {s: to_jsonl(records).encode("utf-8") for s, records in _dataset().records.items()}

    assert load_dataset_config(ROOT / "configs" / "dataset.yaml").name == NAME
    assert {split: hashlib.sha256(text).hexdigest() for split, text in built.items()} == SHA256


def test_leakage_into_train_and_dev_is_none() -> None:
    records = [r for split in _dataset().records.values() for r in split]
    found = {r.message.id: leaks(r, _reference(), _max_leakage()) for r in records}

    assert {i: kinds for i, kinds in found.items() if kinds} == {}


def test_leakage_from_dev_into_train_is_none() -> None:
    train = [shingles(r.message.text) for r in _dataset().records["train"]]
    dev = {r.message.id: shingles(r.message.text) for r in _dataset().records["dev"]}
    near = {i: closest(text, train) for i, text in dev.items()}

    assert {i: score for i, score in near.items() if score >= _max_leakage()} == {}


def test_both_splits_have_every_intent_and_language() -> None:
    for records in _dataset().records.values():
        assert {r.label.intent for r in records} == set(Intent)
        assert {r.label.language for r in records} == set(Language)


def test_every_train_record_can_be_trained_on() -> None:
    examples = [TrainingExample(record=r) for r in _dataset().records["train"]]
    assert len(examples) == 476
