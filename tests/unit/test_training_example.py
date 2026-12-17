"""TrainingExample is the provenance and split gate in front of training (ADR-0005)."""

import pytest
from pydantic import ValidationError

from tests.fakes import make_record, make_snippet
from triagelm.schemas import Provenance, Split, TrainingExample


@pytest.mark.parametrize("provenance", ["human", "open_weight"])
def test_accepts_trainable_train_record_with_trainable_context(provenance: Provenance) -> None:
    example = TrainingExample(
        record=make_record(provenance=provenance),
        context=(make_snippet("a", "human"), make_snippet("b", "open_weight")),
    )
    assert [s.doc_id for s in example.context] == ["a", "b"]


def test_context_defaults_to_empty() -> None:
    assert TrainingExample(record=make_record()).context == ()


@pytest.mark.parametrize("split", ["dev", "test_frozen"])
def test_rejects_records_outside_the_train_split(split: Split) -> None:
    with pytest.raises(ValidationError, match=rf"record 'r1' is in split '{split}'"):
        TrainingExample(record=make_record(split=split))


def test_rejects_frontier_drafted_record() -> None:
    with pytest.raises(ValidationError, match=r"record 'r1' has provenance 'frontier_draft'"):
        TrainingExample(record=make_record(provenance="frontier_draft"))


def test_rejects_frontier_drafted_context_and_names_the_docs() -> None:
    context = (
        make_snippet("ok"),
        make_snippet("z-doc", "frontier_draft"),
        make_snippet("a-doc", "frontier_draft"),
    )
    with pytest.raises(
        ValidationError, match=r"context docs \['a-doc', 'z-doc'\] are not trainable"
    ):
        TrainingExample(record=make_record(), context=context)


def test_context_is_immutable() -> None:
    example = TrainingExample(record=make_record(), context=[make_snippet()])
    assert isinstance(example.context, tuple)
    with pytest.raises(ValidationError, match="frozen"):
        example.__setattr__("context", ())


def test_model_copy_cannot_smuggle_in_frontier_context() -> None:
    example = TrainingExample(record=make_record())
    with pytest.raises(ValidationError, match="are not trainable"):
        example.model_copy(update={"context": (make_snippet("x", "frontier_draft"),)})


def test_model_copy_cannot_swap_in_a_test_record() -> None:
    example = TrainingExample(record=make_record())
    with pytest.raises(ValidationError, match="is in split 'test_frozen'"):
        example.model_copy(update={"record": make_record(split="test_frozen")})


def test_model_copy_with_valid_update_returns_validated_copy() -> None:
    example = TrainingExample(record=make_record())
    copied = example.model_copy(update={"context": (make_snippet("new"),)}, deep=True)
    assert [s.doc_id for s in copied.context] == ["new"]
    assert example.context == ()
