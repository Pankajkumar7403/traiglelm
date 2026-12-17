import pytest

from triagelm.data.agreement import cohen_kappa


def test_perfect_agreement_is_one() -> None:
    assert cohen_kappa(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)


def test_textbook_two_by_two_case() -> None:
    # yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> observed 0.7, expected 0.5*0.6 + 0.5*0.4 = 0.5.
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_chance_level_agreement_is_zero() -> None:
    assert cohen_kappa(["x", "x", "y", "y"], ["x", "y", "x", "y"]) == pytest.approx(0.0)


def test_labels_seen_by_only_one_annotator_count() -> None:
    # observed 2/3; expected: a=(x 2/3, y 1/3), b=(x 1/3, y 1/3, z 1/3) -> 2/9 + 1/9 = 1/3.
    assert cohen_kappa(["x", "x", "y"], ["x", "z", "y"]) == pytest.approx(
        (2 / 3 - 1 / 3) / (1 - 1 / 3)
    )


def test_unequal_lengths_raise() -> None:
    with pytest.raises(ValueError, match="same items"):
        cohen_kappa(["a"], ["a", "b"])


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="no items"):
        cohen_kappa([], [])


def test_single_shared_label_is_undefined() -> None:
    with pytest.raises(ValueError, match="undefined"):
        cohen_kappa(["a", "a"], ["a", "a"])


def test_one_constant_annotator_gives_zero() -> None:
    assert cohen_kappa(["a", "a", "a", "a"], ["a", "a", "b", "b"]) == pytest.approx(0.0)


def test_systematic_disagreement_is_negative() -> None:
    assert cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)
