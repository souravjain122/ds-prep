from ds_prep.dsa.arrays_hashing import contains_duplicate


def test_contains_duplicate_returns_true_for_duplicate() -> None:
    assert contains_duplicate([1, 2, 3, 1]) is True


def test_contains_duplicate_returns_false_for_no_duplicate() -> None:
    assert contains_duplicate([1, 2, 3]) is False


def test_contains_duplicate_returns_false_for_empty() -> None:
    assert contains_duplicate([]) is False


def test_contains_duplicate_doesnt_change_input_list() -> None:
    x = [1, 2, 3, 1]
    contains_duplicate(x)

    assert x == [1, 2, 3, 1]


def test_contains_duplicate_returns_false_for_single_element() -> None:
    assert contains_duplicate([1]) is False
