from ds_prep.dsa.arrays_hashing import contains_duplicate, is_anagram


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


def test_is_anagram_returns_true_for_anagram() -> None:
    assert is_anagram("anagram", "nagaram") is True


def test_is_anagram_returns_false_for_same_char_diff_count() -> None:
    assert is_anagram("anagram", "nagarmm") is False


def test_is_anagram_returns_false_for_diff_len() -> None:
    assert is_anagram("anagram", "nagar") is False


def test_is_anagram_returns_true_for_blank_strings() -> None:
    assert is_anagram("", "") is True
