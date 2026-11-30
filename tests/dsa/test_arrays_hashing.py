import pytest

from ds_prep.dsa.arrays_hashing import (
    can_construct,
    contains_duplicate,
    is_anagram,
    is_isomorphic,
    missing_number,
    two_sum,
)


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


def test_two_sum_works() -> None:
    assert two_sum([1, 2, 3, 4, 5, 6], 10) == [3, 5]


def test_two_sum_raises_value_error_on_empty_list() -> None:
    with pytest.raises(ValueError, match="no two numbers in nums sum to"):
        two_sum([], 5)


def test_two_sum_raises_value_error_on_no_found() -> None:
    with pytest.raises(ValueError, match="no two numbers in nums sum to"):
        two_sum([1, 2, 3, 4], 10)


def test_two_sum_doesnt_use_same_element_twice() -> None:
    assert two_sum([3, 2, 4], 6) == [1, 2]


def test_two_sum_handles_duplicates() -> None:
    assert two_sum([3, 3], 6) == [0, 1]


def test_can_construct_returns_true_if_magazine_can_build_ransom_note() -> None:
    assert can_construct("abc", "abcde") is True


def test_can_construct_returns_false_if_magazine_cannot_build_ransom_note() -> None:
    assert can_construct("abc", "abd") is False


def test_can_construct_returns_false_if_magazine_doesnt_have_enough_char() -> None:
    assert can_construct("abcc", "abcd") is False


def test_can_construct_returns_false_if_magazine_has_less_char_than_ransom_note() -> None:
    assert can_construct("abc", "ab") is False


def test_can_construct_returns_true_for_blank_strings() -> None:
    assert can_construct("", "") is True


def test_is_isomorphic_returns_true_for_isomorphic() -> None:
    assert is_isomorphic("egg", "add") is True


def test_is_isomorphic_returns_false_when_one_char_maps_to_two() -> None:
    assert is_isomorphic("foo", "bar") is False


def test_is_isomorphic_returns_false_when_two_chars_map_to_one() -> None:
    assert is_isomorphic("badc", "baba") is False


def test_is_isomorphic_returns_false_for_diff_len() -> None:
    assert is_isomorphic("ab", "abc") is False


def test_is_isomorphic_returns_true_for_blank_strings() -> None:
    assert is_isomorphic("", "") is True


def test_missing_number_returns_middle_value() -> None:
    assert missing_number([3, 0, 1]) == 2


def test_missing_number_returns_n_when_last_is_missing() -> None:
    assert missing_number([0, 1]) == 2


def test_missing_number_returns_zero_when_zero_is_missing() -> None:
    assert missing_number([1]) == 0


def test_missing_number_single_zero() -> None:
    assert missing_number([0]) == 1


def test_missing_number_returns_zero_for_empty() -> None:
    assert missing_number([]) == 0
