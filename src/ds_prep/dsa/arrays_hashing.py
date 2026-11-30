from collections import Counter


def contains_duplicate(nums: list[int]) -> bool:
    """Return True if any value appears at least twice in nums. LC 217.

    Time: O(n). One pass; each `in` check and `add` on a set is O(1) on average,
        and the loop stops at the first repeat.
    Space: O(n). In the worst case (no duplicates) `seen` ends up holding all n values.

    Other approaches:
        Brute: O(n^2) time, O(1) space. Compare every pair (i, j) with i < j.
        Sort: O(n log n) time. Sort, then check adjacent pairs. O(n) space with
            sorted(nums); O(1) extra if mutating nums in place is allowed, so it wins
            only when memory is tight and the caller accepts the side effect.
    """
    seen: set[int] = set()

    for num in nums:
        if num in seen:
            return True
        seen.add(num)

    return False


def is_anagram(s: str, t: str) -> bool:
    """Return True if s and t are anagrams of each other. LC 242.

    Time: O(n) average.
        Counter builds a frequency dictionary for each string in O(n + m).
        Comparing the two Counters takes O(k) in the worst case.
        Since n == m and k <= n, total time is O(n).
    Space: O(k).
        Each Counter stores the frequency of distinct characters.
        k = number of distinct characters.

    Other approaches:
        Brute: O(n^2) time, O(n) space. Copy t into a list; for each char in s,
            find it in the list (O(n) scan) and remove it (O(n) shift); return
            False if any char is missing, else True if the list ends up empty.
        Sort: O(n log n) time, O(n) space. Sort both strings and compare; after the
            length check n = m, so O(n log n + m log m) = O(n log n).
        No import: O(n) time, O(1) space. Count into a dict with d.get(ch, 0) + 1
            (one +1 pass over s, one -1 pass over t, all counts must end at 0), or a
            26-slot list indexed by ord(ch) - ord("a").
    """
    if len(s) != len(t):
        return False
    return Counter(s) == Counter(t)


def two_sum(nums: list[int], target: int) -> list[int]:
    """Return indices of two numbers whose sum is equal to target. LC 1.

    Time: O(n) average
        Single pass through nums.
        Dictionary lookup and insertion take O(1) on average.

    Space: O(n)
        Dictionary stores at most n elements.

    Other approaches:
        Brute: O(n^2) time, O(1) space. Check every pair i < j (j starts at i + 1)
    """
    seen: dict[int, int] = {}

    for i, num in enumerate(nums):
        complement = target - num

        if complement in seen:
            return [seen[complement], i]

        seen[num] = i

    raise ValueError(f"no two numbers in nums sum to {target}")


def can_construct(ransom_note: str, magazine: str) -> bool:
    """Return True if ransom_note can be generated using characters in magazine. LC 383.

    Time O(n + m):
        Counter builds a frequency dictionary for each string in O(n + m).
        Since characters can only be 26 that means comparison is O(1)

    Space O(k):
        Each Counter stores the frequency of distinct characters.
        k = number of distinct characters.

    Other approaches:
        Brute: O(n^2) time, O(n) space. Copy magazine into a list; for each char in ransom_note,
            find it in the list (O(n) scan) and remove it (O(n) shift); return
            False if any char is missing, else True.

        Alt: Loop: O(n + m) time, O(k) space.
            Count both, return False if any note count exceeds the magazine count.
    """
    if len(ransom_note) > len(magazine):
        return False
    return Counter(ransom_note) <= Counter(magazine)
