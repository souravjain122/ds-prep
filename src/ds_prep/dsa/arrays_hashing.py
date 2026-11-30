from collections import Counter, defaultdict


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


def _char_position_groups(text: str) -> list[list[int]]:
    """Group the positions of each character, in order of first appearance.

    "egg" -> [[0], [1, 2]]: 'e' sits at 0, 'g' at 1 and 2.
    """
    positions: defaultdict[str, list[int]] = defaultdict(list)
    for i, char in enumerate(text):
        positions[char].append(i)
    return list(positions.values())


def is_isomorphic(s: str, t: str) -> bool:
    """Return True if s and t are isomorphic. LC 205.

    Isomorphic: the characters of s can be replaced one-to-one to get t, so
    equal characters in s sit at exactly the same positions as equal characters in t.
    Implemented by comparing the position groups of both strings.

    Time: O(n).
        Building the groups is one pass over each string, O(n) + O(m); comparing
        the two lists touches each stored index once. After the length check n = m.
    Space: O(n).
        Each dict has at most k keys, but its lists together hold all n positions,
        so the total stored is n integers per string (keys x size of each value).

    Other approaches:
        Two maps: O(n) time, O(k) space (k = distinct characters, <= 256 for ASCII,
            so O(1)). Walk s and t together with s_to_t and t_to_s; return False if
            a is already mapped to another b, or b to another a. The reverse map is
            what catches "badc"/"baba".
        Brute: O(n^2) time, O(1) space. For every pair (i, j), check
            s[i] == s[j] if and only if t[i] == t[j].
    """
    if len(s) != len(t):
        return False
    return _char_position_groups(s) == _char_position_groups(t)


def missing_number(nums: list[int]) -> int:
    """Return the one number in [0, n] that is missing from nums. LC 268.

    nums holds n distinct numbers from 0..n (n + 1 possible values), so exactly one
    is absent. 0 + 1 + ... + n = n(n + 1) / 2 (pair 0 with n, 1 with n - 1, ...),
    and the missing number is that expected sum minus the actual sum.

    Time: O(n). sum(nums) is one pass; the formula is O(1).
    Space: O(1). Two integers, whatever n is. (Python ints are arbitrary
        precision, so the sum can't overflow; in C/Java use XOR or long.)

    Other approaches:
        Brute: O(n^2) time, O(1) space. For each k in range(n + 1), check
            k not in nums (O(n) list scan) and return the first one missing.
        Sort: O(n log n) time, O(n) space with sorted(nums). Return the first i
            where s[i] != i, else n.
        Set: O(n) time, O(n) space. Build set(nums) once, then check 0..n against it.
        XOR: O(n) time, O(1) space. XOR every index 0..n and every value; pairs
            cancel (x ^ x = 0), leaving the missing number. No large intermediate sum.
    """
    n = len(nums)
    return n * (n + 1) // 2 - sum(nums)
