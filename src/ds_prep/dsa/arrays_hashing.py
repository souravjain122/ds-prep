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
