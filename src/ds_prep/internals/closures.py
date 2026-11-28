"""
Utilities demonstrating Python closures and lexical scoping.

Includes:
- make_scorers(): Creates independent scoring functions using closures.
- make_counter(): Creates an independent counter using nonlocal.
"""

from collections.abc import Callable


def make_scorers(thresholds: list[float]) -> list[Callable[[float], bool]]:
    """Create scoring functions with independent threshold values."""

    def make_scorer(threshold: float) -> Callable[[float], bool]:
        def scorer(p: float) -> bool:
            return p > threshold

        return scorer

    return [make_scorer(t) for t in thresholds]


def make_counter() -> Callable[[], int]:
    """Create an independent counter using nonlocal."""
    count = 0

    def counter() -> int:
        nonlocal count
        count += 1
        return count

    return counter
