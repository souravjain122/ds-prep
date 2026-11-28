"""
Utilities demonstrating Python generators and lazy iteration.

Includes:
- read_batches(): Streams CSV records in batches without loading the entire file into memory.
- running_total(): Yields cumulative sums lazily from an iterable.
"""

import csv
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path


def read_batches(path: Path, size: int) -> Iterator[list[dict[str, str]]]:
    """Yield CSV records in batches without loading the entire file."""
    if size <= 0:
        raise ValueError("size must be greater than zero")
    if not path.is_file():
        raise FileNotFoundError(path)
    return _read_batches(path, size)


def _read_batches(path: Path, size: int) -> Iterator[list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        while batch := list(islice(reader, size)):
            yield batch


def running_total(values: Iterable[float]) -> Iterator[float]:
    """Yield cumulative sums lazily from an iterable."""
    total = 0.0

    for value in values:
        total += value
        yield total
