from pathlib import Path

import pytest

from ds_prep.internals.generators import read_batches, running_total


@pytest.fixture
def orders_csv(tmp_path: Path) -> Path:
    path = tmp_path / "orders.csv"
    path.write_text("order_id,gmv\n1,100.0\n2,250.5\n3,80.0\n4,120.0\n5,60.0\n")
    return path


def test_read_batches_correct_batch_sizes(orders_csv: Path) -> None:
    batches = list(read_batches(orders_csv, 2))

    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert batches[0][0] == {"order_id": "1", "gmv": "100.0"}
    assert sum(len(batch) for batch in batches) == 5


def test_read_batches_generator_exhaustion(orders_csv: Path) -> None:
    batches = read_batches(orders_csv, 2)

    assert len(list(batches)) == 3
    assert list(batches) == []


def test_read_batches_invalid_size(orders_csv: Path) -> None:
    with pytest.raises(ValueError, match="size must be greater than zero"):
        read_batches(orders_csv, 0)


def test_read_batches_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        read_batches(missing_path, 2)


def test_running_total() -> None:
    assert list(running_total([1, 2, 3])) == [1, 3, 6]


def test_running_total_empty_iterable() -> None:
    assert list(running_total([])) == []
