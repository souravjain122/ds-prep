import copy

import pytest


@pytest.fixture
def orders() -> dict[str, list[int]]:
    return {"u1": [101, 102], "u2": [103]}


def test_shallow_copy_creates_new_outer_object(orders: dict[str, list[int]]) -> None:
    sh = dict(orders)

    assert sh is not orders
    assert sh == orders


def test_shallow_copy_shares_inner_list(orders: dict[str, list[int]]) -> None:
    sh = dict(orders)

    assert sh["u1"] is orders["u1"]
    sh["u1"].append(104)

    assert orders["u1"] == [101, 102, 104]


def test_deep_copy_shares_nothing(orders: dict[str, list[int]]) -> None:
    dp = copy.deepcopy(orders)

    assert dp is not orders
    assert dp["u1"] is not orders["u1"]
    dp["u1"].append(104)

    assert orders["u1"] == [101, 102]


def test_rebind_removes_sharing(orders: dict[str, list[int]]) -> None:
    sh = dict(orders)
    sh["u1"] = [999]

    assert orders["u1"] == [101, 102]
    assert sh["u1"] is not orders["u1"]
    assert sh["u2"] is orders["u2"]
