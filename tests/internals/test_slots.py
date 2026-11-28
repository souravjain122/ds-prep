import dataclasses

import pytest

from ds_prep.internals.slots import OrderPlain, OrderSlots, StoreConfig, memory_mb


def test_order_slots_has_no_instance_dict() -> None:
    order = OrderSlots(1, 100.0, 7)

    assert not hasattr(order, "__dict__")


def test_order_plain_stores_attributes_in_dict() -> None:
    order = OrderPlain(1, 100.0, 7)

    assert order.__dict__ == {"order_id": 1, "gmv": 100.0, "store_id": 7}


def test_order_slots_rejects_typo_attribute() -> None:
    order = OrderSlots(1, 100.0, 7)

    with pytest.raises(AttributeError):
        order.gvm = 1.0  # type: ignore[attr-defined]


def test_order_plain_accepts_typo_silently() -> None:
    order = OrderPlain(1, 100.0, 7)
    order.gvm = 1.0  # type: ignore[attr-defined]

    assert order.gmv == 100.0  # the real field is untouched; the typo made a new attribute
    assert "gvm" in order.__dict__


def test_slots_use_less_memory_than_plain() -> None:
    assert memory_mb(OrderSlots, 50_000) < memory_mb(OrderPlain, 50_000)


def test_memory_mb_rejects_non_positive_n() -> None:
    with pytest.raises(ValueError, match="n must be greater than zero"):
        memory_mb(OrderSlots, 0)


def test_store_config_is_immutable() -> None:
    cfg = StoreConfig(1, "DEL")

    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.city = "BLR"  # type: ignore[misc]


def test_store_config_works_as_dict_key() -> None:
    limits = {StoreConfig(1, "DEL"): 500}

    assert limits[StoreConfig(1, "DEL")] == 500  # a new, equal object finds the same entry
