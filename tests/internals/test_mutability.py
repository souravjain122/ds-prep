from ds_prep.internals.mutability import add_item, normalize_basket


def test_add_item_does_not_mutate_input() -> None:
    basket = ["x", "y", "z"]
    new_basket1 = add_item("a", basket)
    new_basket2 = add_item("b", basket)

    assert basket == ["x", "y", "z"]
    assert new_basket1 == ["x", "y", "z", "a"]
    assert new_basket2 == ["x", "y", "z", "b"]


def test_add_item_default_not_shared() -> None:
    basket1 = add_item("a")
    basket2 = add_item("b")

    assert basket1 == ["a"]
    assert basket2 == ["b"]


def test_normalize_basket_does_not_mutate_input() -> None:
    basket = ["Milk", "bread", "milk"]
    new_basket = normalize_basket(basket)

    assert new_basket == ["bread", "milk"]
    assert basket == ["Milk", "bread", "milk"]
