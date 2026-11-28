"""
Utilities demonstrating Python mutability concepts through list operations.

Includes:
- normalize_basket(): Non-mutating transformation using lowercasing,
  set-based deduplication, and sorting.
- add_item(): Safe handling of mutable default arguments and returning
  a new list without modifying the input list.
"""


def normalize_basket(items: list[str]) -> list[str]:
    """Returns lowercased, de-duplicated, sorted list of items"""
    return sorted({item.lower() for item in items})


def add_item(item: str, basket: list[str] | None = None) -> list[str]:
    """Adds item and returns a new basket"""
    new_basket = basket.copy() if basket is not None else []
    new_basket.append(item)
    return new_basket
