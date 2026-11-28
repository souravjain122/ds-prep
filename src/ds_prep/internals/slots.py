"""
Utilities demonstrating per-instance __dict__ versus __slots__.

Includes:
- OrderPlain: an ordinary class; each instance keeps its attributes in its own __dict__.
- OrderSlots: a slotted dataclass; fixed attribute slots, no __dict__, typos rejected.
- StoreConfig: a frozen slotted dataclass; immutable and hashable, usable as a dict key.
- memory_mb(): measures the memory n instances of a class use, with tracemalloc.
"""

import gc
import logging
import tracemalloc
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class OrderPlain:
    """Ordinary class: attributes live in a per-instance __dict__."""

    def __init__(self, order_id: int, gmv: float, store_id: int) -> None:
        self.order_id = order_id
        self.gmv = gmv
        self.store_id = store_id


@dataclass(slots=True)
class OrderSlots:
    """Slotted dataclass: one fixed slot per field, no __dict__."""

    order_id: int
    gmv: float
    store_id: int


@dataclass(frozen=True, slots=True)
class StoreConfig:
    """Frozen slotted dataclass: fields can't be reassigned, so instances are hashable."""

    store_id: int
    city: str


def memory_mb(cls: type[OrderPlain] | type[OrderSlots], n: int) -> float:
    """Return the memory, in MB, allocated while building n instances of cls."""
    if n <= 0:
        raise ValueError("n must be greater than zero")

    gc.collect()  # clear leftover garbage so it doesn't distort the measurement
    tracemalloc.start()
    try:
        objs = [cls(i, i * 1.5, i % 500) for i in range(n)]  # keep a reference: nothing freed
        current, _peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    logger.debug("built %d %s objects: %.2f MB", len(objs), cls.__name__, current / 1e6)
    return current / 1e6
