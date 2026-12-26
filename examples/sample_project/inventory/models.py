"""Data models for the Sample Inventory Toolkit."""

from __future__ import annotations

from dataclasses import dataclass

LOW_STOCK_THRESHOLD = 3
DEFAULT_CURRENCY = "USD"


@dataclass
class Item:
    """A single warehouse item with a SKU, quantity, and unit price."""

    sku: str
    name: str
    quantity: int = 0
    unit_price: float = 0.0

    def __post_init__(self) -> None:
        """Validate the item fields after initialization."""
        if not self.sku.strip():
            raise ValueError("sku must not be empty")
        if self.quantity < 0:
            raise ValueError("quantity must be non-negative")
        if self.unit_price < 0:
            raise ValueError("unit_price must be non-negative")

    @property
    def total_value(self) -> float:
        """Return the total value of this item in stock."""
        return round(self.quantity * self.unit_price, 2)

    def restock(self, amount: int) -> int:
        """Add amount units to stock and return the new quantity."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.quantity += amount
        return self.quantity


class Inventory:
    """An in-memory collection of items keyed by SKU."""

    def __init__(self) -> None:
        self._items: dict[str, Item] = {}

    def add(self, item: Item) -> None:
        """Add an item, rejecting duplicate SKUs."""
        if item.sku in self._items:
            raise KeyError(f"duplicate sku: {item.sku}")
        self._items[item.sku] = item

    def remove(self, sku: str) -> Item:
        """Remove and return the item with the given SKU."""
        if sku not in self._items:
            raise KeyError(f"unknown sku: {sku}")
        return self._items.pop(sku)

    def find(self, sku: str) -> Item | None:
        """Return the item for sku, or None when it is not stocked."""
        return self._items.get(sku)

    def low_stock(self, threshold: int = LOW_STOCK_THRESHOLD) -> list[Item]:
        """Return items at or below threshold, sorted by quantity then SKU."""
        return sorted(
            (item for item in self._items.values() if item.quantity <= threshold),
            key=lambda item: (item.quantity, item.sku),
        )

    def total_value(self) -> float:
        """Return the combined value of every item in the inventory."""
        return round(sum(item.total_value for item in self._items.values()), 2)
