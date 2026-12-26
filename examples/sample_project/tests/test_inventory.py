"""Unit tests for the Sample Inventory Toolkit."""

import unittest

from inventory.models import Inventory, Item


class ItemTests(unittest.TestCase):
    def test_total_value_multiplies_quantity_and_price(self) -> None:
        item = Item("SKU-100", "Marker", quantity=3, unit_price=1.5)
        self.assertEqual(item.total_value, 4.5)

    def test_negative_quantity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Item("SKU-101", "Marker", quantity=-1)

    def test_restock_increases_quantity(self) -> None:
        item = Item("SKU-102", "Marker", quantity=1)
        self.assertEqual(item.restock(4), 5)


class InventoryTests(unittest.TestCase):
    def test_low_stock_sorted_by_quantity_then_sku(self) -> None:
        inventory = Inventory()
        inventory.add(Item("B", "Binder", quantity=1))
        inventory.add(Item("A", "Clip", quantity=1))
        inventory.add(Item("C", "Ruler", quantity=9))
        self.assertEqual([item.sku for item in inventory.low_stock()], ["A", "B"])

    def test_duplicate_sku_is_rejected(self) -> None:
        inventory = Inventory()
        inventory.add(Item("A", "Clip", quantity=1))
        with self.assertRaises(KeyError):
            inventory.add(Item("A", "Clip", quantity=2))

    def test_find_missing_returns_none(self) -> None:
        self.assertIsNone(Inventory().find("missing"))


if __name__ == "__main__":
    unittest.main()
