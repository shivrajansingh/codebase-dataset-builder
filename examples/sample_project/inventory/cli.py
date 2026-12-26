"""Command-line interface for the Sample Inventory Toolkit."""

from __future__ import annotations

import argparse
import json
from typing import Iterable

from .models import Inventory, Item


def parse_item(raw: str) -> Item:
    """Parse a 'sku,name,quantity,unit_price' string into an Item."""
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("expected sku,name,quantity,unit_price")
    sku, name, quantity, unit_price = parts
    return Item(sku=sku, name=name, quantity=int(quantity), unit_price=float(unit_price))


def format_report(items: Iterable[Item]) -> str:
    """Format items as a human-readable restock report."""
    lines = ["Low stock report", "----------------"]
    for item in items:
        lines.append(f"{item.sku}: {item.name} ({item.quantity} left, {item.total_value:.2f})")
    if len(lines) == 2:
        lines.append("All items are sufficiently stocked.")
    return "\n".join(lines)


def build_demo_inventory() -> Inventory:
    """Create a small inventory used by the default demo run."""
    inventory = Inventory()
    inventory.add(Item("SKU-001", "Blue notebook", quantity=8, unit_price=2.5))
    inventory.add(Item("SKU-002", "Gel pen", quantity=2, unit_price=1.25))
    inventory.add(Item("SKU-003", "Sticky notes", quantity=1, unit_price=3.0))
    return inventory


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = argparse.ArgumentParser(description="Sample Inventory Toolkit")
    parser.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="SKU,NAME,QTY,PRICE",
        help="item to add before reporting (repeatable)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the low stock report as JSON",
    )
    args = parser.parse_args(argv)

    inventory = build_demo_inventory()
    for raw in args.add:
        inventory.add(parse_item(raw))

    flagged = inventory.low_stock()
    if args.json:
        payload = [
            {"sku": item.sku, "name": item.name, "quantity": item.quantity}
            for item in flagged
        ]
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(flagged))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
