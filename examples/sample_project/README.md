# Sample Inventory Toolkit

A tiny, dependency-free Python project used as demo input for Codebase Dataset Builder. It tracks warehouse items, computes stock value, and prints a restock report.

## Modules

- `inventory/models.py` - `Item`, `Inventory`, and stock constants.
- `inventory/cli.py` - command-line entry point, item parsing, and report formatting.
- `inventory/__init__.py` - package exports.

## Usage

Run the demo report from this folder:

```bash
python -m inventory.cli
```

Add extra items and print JSON instead:

```bash
python -m inventory.cli --add "SKU-004,Tape roll,2,4.5" --json
```

## Tests

```bash
python -m unittest discover -s tests
```

## Notes

This project is intentionally small and contains no real data. All SKUs, item names, and prices are examples.
