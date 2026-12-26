#!/usr/bin/env python3
"""
count_files.py - Diagnostic tool that lists the source files the pipeline would scan.

Uses the exact same filtering logic as ``build_dataset.py``.

Usage:
    python scripts/count_files.py [TARGET_DIR]

When TARGET_DIR is omitted, the CODEBASE_PATH configured in ``main.py`` is used.
"""

from __future__ import annotations

import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.build_dataset import DEFAULT_ROOT, walk_files  # noqa: E402


def _default_target() -> str:
    try:
        import main  # noqa: PLC0415

        return str(main.CODEBASE_PATH)
    except Exception:
        return DEFAULT_ROOT


def count_target_files(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    target_dir = args[0] if args else _default_target()

    root_path = pathlib.Path(target_dir)
    if not root_path.is_absolute():
        root_path = WORKSPACE_ROOT / root_path
    root_path = root_path.resolve()

    if not root_path.exists() or not root_path.is_dir():
        print(f"Error: the directory '{root_path}' does not exist.")
        return 1

    print("=" * 60)
    print(f"Scanning codebase: {root_path}")
    print("=" * 60)

    processable_files = walk_files(root_path)

    for idx, file_path in enumerate(processable_files, start=1):
        rel_path = file_path.relative_to(root_path)
        print(f" {idx:03d}  |  {rel_path.as_posix()}")

    print("\n" + "=" * 60)
    print(f"Total processable source files found: {len(processable_files)}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(count_target_files())
