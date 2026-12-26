#!/usr/bin/env python3
"""
split_jsonl.py - Split a large JSONL file into smaller chunk files.

Usage:
    python scripts/helper/split_jsonl.py data.jsonl --output parts/ --limit 100

Output files are named ``<input>_part_1.jsonl``, ``<input>_part_2.jsonl``, ...
"""

from __future__ import annotations

import argparse
import pathlib
import sys


def split_jsonl(input_file: str, output_dir: str, entries_per_file: int = 100) -> int:
    """Split *input_file* into files holding at most *entries_per_file* non-empty lines."""
    if entries_per_file < 1:
        print("Error: entries per file must be at least 1.")
        return 1

    source = pathlib.Path(input_file).resolve()
    destination_dir = pathlib.Path(output_dir).resolve()

    if not source.is_file():
        print(f"Error: the file {source} was not found.")
        return 1

    destination_dir.mkdir(parents=True, exist_ok=True)
    base_name = source.stem

    file_count = 0
    entry_count = 0
    out_handle = None
    try:
        with source.open("r", encoding="utf-8") as infile:
            for line in infile:
                if not line.strip():
                    continue
                if entry_count % entries_per_file == 0:
                    if out_handle is not None:
                        out_handle.close()
                    file_count += 1
                    output_path = destination_dir / f"{base_name}_part_{file_count}.jsonl"
                    out_handle = output_path.open("w", encoding="utf-8")
                out_handle.write(line if line.endswith("\n") else line + "\n")
                entry_count += 1
                if entry_count % 1000 == 0:
                    print(f"Processed {entry_count} entries...", end="\r")
        if out_handle is not None:
            out_handle.close()
            out_handle = None
    except OSError as exc:
        print(f"\nAn error occurred: {exc}")
        return 1
    finally:
        if out_handle is not None:
            out_handle.close()

    if entry_count == 0:
        print(f"No entries found in {source}; nothing was split.")
        return 1

    print(f"\nSuccessfully split {source} ({entry_count} entries) into {file_count} files.")
    print(f"Files are located in: {destination_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Split a large JSONL file into smaller chunks."
    )
    parser.add_argument("input", help="Path to the input JSONL file.")
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Directory where split files will be saved (default: '<input folder>/parts').",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=100,
        help="Number of entries per file (default: 100).",
    )
    args = parser.parse_args(argv)

    output_dir = args.output
    if output_dir is None:
        output_dir = str(pathlib.Path(args.input).resolve().parent / "parts")
    return split_jsonl(args.input, output_dir, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
