#!/usr/bin/env python3
"""
combine_jsonl.py - Combine every .jsonl file in a folder into one JSONL file.

Usage:
    python scripts/helper/combine_jsonl.py <folder> <output.jsonl>
"""

from __future__ import annotations

import argparse
import pathlib
import sys


def combine_jsonl(input_dir: str, output_file: str) -> int:
    """Combine all ``*.jsonl`` files directly inside *input_dir* into *output_file*.

    Args:
        input_dir: Folder containing the .jsonl files.
        output_file: Path of the combined output .jsonl file.

    Returns:
        Process exit code (0 on success, 1 when nothing was combined).
    """
    source_dir = pathlib.Path(input_dir).resolve()
    destination = pathlib.Path(output_file).resolve()

    if not source_dir.is_dir():
        print(f"Error: input folder does not exist: {source_dir}")
        return 1

    jsonl_files = sorted(source_dir.glob("*.jsonl"))
    jsonl_files = [path for path in jsonl_files if path.resolve() != destination]

    if not jsonl_files:
        print(f"No .jsonl files found in {source_dir}")
        return 1

    print(f"Found {len(jsonl_files)} files to combine.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("w", encoding="utf-8") as outfile:
            for file_path in jsonl_files:
                print(f"Combining {file_path.name}...")
                with file_path.open("r", encoding="utf-8") as infile:
                    for line in infile:
                        if line.strip():
                            outfile.write(line if line.endswith("\n") else line + "\n")
    except OSError as exc:
        print(f"An error occurred during combination: {exc}")
        return 1

    print(f"\nSuccessfully combined files into: {destination}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Combine multiple JSONL files from a folder into one."
    )
    parser.add_argument("folder", help="The folder containing .jsonl files to combine.")
    parser.add_argument("output", help="The path for the combined output file.")
    args = parser.parse_args(argv)
    return combine_jsonl(args.folder, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
