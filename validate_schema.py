#!/usr/bin/env python3
"""
validate_schema.py - Validate a generated JSONL dataset against its schema.

Usage:
    python validate_schema.py datasets/out/sample_qa.jsonl
    python validate_schema.py sample/sft_train_data.jsonl --format vertex
    python validate_schema.py datasets/out/demo.jsonl --format openai

Supports both output formats:
    vertex  - {"contents": [...], "systemInstruction": {...}}
    openai  - {"messages": [...], "metadata": {...}}
With --format auto (the default) the format is detected per line.

Exit codes: 0 = every line is valid, 1 = validation issues found, 2 = usage/IO error.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Optional

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.schema import detect_format, validate_record  # noqa: E402


def validate_jsonl(
    filepath: str | pathlib.Path,
    output_format: str = "auto",
) -> tuple[int, int, list[str]]:
    """Validate every non-empty line of *filepath*.

    Returns:
        ``(total_lines, valid_lines, issues)`` where each issue is prefixed
        with its 1-based line number.
    """
    issues: list[str] = []
    total = 0
    valid = 0

    with open(filepath, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                issues.append(f"Line {line_number}: Invalid JSON ({exc.msg})")
                continue

            line_format = output_format
            if line_format == "auto":
                line_format = detect_format(record) or "auto"
            problems = validate_record(record, line_format)
            if problems:
                for problem in problems:
                    issues.append(f"Line {line_number}: {problem}")
            else:
                valid += 1

    return total, valid, issues


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a Codebase Dataset Builder JSONL dataset against its schema."
    )
    parser.add_argument("path", help="Path to the JSONL dataset file to validate.")
    parser.add_argument(
        "--format",
        choices=["auto", "openai", "vertex"],
        default="auto",
        help="Expected record format (default: auto-detect per line).",
    )
    parser.add_argument(
        "--max-issues",
        type=int,
        default=10,
        metavar="N",
        help="Maximum number of issues to print (default: 10).",
    )
    args = parser.parse_args(argv)

    try:
        total, valid, issues = validate_jsonl(args.path, output_format=args.format)
    except OSError as exc:
        print(f"Error: could not read {args.path}: {exc}")
        return 2

    print(f"Total lines checked: {total}")
    print(f"Valid schema lines: {valid}")

    if total == 0:
        print("No records found in file.")
        return 1

    if issues:
        print("Schema issues:")
        for item in issues[: max(0, args.max_issues)]:
            print(f"  - {item}")
        if len(issues) > args.max_issues:
            print(f"  ... and {len(issues) - args.max_issues} more issues.")
        return 1

    print(f"All lines conform to the {args.format} dataset schema.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
