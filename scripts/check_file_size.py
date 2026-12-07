"""Enforce per-source-file line limits: warn above 500 lines, error at 1000 or more."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

WARN_LINE_LIMIT = 500
ERROR_LINE_LIMIT = 1000


def count_lines(path: Path) -> int:
    """Return total line count for a UTF-8 source file."""

    text = path.read_text(encoding="utf-8")
    return len(text.splitlines())


def _tracked_python_files() -> list[Path]:
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"])
    paths: list[Path] = []
    for raw in os.fsdecode(tracked).split("\0"):
        if not raw:
            continue
        candidate = Path(raw)
        if candidate.is_file():
            paths.append(candidate)
    return paths


def check_paths(paths: Sequence[Path]) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Return (warnings, errors) for the given files."""

    warnings: list[tuple[Path, int]] = []
    errors: list[tuple[Path, int]] = []
    for path in paths:
        if not path.is_file():
            continue
        lines = count_lines(path)
        if lines >= ERROR_LINE_LIMIT:
            errors.append((path, lines))
        elif lines > WARN_LINE_LIMIT:
            warnings.append((path, lines))
    return warnings, errors


def main(argv: Sequence[str] | None = None) -> int:
    """Check tracked Python files (or explicit paths) against LOC thresholds."""

    args = list(sys.argv[1:] if argv is None else argv)
    paths = [Path(arg) for arg in args] if args else _tracked_python_files()
    warnings, errors = check_paths(paths)

    for path, lines in warnings:
        print(
            f"WARNING: {path}: {lines} lines (warning threshold: >{WARN_LINE_LIMIT})",
            file=sys.stderr,
        )
    for path, lines in errors:
        print(
            f"ERROR: {path}: {lines} lines (error threshold: >={ERROR_LINE_LIMIT})",
            file=sys.stderr,
        )

    if errors:
        return 1
    if not warnings:
        print("size check: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
