"""
Check the notebooks a CI job has just executed: a cell that raised fails the check (#152).

``jupyter nbconvert --execute --output-dir executed`` writes each executed notebook to
``executed/``. This script reads those copies. Until 2.6.0 the jobs read the notebooks in
``notebooks/``, whose outputs are whatever was last saved, so the check could not see the run.

- A code cell with an error output fails the check, naming the notebook, the cell and the
  exception.
- Text on stderr that mentions a warning is printed as a GitHub Actions warning and does not fail.
- A folder without notebooks fails, and so does a notebook of ``--expected`` that has no executed
  copy: a check that read nothing has checked nothing.

Usage::

    python scripts/check_executed_notebooks.py executed --expected notebooks
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _text(output: dict[str, Any]) -> str:
    """The text of a stream output, which the format stores as a string or a list of lines."""
    text = output.get("text", "")
    return "".join(text) if isinstance(text, list) else str(text)


def read_notebook(path: Path) -> tuple[list[str], list[str]]:
    """The errors and the warnings that the executed notebook at ``path`` holds."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []
    for number, cell in enumerate(notebook.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        for output in cell.get("outputs", []):
            kind = output.get("output_type")
            if kind == "error":
                errors.append(
                    f"{path.name}, cell {number}: {output.get('ename', 'an error')}: "
                    f"{output.get('evalue', '')}"
                )
            elif kind == "stream" and output.get("name") == "stderr":
                text = _text(output)
                if "warning" in text.lower():
                    first = next(line for line in text.splitlines() if line.strip())
                    warnings.append(f"{path.name}, cell {number}: {first.strip()[:200]}")
    return errors, warnings


def check(executed: Path, expected: Path | None = None) -> tuple[list[str], list[str], int]:
    """The errors and warnings of every notebook in ``executed``, and how many were read."""
    paths = sorted(executed.glob("*.ipynb"))
    errors: list[str] = []
    warnings: list[str] = []
    if not paths:
        errors.append(f"{executed} holds no notebook: nothing was executed")
    if expected is not None:
        run = {path.name for path in paths}
        errors += [
            f"{source.name} has no executed copy in {executed}"
            for source in sorted(expected.glob("*.ipynb"))
            if source.name not in run
        ]
    for path in paths:
        found_errors, found_warnings = read_notebook(path)
        errors += found_errors
        warnings += found_warnings
    return errors, warnings, len(paths)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0].strip())
    parser.add_argument("executed", type=Path, help="the folder of executed notebooks")
    parser.add_argument(
        "--expected", type=Path, help="the folder of the notebooks that each must have been run"
    )
    arguments = parser.parse_args(argv)
    errors, warnings, count = check(arguments.executed, arguments.expected)
    for warning in warnings:
        print(f"::warning::{_escape(warning)}")
    for error in errors:
        print(f"::error::{_escape(error)}")
    print(f"Read {count} executed notebooks: {len(errors)} errors, {len(warnings)} warnings.")
    return 1 if errors else 0


def _escape(message: str) -> str:
    """A message as a GitHub Actions workflow command carries it on one line."""
    return message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


if __name__ == "__main__":
    sys.exit(main())
