"""
Report the external links that Sphinx's link check found broken, as warnings (#152).

The HTML build fails on a broken internal link or anchor (``-W``; ``myst.xref_missing``). An
external link fails for reasons outside this repository, such as a site that is down or that
refuses automated requests, so this script prints each broken or timed-out one as a GitHub
Actions warning on its page and line, adds the counts to the job summary, and passes. Until
2.6.0 the step ran ``sphinx-build -b linkcheck ... || true`` and reported nothing.

It fails when the check did not run: the output file is missing, or holds no link.

Usage::

    python scripts/report_broken_links.py docs/_build/linkcheck/output.json --source docs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# The statuses of Sphinx's link check that are reported; the others are working, redirected,
# ignored, unchecked (a local file) or rate-limited
REPORTED = ("broken", "timeout")


def read(path: Path) -> list[dict[str, Any]]:
    """The link check's records, one per link: filename, lineno, status, code, uri and info."""
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: the link check did not run")
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    if not records:
        raise SystemExit(f"{path} holds no link: the link check read nothing")
    return records


def annotation(record: dict[str, Any], source: str) -> str:
    """A GitHub Actions warning on the page and line of a broken link."""
    page = _escape_property(f"{source}/{record['filename']}")
    message = _escape_data(f"{record['uri']} is {record['status']}: {record['info']}")
    return f"::warning file={page},line={record['lineno']}::{message}"


def summary(counts: Counter[str]) -> str:
    """One line with the number of links in each status."""
    parts = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    return f"Checked {sum(counts.values())} links: {parts}."


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0].strip())
    parser.add_argument("output", type=Path, help="the link check's output.json")
    parser.add_argument(
        "--source", default="docs", help="the documentation's source folder, from the root"
    )
    arguments = parser.parse_args(argv)
    records = read(arguments.output)
    counts = Counter(str(record["status"]) for record in records)
    for record in records:
        if record["status"] in REPORTED:
            print(annotation(record, arguments.source))
    line = summary(counts)
    print(line)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as out:
            out.write(f"### External links\n\n{line}\n")
    return 0


def _escape_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_property(text: str) -> str:
    return _escape_data(text).replace(":", "%3A").replace(",", "%2C")


if __name__ == "__main__":
    sys.exit(main())
