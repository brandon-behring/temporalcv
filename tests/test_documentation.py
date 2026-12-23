"""
The pages a new user copies from run as printed, and say what the gates mean.

In 2.3.0 the quickstart raised at its second step (issue #68), the README called ``mase``
with arguments it does not take, and about thirty places called the signal gate a
leakage detector although it HALTs on every model that works.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "docs" / "quickstart.md").exists(), reason="the documentation is not shipped here"
)

PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
TEXT_BLOCK = re.compile(r"^```text\n(.*?)^```", re.MULTILINE | re.DOTALL)
# An output shown in a comment directly under the print that makes it
SHOWN_OUTPUT = re.compile(r"^print\(.*\)\n# (.+)$", re.MULTILINE)

# Phrases that present a gate's HALT as a verdict of leakage, or its PASS as clearance
VERDICT = re.compile(
    r"definitive\W+(leakage|test)|leakage detected|you have leakage|test is definitive"
    r"|encode target position|information that shouldn't exist"
    r"|(?<!cross-)validation passed\b|safe to proceed|gates catch data leakage",
    re.IGNORECASE,
)
HISTORICAL = ("docs/audits", "docs/plans", "docs/auto_examples", "docs/_build")


def _run_page(name: str) -> dict[str, Any]:
    """Run a page's Python blocks in order, in one namespace, as a reader would."""
    text = (ROOT / name).read_text(encoding="utf-8")
    namespace: dict[str, Any] = {}
    blocks = list(PYTHON_BLOCK.finditer(text))
    assert blocks, f"{name} has no Python block"
    for match in blocks:
        line = text.count("\n", 0, match.start(1))
        code = compile("\n" * line + match.group(1), str(ROOT / name), "exec")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exec(code, namespace)  # noqa: S102
    return namespace


def _assert_shown_output_is_real(name: str, printed: str) -> None:
    """Every output the page shows is an output the page's code printed."""
    text = (ROOT / name).read_text(encoding="utf-8")
    shown = SHOWN_OUTPUT.findall(text)
    shown += [line for block in TEXT_BLOCK.findall(text) for line in block.splitlines()]
    assert shown, f"{name} shows no output"
    missing = [line for line in shown if line not in printed.splitlines()]
    assert not missing, f"{name} shows output its code does not print: {missing}"


def _user_facing_files() -> list[Path]:
    patterns = ("README.md", "SPECIFICATION.md", "docs/**/*.md", "docs/**/*.rst")
    patterns += ("src/**/*.py", "examples/*.py", "notebooks/*.md", "notebooks/*.ipynb")
    files = [path for pattern in patterns for path in ROOT.glob(pattern)]
    return [f for f in files if not f.relative_to(ROOT).as_posix().startswith(HISTORICAL)]


def _prose(path: Path) -> str:
    """The text a reader sees. For a notebook: cell sources, not stored images."""
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return text
    return "\n".join("".join(cell["source"]) for cell in json.loads(text)["cells"])


def test_readme_runs_as_printed(capsys: pytest.CaptureFixture[str]) -> None:
    page = _run_page("README.md")
    _assert_shown_output_is_real("README.md", capsys.readouterr().out)
    # What the README says of its two feature sets: both have signal, so both signal gates pass
    assert page["signal_lags"].status == "PASS"
    assert page["signal_leaky"].status == "PASS"
    assert page["improvement_lags"].status == "PASS"
    assert page["improvement_leaky"].status == "HALT"


def test_quickstart_runs_as_printed(capsys: pytest.CaptureFixture[str]) -> None:
    page = _run_page("docs/quickstart.md")
    _assert_shown_output_is_real("docs/quickstart.md", capsys.readouterr().out)
    assert page["signal"].has_signal
    assert page["report"].status == "PASS"
    # The baseline is persistence, not a forecast of zero
    assert page["dm"].pvalue > 0.05


def test_leakage_tutorial_runs_as_printed(capsys: pytest.CaptureFixture[str]) -> None:
    page = _run_page("docs/tutorials/leakage_detection.md")
    _assert_shown_output_is_real("docs/tutorials/leakage_detection.md", capsys.readouterr().out)
    assert page["signal_lags"].has_signal
    assert page["signal_leaky"].has_signal
    assert page["improvement_lags"].status == "PASS"
    assert page["improvement_leaky"].status == "HALT"


def test_no_page_reads_a_gate_as_a_verdict() -> None:
    found = [
        f"{path.relative_to(ROOT)}: {match.group(0)!r}"
        for path in _user_facing_files()
        for match in VERDICT.finditer(_prose(path))
    ]
    assert not found, "\n".join(found)
