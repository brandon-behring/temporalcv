"""
The two scripts that CI uses to report what a step found (#152).

- ``scripts/check_executed_notebooks.py`` reads the notebooks a job has just executed.
- ``scripts/report_broken_links.py`` turns Sphinx's link check into warnings.

The scripts live in the repository and are not in the sdist, so these tests skip where they are
absent.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

pytestmark = pytest.mark.skipif(
    not (SCRIPTS / "check_executed_notebooks.py").exists(),
    reason="the scripts folder is not in the sdist",
)


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def notebook(path: Path, *outputs: list[dict[str, Any]]) -> Path:
    """A notebook whose first cell is Markdown and whose code cells have ``outputs``."""
    cells: list[dict[str, Any]] = [{"cell_type": "markdown", "metadata": {}, "source": "# Title"}]
    cells += [
        {"cell_type": "code", "metadata": {}, "source": "x = 1", "outputs": cell_outputs}
        for cell_outputs in outputs
    ]
    path.write_text(json.dumps({"cells": cells, "nbformat": 4, "nbformat_minor": 5}))
    return path


ERROR = {"output_type": "error", "ename": "ValueError", "evalue": "horizon must be >= 1"}
PRINTED = {"output_type": "stream", "name": "stdout", "text": "a warning in stdout is not one\n"}
WARNED = {
    "output_type": "stream",
    "name": "stderr",
    "text": ["\n", "/work/x.py:3: UserWarning: few observations\n", "  warnings.warn(\n"],
}


# ---------------------------------------------------------------------------------------
# check_executed_notebooks
# ---------------------------------------------------------------------------------------


@pytest.fixture
def notebooks() -> ModuleType:
    return load("check_executed_notebooks")


def test_a_clean_run_passes_and_says_what_it_read(
    notebooks: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notebook(tmp_path / "a.ipynb", [PRINTED], [])
    notebook(tmp_path / "b.ipynb", [])

    assert notebooks.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out == "Read 2 executed notebooks: 0 errors, 0 warnings.\n"


def test_a_cell_that_raised_fails_and_is_named(
    notebooks: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notebook(tmp_path / "a.ipynb", [], [ERROR])

    assert notebooks.main([str(tmp_path)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "::error::a.ipynb, cell 3: ValueError: horizon must be >= 1",
        "Read 1 executed notebooks: 1 errors, 0 warnings.",
    ]


def test_a_warning_on_stderr_is_reported_and_passes(
    notebooks: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    notebook(tmp_path / "a.ipynb", [WARNED])

    assert notebooks.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == (
        "::warning::a.ipynb, cell 2: /work/x.py:3: UserWarning: few observations"
    )


def test_a_folder_without_notebooks_fails(
    notebooks: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert notebooks.main([str(tmp_path)]) == 1
    assert "holds no notebook: nothing was executed" in capsys.readouterr().out


def test_a_notebook_that_was_not_executed_fails(
    notebooks: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, executed = tmp_path / "notebooks", tmp_path / "executed"
    source.mkdir()
    executed.mkdir()
    notebook(source / "a.ipynb", [])
    notebook(source / "b.ipynb", [])
    notebook(executed / "a.ipynb", [])

    assert notebooks.main([str(executed), "--expected", str(source)]) == 1
    assert f"::error::b.ipynb has no executed copy in {executed}" in capsys.readouterr().out


def test_the_notebooks_of_the_repository_are_read_without_error(notebooks: ModuleType) -> None:
    """The saved notebooks parse, so the check can read what nbconvert writes from them."""
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))

    assert paths
    for path in paths:
        notebooks.read_notebook(path)


# ---------------------------------------------------------------------------------------
# report_broken_links
# ---------------------------------------------------------------------------------------


@pytest.fixture
def links() -> ModuleType:
    return load("report_broken_links")


def link(status: str, uri: str = "https://example.org/a", info: str = "") -> dict[str, Any]:
    return {
        "filename": "api/gates.md",
        "lineno": 12,
        "status": status,
        "code": 0,
        "uri": uri,
        "info": info,
    }


def output(path: Path, *records: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_a_broken_link_is_a_warning_on_its_page_and_line(
    links: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    found = output(
        tmp_path / "output.json",
        link("working"),
        link("broken", info="404 Client Error: Not Found\nfor url"),
        link("timeout", uri="https://slow.example.org/100%"),
        link("unchecked", uri="../quickstart.md"),
    )

    assert links.main([str(found), "--source", "docs"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == [
        "::warning file=docs/api/gates.md,line=12::https://example.org/a is broken: "
        "404 Client Error: Not Found%0Afor url",
        "::warning file=docs/api/gates.md,line=12::https://slow.example.org/100%25 is timeout: ",
        "Checked 4 links: 1 broken, 1 timeout, 1 unchecked, 1 working.",
    ]
    assert summary.read_text() == f"### External links\n\n{printed[-1]}\n"


def test_a_link_a_site_refused_to_the_checker_is_listed_without_a_warning(
    links: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Publishers answer 403 to automated requests for the DOIs of most papers."""
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    doi = "https://doi.org/10.1080/07350015.1995.10524599"
    found = output(
        tmp_path / "output.json",
        link("broken", uri=doi, info="403 Client Error: Forbidden for url: https://example.org"),
        link("broken", info="404 Client Error: Not Found for url: https://example.org/a"),
    )

    assert links.main([str(found)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert [line for line in printed if line.startswith("::warning")] == [
        "::warning file=docs/api/gates.md,line=12::https://example.org/a is broken: "
        "404 Client Error: Not Found for url: https://example.org/a"
    ]
    assert printed[-1] == "Checked 2 links: 1 broken, 1 refused."
    assert f"- `docs/api/gates.md:12` {doi}" in summary.read_text()


def test_a_property_is_escaped(links: ModuleType) -> None:
    record = {**link("broken"), "filename": "a,b:c.md"}

    assert links.annotation(record, "docs").startswith("::warning file=docs/a%2Cb%3Ac.md,line=12::")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "does not exist: the link check did not run"),
        ("\n", "holds no link: the link check read nothing"),
    ],
)
def test_a_check_that_did_not_run_fails(
    links: ModuleType, tmp_path: Path, content: str | None, message: str
) -> None:
    path = tmp_path / "output.json"
    if content is not None:
        path.write_text(content)

    with pytest.raises(SystemExit, match=message):
        links.main([str(path)])
