"""
The documentation's code uses the package as it is: ``scripts/check_doc_signatures.py``.

The script reads every Python code block of the README and of the pages Sphinx
builds, and every docstring example the doctests skip, and checks each import, call,
attribute and signature stub against the package, without running the code. The 2026-12-08
audits ran such a scan once and it flagged 36 blocks; issue #88 asks for it in CI.

Two things are tested here. The first is the scan itself, on small pages written for
the purpose: it reports each kind of mistake, and it leaves the reader's own names
alone. The second is the repository: the scan finds nothing in it, and it has read
enough for that to mean something.

The script and the pages are not part of the source distribution, so the module is
skipped where they are absent.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_doc_signatures.py"

pytestmark = pytest.mark.skipif(
    not (SCRIPT.exists() and (ROOT / "docs" / "quickstart.md").exists()),
    reason="the scan script and the pages are not shipped in the source distribution",
)

FENCE = "```"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """The scan script, loaded from its file: ``scripts/`` is not a package."""
    spec = importlib.util.spec_from_file_location("check_doc_signatures", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _restore_sys_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A scan puts ``<root>/src`` on ``sys.path``; a test must not leave it there."""
    monkeypatch.setattr(sys, "path", list(sys.path))


@pytest.fixture(scope="module")
def repository(checker: ModuleType):
    """One scan of the repository, shared by the tests that read it."""
    saved = list(sys.path)
    try:
        return checker.scan(ROOT)
    finally:
        sys.path[:] = saved


def python_block(*lines: str) -> str:
    return "\n".join([f"{FENCE}python", *lines, FENCE, ""])


def scan_page(checker: ModuleType, root: Path, text: str, name: str = "docs/page.md"):
    """Scan a repository that consists of one page."""
    page = root / name
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(text, encoding="utf-8")
    return checker.scan(root)


# ---------------------------------------------------------------------------------------
# What the scan reports
# ---------------------------------------------------------------------------------------

MISTAKES = [
    pytest.param(
        python_block("from temporalcv import NoSuchName"),
        "import",
        2,
        "cannot import 'NoSuchName' from 'temporalcv'",
        id="an imported name that does not exist",
    ),
    pytest.param(
        python_block("from temporalcv import compute_mae"),
        "import",
        2,
        "'compute_mae' leaves the top level in 3.0.0: from temporalcv.metrics import compute_mae",
        id="a name of tier 2 imported from the top level",
    ),
    pytest.param(
        python_block("import temporalcv as tc", "print(tc.compute_mae(predictions=a, actuals=b))"),
        "attribute",
        3,
        "tc.compute_mae leaves the top level in 3.0.0: from temporalcv.metrics import compute_mae",
        id="a name of tier 2 read from the package under another name",
    ),
    pytest.param(
        python_block("from temporalcv import *", "print(compute_mae(predictions=a, actuals=b))"),
        "import",
        2,
        "'from temporalcv import *' takes the names that leave the top level in 3.0.0",
        id="a star import from the top level",
    ),
    pytest.param(
        python_block("from temporalcv.cv import WalkForwardCV", "cv = WalkForwardCV(n_split=5)"),
        "call",
        3,
        "unexpected keyword argument 'n_split'",
        id="a keyword the class does not take",
    ),
    pytest.param(
        python_block("from temporalcv import dm_test", "dm_test()"),
        "call",
        3,
        "missing a required argument: 'errors_1'",
        id="a required argument left out",
    ),
    pytest.param(
        python_block(
            "from temporalcv import dm_test", "result = dm_test(errors_a, errors_b, horizon=2)"
        ),
        "keyword",
        3,
        "dm_test takes errors_1, errors_2 by keyword from 3.0.0: pass errors_1=..., errors_2=...",
        id="paired arrays passed by position",
    ),
    pytest.param(
        python_block("from temporalcv.cv import WalkForwardCV", "cv = WalkForwardCV(5, 2)"),
        "keyword",
        3,
        "WalkForwardCV takes horizon by keyword from 3.0.0: pass horizon=...",
        id="an option of a class passed by position",
    ),
    pytest.param(
        python_block(
            "from temporalcv.statistical_tests import dm_test",
            "dm_test(errors_a, errors_b, **options)",
        ),
        "keyword",
        3,
        "dm_test takes errors_1, errors_2 by keyword from 3.0.0",
        id="paired arrays by position before an unpacked dict",
    ),
    pytest.param(
        python_block(
            "from temporalcv.conformal import SplitConformalPredictor",
            "conformal = SplitConformalPredictor(alpha=0.1)",
            "conformal.calibrate(predictions, actuals)",
        ),
        "keyword",
        4,
        "SplitConformalPredictor.calibrate takes predictions, actuals by keyword from 3.0.0",
        id="the arrays of a method of an instance by position",
    ),
    pytest.param(
        python_block(
            "from temporalcv.conformal import SplitConformalPredictor",
            "conformal = SplitConformalPredictor(alpha=0.1)",
            "SplitConformalPredictor.calibrate(conformal, predictions, actuals)",
        ),
        "keyword",
        4,
        "SplitConformalPredictor.calibrate takes predictions, actuals by keyword from 3.0.0",
        id="the arrays of a method reached through its class by position",
    ),
    pytest.param(
        python_block(
            "from temporalcv.viz import MetricComparisonDisplay",
            'MetricComparisonDisplay.from_arrays(["a"], ["MAE"], values)',
        ),
        "keyword",
        3,
        "MetricComparisonDisplay.from_arrays takes model_names, metric_names, values by keyword",
        id="the arguments of a class method by position",
    ),
    pytest.param(
        python_block(
            "from temporalcv.cv import WalkForwardCV",
            "cv = WalkForwardCV(n_splits=5)",
            "for train, test in cv.split(X, nope=1):",
            "    pass",
        ),
        "call",
        4,
        "WalkForwardCV.split(X, y, groups): got an unexpected keyword argument 'nope'",
        id="a keyword a method of an instance does not take",
    ),
    pytest.param(
        python_block(
            "from temporalcv import dm_test",
            "result = dm_test(errors_1=errors_a, errors_2=errors_b)",
            "print(result.p_value)",
        ),
        "attribute",
        4,
        "DMTestResult has no attribute 'p_value'",
        id="an attribute the result of a call does not have",
    ),
    pytest.param(
        python_block("cv = WalkForwardCV(n_split=5)"),
        "call",
        2,
        "unexpected keyword argument 'n_split'",
        id="a public name the fragment does not import",
    ),
    pytest.param(
        python_block(
            ">>> from temporalcv.cv import WalkForwardCV", ">>> cv = WalkForwardCV(n_split=5)"
        ),
        "call",
        3,
        "unexpected keyword argument 'n_split'",
        id="a call in an interpreter transcript",
    ),
    pytest.param(
        python_block(
            "def theoretical_ar1_mae_bound(",
            "    sigma: float,",
            "    phi: float = 0.0,",
            ") -> float",
        ),
        "stub",
        2,
        "is shown with parameters (sigma, phi); it has (sigma, phi, horizon)",
        id="a signature stub that leaves a parameter out",
    ),
    pytest.param(
        python_block(
            "def theoretical_ar1_mae_bound(",
            "    sigma: float,",
            "    phi: float = 0.0,",
            "    horizon: int = 2,",
            ") -> float",
        ),
        "stub",
        2,
        "horizon=2 is shown; the default is 1",
        id="a signature stub with another default",
    ),
    pytest.param(
        python_block(
            "@dataclass",
            "class BrierScoreResult:",
            "    brier_score: float",
            "    reliability: float",
            "    resolution: float",
            "    uncertainty: float",
            "    n_samples: int",
            "    details: dict",
        ),
        "stub",
        3,
        "it has no field details; not shown: n_classes",
        id="a dataclass shown with fields it does not have",
    ),
    pytest.param(
        "Call `gate_temporal_boundary(train_end_idx=1, test_start_idx=2, horizon=1, gapp=0)`.\n",
        "call",
        1,
        "unexpected keyword argument 'gapp'",
        id="an inline call with a keyword the function does not take",
    ),
    pytest.param(
        "Call `theoretical_ar1_mae_bound(1.0, 0.5, 1, 7)`.\n",
        "call",
        1,
        "too many positional arguments",
        id="an inline call with more positional arguments than the function takes",
    ),
    pytest.param(
        "Call `dm_test(errors_a, errors_b, horizon=2)`.\n",
        "keyword",
        1,
        "dm_test takes errors_1, errors_2 by keyword from 3.0.0",
        id="an inline call that passes paired arrays by position",
    ),
    pytest.param(
        "Call `dm_test(errors_a, errors_b, ...)`.\n",
        "keyword",
        1,
        "dm_test takes errors_1, errors_2 by keyword from 3.0.0",
        id="an inline call with paired arrays by position before an ellipsis",
    ),
    pytest.param(
        python_block(
            "from temporalcv import dm_test",
            "result = dm_test(errors_1=errors_a, errors_2=errors_b, h=2)",
        ),
        "renamed",
        3,
        "dm_test(h=...) is deprecated: pass horizon=... (ADR 0003, decision 4)",
        id="a keyword that ADR 0003 renamed",
    ),
    pytest.param(
        python_block(
            "from temporalcv.bagging import TimeSeriesBagger",
            "bagger = TimeSeriesBagger(",
            "    model,",
            "    strategy=strategy,",
            "    random_state=0,",
            ")",
        ),
        "renamed",
        6,
        "TimeSeriesBagger(random_state=...) is deprecated: pass rng=...",
        id="a renamed keyword of a class, at the line of the keyword",
    ),
    pytest.param(
        python_block(
            "from temporalcv.conformal import AdaptiveConformalPredictor",
            "acp = AdaptiveConformalPredictor(alpha=0.1)",
            "acp.initialize(predictions=p, initial_actuals=a)",
        ),
        "renamed",
        4,
        "AdaptiveConformalPredictor.initialize(initial_actuals=...) is deprecated: pass actuals=...",
        id="a renamed keyword of a method of an instance",
    ),
    pytest.param(
        python_block(
            "from temporalcv import dm_test",
            "result = dm_test(errors_1=errors_a, errors_2=errors_b)",
            "print(result.h)",
        ),
        "renamed",
        4,
        "DMTestResult.h is deprecated: use horizon (ADR 0003, decision 4)",
        id="a result field that ADR 0003 renamed",
    ),
    pytest.param(
        "Call `dm_test(errors_1=e1, errors_2=e2, h=2)`.\n",
        "renamed",
        1,
        "dm_test(h=...) is deprecated: pass horizon=...",
        id="an inline call with a keyword that ADR 0003 renamed",
    ),
    pytest.param(
        python_block(
            "from temporalcv.bagging import TimeSeriesBagger",
            "bagger = TimeSeriesBagger(model, strategy=strategy)",
            "bagger.random_state = 7",
        ),
        "renamed",
        4,
        "TimeSeriesBagger.random_state is deprecated: use rng (ADR 0003, decision 4)",
        id="an attribute that ADR 0003 renamed, set",
    ),
    pytest.param(
        "Call `dm_test(*errors, h=2)`.\n",
        "renamed",
        1,
        "dm_test(h=...) is deprecated: pass horizon=...",
        id="an inline call with a renamed keyword beside an unpacked argument",
    ),
]


def test_two_names_of_one_parameter_are_a_call_that_fails(
    checker: ModuleType, tmp_path: Path
) -> None:
    """The old name is mapped onto the new one only after this check: the two would merge."""
    text = (
        python_block(
            "from temporalcv import dm_test",
            "result = dm_test(errors_1=errors_a, errors_2=errors_b, h=2, horizon=2)",
        )
        + "\nInline, `dm_test(errors_1=e1, errors_2=e2, h=2, horizon=3)`.\n"
    )

    report = scan_page(checker, tmp_path, text)

    calls = [f for f in report.findings if f.kind == "call"]
    assert sorted(f.kind for f in report.findings) == ["call", "call", "renamed", "renamed"]
    assert [f.line for f in calls] == [3, 6]
    assert all(
        "h and horizon are two names of horizon: pass horizon only" in f.message for f in calls
    )


@pytest.mark.parametrize(("text", "kind", "line", "message"), MISTAKES)
def test_a_mistake_is_reported_once_at_its_line(
    checker: ModuleType, tmp_path: Path, text: str, kind: str, line: int, message: str
) -> None:
    report = scan_page(checker, tmp_path, text)

    assert len(report.findings) == 1, [str(f) for f in report.findings]
    finding = report.findings[0]
    assert (finding.file, finding.line, finding.kind) == ("docs/page.md", line, kind)
    assert message in finding.message
    assert report.flagged_blocks == 1


CORRECT = [
    pytest.param(
        python_block(
            "from temporalcv import dm_test",
            "from temporalcv.cv import WalkForwardCV",
            "cv = WalkForwardCV(n_splits=5, horizon=2, extra_gap=1)",
            "for train, test in cv.split(X, y):",
            "    pass",
            "result = dm_test(errors_1=errors_a, errors_2=errors_b, horizon=2)",
            "print(result.pvalue, result.horizon)",
        ),
        id="correct imports, calls and attributes",
    ),
    pytest.param(
        python_block(
            "def theoretical_ar1_mae_bound(",
            "    sigma: float,",
            "    phi: float = 0.0,",
            "    horizon: int = 1,",
            ") -> float",
        ),
        id="a signature stub that matches the function",
    ),
    pytest.param(
        python_block(
            "@dataclass",
            "class BrierScoreResult:",
            "    brier_score: float",
            "    reliability: float",
            "    resolution: float",
            "    uncertainty: float",
            "    n_samples: int",
            "    n_classes: int",
        ),
        id="a dataclass shown with its own fields",
    ),
    pytest.param(
        python_block(
            "model.fit(X, y)",
            "my_function(anything=1)",
            "result = helper()",
            "print(result.whatever)",
        ),
        id="the reader's own names, about which the scan has no opinion",
    ),
    pytest.param(
        "Call `dm_test(errors_1=errors_a, errors_2=errors_b)`, `dm_test(..., horizon=2)`, `dm_test()` "
        "or `gate_temporal_boundary(horizon=2)`.\n",
        id="an inline call that is abbreviated, which a sentence may do",
    ),
    pytest.param(
        "\n".join([f"{FENCE}bash", "from temporalcv import NoSuchName", FENCE, ""]),
        id="a fence that is not Python",
    ),
    pytest.param(
        python_block(
            "from temporalcv.conformal import SplitConformalPredictor",
            "conformal = SplitConformalPredictor(alpha=0.1)",
            "SplitConformalPredictor.calibrate(conformal, predictions=p, actuals=a)",
        ),
        id="a method reached through its class, with its receiver by position",
    ),
    pytest.param(
        python_block(
            "from temporalcv.viz import MetricComparisonDisplay",
            "MetricComparisonDisplay.from_arrays(",
            '    model_names=["a"], metric_names=["MAE"], values=values',
            ")",
        ),
        id="a class method called by keyword",
    ),
    pytest.param(
        python_block(
            "from temporalcv.cv import WalkForwardCV",
            "cv = WalkForwardCV(5, horizon=2, test_size=10)",
        ),
        id="exactly the prefix by position",
    ),
]


@pytest.mark.parametrize("text", CORRECT)
def test_correct_code_is_not_reported(checker: ModuleType, tmp_path: Path, text: str) -> None:
    report = scan_page(checker, tmp_path, text)

    assert report.findings == [], [str(f) for f in report.findings]


def test_a_decision_record_may_quote_in_its_prose_the_calls_it_changes(
    checker: ModuleType, tmp_path: Path
) -> None:
    """ADR 0003 states its problem with the orders of today: `compute_mae(predictions, actuals)`."""
    text = "Today `compute_mae(predictions, actuals)` but `pt_test(actual, predicted)`.\n"

    report = scan_page(checker, tmp_path, text, name="docs/adr/0009-a-decision.md")

    assert report.findings == [], [str(f) for f in report.findings]
    assert report.inline == 2


def test_a_decision_record_may_quote_the_keywords_it_renames(
    checker: ModuleType, tmp_path: Path
) -> None:
    """ADR 0003 quotes the warning ``dm_test(h=...) is deprecated``: the old name is its subject."""
    text = "Today `dm_test(h=...)` warns; from 3.0.0 only `dm_test(horizon=...)` is accepted.\n"

    report = scan_page(checker, tmp_path, text, name="docs/adr/0009-a-decision.md")

    assert report.findings == [], [str(f) for f in report.findings]
    assert report.inline == 2


def test_a_decision_record_may_quote_a_call_that_the_signature_no_longer_takes(
    checker: ModuleType, tmp_path: Path
) -> None:
    """In 3.0.0 each signature gains its ``*``: the record's old calls must still pass."""
    text = "Before, `check_temporal_splitter(splitter, X, n)`; never `check_temporal_splitter(s, size=3)`.\n"

    report = scan_page(checker, tmp_path, text, name="docs/adr/0009-a-decision.md")

    assert [f.message for f in report.findings] == [
        "`check_temporal_splitter(s, size=3)`: check_temporal_splitter(splitter, X, n_samples): "
        "got an unexpected keyword argument 'size'"
    ]


def notebook(*cells: str) -> str:
    """A notebook of code cells, as Jupyter writes it."""
    code = [
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c}
        for c in cells
    ]
    return json.dumps({"cells": code, "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def test_a_notebook_cell_is_checked_with_the_imports_of_the_cells_before_it(
    checker: ModuleType, tmp_path: Path
) -> None:
    text = notebook(
        "%matplotlib inline\nfrom temporalcv.statistical_tests import dm_test",
        "if True:\n    !echo the shell\nresult = dm_test(e1, e2, horizon=2)",
    )

    report = scan_page(checker, tmp_path, text, name="notebooks/n.ipynb")

    assert [str(f) for f in report.findings] == [
        "notebooks/n.ipynb cell 2:3: [keyword] dm_test takes errors_1, errors_2 by keyword from "
        "3.0.0: pass errors_1=..., errors_2=... (ADR 0003, decision 2)"
    ]


def test_a_notebook_cell_in_another_language_is_not_read(
    checker: ModuleType, tmp_path: Path
) -> None:
    text = notebook("from temporalcv.statistical_tests import dm_test", "%%bash\ndm_test(e1, e2)")

    report = scan_page(checker, tmp_path, text, name="notebooks/n.ipynb")

    assert report.findings == []
    assert report.blocks == 1


def test_what_was_checked_is_counted(checker: ModuleType, tmp_path: Path) -> None:
    """The counts say how much was read, so a scan that read nothing cannot pass for one that did."""
    text = (
        python_block(
            "from temporalcv import dm_test",
            "result = dm_test(errors_1=errors_a, errors_2=errors_b, horizon=2)",
            "print(result.pvalue)",
        )
        + python_block(
            "def theoretical_ar1_mae_bound(sigma: float, phi: float = 0.0, horizon: int = 1) -> float"
        )
        + "Call `dm_test(errors_1=errors_a, errors_2=errors_b)`.\n"
    )

    report = scan_page(checker, tmp_path, text)

    assert (report.files, report.blocks, report.parsed, report.stubs) == (1, 2, 2, 1)
    assert (report.imports, report.calls, report.attributes) == (1, 1, 1)
    assert (report.stub_signatures, report.inline) == (1, 1)
    assert "2 code blocks (2 in 1 pages" in checker.summary(report)


def test_a_block_that_is_not_python_is_counted_not_reported(
    checker: ModuleType, tmp_path: Path
) -> None:
    text = python_block("result.details = {", "    'a': ...", "  and more")

    report = scan_page(checker, tmp_path, text)

    assert report.findings == []
    assert (report.blocks, report.parsed, len(report.unparsed)) == (1, 0, 1)


def test_a_restructuredtext_code_block_is_read(checker: ModuleType, tmp_path: Path) -> None:
    text = "Title\n=====\n\n.. code-block:: python\n\n    from temporalcv import NoSuchName\n"

    report = scan_page(checker, tmp_path, text, name="docs/page.rst")

    assert [(f.file, f.line, f.kind) for f in report.findings] == [("docs/page.rst", 6, "import")]


@pytest.mark.parametrize("folder", ["audits", "plans", "_build", "auto_examples"])
def test_pages_sphinx_does_not_build_are_not_read(
    checker: ModuleType, tmp_path: Path, folder: str
) -> None:
    text = python_block("from temporalcv import NoSuchName")

    report = scan_page(checker, tmp_path, text, name=f"docs/{folder}/page.md")

    assert (report.files, report.blocks, report.findings) == (0, 0, [])


# ---------------------------------------------------------------------------------------
# The marker for a block that is wrong on purpose
# ---------------------------------------------------------------------------------------

WRONG_ON_PURPOSE = python_block(
    "from temporalcv.cv import WalkForwardCV", "cv = WalkForwardCV(n_split=5)"
)


def test_a_marked_block_is_skipped_and_its_reason_is_kept(
    checker: ModuleType, tmp_path: Path
) -> None:
    text = "<!-- signature-scan: skip (shows the old call) -->\n" + WRONG_ON_PURPOSE

    report = scan_page(checker, tmp_path, text)

    assert report.findings == []
    assert report.skipped == [("docs/page.md", 3, "shows the old call")]
    assert "1 skipped by a marker" in checker.summary(report)


def test_a_marker_covers_only_the_block_after_it(checker: ModuleType, tmp_path: Path) -> None:
    text = (
        "<!-- signature-scan: skip (shows the old call) -->\n"
        + WRONG_ON_PURPOSE
        + "\n"
        + WRONG_ON_PURPOSE
    )

    report = scan_page(checker, tmp_path, text)

    assert len(report.skipped) == 1
    assert [f.kind for f in report.findings] == ["call"]


def test_a_marker_without_a_reason_is_an_error(checker: ModuleType, tmp_path: Path) -> None:
    text = "<!-- signature-scan: skip -->\n" + WRONG_ON_PURPOSE

    with pytest.raises(ValueError, match="must give its reason"):
        scan_page(checker, tmp_path, text)


# ---------------------------------------------------------------------------------------
# The command, as CI runs it
# ---------------------------------------------------------------------------------------


def test_the_command_fails_on_a_finding_and_says_where(
    checker: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "page.md").write_text(WRONG_ON_PURPOSE, encoding="utf-8")

    status = checker.main(["--root", str(tmp_path)])

    printed = capsys.readouterr().out
    assert status == 1
    assert "docs/page.md:3: [call]" in printed
    assert "Flagged: 1 findings in 1 blocks." in printed


def test_the_command_passes_on_a_correct_page(
    checker: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "page.md").write_text(
        python_block("from temporalcv.cv import WalkForwardCV", "cv = WalkForwardCV(n_splits=5)"),
        encoding="utf-8",
    )

    status = checker.main(["--root", str(tmp_path)])

    assert status == 0
    assert "Flagged: 0 findings in 0 blocks." in capsys.readouterr().out


# ---------------------------------------------------------------------------------------
# The repository
# ---------------------------------------------------------------------------------------


def test_the_repository_has_no_finding(repository) -> None:
    assert repository.findings == [], "\n" + "\n".join(str(f) for f in repository.findings)


def test_the_repository_scan_reads_the_documentation(repository) -> None:
    """
    Zero findings mean something only if the scan read the pages and resolved their calls.

    The floors are well under the counts of release 2.5.0 (450 blocks in 68 pages,
    9 docstrings, 507 calls, 326 imports, 87 stubs), so that pages can be removed
    without touching this test, and a scan that silently stops reading cannot pass.
    """
    report = repository

    assert report.files >= 50
    assert report.blocks - report.docstrings >= 350
    assert report.docstrings >= 5
    assert report.parsed >= 0.95 * report.blocks
    assert report.imports >= 250
    assert report.calls >= 400
    assert report.attributes >= 150
    assert report.stub_signatures >= 60
    assert report.listings >= 15
    assert report.inline >= 20


def test_the_repository_skips_few_blocks_and_says_why(repository) -> None:
    """A marker switches the check off for a block, so markers are kept rare and explained."""
    assert len(repository.skipped) <= 3, repository.skipped
    for file, line, reason in repository.skipped:
        assert len(reason) >= 20, f"{file}:{line}: {reason!r}"
