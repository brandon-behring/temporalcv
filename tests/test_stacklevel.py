"""
A warning of temporalcv names the line of the caller's code that called into the package.

A fixed ``stacklevel`` counts frames from the function that warns, so it names a line of the
package as soon as a frame of the package sits between that function and the caller: a public
function called by another, a helper that warns for its caller, or the wrapper of a decorator
(the keyword-only calls of ADR 0003, decision 2, add one to every public function).
``temporalcv._stacklevel.find_stack_level`` counts instead the frames of the package above the
warning, so the line is the caller's at any depth.
"""

from __future__ import annotations

import ast
import re
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src" / "temporalcv"

pytestmark = pytest.mark.skipif(
    not SOURCE.is_dir(), reason="reads the package's source files, which an installed copy lacks"
)


def _warn_calls() -> list[tuple[str, int, ast.Call, set[str]]]:
    """Each call of ``warnings.warn`` in the source, under whatever name the file binds it.

    With each call come the names the file binds ``find_stack_level`` to.
    """
    calls = []
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules = {"warnings"}  # names bound to the module
        functions: set[str] = set()  # names bound to its warn
        levels: set[str] = set()  # names bound to find_stack_level
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {a.asname or a.name for a in node.names if a.name == "warnings"}
            elif isinstance(node, ast.ImportFrom) and node.module == "warnings":
                functions |= {a.asname or a.name for a in node.names if a.name == "warn"}
            elif isinstance(node, ast.ImportFrom) and node.module == "temporalcv._stacklevel":
                levels |= {a.asname or a.name for a in node.names if a.name == "find_stack_level"}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "warn"
                and isinstance(func.value, ast.Name)
                and func.value.id in modules
            ) or (isinstance(func, ast.Name) and func.id in functions):
                calls.append((str(path.relative_to(SOURCE)), node.lineno, node, levels))
    return calls


def test_every_warning_of_the_package_takes_its_level_from_find_stack_level() -> None:
    calls = _warn_calls()
    fixed = [
        f"{path}:{line}"
        for path, line, call, levels in calls
        if len(call.args) > 2
        or [ast.unparse(k.value) for k in call.keywords if k.arg == "stacklevel"]
        not in [[f"{name}()"] for name in levels]
    ]

    assert len(calls) > 50, "the scan found too few warnings to mean anything"
    assert fixed == [], f"warnings.warn without stacklevel=find_stack_level(): {fixed}"


def test_called_from_outside_the_package_it_names_the_caller() -> None:
    from temporalcv._stacklevel import find_stack_level

    assert find_stack_level() == 1


def _pairs(counts: dict[tuple[float, float], int]) -> tuple[np.ndarray, np.ndarray]:
    """Actual and predicted values with the given count of each (actual, predicted) pair."""
    actual = [a for (a, _), n in counts.items() for _ in range(n)]
    predicted = [p for (_, p), n in counts.items() for _ in range(n)]
    return np.array(actual), np.array(predicted)


@pytest.mark.parametrize(
    ("counts", "move_threshold"),
    [
        pytest.param(
            {(1.0, 1.0): 1, (-1.0, 1.0): 13, (-1.0, -1.0): 16},
            None,
            id="two classes: pt_test calls the helper that warns",
        ),
        pytest.param(
            {(1.0, 1.0): 24, (1.0, 0.0): 3, (1.0, -1.0): 1, (0.0, 1.0): 1, (-1.0, -1.0): 1},
            0.5,
            id="three classes: through a second helper",
        ),
    ],
)
def test_a_warning_raised_in_a_helper_names_the_caller(
    counts: dict[tuple[float, float], int], move_threshold: float | None
) -> None:
    """pt_test's warning on a coarse table is raised one or two helpers below pt_test."""
    from temporalcv.statistical_tests import pt_test

    actual, predicted = _pairs(counts)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call_line = sys._getframe().f_lineno + 1
        pt_test(actuals=actual, predictions=predicted, move_threshold=move_threshold)
    coarse = [w for w in caught if "below one step" in str(w.message)]

    assert len(coarse) == 1, [str(w.message) for w in caught]
    assert (coarse[0].filename, coarse[0].lineno) == (__file__, call_line)


def test_a_warning_raised_while_copy_calls_the_package_back_names_the_caller_of_copy() -> None:
    """
    copy.deepcopy calls __deepcopy__ for its caller, so its frames are skipped as the package's
    are. The hook is compiled under a file name of the package, which is what makes a frame the
    package's.
    """
    import copy
    import os

    import temporalcv._stacklevel

    package = os.path.dirname(os.path.abspath(temporalcv._stacklevel.__file__))
    source = (
        "import warnings\n"
        "from temporalcv._stacklevel import find_stack_level\n"
        "def hook(self, memo):\n"
        "    warnings.warn('copied', UserWarning, stacklevel=find_stack_level())\n"
        "    return self\n"
    )
    namespace: dict[str, Any] = {}
    exec(compile(source, os.path.join(package, "_a_module.py"), "exec"), namespace)
    copied = type("Copied", (), {"__deepcopy__": namespace["hook"]})()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call_line = sys._getframe().f_lineno + 1
        copy.deepcopy(copied)

    assert [(w.filename, w.lineno) for w in caught] == [(__file__, call_line)]


# A call: the public function, its arguments, and a pattern of the warning it gives.
Call = tuple[Callable[..., Any], tuple[Any, ...], dict[str, Any], str]


def _errors(count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.standard_normal(30) for _ in range(count)]


def _deprecated_splitter() -> Any:
    """A TimeSeriesCrossValidator whose warning waits for its first split, as test_size is unset."""
    from temporalcv.cv import TimeSeriesCrossValidator

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return TimeSeriesCrossValidator(n_splits=3)


def _compare_horizons(tmp_path: Path) -> Call:
    from temporalcv.statistical_tests import compare_horizons

    e1, e2 = _errors(2)
    return (
        compare_horizons,
        (),
        {"errors_1": {10: e1}, "errors_2": {10: e2}},
        "needs 9 autocovariances",
    )


def _compare_multiple_models(tmp_path: Path) -> Call:
    from temporalcv.statistical_tests import compare_multiple_models

    errors = dict(zip("abc", _errors(3)))
    return compare_multiple_models, (errors,), {"horizon": 10}, "needs 9 autocovariances"


def _walk_forward_conformal(tmp_path: Path) -> Call:
    from temporalcv.conformal import walk_forward_conformal

    rng = np.random.default_rng(0)
    actuals = rng.standard_normal(100)
    predictions = actuals + 0.5 * rng.standard_normal(100)
    return (
        walk_forward_conformal,
        (),
        {"predictions": predictions, "actuals": actuals},
        "exchangeability",
    )


def _check_temporal_splitter(tmp_path: Path) -> Call:
    from temporalcv.conformance import check_temporal_splitter

    splitter = _deprecated_splitter()
    return check_temporal_splitter, (splitter,), {}, "TimeSeriesCrossValidator is deprecated"


def _get_split_info(tmp_path: Path) -> Call:
    splitter = _deprecated_splitter()
    return (
        splitter.get_split_info,
        (np.zeros((60, 1)),),
        {},
        "TimeSeriesCrossValidator is deprecated",
    )


def _run_benchmark_suite(tmp_path: Path) -> Call:
    from temporalcv.benchmarks import create_synthetic_dataset
    from temporalcv.compare import NaiveAdapter, SeasonalNaiveAdapter, run_benchmark_suite
    from temporalcv.compare.results import save_checkpoint

    dataset = create_synthetic_dataset(rng=0)
    stale = run_benchmark_suite([dataset], [SeasonalNaiveAdapter(season_length=4)]).results[0]
    save_checkpoint(
        stale, checkpoint_dir=tmp_path, dataset_name="synthetic_ar1"
    )  # a file without a key, as 2.5.0 wrote
    return (
        run_benchmark_suite,
        ([dataset], [NaiveAdapter()]),
        {"checkpoint_dir": tmp_path},
        "no key",
    )


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_compare_horizons, id="compare_horizons calls dm_test"),
        pytest.param(_compare_multiple_models, id="compare_multiple_models calls dm_test"),
        pytest.param(_walk_forward_conformal, id="walk_forward_conformal calls calibrate"),
        pytest.param(_check_temporal_splitter, id="check_temporal_splitter calls split"),
        pytest.param(_get_split_info, id="get_split_info calls split"),
        pytest.param(_run_benchmark_suite, id="run_benchmark_suite calls load_checkpoint"),
    ],
)
def test_a_warning_raised_in_a_function_another_calls_names_the_caller(
    case: Callable[[Path], Call], tmp_path: Path
) -> None:
    """The six calls whose warnings named a line of the package before ``find_stack_level``."""
    function, args, kwargs, pattern = case(tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call_line = sys._getframe().f_lineno + 1
        function(*args, **kwargs)
    matching = [w for w in caught if re.search(pattern, str(w.message))]

    assert matching, [str(w.message) for w in caught]
    assert {(w.filename, w.lineno) for w in matching} == {(__file__, call_line)}
