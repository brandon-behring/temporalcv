"""
ADR 0003, decision 2, applied to the package: which calls warn, and what a call keeps.

- The callables that ``keyword_only_after`` decorates are those of appendices B and B2 of the
  ADR, each with the prefix its row gives. Any other public callable with two positional
  parameters or more is left alone for a reason this module states.
- Every callable of the appendices warns on a positional call, returns what the keyword call
  returns, and does not warn on the keyword call.
- Every public signature is the one recorded in ``fixtures/public_signatures.json``, so that a
  renamed, reordered or re-defaulted parameter is a reviewable diff (03 CODE-19). After a
  deliberate change, ``python tests/test_keyword_only_api.py`` rewrites the record.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import importlib
import importlib.util
import inspect
import json
import math
import pkgutil
import re
import shutil
import sys
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import temporalcv
from temporalcv._keyword_only import PREFIX_ATTRIBUTE

ROOT = Path(__file__).resolve().parents[1]
ADR = ROOT / "docs" / "adr" / "0003-api-3.0.md"
SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "public_signatures.json"

# The source distribution ships the tests without docs/: the tests that read the ADR skip there.
needs_adr = pytest.mark.skipif(not ADR.exists(), reason="docs/adr is not in this tree")

# The modules whose ``__all__`` is the public API (ADR 0003, decision 1)
SUPPORTED = (
    "bagging",
    "benchmarks",
    "changepoint",
    "compare",
    "conformal",
    "conformance",
    "cv",
    "cv_financial",
    "diagnostics",
    "gates",
    "guardrails",
    "hac",
    "inference",
    "lag_selection",
    "metrics",
    "persistence",
    "protocols",
    "regimes",
    "simulators",
    "stationarity",
    "statistical_tests",
    "tags",
    "validators",
    "viz",
)

ROW = re.compile(r"^\| `(?P<name>[A-Za-z_][\w.]*)` \| (?P<positional>[^|]*) \| [^|]* \|$")
NAME = re.compile(r"`\w+`(?: \([^)]*\))?")  # a parameter, with its note "(was `old`)"

_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)

# Rule (a) of decision 2: scikit-learn's names stay positional where scikit-learn has them.
SKLEARN_NAMES = frozenset({"model", "estimator", "base_model", "cv", "X", "y", "groups"})

# Methods the package calls on an adapter, a bootstrap strategy or a splitter
PROTOCOL_METHODS = frozenset({"fit_predict", "generate_samples", "transform_for_predict", "split"})

# The public callables with two positional parameters or more that no row of the appendices
# names, and why. Records, protocols and exceptions are left alone by rule; see _left_alone.
NOT_DECORATED = {
    "temporalcv.cv.TimeSeriesCrossValidator": "deprecated since 2.5.0; it leaves in 3.0.0",
    "temporalcv.gates.gate_signal_verification": "deprecated since 2.6.0; it leaves in 3.0.0",
    "temporalcv.statistical_tests.compute_hac_variance": (
        "deprecated since 2.5.0; it leaves in 3.0.0 (one HAC, decision 5)"
    ),
    "temporalcv.viz._style.set_tufte_title": (
        "keeps ax and title by position, as Axes.set_title does (appendix B2)"
    ),
}


# ---------------------------------------------------------------------------------------
# Reading the appendices and the package
# ---------------------------------------------------------------------------------------


@functools.cache
def appendix_rows() -> dict[str, int]:
    """Each callable of appendices B and B2, with the number of parameters it keeps by position."""
    if not ADR.exists():
        return {}
    text = ADR.read_text(encoding="utf-8")
    rows: dict[str, int] = {}
    for start, end in (("## Appendix B —", "## Appendix B2"), ("## Appendix B2", "## Appendix C")):
        for line in text[text.index(start) : text.index(end)].splitlines():
            if not line.startswith("| `"):
                continue  # prose, a header or a separator
            match = ROW.match(line)
            if match is None:
                raise ValueError(f"a row of the appendices this test cannot read: {line}")
            name, positional = match["name"], match["positional"].strip()
            names = NAME.findall(positional)
            if name in rows:
                raise ValueError(f"{name} has two rows")
            if positional != "—" and not names:
                raise ValueError(f"the positional cell of {name} names no parameter: {positional}")
            rows[name] = len(names)
    return rows


def resolve(name: str) -> tuple[type | None, Any]:
    """The class a row's method belongs to (or None), and the object the row names."""
    parts = name.split(".")
    found: Any = temporalcv
    if importlib.util.find_spec(f"temporalcv.{parts[0]}") is not None:
        found, parts = importlib.import_module(f"temporalcv.{parts[0]}"), parts[1:]
    owner: Any = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # a name of tier 2 read from the top
        for part in parts:
            owner, found = found, getattr(found, part)
    return (owner if inspect.isclass(owner) else None), found


def prefix_of(obj: Any) -> int | None:
    target = obj.__init__ if inspect.isclass(obj) else obj
    prefix = getattr(target, PREFIX_ATTRIBUTE, None)
    return prefix if isinstance(prefix, int) and not isinstance(prefix, bool) else None


def home(obj: Any) -> str:
    """Where a function or class is defined: ``temporalcv.metrics.core.compute_mae``."""
    function = inspect.unwrap(obj.__func__ if inspect.ismethod(obj) else obj)
    return f"{function.__module__}.{function.__qualname__}"


def called_function(obj: Any) -> str:
    """The home of the function a call of ``obj`` runs: a class runs its ``__init__``."""
    return home(obj.__init__ if inspect.isclass(obj) else obj)


def public_callables() -> Iterator[tuple[str, Any, type | None]]:
    """Each public function, class and method of the supported modules: its home name, the
    object, and the class of a method. A method a public class inherits from a base of the
    package counts, a public base or not; a name exported twice is given once."""
    seen: set[str] = set()
    for module_name in SUPPORTED:
        module = importlib.import_module(f"temporalcv.{module_name}")
        for name in sorted(module.__all__):
            obj = getattr(module, name)
            if not (inspect.isfunction(obj) or inspect.isclass(obj)):
                continue
            entries: list[tuple[Any, type | None]] = [(obj, None)]
            if inspect.isclass(obj):
                for klass in inspect.getmro(obj):
                    if not klass.__module__.startswith("temporalcv"):
                        continue
                    for attribute, raw in sorted(vars(klass).items()):
                        if attribute.startswith("_") and attribute != "__call__":
                            continue
                        if isinstance(raw, (classmethod, staticmethod)) or inspect.isfunction(raw):
                            entries.append((getattr(obj, attribute), obj))
            for entry, owner in entries:
                key = home(entry)
                if key in seen:
                    continue
                seen.add(key)
                yield key, entry, owner


def positional_slots(obj: Any) -> list[str]:
    try:
        parameters = list(inspect.signature(obj).parameters.values())
    except (TypeError, ValueError):
        return []
    if parameters and parameters[0].name in ("self", "cls"):
        parameters = parameters[1:]  # an unbound method
    return [p.name for p in parameters if p.kind in _POSITIONAL]


def left_alone(obj: Any, owner: type | None) -> str | None:
    """Why decision 2 does not cover a callable, when a rule says so."""
    cls = obj if inspect.isclass(obj) else owner
    if cls is not None and dataclasses.is_dataclass(cls) and obj is cls:
        return "a record: its constructor is the package's"
    if cls is not None and getattr(cls, "_is_protocol", False):
        return "a protocol"
    if inspect.isclass(obj) and issubclass(obj, BaseException):
        return "an exception"
    if inspect.isclass(obj) and issubclass(obj, enum.Enum):
        return "an enumeration"
    if set(positional_slots(obj)) <= SKLEARN_NAMES:
        return "scikit-learn's names, rule (a)"
    if owner is not None and obj.__name__ in PROTOCOL_METHODS:
        return "a method of a protocol the package calls"
    return None


# ---------------------------------------------------------------------------------------
# Which callables are decorated
# ---------------------------------------------------------------------------------------


@needs_adr
def test_the_decorated_callables_are_the_rows_of_the_appendices_with_their_prefixes() -> None:
    rows = appendix_rows()
    from_rows = {called_function(resolve(name)[1]): prefix for name, prefix in rows.items()}
    decorated = {
        called_function(obj): prefix_of(obj)
        for _, obj, _ in public_callables()
        if prefix_of(obj) is not None
    }

    assert len(rows) == 174
    assert len(from_rows) == len(rows), "two rows name one function"
    assert decorated == from_rows


def test_the_supported_modules_are_the_public_modules_of_the_package() -> None:
    """A new module is read by these tests from the day it exists."""
    public = {m.name for m in pkgutil.iter_modules(temporalcv.__path__) if m.name[0] != "_"}

    assert set(SUPPORTED) == public


def test_every_exported_callable_is_a_function_or_a_class_or_a_type_alias() -> None:
    """These tests read functions and classes: another callable would pass them unread."""
    import typing

    others = []
    for module_name in SUPPORTED:
        module = importlib.import_module(f"temporalcv.{module_name}")
        for name in module.__all__:
            obj = getattr(module, name)
            if not callable(obj) or inspect.isfunction(obj) or inspect.isclass(obj):
                continue
            if typing.get_origin(obj) is not None:
                continue  # an alias such as ``TargetMode = Literal[...]``
            others.append(f"{module_name}.{name}")

    assert others == []


def test_a_public_callable_left_undecorated_is_left_alone_for_a_reason() -> None:
    unexplained = []
    for key, obj, owner in public_callables():
        if prefix_of(obj) is not None or len(positional_slots(obj)) < 2:
            continue
        if left_alone(obj, owner) is None and key not in NOT_DECORATED:
            unexplained.append(key)

    assert unexplained == []


def test_each_reason_names_a_public_callable_that_is_not_decorated() -> None:
    callables = {key: obj for key, obj, _ in public_callables()}

    assert {key: prefix_of(callables.get(key)) for key in NOT_DECORATED} == dict.fromkeys(
        NOT_DECORATED
    )
    assert set(NOT_DECORATED) <= set(callables)


# ---------------------------------------------------------------------------------------
# What a positional call keeps
# ---------------------------------------------------------------------------------------

N = 120


def _normal(seed: int, size: int | tuple[int, ...] = N) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(size)


def _comparison_dataset() -> Any:
    from temporalcv.benchmarks import create_synthetic_dataset

    return create_synthetic_dataset(n_obs=80, seed=0)


def _report() -> Any:
    from temporalcv.compare import NaiveAdapter, run_benchmark_suite

    return run_benchmark_suite([_comparison_dataset()], [NaiveAdapter()])


def _intervals() -> Any:
    from temporalcv.conformal import SplitConformalPredictor

    predictor = SplitConformalPredictor(alpha=0.1)
    predictor.calibrate(predictions=VALUES["predictions"](), actuals=VALUES["actuals"]())
    return predictor.predict_interval(VALUES["predictions"]())


def _changepoints() -> Any:
    from temporalcv.changepoint import detect_changepoints

    return detect_changepoints(np.r_[np.zeros(60), np.full(60, 5.0)] + 0.1 * _normal(30))


def _axes() -> Any:
    import matplotlib.pyplot as plt

    return plt.subplots()[1]


def _gate() -> Any:
    from temporalcv.gates import gate_suspicious_improvement

    return gate_suspicious_improvement(model_metric=0.9, baseline_metric=1.0)


# A value for each required parameter, by name; and the seeds and sizes that make two calls
# draw the same numbers quickly. Each entry is a factory, so the two calls of a case get equal
# objects and neither sees what the other changed. A name missing here fails its case.
VALUES: dict[str, Callable[[], Any]] = {
    "actuals": lambda: _normal(1),
    "predictions": lambda: _normal(1) + 0.5 * _normal(2),
    "actual": lambda: _normal(1),
    "predicted": lambda: _normal(1) + 0.5 * _normal(2),
    "errors": lambda: _normal(5),
    "errors_1": lambda: _normal(3),
    "errors_2": lambda: 1.2 * _normal(4),
    "errors1": lambda: _normal(3),
    "errors2": lambda: 1.2 * _normal(4),
    "benchmark_errors": lambda: _normal(3),
    "errors_dict": lambda: {"a": _normal(3), "b": 1.2 * _normal(4)},
    "model_errors_dict": lambda: {"a": _normal(3), "b": 1.2 * _normal(4)},
    "errors_unrestricted": lambda: _normal(6),
    "errors_restricted": lambda: _normal(7),
    "predictions_unrestricted": lambda: _normal(8),
    "predictions_restricted": lambda: np.zeros(N),
    "forecast_a": lambda: _normal(1) + 0.5 * _normal(2),
    "forecast_b": lambda: _normal(1) + 0.6 * _normal(9),
    "predicted_changes": lambda: _normal(10),
    "actual_changes": lambda: _normal(11),
    "lower": lambda: _normal(1) - 1.0,
    "upper": lambda: _normal(1) + 1.0,
    "naive_predictions": lambda: np.r_[0.0, _normal(1)[:-1]],
    "portfolio_returns": lambda: 0.01 * _normal(12),
    "benchmark_returns": lambda: 0.01 * _normal(13),
    "returns": lambda: 0.01 * _normal(12),
    "values": lambda: _normal(14),
    "series": lambda: _normal(15),
    "residuals": lambda: _normal(16),
    "data": lambda: _normal(17),
    "y": lambda: _normal(18),
    "y_train": lambda: np.cumsum(_normal(19)),
    "X": lambda: _normal(20, (N, 3)),
    "A": lambda: _normal(25),
    "B": lambda: _normal(26),
    "volatility": lambda: np.abs(_normal(21)) + 0.5,
    "pred_probs": lambda: np.random.default_rng(22).uniform(size=N),
    "actual_directions": lambda: (np.random.default_rng(23).uniform(size=N) > 0.5).astype(int),
    "actual_binary": lambda: (np.random.default_rng(23).uniform(size=N) > 0.5).astype(int),
    "point_predictions": lambda: _normal(1),
    "prediction_std": lambda: np.ones(N),
    "quantile_preds": lambda: _normal(1),
    "forecast_samples": lambda: _normal(24, (N, 50)),
    "fold_statistics": lambda: _normal(27, 8),
    "initial_predictions": lambda: _normal(2, 30),
    "initial_actuals": lambda: _normal(1, 30),
    "regimes": lambda: np.array(["LOW", "HIGH"] * (N // 2)),
    "vol_regimes": lambda: np.array(["LOW", "MED", "HIGH"] * (N // 3)),
    "dir_regimes": lambda: np.array(["UP", "DOWN", "FLAT"] * (N // 3)),
    "ar": lambda: np.array([0.5]),
    "ma": lambda: np.array([0.3]),
    "n": lambda: N,
    "n_samples": lambda: 50,
    "phi": lambda: 0.5,
    "phi1": lambda: 0.5,
    "phi2": lambda: 0.2,
    "sigma": lambda: 1.0,
    "sigma_sq": lambda: 1.0,
    "horizon": lambda: 1,
    "horizons": lambda: [1.0, 2.0],
    "lag": lambda: 1,
    "bandwidth": lambda: 3,
    "threshold": lambda: 0.1,
    "alpha": lambda: 0.1,
    "model_metric": lambda: 0.9,
    "baseline_metric": lambda: 1.0,
    "model_mae": lambda: 0.9,
    "model_mse": lambda: 0.9,
    "naive_mae": lambda: 1.0,
    "tau": lambda: 0.5,
    "n_up": lambda: 10,
    "n_down": lambda: 10,
    "train_end_idx": lambda: 50,
    "test_start_idx": lambda: 52,
    "prediction": lambda: 0.1,
    "statistic": lambda: 1.5,
    "model_a": lambda: "a",
    "model_b": lambda: "b",
    "model": lambda: _ridge(),
    "base_model": lambda: _ridge(),
    "estimator": lambda: _ridge(),
    "cv": lambda: _walk_forward(),
    "strategy": lambda: _block_bootstrap(),
    "ax": _axes,
    "dataset": _comparison_dataset,
    "datasets": lambda: [_comparison_dataset()],
    "adapter": lambda: _naive(),
    "adapters": lambda: [_naive()],
    "report": _report,
    "result": lambda: _report().results[0],
    "dataset_name": lambda: "synthetic_ar1",
    "statistic_fn": lambda: np.mean,
    "intervals": _intervals,
    "changepoints": _changepoints,
    "overall_gates": lambda: [_gate()],
    "model_names": lambda: ["a", "b"],
    "metric_names": lambda: ["MAE", "RMSE"],
    "names": lambda: ["a", "b"],
    "statuses": lambda: ["PASS", "HALT"],
    "messages": lambda: ["fine", "leak"],
    "name": lambda: "gate",
    "status": lambda: "PASS",
    "message": lambda: "fine",
    "text": lambda: "label",
    "color": lambda: "#1f77b4",
    "train_indices": lambda: [np.arange(40), np.arange(60)],
    "test_indices": lambda: [np.arange(42, 52), np.arange(62, 72)],
}
SEEDS_AND_SIZES: dict[str, Callable[[], Any]] = {
    "random_state": lambda: 0,
    "rng": lambda: 0,
    "seed": lambda: 0,
    "n_bootstrap": lambda: 49,
    "n_shuffles": lambda: 19,
    "n_estimators": lambda: 3,
}
# A row whose parameter of a common name means something else
OVERRIDES: dict[str, dict[str, Callable[[], Any]]] = {
    "AdaptiveConformalPredictor.update": {"prediction": lambda: 0.1, "actual": lambda: 0.3},
    "BellmanConformalPredictor.update": {"prediction": lambda: 0.1, "actual": lambda: 0.3},
    "viz.MetricComparisonDisplay": {"values": lambda: np.array([[1.0, 2.0], [1.5, 2.5]])},
    "viz.MetricComparisonDisplay.from_arrays": {
        "values": lambda: np.array([[1.0, 2.0], [1.5, 2.5]])
    },
    "viz.direct_label": {"x": lambda: 1.0, "y": lambda: 2.0},
    "check_minimum_sample_size": {"n": lambda: 50},
    "compare_horizons": {"errors_1": lambda: {1: _normal(3)}, "errors_2": lambda: {1: _normal(4)}},
    "compare_models_horizons": {
        "errors_dict": lambda: {"a": {1: _normal(3)}, "b": {1: 1.2 * _normal(4)}}
    },
    "cross_fit_residualize": {"model_a": lambda: _ridge(), "model_b": lambda: _ridge()},
    "compare.compare_to_baseline": {"adapter": lambda: _seasonal_naive()},
    "compute_max_drawdown": {"returns": lambda: 0.01 * _normal(12)},
    "compute_squared_log_error": {
        "predictions": lambda: np.abs(_normal(2)),
        "actuals": lambda: np.abs(_normal(1)),
    },
    "NestedWalkForwardCV": {"param_grid": lambda: {"alpha": [0.1, 1.0]}},
    "reality_check_test": {"model_errors_dict": lambda: {"a": 1.2 * _normal(4), "b": _normal(5)}},
    "spa_test": {"model_errors_dict": lambda: {"a": 1.2 * _normal(4), "b": _normal(5)}},
    # The loaders are made to raise before they read a file or the network.
    "benchmarks.load_m3": {"subset": lambda: "not a subset"},
    "benchmarks.load_m4": {"subset": lambda: "not a subset"},
    "benchmarks.load_fred_rates": {"series": lambda: "DGS10", "frequency": lambda: "?"},
}
# The rows whose calls raise by design, and the error; load_m5 is given a folder that is empty.
RAISES: dict[str, type[BaseException]] = {
    "benchmarks.load_fred_rates": ValueError,
    "benchmarks.load_m3": ValueError,
    "benchmarks.load_m4": ValueError,
    "benchmarks.load_m5": FileNotFoundError,
}
# The rows that need a package the environment may lack, which raise ImportError without it
NEEDS = {
    "compare.StatsforecastAdapter": "statsforecast",
    "detect_changepoints_pelt": "ruptures",
    "pp_test": "arch",
    "reality_check_test": "arch",
    "spa_test": "arch",
}


def _ridge() -> Any:
    from sklearn.linear_model import Ridge

    return Ridge()


def _walk_forward() -> Any:
    from temporalcv.cv import WalkForwardCV

    return WalkForwardCV(n_splits=3)


def _block_bootstrap() -> Any:
    from temporalcv.bagging import MovingBlockBootstrap

    return MovingBlockBootstrap(block_length=5)


def _naive() -> Any:
    from temporalcv.compare import NaiveAdapter

    return NaiveAdapter()


def _seasonal_naive() -> Any:
    from temporalcv.compare import SeasonalNaiveAdapter

    return SeasonalNaiveAdapter(season_length=4)


def _instance(owner: type) -> Any:
    """A fresh instance for a method of ``owner``, ready for the method to be called."""
    name = owner.__name__
    if name == "AdaptiveConformalPredictor":
        return owner(alpha=0.1).initialize(
            initial_predictions=_normal(2, 30), initial_actuals=_normal(1, 30)
        )
    if name == "BellmanConformalPredictor":
        return owner(alpha=0.1).initialize(predictions=_normal(2, 30), actuals=_normal(1, 30))
    if name == "TimeSeriesBagger":
        return owner(
            base_model=_ridge(), strategy=_block_bootstrap(), n_estimators=3, random_state=0
        ).fit(VALUES["X"](), VALUES["y"]())
    if name == "HACResult":
        from temporalcv.hac import newey_west_se

        return newey_west_se(residuals=_normal(16), bandwidth=3)
    if name == "EWCResult":
        from temporalcv.hac import ewc_se

        return ewc_se(residuals=_normal(16))
    if name == "MultiModelComparisonResult":
        from temporalcv.statistical_tests import compare_multiple_models

        return compare_multiple_models({"a": _normal(3), "b": 1.2 * _normal(4)})
    return owner(alpha=0.1) if "alpha" in inspect.signature(owner).parameters else owner()


def _call_target(name: str) -> Callable[[], Any]:
    """A factory of the object to call: the function or class, or a fresh instance's method."""
    owner, found = resolve(name)
    method = name.rsplit(".", 1)[-1]
    if owner is None or inspect.isclass(found) or inspect.ismethod(found):
        return lambda: found  # a function, a class, or a class method bound to its class
    if isinstance(inspect.getattr_static(owner, method), staticmethod):
        return lambda: found
    return lambda: getattr(_instance(owner), method)


def _arguments(name: str, target: Any, tmp_path: Path) -> tuple[list[Any], dict[str, Any]]:
    """The value of each positional slot in order, and each required keyword-only one."""
    override = OVERRIDES.get(name, {})
    written = "report.json" if name == "compare.save_benchmark_results" else "no_such_dir"
    paths = {"path": tmp_path / written, "checkpoint_dir": tmp_path}

    def value(parameter: inspect.Parameter) -> Any:
        if parameter.name in override:
            return override[parameter.name]()
        if parameter.name in paths:
            return paths[parameter.name]
        if parameter.name in SEEDS_AND_SIZES:
            return SEEDS_AND_SIZES[parameter.name]()
        if parameter.default is not inspect.Parameter.empty:
            return parameter.default
        return VALUES[parameter.name]()

    parameters = inspect.signature(target).parameters.values()
    positional = [value(p) for p in parameters if p.kind in _POSITIONAL]
    keyword = {
        p.name: value(p)
        for p in parameters
        if p.kind is inspect.Parameter.KEYWORD_ONLY
        and (p.default is inspect.Parameter.empty or p.name in SEEDS_AND_SIZES)
    }
    return positional, keyword


def _outcome(call: Callable[[], Any]) -> tuple[Any, list[Any], list[tuple[str, str]]]:
    """The result or the error of a call, its positional warnings, and every other warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result: Any = call()
        except Exception as exc:  # noqa: BLE001 - the error is the outcome compared
            result = exc
    positional = [w for w in caught if str(w.message).startswith("Passing ")]
    others = sorted((w.category.__name__, str(w.message)) for w in caught if w not in positional)
    return result, positional, others


# What a call records about its own run, which two runs do not share
OF_THE_RUN = frozenset({"run_id", "timestamp", "runtime_seconds"})


def _plot_state(obj: Any) -> Any:
    """What a reader sees of a figure or axes; any other artist is compared by its type."""
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if isinstance(obj, Figure):
        return [_plot_state(ax) for ax in obj.axes]
    if isinstance(obj, Axes):
        return [
            [obj.get_title(), obj.get_xlabel(), obj.get_ylabel()],
            [*obj.get_xlim(), *obj.get_ylim()],
            [np.asarray(line.get_xydata()) for line in obj.lines],
            [np.asarray(c.get_offsets()) for c in obj.collections],
            [type(p).__name__ for p in obj.patches],
            [text.get_text() for text in obj.texts],
        ]
    return type(obj).__name__


def same(a: Any, b: Any, seen: dict[tuple[int, int], tuple[Any, Any]] | None = None) -> bool:
    """Whether two outcomes are equal: values, arrays, records, objects, plots and errors alike."""
    if type(a) is not type(b):
        return False
    seen = {} if seen is None else seen
    if (id(a), id(b)) in seen:
        return True  # a cycle: the pair is being compared further up
    seen[id(a), id(b)] = (a, b)  # the references keep both ids from being reused meanwhile

    def equal(x: Any, y: Any) -> bool:
        return same(x, y, seen)

    if isinstance(a, BaseException):
        return str(a) == str(b)
    if type(a).__module__.startswith("matplotlib"):
        return equal(_plot_state(a), _plot_state(b))
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype == object:
            return all(equal(x, y) for x, y in zip(a.ravel(), b.ravel()))
        return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, (float, np.floating)):
        return bool(a == b or (math.isnan(a) and math.isnan(b)))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a if k not in OF_THE_RUN)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.random.Generator):
        return equal(a.bit_generator.state, b.bit_generator.state)
    if isinstance(a, np.random.RandomState):
        return equal(a.get_state(), b.get_state())
    if hasattr(a, "equals") and type(a).__module__.startswith("pandas"):
        return bool(a.equals(b))
    if dataclasses.is_dataclass(a):
        return all(
            equal(getattr(a, f.name), getattr(b, f.name))
            for f in dataclasses.fields(a)
            if f.name not in OF_THE_RUN
        )
    if hasattr(a, "__dict__") and not callable(a) or type(a).__module__.startswith("temporalcv"):
        if hasattr(a, "__dict__"):
            return equal(vars(a), vars(b))
        slots = [s for klass in type(a).__mro__ for s in getattr(klass, "__slots__", ())]
        return all(equal(getattr(a, s, None), getattr(b, s, None)) for s in slots)
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - an object without equality is compared by what it shows
        return repr(a) == repr(b)


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    """The plotting cases draw on new figures, which pyplot keeps until they are closed."""
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


@needs_adr
@pytest.mark.parametrize(("name", "prefix"), sorted(appendix_rows().items()))
def test_a_positional_call_warns_and_keeps_the_outcome_of_the_keyword_call(
    name: str, prefix: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The decorator only warns: the call it forwards is the call a keyword call makes."""
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    make_target = _call_target(name)
    slots = positional_slots(resolve(name)[1])
    arguments: dict[str, Any] = {}  # what each call was given, compared after the calls

    work = tmp_path / "work"  # emptied before each call, so neither sees what the other wrote

    def fresh() -> Path:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        return work

    def by_position() -> Any:
        target = make_target()
        arguments["position"] = positional, keyword = _arguments(name, target, fresh())
        return target(*positional, **keyword)

    def by_keyword() -> Any:
        target = make_target()
        arguments["keyword"] = positional, keyword = _arguments(name, target, fresh())
        named = dict(zip(slots[prefix:], positional[prefix:]))
        return target(*positional[:prefix], **named, **keyword)

    positional_result, positional_warnings, positional_others = _outcome(by_position)
    keyword_result, keyword_warnings, keyword_others = _outcome(by_keyword)

    expected = RAISES.get(name)
    if name in NEEDS and importlib.util.find_spec(NEEDS[name]) is None:
        expected = ImportError
    if expected is None:
        assert not isinstance(keyword_result, BaseException), repr(keyword_result)
    else:
        assert isinstance(keyword_result, expected), repr(keyword_result)
    assert [w.category for w in positional_warnings] == [FutureWarning]
    passed = ", ".join(slots[prefix:])
    assert str(positional_warnings[0].message).startswith(f"Passing {passed} to ")
    assert keyword_warnings == []
    assert positional_others == keyword_others
    assert same(positional_result, keyword_result), (positional_result, keyword_result)
    assert same(arguments["position"], arguments["keyword"]), "the calls changed what they got"


# ---------------------------------------------------------------------------------------
# The signatures
# ---------------------------------------------------------------------------------------


def signatures() -> dict[str, str]:
    """Every public signature; an enumeration's is Python's and changed in 3.11, so it is left out."""
    found = {}
    for key, obj, _ in public_callables():
        if inspect.isclass(obj) and issubclass(obj, enum.Enum):
            continue
        try:
            found[key] = str(inspect.signature(obj))
        except (TypeError, ValueError):
            continue
    return dict(sorted(found.items()))


def test_every_public_signature_is_the_recorded_one() -> None:
    """A change is reviewed in the diff of the record: rewrite it with this file's main."""
    recorded = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    current = signatures()

    changed = {
        key: (recorded.get(key), current.get(key))
        for key in sorted(set(recorded) | set(current))
        if recorded.get(key) != current.get(key)
    }
    assert changed == {}, "run `python tests/test_keyword_only_api.py` after a deliberate change"


if __name__ == "__main__":
    SNAPSHOT.write_text(json.dumps(signatures(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {SNAPSHOT}")
    sys.exit(0)
