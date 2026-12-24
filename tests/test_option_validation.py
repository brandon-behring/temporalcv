"""
Every option that is typed ``Literal[...]`` must reject a value outside its list.

Until 2.4.1 the dispatch was ``if x == "two-sided": ... elif x == "less": ... else:``, so a
misspelled string took the last branch: ``dm_test(..., alternative="two_sided")`` returned
the one-sided p-value (#94).

``CALLS`` holds one call per ``Literal`` parameter. ``test_table_is_complete`` scans the
public API and fails when a ``Literal`` parameter of a covered module has no entry.
Modules still to be covered are listed in ``PENDING_MODULES``, each with the 2.5.0 group
that will clear it; the list must be empty when 2.5.0 is released.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import pkgutil
import sys
import typing
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge

import temporalcv
from temporalcv import (
    changepoint,
    conformal,
    cv,
    gates,
    hac,
    lag_selection,
    metrics,
    persistence,
    regimes,
    stationarity,
)
from temporalcv import statistical_tests as st
from temporalcv.bagging import MovingBlockBootstrap, TimeSeriesBagger
from temporalcv.benchmarks import create_synthetic_dataset
from temporalcv.benchmarks.fred import load_fred_rates
from temporalcv.benchmarks.monash import load_m3, load_m4
from temporalcv.compare import NaiveAdapter, run_benchmark_suite, run_comparison
from temporalcv.compare.adapters import StatsforecastAdapter
from temporalcv.diagnostics import compute_dm_influence, gap_sensitivity_analysis
from temporalcv.inference import (
    bootstrap_ci_mae,
    bootstrap_ci_mean,
    moving_block_bootstrap,
    wild_cluster_bootstrap,
)

# The options of the deprecated gate are checked until 3.0.0 removes it (#166)
pytestmark = pytest.mark.filterwarnings(
    "ignore:gate_signal_verification is deprecated:FutureWarning"
)

BOGUS = "two_sided"  # the misspelling of the issue; not a member of any option list

_RNG = np.random.default_rng(0)
_E1 = _RNG.standard_normal(80)
_E2 = _RNG.standard_normal(80)
_Y = _RNG.standard_normal(80)
_MODELS = {"a": _E1, "b": _E2}
_BY_H1, _BY_H2 = {1: _E1, 2: _E2}, {1: _E2, 2: _E1}  # errors at horizons 1 and 2
_X = _RNG.standard_normal((80, 2))
_VOLATILITY = np.abs(_E2) + 0.5
_PROBABILITY = np.linspace(0.05, 0.95, 80)
_DIRECTION = (_Y > 0).astype(float)
_DATASET = create_synthetic_dataset()

# (module, callable, parameter) -> a call that passes ``value`` for that parameter.
CALLS: dict[tuple[str, str, str], Callable[[Any], object]] = {
    ("temporalcv.cv", "WalkForwardCV.__init__", "window_type"): lambda v: cv.WalkForwardCV(
        window_type=v, window_size=20, test_size=1
    ),
    ("temporalcv.cv", "NestedWalkForwardCV.__init__", "window_type"): lambda v: (
        cv.NestedWalkForwardCV(
            estimator=Ridge(), param_grid={"alpha": [1.0]}, window_type=v, window_size=20
        )
    ),
    ("temporalcv.cv", "walk_forward_evaluate", "window_type"): lambda v: cv.walk_forward_evaluate(
        Ridge(), _X, _Y, window_type=v, window_size=20
    ),
    ("temporalcv.statistical_tests", "dm_test", "alternative"): lambda v: st.dm_test(
        errors_1=_E1, errors_2=_E2, alternative=v
    ),
    ("temporalcv.statistical_tests", "dm_test", "loss"): lambda v: st.dm_test(
        errors_1=_E1, errors_2=_E2, loss=v
    ),
    ("temporalcv.statistical_tests", "dm_test", "variance_method"): lambda v: st.dm_test(
        errors_1=_E1, errors_2=_E2, variance_method=v
    ),
    ("temporalcv.statistical_tests", "cw_test", "alternative"): lambda v: st.cw_test(
        errors_unrestricted=_E1,
        errors_restricted=_E2,
        predictions_unrestricted=_Y - _E1,
        predictions_restricted=_Y - _E2,
        alternative=v,
    ),
    ("temporalcv.statistical_tests", "cw_test", "loss"): lambda v: st.cw_test(
        errors_unrestricted=_E1,
        errors_restricted=_E2,
        predictions_unrestricted=_Y - _E1,
        predictions_restricted=_Y - _E2,
        loss=v,
    ),
    ("temporalcv.statistical_tests", "cw_test", "variance_method"): lambda v: st.cw_test(
        errors_unrestricted=_E1,
        errors_restricted=_E2,
        predictions_unrestricted=_Y - _E1,
        predictions_restricted=_Y - _E2,
        variance_method=v,
    ),
    ("temporalcv.statistical_tests", "pt_test", "variance_method"): lambda v: st.pt_test(
        actual=_Y, predicted=_Y - _E1, move_threshold=0.5, variance_method=v
    ),
    ("temporalcv.statistical_tests", "gw_test", "alternative"): lambda v: st.gw_test(
        errors_1=_E1, errors_2=_E2, alternative=v
    ),
    ("temporalcv.statistical_tests", "gw_test", "loss"): lambda v: st.gw_test(
        errors_1=_E1, errors_2=_E2, loss=v
    ),
    (
        "temporalcv.statistical_tests",
        "forecast_encompassing_test",
        "alternative",
    ): lambda v: st.forecast_encompassing_test(
        actual=_Y, forecast_a=_Y - _E1, forecast_b=_Y - _E2, alternative=v
    ),
    (
        "temporalcv.statistical_tests",
        "compare_multiple_models",
        "loss",
    ): lambda v: st.compare_multiple_models(_MODELS, loss=v),
    ("temporalcv.statistical_tests", "compare_horizons", "alternative"): lambda v: (
        st.compare_horizons(errors_1=_BY_H1, errors_2=_BY_H2, alternative=v)
    ),
    ("temporalcv.statistical_tests", "compare_horizons", "loss"): lambda v: st.compare_horizons(
        errors_1=_BY_H1, errors_2=_BY_H2, loss=v
    ),
    ("temporalcv.statistical_tests", "compare_horizons", "variance_method"): lambda v: (
        st.compare_horizons(errors_1=_BY_H1, errors_2=_BY_H2, variance_method=v)
    ),
    (
        "temporalcv.statistical_tests",
        "compare_models_horizons",
        "loss",
    ): lambda v: st.compare_models_horizons({"a": _BY_H1, "b": _BY_H2}, loss=v),
    ("temporalcv.statistical_tests", "reality_check_test", "loss"): lambda v: st.reality_check_test(
        benchmark_errors=_E1, model_errors_dict={"b": _E2}, loss=v, n_bootstrap=20, random_state=0
    ),
    ("temporalcv.statistical_tests", "spa_test", "loss"): lambda v: st.spa_test(
        benchmark_errors=_E1, model_errors_dict={"b": _E2}, loss=v, n_bootstrap=20, random_state=0
    ),
    ("temporalcv.bagging.base", "TimeSeriesBagger.__init__", "aggregation"): lambda v: (
        TimeSeriesBagger(LinearRegression(), strategy=MovingBlockBootstrap(), aggregation=v)
    ),
    (
        "temporalcv.inference.wild_bootstrap",
        "wild_cluster_bootstrap",
        "weight_type",
    ): lambda v: wild_cluster_bootstrap(_E1[:8], weight_type=v, n_bootstrap=20, random_state=0),
    ("temporalcv.lag_selection", "auto_select_lag", "method"): lambda v: (
        lag_selection.auto_select_lag(_Y, method=v)
    ),
    ("temporalcv.lag_selection", "suggest_cv_gap", "method"): lambda v: (
        lag_selection.suggest_cv_gap(_Y, method=v)
    ),
    # The three loaders check the name before they import fredapi or datasetsforecast,
    # so these entries need neither package and make no request. ``series=[]`` leaves
    # the FRED loader nothing to request even if its check were removed.
    ("temporalcv.benchmarks.fred", "load_fred_rates", "frequency"): lambda v: load_fred_rates(
        series=[], frequency=v
    ),
    ("temporalcv.benchmarks.monash", "load_m3", "subset"): lambda v: load_m3(subset=v),
    ("temporalcv.benchmarks.monash", "load_m4", "subset"): lambda v: load_m4(subset=v),
    ("temporalcv.hac", "long_run_covariance", "kernel"): lambda v: hac.long_run_covariance(
        _E1, kernel=v
    ),
    ("temporalcv.hac", "newey_west_covariance", "kernel"): lambda v: hac.newey_west_covariance(
        residuals=_E1, X=_X, kernel=v
    ),
    ("temporalcv.hac", "newey_west_se", "kernel"): lambda v: hac.newey_west_se(
        residuals=_E1, kernel=v
    ),
    ("temporalcv.hac", "optimal_bandwidth", "kernel"): lambda v: hac.optimal_bandwidth(
        _E1, kernel=v
    ),
    ("temporalcv.hac", "optimal_bandwidth", "method"): lambda v: hac.optimal_bandwidth(
        _E1, method=v
    ),
    ("temporalcv.hac", "fixed_b_critical_value", "alternative"): lambda v: (
        hac.fixed_b_critical_value(0.1, alternative=v)
    ),
    ("temporalcv.hac", "HACResult.fixed_b_critical_value", "alternative"): lambda v: (
        hac.newey_west_se(residuals=_E1, bandwidth=4).fixed_b_critical_value(alternative=v)
    ),
    ("temporalcv.hac", "ewc_se", "nu"): lambda v: hac.ewc_se(_E1, nu=v),
    ("temporalcv.hac", "EWCResult.critical_value", "alternative"): lambda v: hac.ewc_se(
        _E1
    ).critical_value(alternative=v),
    ("temporalcv.hac", "EWCResult.p_value", "alternative"): lambda v: hac.ewc_se(_E1).p_value(
        1.0, alternative=v
    ),
    ("temporalcv.metrics.core", "compute_naive_error", "method"): lambda v: (
        metrics.compute_naive_error(_Y, method=v)
    ),
    ("temporalcv.metrics.core", "compute_forecast_correlation", "method"): lambda v: (
        metrics.compute_forecast_correlation(predictions=_E1, actuals=_Y, method=v)
    ),
    ("temporalcv.metrics.event", "compute_direction_brier", "n_classes"): lambda v: (
        metrics.compute_direction_brier(
            pred_probs=_PROBABILITY, actual_directions=_DIRECTION, n_classes=v
        )
    ),
    ("temporalcv.metrics.volatility_weighted", "compute_local_volatility", "method"): lambda v: (
        metrics.compute_local_volatility(_Y, method=v)
    ),
    (
        "temporalcv.metrics.volatility_weighted",
        "compute_volatility_weighted_mae",
        "weighting",
    ): lambda v: metrics.compute_volatility_weighted_mae(
        predictions=_E1, actuals=_Y, volatility=_VOLATILITY, weighting=v
    ),
    (
        "temporalcv.metrics.volatility_weighted",
        "compute_volatility_stratified_metrics",
        "method",
    ): lambda v: metrics.compute_volatility_stratified_metrics(
        predictions=_E1, actuals=_Y, method=v
    ),
    ("temporalcv.persistence", "compute_move_threshold", "target_mode"): lambda v: (
        persistence.compute_move_threshold(_Y, target_mode=v)
    ),
    ("temporalcv.persistence", "compute_move_conditional_metrics", "target_mode"): lambda v: (
        persistence.compute_move_conditional_metrics(
            predictions=_E1, actuals=_Y, threshold=0.5, target_mode=v
        )
    ),
    ("temporalcv.compare.runner", "run_comparison", "aggregation_mode"): lambda v: run_comparison(
        _DATASET, [NaiveAdapter()], aggregation_mode=v
    ),
    ("temporalcv.compare.runner", "run_benchmark_suite", "aggregation_mode"): lambda v: (
        run_benchmark_suite([_DATASET], [NaiveAdapter()], aggregation_mode=v)
    ),
    # The name is checked before the import of statsforecast, so this entry does not
    # need the optional dependency.
    (
        "temporalcv.compare.adapters.statsforecast_adapter",
        "StatsforecastAdapter.__init__",
        "model",
    ): lambda v: StatsforecastAdapter(model=v),
    ("temporalcv.gates", "gate_signal_verification", "method"): lambda v: (
        gates.gate_signal_verification(Ridge(), _X, _Y, method=v, n_shuffles=20, random_state=0)
    ),
    ("temporalcv.gates", "gate_signal_verification", "permutation"): lambda v: (
        gates.gate_signal_verification(
            Ridge(), _X, _Y, permutation=v, n_shuffles=20, random_state=0
        )
    ),
    ("temporalcv.gates", "gate_signal_verification", "block_size"): lambda v: (
        gates.gate_signal_verification(
            Ridge(),
            _X,
            _Y,
            method="permutation",
            permutation="block",
            block_size=v,
            n_shuffles=20,
            random_state=0,
        )
    ),
    ("temporalcv.gates", "gate_signal_verification", "bootstrap_block_length"): lambda v: (
        gates.gate_signal_verification(
            Ridge(),
            _X,
            _Y,
            n_shuffles=20,
            bootstrap_ci=True,
            n_bootstrap=20,
            bootstrap_block_length=v,
            random_state=0,
        )
    ),
    ("temporalcv.gates", "predictive_signal_test", "method"): lambda v: (
        gates.predictive_signal_test(Ridge(), _X, _Y, method=v, n_shuffles=20, random_state=0)
    ),
    ("temporalcv.gates", "predictive_signal_test", "permutation"): lambda v: (
        gates.predictive_signal_test(Ridge(), _X, _Y, permutation=v, n_shuffles=20, random_state=0)
    ),
    ("temporalcv.gates", "predictive_signal_test", "block_size"): lambda v: (
        gates.predictive_signal_test(Ridge(), _X, _Y, block_size=v, n_shuffles=20, random_state=0)
    ),
    ("temporalcv.gates", "predictive_signal_test", "bootstrap_block_length"): lambda v: (
        gates.predictive_signal_test(
            Ridge(),
            _X,
            _Y,
            n_shuffles=20,
            bootstrap_ci=True,
            n_bootstrap=20,
            bootstrap_block_length=v,
            random_state=0,
        )
    ),
    ("temporalcv.gates", "SignalTestResult.to_gate", "on_signal"): lambda v: (
        gates.predictive_signal_test(Ridge(), _X, _Y, n_shuffles=20, random_state=0).to_gate(
            on_signal=v
        )
    ),
    ("temporalcv.gates", "gate_synthetic_ar1", "bootstrap_block_length"): lambda v: (
        gates.gate_synthetic_ar1(
            Ridge(),
            n_samples=150,
            bootstrap_ci=True,
            n_bootstrap=20,
            bootstrap_block_length=v,
            random_state=0,
        )
    ),
    (
        "temporalcv.inference.block_bootstrap_ci",
        "moving_block_bootstrap",
        "block_length",
    ): lambda v: moving_block_bootstrap(
        _Y, np.mean, n_bootstrap=20, block_length=v, random_state=0
    ),
    ("temporalcv.inference.block_bootstrap_ci", "bootstrap_ci_mean", "block_length"): lambda v: (
        bootstrap_ci_mean(_Y, n_bootstrap=20, block_length=v, random_state=0)
    ),
    ("temporalcv.inference.block_bootstrap_ci", "bootstrap_ci_mae", "block_length"): lambda v: (
        bootstrap_ci_mae(_E1, n_bootstrap=20, block_length=v, random_state=0)
    ),
    ("temporalcv.gates", "run_gates_stratified", "regimes"): lambda v: gates.run_gates_stratified(
        overall_gates=[], actuals=_Y, predictions=_Y - _E1, regimes=v
    ),
    ("temporalcv.regimes", "classify_volatility_regime", "basis"): lambda v: (
        regimes.classify_volatility_regime(_Y, basis=v)
    ),
    ("temporalcv.changepoint", "detect_changepoints", "method"): lambda v: (
        changepoint.detect_changepoints(_Y, method=v)
    ),
    ("temporalcv.changepoint", "detect_changepoints", "penalty"): lambda v: (
        changepoint.detect_changepoints(_Y, method="variance", penalty=v)
    ),
    # The options are checked before the import of ruptures, so these two entries do not
    # need the optional dependency. A valid value needs it: see ``ALSO_ACCEPTS``.
    ("temporalcv.changepoint", "detect_changepoints_pelt", "penalty"): lambda v: (
        changepoint.detect_changepoints_pelt(_Y, penalty=v)
    ),
    ("temporalcv.changepoint", "detect_changepoints_pelt", "cost_model"): lambda v: (
        changepoint.detect_changepoints_pelt(_Y, cost_model=v)
    ),
    ("temporalcv.changepoint", "classify_regimes_from_changepoints", "method"): lambda v: (
        changepoint.classify_regimes_from_changepoints(_Y, changepoints=[], method=v)
    ),
    ("temporalcv.diagnostics.influence", "compute_dm_influence", "loss"): lambda v: (
        compute_dm_influence(errors1=_E1, errors2=_E2, loss=v)
    ),
    ("temporalcv.diagnostics.sensitivity", "gap_sensitivity_analysis", "metric"): lambda v: (
        gap_sensitivity_analysis(Ridge(), _X, _Y, gap_range=[0, 1], n_splits=3, metric=v)
    ),
    ("temporalcv.diagnostics.sensitivity", "gap_sensitivity_analysis", "window_type"): lambda v: (
        gap_sensitivity_analysis(
            Ridge(), _X, _Y, gap_range=[0, 1], n_splits=3, window_type=v, window_size=20
        )
    ),
    ("temporalcv.stationarity", "adf_test", "regression"): lambda v: stationarity.adf_test(
        _Y, regression=v
    ),
    ("temporalcv.stationarity", "kpss_test", "regression"): lambda v: stationarity.kpss_test(
        _Y, regression=v
    ),
    ("temporalcv.stationarity", "pp_test", "regression"): lambda v: stationarity.pp_test(
        _Y, regression=v
    ),
    ("temporalcv.stationarity", "check_stationarity", "regression"): lambda v: (
        stationarity.check_stationarity(_Y, regression=v)
    ),
    ("temporalcv.conformal", "AdaptiveConformalPredictor.__init__", "window"): lambda v: (
        conformal.AdaptiveConformalPredictor(window=v)
    ),
}

# Parameters that take a keyword or a value of another type, such as ``"auto"`` or an
# integer: the values of ``test_wrong_type_or_case_raises`` that are valid there. A call
# with one of them must not raise.
ALSO_ACCEPTS: dict[tuple[str, str, str], tuple[object, ...]] = {
    ("temporalcv.gates", "gate_signal_verification", "block_size"): (1,),
    ("temporalcv.gates", "gate_signal_verification", "bootstrap_block_length"): (1,),
    ("temporalcv.gates", "predictive_signal_test", "block_size"): (1,),
    ("temporalcv.gates", "predictive_signal_test", "bootstrap_block_length"): (1,),
    ("temporalcv.gates", "gate_synthetic_ar1", "bootstrap_block_length"): (1,),
    ("temporalcv.inference.block_bootstrap_ci", "moving_block_bootstrap", "block_length"): (1,),
    ("temporalcv.inference.block_bootstrap_ci", "bootstrap_ci_mean", "block_length"): (1,),
    ("temporalcv.inference.block_bootstrap_ci", "bootstrap_ci_mae", "block_length"): (1,),
    ("temporalcv.gates", "run_gates_stratified", "regimes"): (None,),
    ("temporalcv.changepoint", "detect_changepoints", "penalty"): (1,),
    ("temporalcv.changepoint", "detect_changepoints_pelt", "penalty"): (1,),
    ("temporalcv.conformal", "AdaptiveConformalPredictor.__init__", "window"): (None, 1),
    ("temporalcv.hac", "ewc_se", "nu"): (1,),
}

# Entries of ``ALSO_ACCEPTS`` whose valid call runs an optional dependency.
NEEDS_OPTIONAL: dict[tuple[str, str, str], str] = {
    ("temporalcv.changepoint", "detect_changepoints_pelt", "penalty"): "ruptures",
}

# Modules whose ``Literal`` parameters are not yet in ``CALLS``, with the 2.5.0 group that
# adds them (docs/plans/active/2026-12-21_program_to_3.0.0.md, stage 2).
PENDING_MODULES: dict[str, str] = {}


def _literal_args(annotation: object) -> list[tuple[object, ...]]:
    """The argument lists of every ``Literal`` inside ``annotation``."""
    if typing.get_origin(annotation) is typing.Literal:
        return [typing.get_args(annotation)]
    found: list[tuple[object, ...]] = []
    for arg in typing.get_args(annotation):
        found += _literal_args(arg)
    return found


def _parameter_annotations(fn: object) -> tuple[dict[str, object], list[str]]:
    """
    The resolved annotations of ``fn``, and the ``Literal`` ones that did not resolve.

    ``typing.get_type_hints`` fails for the whole callable when one annotation
    names a type imported under ``TYPE_CHECKING``. The annotations are then
    resolved one at a time, so a ``Literal`` beside such a type is still found.
    """
    try:
        return typing.get_type_hints(fn), []
    except Exception:  # noqa: BLE001 - resolved one at a time below
        pass
    namespace = vars(sys.modules[fn.__module__])  # type: ignore[attr-defined]
    resolved: dict[str, object] = {}
    unresolved: list[str] = []
    for parameter, annotation in getattr(fn, "__annotations__", {}).items():
        if not isinstance(annotation, str):
            resolved[parameter] = annotation
            continue
        try:
            resolved[parameter] = eval(annotation, namespace)  # noqa: S307 - our own annotations
        except Exception:  # noqa: BLE001
            if "Literal" in annotation:
                unresolved.append(parameter)
    return resolved, unresolved


@functools.lru_cache(maxsize=1)
def _scan() -> tuple[dict[tuple[str, str, str], tuple[object, ...]], list[str]]:
    """
    Every ``Literal`` parameter of every callable named in a module's ``__all__``.

    The second item lists the ``Literal`` annotations the scan could not resolve.
    """
    found: dict[tuple[str, str, str], tuple[object, ...]] = {}
    unresolved: list[str] = []
    names = ["temporalcv"] + [
        m.name for m in pkgutil.walk_packages(temporalcv.__path__, "temporalcv.")
    ]
    for module_name in names:
        try:
            module = importlib.import_module(module_name)
        except ImportError:  # an optional dependency is absent
            continue
        for name in getattr(module, "__all__", []):
            if module is temporalcv and name in temporalcv._MOVED:
                continue  # its module lists it too; read here, it warns (ADR 0003, decision 1)
            obj = getattr(module, name, None)
            if obj is None or not callable(obj):
                continue
            if inspect.isclass(obj):
                targets = [(f"{name}.__init__", obj.__init__)]
                for attr, member in vars(obj).items():
                    if attr.startswith("_"):
                        continue
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if inspect.isfunction(member):
                        targets.append((f"{name}.{attr}", member))
            else:
                targets = [(name, obj)]
            for qualified, fn in targets:
                hints, failed = _parameter_annotations(fn)
                owner = getattr(fn, "__module__", module_name)
                unresolved += [f"{owner}:{qualified}({parameter})" for parameter in failed]
                for parameter, annotation in hints.items():
                    if parameter == "return":
                        continue
                    for args in _literal_args(annotation):
                        found.setdefault((owner, qualified, parameter), args)
    return found, sorted(set(unresolved))


def _public_literal_parameters() -> dict[tuple[str, str, str], tuple[object, ...]]:
    """Every ``Literal`` parameter of every callable named in a module's ``__all__``."""
    return _scan()[0]


def test_scan_resolves_every_literal_annotation() -> None:
    """A ``Literal`` annotation the scan cannot read would escape the table unnoticed."""
    assert _scan()[1] == []


@pytest.mark.parametrize("key", sorted(CALLS), ids=lambda k: f"{k[1]}({k[2]})")
def test_unknown_option_raises(key: tuple[str, str, str]) -> None:
    """A value outside the list raises ``ValueError`` naming the parameter and the list."""
    _, _, parameter = key
    accepted = _public_literal_parameters()[key]

    with pytest.raises(ValueError, match=parameter) as excinfo:
        CALLS[key](BOGUS)

    message = str(excinfo.value)
    assert repr(BOGUS) in message
    for value in accepted:
        assert repr(value) in message, f"{value!r} is not named in: {message}"


def _is_also_accepted(key: tuple[str, str, str], value: object) -> bool:
    """Whether ``value`` is valid for a parameter that takes a keyword or another type."""
    return any(value is other or value == other for other in ALSO_ACCEPTS.get(key, ()))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        pytest.param(key, value, id=f"{key[1]}({key[2]})-{value!r}")
        for key in sorted(CALLS)
        for value in (None, 1, "TWO-SIDED")
        if not _is_also_accepted(key, value)
    ],
)
def test_wrong_type_or_case_raises(key: tuple[str, str, str], value: object) -> None:
    """``None``, a number and a differently cased string are refused too."""
    with pytest.raises(ValueError, match=key[2]):
        CALLS[key](value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        pytest.param(key, value, id=f"{key[1]}({key[2]})-{value!r}")
        for key in sorted(ALSO_ACCEPTS)
        for value in ALSO_ACCEPTS[key]
    ],
)
def test_value_of_the_other_type_is_accepted(key: tuple[str, str, str], value: object) -> None:
    """A parameter that takes a keyword or another type still takes the other type."""
    if key in NEEDS_OPTIONAL:
        pytest.importorskip(NEEDS_OPTIONAL[key])
    CALLS[key](value)


def test_also_accepts_names_only_union_typed_parameters() -> None:
    """An entry of ``ALSO_ACCEPTS`` for a plain ``Literal`` would hide an unchecked option."""
    assert set(ALSO_ACCEPTS) <= set(CALLS)
    assert set(NEEDS_OPTIONAL) <= set(ALSO_ACCEPTS)
    plain = []
    for key in ALSO_ACCEPTS:
        module, qualified, parameter = key
        fn: Any = importlib.import_module(module)
        for part in qualified.split("."):
            fn = getattr(fn, part)
        annotation = _parameter_annotations(fn)[0][parameter]
        if typing.get_origin(annotation) is typing.Literal:
            plain.append(key)
    assert not plain, f"ALSO_ACCEPTS entries whose parameter is a plain Literal: {plain}"


def test_the_issue_example() -> None:
    """``dm_test(..., alternative="two_sided")`` raises and names the accepted values (#94)."""
    with pytest.raises(ValueError) as excinfo:
        st.dm_test(errors_1=_E1, errors_2=_E2, alternative="two_sided")  # type: ignore[arg-type]

    assert str(excinfo.value) == (
        "alternative must be one of 'two-sided', 'less', 'greater'; got 'two_sided'."
    )


def test_table_is_complete() -> None:
    """Each ``Literal`` parameter of a covered module has an entry in ``CALLS``."""
    public = _public_literal_parameters()
    missing = sorted(key for key in public if key[0] not in PENDING_MODULES and key not in CALLS)
    stale = sorted(key for key in CALLS if key not in public)

    assert not missing, f"Literal parameters without a call in CALLS: {missing}"
    assert not stale, f"entries of CALLS that match no public Literal parameter: {stale}"


def test_pending_modules_still_have_literal_parameters() -> None:
    """A module leaves ``PENDING_MODULES`` when its parameters are in ``CALLS``."""
    modules_with_literals = {key[0] for key in _public_literal_parameters()}
    try:
        importlib.import_module("statsforecast")
        optional_missing: set[str] = set()
    except ImportError:
        optional_missing = {"temporalcv.compare.adapters.statsforecast_adapter"}

    unknown = set(PENDING_MODULES) - modules_with_literals - optional_missing
    assert not unknown, f"PENDING_MODULES names modules with no Literal parameter: {unknown}"
