"""Public-API stability test (issue #16).

The stable v2.0 surface is the top-level ``temporalcv`` namespace exported via ``__all__``
(ADR 0002). This test snapshots that surface so that **any** change to it — an addition, a
removal, or a rename — fails loudly and must be made deliberately by updating
``EXPECTED_PUBLIC_API`` below. That makes a public-contract change a reviewable diff, not an
accident.

It also guards two structural invariants: every exported name must be importable from the
top-level package (no dangling exports), and no private (``_``-prefixed) name may leak into the
public surface (the sole allowed dunder is ``__version__``).

If this test fails because you intentionally changed the public API, update
``EXPECTED_PUBLIC_API`` to match (the assertion message prints the added/removed names).

ADR 0003, decision 1 (#161), splits the top level in two tiers. The 48 names of Tier 1 stay;
the 140 of Tier 2 are imported from their modules from 3.0.0, and warn at the top level until
then. Each supported module's ``__all__`` is its contract, snapshotted in
``EXPECTED_MODULE_API``; the tiers are those of the ADR's appendix A.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
import re
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest

import temporalcv

# The frozen v2.0 public surface (sorted). Update DELIBERATELY when adding/removing an export.
EXPECTED_PUBLIC_API: frozenset[str] = frozenset(
    {
        "AdaptiveConformalPredictor",
        "BellmanConformalPredictor",
        "BidirectionalEncompassingResult",
        "BlockedTimeSeriesCV",
        "BootstrapStrategy",
        "BootstrapUncertainty",
        "CWTestResult",
        "Changepoint",
        "ChangepointResult",
        "CombinatorialPurgedCV",
        "CoverageDiagnostics",
        "CrossFitCV",
        "CrossFitter",
        "DMTestResult",
        "EWMAVolatility",
        "EncompassingTestResult",
        "FeatureBagging",
        "GWTestResult",
        "GapSensitivityResult",
        "GateResult",
        "GateStatus",
        "GuardrailResult",
        "HACResult",
        "InfluenceDiagnostic",
        "JointStationarityResult",
        "LagSelectionResult",
        "MoveConditionalResult",
        "MoveDirection",
        "MovingBlockBootstrap",
        "MultiHorizonResult",
        "MultiModelComparisonResult",
        "MultiModelHorizonResult",
        "NestedCVResult",
        "NestedWalkForwardCV",
        "PTTestResult",
        "PredictionInterval",
        "PurgedKFold",
        "PurgedSplit",
        "PurgedWalkForward",
        "RealityCheckResult",
        "ResidualBootstrap",
        "RollingVolatility",
        "SPATestResult",
        "SignalTestResult",
        "SplitConformalPredictor",
        "SplitInfo",
        "SplitResult",
        "Splitter",
        "StationarityConclusion",
        "StationarityTestResult",
        "StationaryBootstrap",
        "StratifiedMetricsResult",
        "StratifiedValidationReport",
        "SupportsBootstrap",
        "SupportsFitPredict",
        "SupportsForecast",
        "TemporalTags",
        "TimeSeriesBagger",
        "TimeSeriesCrossValidator",
        "ValidationReport",
        "VolatilityEstimator",
        "VolatilityStratifiedResult",
        "WalkForwardCV",
        "WalkForwardResults",
        "WildBootstrapResult",
        "__version__",
        "adf_test",
        "auto_select_lag",
        "bartlett_kernel",
        "check_against_ar1_bounds",
        "check_bootstrap_strategy",
        "check_forecast_adapter",
        "check_forecast_horizon_consistency",
        "check_minimum_sample_size",
        "check_residual_autocorrelation",
        "check_stationarity",
        "check_stratified_sample_size",
        "check_suspicious_improvement",
        "check_temporal_estimator",
        "check_temporal_splitter",
        "ci_ordered",
        "classify_direction_regime",
        "classify_moves",
        "classify_regimes_from_changepoints",
        "classify_volatility_regime",
        "compare_horizons",
        "compare_models_horizons",
        "compare_multiple_models",
        "compute_asymmetric_mape",
        "compute_bias",
        "compute_calmar_ratio",
        "compute_coverage_diagnostics",
        "compute_crps",
        "compute_cumulative_return",
        "compute_direction_accuracy",
        "compute_directional_loss",
        "compute_dm_influence",
        "compute_forecast_correlation",
        "compute_hac_variance",
        "compute_hit_rate",
        "compute_huber_loss",
        "compute_information_ratio",
        "compute_interval_score",
        "compute_label_overlap",
        "compute_linex_loss",
        "compute_local_volatility",
        "compute_mae",
        "compute_mape",
        "compute_mase",
        "compute_max_drawdown",
        "compute_move_conditional_metrics",
        "compute_move_only_mae",
        "compute_move_threshold",
        "compute_mrae",
        "compute_mse",
        "compute_naive_error",
        "compute_persistence_mae",
        "compute_pinball_loss",
        "compute_profit_factor",
        "compute_quantile_coverage",
        "compute_r_squared",
        "compute_rmse",
        "compute_sharpe_ratio",
        "compute_smape",
        "compute_squared_log_error",
        "compute_stratified_metrics",
        "compute_theils_u",
        "compute_volatility_normalized_mae",
        "compute_volatility_stratified_metrics",
        "compute_volatility_weighted_mae",
        "compute_winkler_score",
        "coverage_in_unit",
        "create_block_bagger",
        "create_feature_bagger",
        "create_regime_indicators",
        "create_residual_bagger",
        "create_stationary_bagger",
        "cross_fit_residualize",
        "cw_test",
        "detect_changepoints",
        "detect_changepoints_pelt",
        "detect_changepoints_variance",
        "difference_until_stationary",
        "dm_test",
        "estimate_purge_gap",
        "evaluate_interval_quality",
        "finite_se",
        "forecast_encompassing_bidirectional",
        "forecast_encompassing_test",
        "gap_sensitivity_analysis",
        "gate_residual_diagnostics",
        "gate_signal_verification",
        "gate_suspicious_improvement",
        "gate_synthetic_ar1",
        "gate_temporal_boundary",
        "gate_theoretical_bounds",
        "generate_ar1_series",
        "generate_ar2_series",
        "get_combined_regimes",
        "get_regime_counts",
        "get_segment_boundaries",
        "gw_test",
        "kpss_test",
        "long_run_covariance",
        "mask_low_n_regimes",
        "newey_west_covariance",
        "newey_west_se",
        "optimal_bandwidth",
        "parzen_kernel",
        "pp_test",
        "predictive_signal_test",
        "psd",
        "pt_test",
        "quadratic_spectral_kernel",
        "reality_check_test",
        "run_all_guardrails",
        "run_gates",
        "run_gates_stratified",
        "select_lag_aic",
        "select_lag_bic",
        "select_lag_pacf",
        "simulate_ar",
        "simulate_arma",
        "spa_test",
        "suggest_cv_gap",
        "theoretical_ar1_mae_bound",
        "theoretical_ar1_mse_bound",
        "theoretical_ar2_mse_bound",
        "walk_forward_conformal",
        "walk_forward_evaluate",
        "wild_cluster_bootstrap",
    }
)


def test_public_api_matches_snapshot() -> None:
    """The exported public surface must match the frozen snapshot exactly (fail-loud on drift)."""
    actual = set(temporalcv.__all__)
    added = actual - EXPECTED_PUBLIC_API
    removed = EXPECTED_PUBLIC_API - actual
    assert actual == EXPECTED_PUBLIC_API, (
        "temporalcv public API (__all__) drifted from the v2.0 snapshot.\n"
        f"  ADDED (new exports not in snapshot):   {sorted(added)}\n"
        f"  REMOVED (snapshot names now missing):  {sorted(removed)}\n"
        "If this change is intentional, update EXPECTED_PUBLIC_API in tests/test_public_api.py "
        "(and confirm it is a deliberate public-contract change per ADR 0002)."
    )


def test_public_api_has_no_duplicates() -> None:
    """``__all__`` must not list any name twice."""
    all_list = list(temporalcv.__all__)
    seen: set[str] = set()
    dupes = sorted({n for n in all_list if n in seen or seen.add(n)})  # type: ignore[func-returns-value]
    assert not dupes, f"temporalcv.__all__ contains duplicate names: {dupes}"


def test_every_exported_name_is_importable() -> None:
    """No dangling exports: every name in ``__all__`` must resolve on the package."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # the names of Tier 2 warn
        missing = sorted(n for n in temporalcv.__all__ if not hasattr(temporalcv, n))
    assert not missing, f"temporalcv.__all__ lists names not importable from the package: {missing}"


def test_no_private_name_leaked() -> None:
    """No ``_``-prefixed name may be public except the ``__version__`` dunder."""
    leaked = sorted(n for n in temporalcv.__all__ if n.startswith("_") and n != "__version__")
    assert not leaked, f"private names leaked into temporalcv.__all__: {leaked}"


# -- ADR 0003, decision 1: two tiers (#161) ----------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
ADR = ROOT / "docs" / "adr" / "0003-api-3.0.md"
REMOVED_IN_3 = frozenset(
    {"TimeSeriesCrossValidator", "compute_hac_variance", "gate_signal_verification"}
)
MOVED = sorted(temporalcv._MOVED)

# The contract of each supported module (decision 1, item 2). Update DELIBERATELY.
EXPECTED_MODULE_API: dict[str, frozenset[str]] = {
    "temporalcv.bagging": frozenset(
        {
            "BootstrapStrategy",
            "FeatureBagging",
            "MovingBlockBootstrap",
            "ResidualBootstrap",
            "StationaryBootstrap",
            "SupportsFitPredict",
            "TimeSeriesBagger",
            "create_block_bagger",
            "create_feature_bagger",
            "create_residual_bagger",
            "create_stationary_bagger",
        }
    ),
    "temporalcv.benchmarks": frozenset(
        {
            "Dataset",
            "DatasetMetadata",
            "DatasetNotFoundError",
            "FRED_RATE_SERIES",
            "M3_HORIZONS",
            "M4_HORIZONS",
            "M5_DOWNLOAD_URL",
            "M5_INSTRUCTIONS",
            "TimeSeriesDataset",
            "create_synthetic_dataset",
            "list_available_series",
            "load_electricity",
            "load_fred_rates",
            "load_m3",
            "load_m4",
            "load_m5",
            "load_traffic",
            "validate_dataset",
        }
    ),
    "temporalcv.changepoint": frozenset(
        {
            "Changepoint",
            "ChangepointResult",
            "classify_regimes_from_changepoints",
            "create_regime_indicators",
            "detect_changepoints",
            "detect_changepoints_pelt",
            "detect_changepoints_variance",
            "get_segment_boundaries",
        }
    ),
    "temporalcv.compare": frozenset(
        {
            "ComparisonReport",
            "ComparisonResult",
            "ForecastAdapter",
            "ModelResult",
            "NaiveAdapter",
            "SeasonalNaiveAdapter",
            "StatsforecastAdapter",
            "compare_to_baseline",
            "compute_comparison_metrics",
            "create_run_metadata",
            "generate_benchmark_docs",
            "generate_ranking_table",
            "generate_summary_table",
            "load_benchmark_results",
            "load_checkpoint",
            "run_benchmark_suite",
            "run_comparison",
            "save_benchmark_results",
            "save_checkpoint",
        }
    ),
    "temporalcv.conformal": frozenset(
        {
            "AdaptiveConformalPredictor",
            "BellmanConformalPredictor",
            "BootstrapUncertainty",
            "CoverageDiagnostics",
            "PredictionInterval",
            "SplitConformalPredictor",
            "compute_coverage_diagnostics",
            "evaluate_interval_quality",
            "walk_forward_conformal",
        }
    ),
    "temporalcv.conformance": frozenset(
        {
            "check_bootstrap_strategy",
            "check_forecast_adapter",
            "check_temporal_estimator",
            "check_temporal_splitter",
        }
    ),
    "temporalcv.cv": frozenset(
        {
            "BlockedTimeSeriesCV",
            "CrossFitCV",
            "NestedCVResult",
            "NestedWalkForwardCV",
            "SplitInfo",
            "SplitResult",
            "TimeSeriesCrossValidator",
            "WalkForwardCV",
            "WalkForwardResults",
            "cross_fit_residualize",
            "walk_forward_evaluate",
        }
    ),
    "temporalcv.cv_financial": frozenset(
        {
            "CombinatorialPurgedCV",
            "PurgedKFold",
            "PurgedSplit",
            "PurgedWalkForward",
            "compute_label_overlap",
            "estimate_purge_gap",
        }
    ),
    "temporalcv.diagnostics": frozenset(
        {
            "GapSensitivityResult",
            "InfluenceDiagnostic",
            "compute_dm_influence",
            "gap_sensitivity_analysis",
        }
    ),
    "temporalcv.gates": frozenset(
        {
            "GateResult",
            "GateStatus",
            "SignalTestResult",
            "StratifiedValidationReport",
            "ValidationReport",
            "gate_residual_diagnostics",
            "gate_signal_verification",
            "gate_suspicious_improvement",
            "gate_synthetic_ar1",
            "gate_temporal_boundary",
            "gate_theoretical_bounds",
            "predictive_signal_test",
            "run_gates",
            "run_gates_stratified",
        }
    ),
    "temporalcv.guardrails": frozenset(
        {
            "GuardrailResult",
            "check_forecast_horizon_consistency",
            "check_minimum_sample_size",
            "check_residual_autocorrelation",
            "check_stratified_sample_size",
            "check_suspicious_improvement",
            "run_all_guardrails",
        }
    ),
    "temporalcv.hac": frozenset(
        {
            "EWCResult",
            "HACResult",
            "bartlett_kernel",
            "ewc_se",
            "fixed_b_critical_value",
            "long_run_covariance",
            "newey_west_covariance",
            "newey_west_se",
            "optimal_bandwidth",
            "parzen_kernel",
            "quadratic_spectral_kernel",
        }
    ),
    "temporalcv.inference": frozenset(
        {
            "BlockBootstrapResult",
            "WildBootstrapResult",
            "bootstrap_ci_mae",
            "bootstrap_ci_mean",
            "compute_block_length",
            "moving_block_bootstrap",
            "wild_cluster_bootstrap",
        }
    ),
    "temporalcv.lag_selection": frozenset(
        {
            "LagSelectionResult",
            "auto_select_lag",
            "select_lag_aic",
            "select_lag_bic",
            "select_lag_pacf",
            "suggest_cv_gap",
        }
    ),
    "temporalcv.metrics": frozenset(
        {
            "BrierScoreResult",
            "EWMAVolatility",
            "PRAUCResult",
            "RollingVolatility",
            "VolatilityEstimator",
            "VolatilityStratifiedResult",
            "compute_asymmetric_mape",
            "compute_bias",
            "compute_calibrated_direction_brier",
            "compute_calmar_ratio",
            "compute_crps",
            "compute_cumulative_return",
            "compute_direction_brier",
            "compute_directional_loss",
            "compute_forecast_correlation",
            "compute_hit_rate",
            "compute_huber_loss",
            "compute_information_ratio",
            "compute_interval_score",
            "compute_linex_loss",
            "compute_local_volatility",
            "compute_mae",
            "compute_mape",
            "compute_mase",
            "compute_max_drawdown",
            "compute_mrae",
            "compute_mse",
            "compute_naive_error",
            "compute_pinball_loss",
            "compute_pr_auc",
            "compute_profit_factor",
            "compute_quantile_coverage",
            "compute_r_squared",
            "compute_rmse",
            "compute_sharpe_ratio",
            "compute_smape",
            "compute_squared_log_error",
            "compute_theils_u",
            "compute_volatility_normalized_mae",
            "compute_volatility_stratified_metrics",
            "compute_volatility_weighted_mae",
            "compute_winkler_score",
            "convert_predictions_to_direction_probs",
            "mase",
            "mc_skill_score",
        }
    ),
    "temporalcv.persistence": frozenset(
        {
            "MoveConditionalResult",
            "MoveDirection",
            "TargetMode",
            "classify_moves",
            "compute_direction_accuracy",
            "compute_move_conditional_metrics",
            "compute_move_only_mae",
            "compute_move_threshold",
            "compute_persistence_mae",
        }
    ),
    "temporalcv.protocols": frozenset(
        {
            "CrossFitter",
            "Splitter",
            "SupportsBootstrap",
            "SupportsFitPredict",
            "SupportsForecast",
        }
    ),
    "temporalcv.regimes": frozenset(
        {
            "StratifiedMetricsResult",
            "classify_direction_regime",
            "classify_volatility_regime",
            "compute_stratified_metrics",
            "get_combined_regimes",
            "get_regime_counts",
            "mask_low_n_regimes",
        }
    ),
    "temporalcv.simulators": frozenset(
        {
            "simulate_ar",
            "simulate_arma",
        }
    ),
    "temporalcv.stationarity": frozenset(
        {
            "JointStationarityResult",
            "StationarityConclusion",
            "StationarityTestResult",
            "adf_test",
            "check_stationarity",
            "difference_until_stationary",
            "kpss_test",
            "pp_test",
        }
    ),
    "temporalcv.statistical_tests": frozenset(
        {
            "BidirectionalEncompassingResult",
            "CWTestResult",
            "DMTestResult",
            "EncompassingTestResult",
            "GWTestResult",
            "MultiHorizonResult",
            "MultiModelComparisonResult",
            "MultiModelHorizonResult",
            "PTTestResult",
            "RealityCheckResult",
            "SPATestResult",
            "compare_horizons",
            "compare_models_horizons",
            "compare_multiple_models",
            "compute_hac_variance",
            "compute_self_normalized_variance",
            "cw_test",
            "dm_test",
            "forecast_encompassing_bidirectional",
            "forecast_encompassing_test",
            "gw_test",
            "pt_test",
            "reality_check_test",
            "spa_test",
        }
    ),
    "temporalcv.tags": frozenset(
        {
            "TemporalTags",
        }
    ),
    "temporalcv.validators": frozenset(
        {
            "check_against_ar1_bounds",
            "ci_ordered",
            "coverage_in_unit",
            "finite_se",
            "generate_ar1_series",
            "generate_ar2_series",
            "psd",
            "theoretical_ar1_mae_bound",
            "theoretical_ar1_mse_bound",
            "theoretical_ar2_mse_bound",
        }
    ),
    "temporalcv.viz": frozenset(
        {
            "COLORS",
            "CVFoldsDisplay",
            "GateComparisonDisplay",
            "GateResultDisplay",
            "MetricComparisonDisplay",
            "PredictionIntervalDisplay",
            "TUFTE_PALETTE",
            "apply_tufte_style",
            "create_tufte_figure",
            "direct_label",
            "minimal_spines",
            "muted_color",
            "plot_cv_folds",
            "plot_gate_comparison",
            "plot_gate_result",
            "plot_interval_width",
            "plot_metric_comparison",
            "plot_prediction_intervals",
            "range_frame",
            "set_tufte_labels",
            "set_tufte_title",
        }
    ),
}


def _names(cell: str) -> list[str]:
    return re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)`", cell)


def _appendix_a() -> tuple[set[str], dict[str, str], set[str]]:
    """Tier 1, Tier 2 (name to module) and the removed names, as ADR 0003's appendix A lists them."""
    text = ADR.read_text(encoding="utf-8")
    appendix = text[text.index("## Appendix A") : text.index("## Appendix B")]
    tier_1_part, rest = appendix.split("**Removed in 3.0.0", 1)
    removed_part, tier_2_part = rest.split("**Tier 2", 1)
    rows = [
        line.strip("|").split("|") for line in tier_1_part.splitlines() if line.startswith("| ")
    ]
    tier_1 = {name for cells in rows[1:] if len(cells) == 3 for name in _names(cells[2])}
    tier_2 = {}
    for line in tier_2_part.splitlines():
        if line.startswith("| `temporalcv."):
            module, _, names = (cell.strip() for cell in line.strip("|").split("|"))
            tier_2.update(dict.fromkeys(_names(names), module.strip("`")))
    return tier_1, tier_2, set(_names(removed_part))


@pytest.mark.skipif(not ADR.exists(), reason="the ADR is not shipped here")
def test_the_tiers_are_those_of_appendix_a() -> None:
    tier_1, tier_2, removed = _appendix_a()

    assert (len(tier_1), len(tier_2), len(removed)) == (48, 140, 3)
    assert tier_2 == temporalcv._MOVED
    assert removed == REMOVED_IN_3
    assert set(temporalcv.__all__) - set(temporalcv._MOVED) - REMOVED_IN_3 == tier_1


@pytest.mark.parametrize("module", sorted(EXPECTED_MODULE_API))
def test_each_supported_module_keeps_its_contract(module: str) -> None:
    loaded = importlib.import_module(module)
    actual = list(loaded.__all__)
    expected = EXPECTED_MODULE_API[module]

    assert len(actual) == len(set(actual)), f"{module}.__all__ lists a name twice"
    assert [n for n in actual if n.startswith("_")] == [], f"{module}.__all__ lists a private name"
    assert [n for n in actual if not hasattr(loaded, n)] == [], (
        f"{module}.__all__ lists a name it lacks"
    )
    assert set(actual) == expected, (
        f"{module}.__all__ drifted from its snapshot.\n"
        f"  ADDED:   {sorted(set(actual) - expected)}\n"
        f"  REMOVED: {sorted(expected - set(actual))}"
    )


@pytest.mark.parametrize(
    "module",
    [
        "temporalcv.bagging.strategies.residual_bootstrap",
        "temporalcv.diagnostics.influence",
        "temporalcv.diagnostics.sensitivity",
    ],
)
def test_a_submodule_the_adr_names_lists_what_it_defines(module: str) -> None:
    """ADR 0003 counts three submodules among the seven without an ``__all__``.

    They are not supported paths, so no snapshot holds them: each lists the public classes and
    functions it defines, and its package imports them from it.
    """
    loaded = importlib.import_module(module)
    defined = {
        name
        for name, obj in vars(loaded).items()
        if not name.startswith("_")
        and (inspect.isclass(obj) or inspect.isfunction(obj))
        and obj.__module__ == module
    }

    parent = importlib.import_module(module.rsplit(".", 1)[0])

    assert sorted(loaded.__all__) == sorted(defined)
    assert all(getattr(parent, name) is getattr(loaded, name) for name in loaded.__all__)


def test_each_top_level_name_is_in_the_contract_of_a_supported_module() -> None:
    """A name of Tier 2 is in its module's ``__all__``; one of Tier 1 can be imported there too."""
    for name, module in temporalcv._MOVED.items():
        assert name in EXPECTED_MODULE_API[module], (name, module)
    for name in sorted(set(temporalcv.__all__) - set(temporalcv._MOVED) - {"__version__"}):
        homes = [
            module
            for module, names in EXPECTED_MODULE_API.items()
            if name in names
            and getattr(importlib.import_module(module), name) is getattr(temporalcv, name)
        ]
        assert homes, f"{name} is in no supported module's __all__"


@pytest.mark.parametrize("name", MOVED)
def test_a_name_of_tier_2_warns_once_and_is_the_object_of_its_module(name: str) -> None:
    module = temporalcv._MOVED[name]
    namespace: dict[str, object] = {}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(f"from temporalcv import {name}", namespace)  # noqa: S102

    assert [(w.category, str(w.message)) for w in caught] == [
        (
            FutureWarning,
            f"Importing {name} from temporalcv is deprecated and will stop working in temporalcv "
            f"3.0.0. Import it from its module: from {module} import {name}.",
        )
    ]
    assert namespace[name] is getattr(importlib.import_module(module), name)


def test_the_warning_points_at_the_line_that_imports() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import_line = sys._getframe().f_lineno + 1
        from temporalcv import compute_mae  # noqa: F401

        read_line = sys._getframe().f_lineno + 1
        mae = temporalcv.compute_mae  # noqa: F841

    assert [(w.filename, w.lineno, w.category) for w in caught] == [
        (__file__, import_line, FutureWarning),
        (__file__, read_line, FutureWarning),
    ]


def test_the_names_of_tier_1_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in sorted(set(temporalcv.__all__) - set(temporalcv._MOVED)):
            exec(f"from temporalcv import {name}", {})  # noqa: S102


def test_a_star_import_warns_once_for_each_name_of_tier_2() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec("from temporalcv import *", {})  # noqa: S102

    assert sorted(str(w.message).split()[1] for w in caught) == MOVED


def test_dir_still_lists_every_exported_name() -> None:
    assert set(temporalcv.__all__) <= set(dir(temporalcv))


def test_an_unknown_name_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        temporalcv.no_such_name  # noqa: B018


def test_importing_the_package_leaves_out_the_modules_of_tier_2() -> None:
    """Issue #140: statsmodels loads with the modules that need it, when they are first used."""
    code = (
        "import sys, temporalcv; "
        "print([m for m in ('statsmodels', 'patsy') if m in sys.modules]); "
        "print(sorted(n for n in temporalcv._LAZY_MODULES if 'temporalcv.' + n in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["[]", "[]"]


LAZY = (
    "bagging",
    "changepoint",
    "diagnostics",
    "guardrails",
    "inference",
    "lag_selection",
    "metrics",
    "persistence",
    "regimes",
    "simulators",
    "stationarity",
    "validators",
)


def test_the_modules_left_out_are_the_twelve_no_name_of_tier_1_needs() -> None:
    assert frozenset(LAZY) == temporalcv._LAZY_MODULES


def test_a_module_left_out_is_listed_and_loads_when_first_read() -> None:
    """In a fresh interpreter, where no other test has imported the modules already.

    Each is in ``dir(temporalcv)`` but neither loaded nor an attribute until it is read; read,
    it is the module, without a warning.
    """
    code = textwrap.dedent(
        """
        import sys, warnings, temporalcv
        names = sys.argv[1:]
        print(all(n in dir(temporalcv) for n in names))
        print([n for n in names if "temporalcv." + n in sys.modules or n in vars(temporalcv)])
        warnings.simplefilter("error")
        print(all(getattr(temporalcv, n) is sys.modules["temporalcv." + n] for n in names))
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code, *LAZY], capture_output=True, text=True, check=False
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["True", "[]", "True"]


def _module_tree() -> ast.Module:
    return ast.parse(Path(temporalcv.__file__).read_text(encoding="utf-8"))


def test_the_names_a_type_checker_sees_are_the_table_of_tier_2() -> None:
    """The imports under TYPE_CHECKING give each moved name from the module ``_MOVED`` names."""
    block = [
        node
        for node in _module_tree().body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "_stdlib_typing.TYPE_CHECKING"
    ]
    imported: dict[str, str] = {}
    modules: set[str] = set()
    for node in block[0].body:
        if isinstance(node, ast.ImportFrom) and node.module == "temporalcv":
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module != "typing":
            imported |= {alias.asname or alias.name: str(node.module) for alias in node.names}

    assert len(block) == 1
    assert imported == temporalcv._MOVED
    assert modules == set(LAZY)


def test_a_type_checker_does_not_see_the_module_getattr() -> None:
    """Seen, it would type every name the package lacks as Any, and a misspelling would pass."""
    tree = _module_tree()
    defined = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in ("__getattr__", "_getattr")
    ]
    guarded = [
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "not _stdlib_typing.TYPE_CHECKING"
        and [ast.unparse(statement) for statement in node.body] == ["__getattr__ = _getattr"]
    ]

    assert defined == ["_getattr"]
    assert len(guarded) == 1
    assert temporalcv.__getattr__ is temporalcv._getattr


def test_the_package_exposes_no_name_of_its_machinery() -> None:
    """Beyond ``__all__``, the public attributes are the package's modules (and ``annotations``,
    which ``from __future__ import annotations`` has bound since 2.5.0)."""
    modules = {info.name for info in pkgutil.iter_modules(temporalcv.__path__)}
    public = {name for name in vars(temporalcv) if not name.startswith("_")}

    assert public - set(temporalcv.__all__) - modules == {"annotations"}
