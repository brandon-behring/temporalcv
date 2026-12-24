"""
temporalcv: Temporal cross-validation with leakage protection for time-series ML.

This package provides rigorous validation tools for time-series forecasting,
including:

- Validation gates for implausible results, short gaps and models without signal
- Walk-forward cross-validation with gap enforcement
- Statistical tests (Diebold-Mariano, Pesaran-Timmermann)
- High-persistence series handling (MC-SS, move thresholds)
- Regime classification (volatility, direction)
- Conformal prediction intervals with coverage guarantees
- Time-series-aware bagging with bootstrap strategies

The top level holds the splitters, the gates and the signal test, the four
forecast-comparison tests, conformal prediction and the HAC entry points (ADR 0003,
decision 1). Every other name is imported from its module, such as
``from temporalcv.metrics import compute_mae``. Until 3.0.0 the names that the top level
gave in 2.5.0 can still be imported from it, with a ``FutureWarning``. The twelve modules
that no top-level name needs, such as ``temporalcv.metrics``, load on first use.

Example
-------
>>> import numpy as np
>>> from sklearn.linear_model import Ridge
>>> from temporalcv import run_gates
>>> from temporalcv.gates import gate_suspicious_improvement, predictive_signal_test
>>>
>>> # A model with genuine predictive power (synthetic, fixed seed)
>>> rng = np.random.default_rng(0)
>>> X = rng.standard_normal((120, 3))
>>> y = X @ np.array([1.0, -0.5, 0.25]) + 0.1 * rng.standard_normal(120)
>>>
>>> # Does the model have predictive power? Signal is expected, honest or leaked
>>> predictive_signal_test(Ridge(), X, y, random_state=42).has_signal
True
>>>
>>> # The report to stop on: is the gain over the baseline plausible?
>>> report = run_gates(
...     [gate_suspicious_improvement(model_metric=0.95, baseline_metric=1.0, actuals=y)]
... )
>>> report.status
'PASS'

>>> # Move-conditional metrics for high-persistence series
>>> from temporalcv.persistence import compute_move_threshold, compute_move_conditional_metrics
>>> train_actuals = rng.standard_normal(100)
>>> threshold = compute_move_threshold(train_actuals)  # From training only!
>>> predictions = rng.standard_normal(50)
>>> actuals = rng.standard_normal(50)
>>> mc = compute_move_conditional_metrics(
...     predictions=predictions, actuals=actuals, threshold=threshold
... )
>>> bool(np.isfinite(mc.skill_score))
True

>>> # Conformal prediction intervals
>>> from temporalcv import SplitConformalPredictor
>>> conformal = SplitConformalPredictor(alpha=0.05)
>>> cal_preds = rng.standard_normal(50)
>>> cal_actuals = cal_preds + 0.1 * rng.standard_normal(50)
>>> _ = conformal.calibrate(predictions=cal_preds, actuals=cal_actuals)
>>> test_preds = rng.standard_normal(20)
>>> test_actuals = test_preds + 0.1 * rng.standard_normal(20)
>>> intervals = conformal.predict_interval(test_preds)
>>> bool(0.0 <= intervals.coverage(test_actuals) <= 1.0)
True
"""

from __future__ import annotations

import importlib as _importlib
import sys as _sys
import typing as _stdlib_typing  # not _typing: the package has a module of that name
import warnings as _warnings

from temporalcv._stacklevel import find_stack_level as _find_stack_level

__version__ = "2.5.0"

# Tier 1 (ADR 0003, decision 1, appendix A): the names that stay at the top level, and the
# three that 3.0.0 removes (TimeSeriesCrossValidator, gate_signal_verification and
# compute_hac_variance), which warn when they are used.
from temporalcv.conformal import (
    AdaptiveConformalPredictor,
    PredictionInterval,
    SplitConformalPredictor,
    walk_forward_conformal,
)
from temporalcv.conformance import check_temporal_splitter
from temporalcv.cv import (
    BlockedTimeSeriesCV,
    CrossFitCV,
    NestedCVResult,
    NestedWalkForwardCV,
    SplitInfo,
    SplitResult,
    TimeSeriesCrossValidator,
    WalkForwardCV,
    WalkForwardResults,
    cross_fit_residualize,
    walk_forward_evaluate,
)
from temporalcv.cv_financial import (
    CombinatorialPurgedCV,
    PurgedKFold,
    PurgedSplit,
    PurgedWalkForward,
)
from temporalcv.gates import (
    GateResult,
    GateStatus,
    SignalTestResult,
    StratifiedValidationReport,
    ValidationReport,
    gate_residual_diagnostics,
    gate_signal_verification,
    gate_suspicious_improvement,
    gate_synthetic_ar1,
    gate_temporal_boundary,
    gate_theoretical_bounds,
    predictive_signal_test,
    run_gates,
    run_gates_stratified,
)
from temporalcv.hac import (
    HACResult,
    long_run_covariance,
    newey_west_se,
)
from temporalcv.protocols import (
    CrossFitter,
    Splitter,
    SupportsFitPredict,
)
from temporalcv.statistical_tests import (
    CWTestResult,
    DMTestResult,
    GWTestResult,
    PTTestResult,
    compute_hac_variance,
    cw_test,
    dm_test,
    gw_test,
    pt_test,
)
from temporalcv.tags import TemporalTags

if _stdlib_typing.TYPE_CHECKING:
    from typing import Any

    from temporalcv import (
        bagging as bagging,
    )
    from temporalcv import (
        changepoint as changepoint,
    )
    from temporalcv import (
        diagnostics as diagnostics,
    )
    from temporalcv import (
        guardrails as guardrails,
    )
    from temporalcv import (
        inference as inference,
    )
    from temporalcv import (
        lag_selection as lag_selection,
    )
    from temporalcv import (
        metrics as metrics,
    )
    from temporalcv import (
        persistence as persistence,
    )
    from temporalcv import (
        regimes as regimes,
    )
    from temporalcv import (
        simulators as simulators,
    )
    from temporalcv import (
        stationarity as stationarity,
    )
    from temporalcv import (
        validators as validators,
    )
    from temporalcv.bagging import (
        BootstrapStrategy,
        FeatureBagging,
        MovingBlockBootstrap,
        ResidualBootstrap,
        StationaryBootstrap,
        TimeSeriesBagger,
        create_block_bagger,
        create_feature_bagger,
        create_residual_bagger,
        create_stationary_bagger,
    )
    from temporalcv.changepoint import (
        Changepoint,
        ChangepointResult,
        classify_regimes_from_changepoints,
        create_regime_indicators,
        detect_changepoints,
        detect_changepoints_pelt,
        detect_changepoints_variance,
        get_segment_boundaries,
    )
    from temporalcv.conformal import (
        BellmanConformalPredictor,
        BootstrapUncertainty,
        CoverageDiagnostics,
        compute_coverage_diagnostics,
        evaluate_interval_quality,
    )
    from temporalcv.conformance import (
        check_bootstrap_strategy,
        check_forecast_adapter,
        check_temporal_estimator,
    )
    from temporalcv.cv_financial import (
        compute_label_overlap,
        estimate_purge_gap,
    )
    from temporalcv.diagnostics import (
        GapSensitivityResult,
        InfluenceDiagnostic,
        compute_dm_influence,
        gap_sensitivity_analysis,
    )
    from temporalcv.guardrails import (
        GuardrailResult,
        check_forecast_horizon_consistency,
        check_minimum_sample_size,
        check_residual_autocorrelation,
        check_stratified_sample_size,
        check_suspicious_improvement,
        run_all_guardrails,
    )
    from temporalcv.hac import (
        bartlett_kernel,
        newey_west_covariance,
        optimal_bandwidth,
        parzen_kernel,
        quadratic_spectral_kernel,
    )
    from temporalcv.inference import (
        WildBootstrapResult,
        wild_cluster_bootstrap,
    )
    from temporalcv.lag_selection import (
        LagSelectionResult,
        auto_select_lag,
        select_lag_aic,
        select_lag_bic,
        select_lag_pacf,
        suggest_cv_gap,
    )
    from temporalcv.metrics import (
        EWMAVolatility,
        RollingVolatility,
        VolatilityEstimator,
        VolatilityStratifiedResult,
        compute_asymmetric_mape,
        compute_bias,
        compute_calmar_ratio,
        compute_crps,
        compute_cumulative_return,
        compute_directional_loss,
        compute_forecast_correlation,
        compute_hit_rate,
        compute_huber_loss,
        compute_information_ratio,
        compute_interval_score,
        compute_linex_loss,
        compute_local_volatility,
        compute_mae,
        compute_mape,
        compute_mase,
        compute_max_drawdown,
        compute_mrae,
        compute_mse,
        compute_naive_error,
        compute_pinball_loss,
        compute_profit_factor,
        compute_quantile_coverage,
        compute_r_squared,
        compute_rmse,
        compute_sharpe_ratio,
        compute_smape,
        compute_squared_log_error,
        compute_theils_u,
        compute_volatility_normalized_mae,
        compute_volatility_stratified_metrics,
        compute_volatility_weighted_mae,
        compute_winkler_score,
    )
    from temporalcv.persistence import (
        MoveConditionalResult,
        MoveDirection,
        classify_moves,
        compute_direction_accuracy,
        compute_move_conditional_metrics,
        compute_move_only_mae,
        compute_move_threshold,
        compute_persistence_mae,
    )
    from temporalcv.protocols import (
        SupportsBootstrap,
        SupportsForecast,
    )
    from temporalcv.regimes import (
        StratifiedMetricsResult,
        classify_direction_regime,
        classify_volatility_regime,
        compute_stratified_metrics,
        get_combined_regimes,
        get_regime_counts,
        mask_low_n_regimes,
    )
    from temporalcv.simulators import (
        simulate_ar,
        simulate_arma,
    )
    from temporalcv.stationarity import (
        JointStationarityResult,
        StationarityConclusion,
        StationarityTestResult,
        adf_test,
        check_stationarity,
        difference_until_stationary,
        kpss_test,
        pp_test,
    )
    from temporalcv.statistical_tests import (
        BidirectionalEncompassingResult,
        EncompassingTestResult,
        MultiHorizonResult,
        MultiModelComparisonResult,
        MultiModelHorizonResult,
        RealityCheckResult,
        SPATestResult,
        compare_horizons,
        compare_models_horizons,
        compare_multiple_models,
        forecast_encompassing_bidirectional,
        forecast_encompassing_test,
        reality_check_test,
        spa_test,
    )
    from temporalcv.validators import (
        check_against_ar1_bounds,
        ci_ordered,
        coverage_in_unit,
        finite_se,
        generate_ar1_series,
        generate_ar2_series,
        psd,
        theoretical_ar1_mae_bound,
        theoretical_ar1_mse_bound,
        theoretical_ar2_mse_bound,
    )

# Tier 2: the 140 names that leave the top level in 3.0.0, by the module that keeps them.
# They are not bound here: __getattr__ (PEP 562) imports the module on first use and warns.
_MOVED: dict[str, str] = {
    "BootstrapStrategy": "temporalcv.bagging",
    "FeatureBagging": "temporalcv.bagging",
    "MovingBlockBootstrap": "temporalcv.bagging",
    "ResidualBootstrap": "temporalcv.bagging",
    "StationaryBootstrap": "temporalcv.bagging",
    "TimeSeriesBagger": "temporalcv.bagging",
    "create_block_bagger": "temporalcv.bagging",
    "create_feature_bagger": "temporalcv.bagging",
    "create_residual_bagger": "temporalcv.bagging",
    "create_stationary_bagger": "temporalcv.bagging",
    "Changepoint": "temporalcv.changepoint",
    "ChangepointResult": "temporalcv.changepoint",
    "classify_regimes_from_changepoints": "temporalcv.changepoint",
    "create_regime_indicators": "temporalcv.changepoint",
    "detect_changepoints": "temporalcv.changepoint",
    "detect_changepoints_pelt": "temporalcv.changepoint",
    "detect_changepoints_variance": "temporalcv.changepoint",
    "get_segment_boundaries": "temporalcv.changepoint",
    "BellmanConformalPredictor": "temporalcv.conformal",
    "BootstrapUncertainty": "temporalcv.conformal",
    "CoverageDiagnostics": "temporalcv.conformal",
    "compute_coverage_diagnostics": "temporalcv.conformal",
    "evaluate_interval_quality": "temporalcv.conformal",
    "check_bootstrap_strategy": "temporalcv.conformance",
    "check_forecast_adapter": "temporalcv.conformance",
    "check_temporal_estimator": "temporalcv.conformance",
    "compute_label_overlap": "temporalcv.cv_financial",
    "estimate_purge_gap": "temporalcv.cv_financial",
    "GapSensitivityResult": "temporalcv.diagnostics",
    "InfluenceDiagnostic": "temporalcv.diagnostics",
    "compute_dm_influence": "temporalcv.diagnostics",
    "gap_sensitivity_analysis": "temporalcv.diagnostics",
    "GuardrailResult": "temporalcv.guardrails",
    "check_forecast_horizon_consistency": "temporalcv.guardrails",
    "check_minimum_sample_size": "temporalcv.guardrails",
    "check_residual_autocorrelation": "temporalcv.guardrails",
    "check_stratified_sample_size": "temporalcv.guardrails",
    "check_suspicious_improvement": "temporalcv.guardrails",
    "run_all_guardrails": "temporalcv.guardrails",
    "bartlett_kernel": "temporalcv.hac",
    "newey_west_covariance": "temporalcv.hac",
    "optimal_bandwidth": "temporalcv.hac",
    "parzen_kernel": "temporalcv.hac",
    "quadratic_spectral_kernel": "temporalcv.hac",
    "WildBootstrapResult": "temporalcv.inference",
    "wild_cluster_bootstrap": "temporalcv.inference",
    "LagSelectionResult": "temporalcv.lag_selection",
    "auto_select_lag": "temporalcv.lag_selection",
    "select_lag_aic": "temporalcv.lag_selection",
    "select_lag_bic": "temporalcv.lag_selection",
    "select_lag_pacf": "temporalcv.lag_selection",
    "suggest_cv_gap": "temporalcv.lag_selection",
    "EWMAVolatility": "temporalcv.metrics",
    "RollingVolatility": "temporalcv.metrics",
    "VolatilityEstimator": "temporalcv.metrics",
    "VolatilityStratifiedResult": "temporalcv.metrics",
    "compute_asymmetric_mape": "temporalcv.metrics",
    "compute_bias": "temporalcv.metrics",
    "compute_calmar_ratio": "temporalcv.metrics",
    "compute_crps": "temporalcv.metrics",
    "compute_cumulative_return": "temporalcv.metrics",
    "compute_directional_loss": "temporalcv.metrics",
    "compute_forecast_correlation": "temporalcv.metrics",
    "compute_hit_rate": "temporalcv.metrics",
    "compute_huber_loss": "temporalcv.metrics",
    "compute_information_ratio": "temporalcv.metrics",
    "compute_interval_score": "temporalcv.metrics",
    "compute_linex_loss": "temporalcv.metrics",
    "compute_local_volatility": "temporalcv.metrics",
    "compute_mae": "temporalcv.metrics",
    "compute_mape": "temporalcv.metrics",
    "compute_mase": "temporalcv.metrics",
    "compute_max_drawdown": "temporalcv.metrics",
    "compute_mrae": "temporalcv.metrics",
    "compute_mse": "temporalcv.metrics",
    "compute_naive_error": "temporalcv.metrics",
    "compute_pinball_loss": "temporalcv.metrics",
    "compute_profit_factor": "temporalcv.metrics",
    "compute_quantile_coverage": "temporalcv.metrics",
    "compute_r_squared": "temporalcv.metrics",
    "compute_rmse": "temporalcv.metrics",
    "compute_sharpe_ratio": "temporalcv.metrics",
    "compute_smape": "temporalcv.metrics",
    "compute_squared_log_error": "temporalcv.metrics",
    "compute_theils_u": "temporalcv.metrics",
    "compute_volatility_normalized_mae": "temporalcv.metrics",
    "compute_volatility_stratified_metrics": "temporalcv.metrics",
    "compute_volatility_weighted_mae": "temporalcv.metrics",
    "compute_winkler_score": "temporalcv.metrics",
    "MoveConditionalResult": "temporalcv.persistence",
    "MoveDirection": "temporalcv.persistence",
    "classify_moves": "temporalcv.persistence",
    "compute_direction_accuracy": "temporalcv.persistence",
    "compute_move_conditional_metrics": "temporalcv.persistence",
    "compute_move_only_mae": "temporalcv.persistence",
    "compute_move_threshold": "temporalcv.persistence",
    "compute_persistence_mae": "temporalcv.persistence",
    "SupportsBootstrap": "temporalcv.protocols",
    "SupportsForecast": "temporalcv.protocols",
    "StratifiedMetricsResult": "temporalcv.regimes",
    "classify_direction_regime": "temporalcv.regimes",
    "classify_volatility_regime": "temporalcv.regimes",
    "compute_stratified_metrics": "temporalcv.regimes",
    "get_combined_regimes": "temporalcv.regimes",
    "get_regime_counts": "temporalcv.regimes",
    "mask_low_n_regimes": "temporalcv.regimes",
    "simulate_ar": "temporalcv.simulators",
    "simulate_arma": "temporalcv.simulators",
    "JointStationarityResult": "temporalcv.stationarity",
    "StationarityConclusion": "temporalcv.stationarity",
    "StationarityTestResult": "temporalcv.stationarity",
    "adf_test": "temporalcv.stationarity",
    "check_stationarity": "temporalcv.stationarity",
    "difference_until_stationary": "temporalcv.stationarity",
    "kpss_test": "temporalcv.stationarity",
    "pp_test": "temporalcv.stationarity",
    "BidirectionalEncompassingResult": "temporalcv.statistical_tests",
    "EncompassingTestResult": "temporalcv.statistical_tests",
    "MultiHorizonResult": "temporalcv.statistical_tests",
    "MultiModelComparisonResult": "temporalcv.statistical_tests",
    "MultiModelHorizonResult": "temporalcv.statistical_tests",
    "RealityCheckResult": "temporalcv.statistical_tests",
    "SPATestResult": "temporalcv.statistical_tests",
    "compare_horizons": "temporalcv.statistical_tests",
    "compare_models_horizons": "temporalcv.statistical_tests",
    "compare_multiple_models": "temporalcv.statistical_tests",
    "forecast_encompassing_bidirectional": "temporalcv.statistical_tests",
    "forecast_encompassing_test": "temporalcv.statistical_tests",
    "reality_check_test": "temporalcv.statistical_tests",
    "spa_test": "temporalcv.statistical_tests",
    "check_against_ar1_bounds": "temporalcv.validators",
    "ci_ordered": "temporalcv.validators",
    "coverage_in_unit": "temporalcv.validators",
    "finite_se": "temporalcv.validators",
    "generate_ar1_series": "temporalcv.validators",
    "generate_ar2_series": "temporalcv.validators",
    "psd": "temporalcv.validators",
    "theoretical_ar1_mae_bound": "temporalcv.validators",
    "theoretical_ar1_mse_bound": "temporalcv.validators",
    "theoretical_ar2_mse_bound": "temporalcv.validators",
}

# The modules that were attributes of the package after ``import temporalcv`` in 2.5.0.
# Those that no top-level name needs now load on first use (issue #140).
_LAZY_MODULES = frozenset(
    {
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
    }
)


def _getattr(name: str) -> Any:
    """Load a module, or a name that leaves the top level in 3.0.0, when it is first used."""
    if name in _LAZY_MODULES:
        return _importlib.import_module(f"{__name__}.{name}")
    module = _MOVED.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if not _the_import_system_is_asking():
        _warnings.warn(
            f"Importing {name} from temporalcv is deprecated and will stop working in "
            f"temporalcv 3.0.0. Import it from its module: from {module} import {name}.",
            FutureWarning,
            stacklevel=_find_stack_level(),
        )
    return getattr(_importlib.import_module(module), name)


# Only the interpreter sees the module's __getattr__. A type checker that saw it would type
# every name the package lacks as Any, so that a misspelt name would pass; the imports above
# give it the names of Tier 2 and the lazy modules instead.
if not _stdlib_typing.TYPE_CHECKING:
    __getattr__ = _getattr


def _the_import_system_is_asking() -> bool:
    """
    Whether ``__getattr__`` was called by importlib, to see that the name exists.

    ``from temporalcv import name`` looks the name up twice: importlib's
    ``_handle_fromlist`` asks ``hasattr`` first, and the statement then reads it. Only
    the second lookup warns, so that each statement warns once whatever the filter.
    """
    getframe = getattr(_sys, "_getframe", None)
    if getframe is None:  # an interpreter without frames: every lookup warns
        return False
    try:
        caller = getframe(2).f_code
    except ValueError:  # no Python code above: C code read the attribute
        return False
    return caller.co_name == "_handle_fromlist" and "importlib" in caller.co_filename


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_MOVED) | _LAZY_MODULES)


__all__ = [
    "__version__",
    # Gates
    "GateStatus",
    "GateResult",
    "ValidationReport",
    "StratifiedValidationReport",
    "SignalTestResult",
    "predictive_signal_test",
    "gate_signal_verification",
    "gate_synthetic_ar1",
    "gate_suspicious_improvement",
    "gate_temporal_boundary",
    "gate_residual_diagnostics",
    "gate_theoretical_bounds",
    "run_gates",
    "run_gates_stratified",
    # Statistical tests
    "DMTestResult",
    "PTTestResult",
    "GWTestResult",
    "CWTestResult",
    "EncompassingTestResult",
    "BidirectionalEncompassingResult",
    "RealityCheckResult",
    "SPATestResult",
    "MultiHorizonResult",
    "MultiModelHorizonResult",
    "MultiModelComparisonResult",
    "dm_test",
    "pt_test",
    "gw_test",
    "cw_test",
    "compare_multiple_models",
    "compare_horizons",
    "compare_models_horizons",
    "forecast_encompassing_test",
    "forecast_encompassing_bidirectional",
    "reality_check_test",
    "spa_test",
    "compute_hac_variance",
    # Cross-validation
    "SplitInfo",
    "SplitResult",
    "WalkForwardResults",
    "NestedCVResult",
    "WalkForwardCV",
    "TimeSeriesCrossValidator",
    "BlockedTimeSeriesCV",
    "CrossFitCV",
    "NestedWalkForwardCV",
    "walk_forward_evaluate",
    "cross_fit_residualize",
    # Typed seams (static Protocols)
    "Splitter",
    "CrossFitter",
    "SupportsFitPredict",
    "SupportsBootstrap",
    "SupportsForecast",
    # Capability tags
    "TemporalTags",
    # Conformance suite
    "check_temporal_splitter",
    "check_temporal_estimator",
    "check_bootstrap_strategy",
    "check_forecast_adapter",
    # Regime classification
    "classify_volatility_regime",
    "classify_direction_regime",
    "get_combined_regimes",
    "get_regime_counts",
    "mask_low_n_regimes",
    "StratifiedMetricsResult",
    "compute_stratified_metrics",
    # High-persistence metrics
    "MoveDirection",
    "MoveConditionalResult",
    "compute_move_threshold",
    "classify_moves",
    "compute_move_conditional_metrics",
    "compute_direction_accuracy",
    "compute_move_only_mae",
    "compute_persistence_mae",
    # Core metrics
    "compute_mae",
    "compute_mse",
    "compute_rmse",
    "compute_mape",
    "compute_smape",
    "compute_bias",
    "compute_naive_error",
    "compute_mase",
    "compute_mrae",
    "compute_theils_u",
    "compute_forecast_correlation",
    "compute_r_squared",
    # Quantile/interval metrics
    "compute_pinball_loss",
    "compute_crps",
    "compute_interval_score",
    "compute_quantile_coverage",
    "compute_winkler_score",
    # Financial/trading metrics
    "compute_sharpe_ratio",
    "compute_max_drawdown",
    "compute_cumulative_return",
    "compute_information_ratio",
    "compute_hit_rate",
    "compute_profit_factor",
    "compute_calmar_ratio",
    # Asymmetric loss functions
    "compute_linex_loss",
    "compute_asymmetric_mape",
    "compute_directional_loss",
    "compute_squared_log_error",
    "compute_huber_loss",
    # Volatility-weighted metrics
    "VolatilityEstimator",
    "RollingVolatility",
    "EWMAVolatility",
    "compute_local_volatility",
    "compute_volatility_normalized_mae",
    "compute_volatility_weighted_mae",
    "VolatilityStratifiedResult",
    "compute_volatility_stratified_metrics",
    # Conformal prediction
    "PredictionInterval",
    "SplitConformalPredictor",
    "AdaptiveConformalPredictor",
    "BellmanConformalPredictor",
    "BootstrapUncertainty",
    "evaluate_interval_quality",
    "walk_forward_conformal",
    "CoverageDiagnostics",
    "compute_coverage_diagnostics",
    # Bagging
    "BootstrapStrategy",
    "TimeSeriesBagger",
    "MovingBlockBootstrap",
    "StationaryBootstrap",
    "FeatureBagging",
    "ResidualBootstrap",
    "create_block_bagger",
    "create_stationary_bagger",
    "create_feature_bagger",
    "create_residual_bagger",
    # Diagnostics
    "InfluenceDiagnostic",
    "compute_dm_influence",
    "GapSensitivityResult",
    "gap_sensitivity_analysis",
    # HAC (kernels, bandwidth, long-run covariance, Newey-West SEs)
    "HACResult",
    "bartlett_kernel",
    "parzen_kernel",
    "quadratic_spectral_kernel",
    "optimal_bandwidth",
    "long_run_covariance",
    "newey_west_se",
    "newey_west_covariance",
    # Inference
    "WildBootstrapResult",
    "wild_cluster_bootstrap",
    # Validators (theoretical bounds)
    "theoretical_ar1_mse_bound",
    "theoretical_ar1_mae_bound",
    "theoretical_ar2_mse_bound",
    "check_against_ar1_bounds",
    "generate_ar1_series",
    "generate_ar2_series",
    # Validators (numeric output guards)
    "finite_se",
    "psd",
    "ci_ordered",
    "coverage_in_unit",
    # Simulators (generic AR/ARMA path generators)
    "simulate_ar",
    "simulate_arma",
    # Guardrails (unified validation)
    "GuardrailResult",
    "check_suspicious_improvement",
    "check_minimum_sample_size",
    "check_stratified_sample_size",
    "check_forecast_horizon_consistency",
    "check_residual_autocorrelation",
    "run_all_guardrails",
    # Stationarity tests
    "StationarityTestResult",
    "StationarityConclusion",
    "JointStationarityResult",
    "adf_test",
    "kpss_test",
    "pp_test",
    "check_stationarity",
    "difference_until_stationary",
    # Lag selection
    "LagSelectionResult",
    "select_lag_pacf",
    "select_lag_aic",
    "select_lag_bic",
    "auto_select_lag",
    "suggest_cv_gap",
    # Changepoint detection
    "Changepoint",
    "ChangepointResult",
    "detect_changepoints",
    "detect_changepoints_variance",
    "detect_changepoints_pelt",
    "classify_regimes_from_changepoints",
    "create_regime_indicators",
    "get_segment_boundaries",
    # Financial CV
    "PurgedSplit",
    "PurgedKFold",
    "CombinatorialPurgedCV",
    "PurgedWalkForward",
    "compute_label_overlap",
    "estimate_purge_gap",
]
