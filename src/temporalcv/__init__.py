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
>>> from temporalcv import compute_move_threshold, compute_move_conditional_metrics
>>> train_actuals = rng.standard_normal(100)
>>> threshold = compute_move_threshold(train_actuals)  # From training only!
>>> predictions = rng.standard_normal(50)
>>> actuals = rng.standard_normal(50)
>>> mc = compute_move_conditional_metrics(predictions, actuals, threshold=threshold)
>>> bool(np.isfinite(mc.skill_score))
True

>>> # Conformal prediction intervals
>>> from temporalcv import SplitConformalPredictor
>>> conformal = SplitConformalPredictor(alpha=0.05)
>>> cal_preds = rng.standard_normal(50)
>>> cal_actuals = cal_preds + 0.1 * rng.standard_normal(50)
>>> _ = conformal.calibrate(cal_preds, cal_actuals)
>>> test_preds = rng.standard_normal(20)
>>> test_actuals = test_preds + 0.1 * rng.standard_normal(20)
>>> intervals = conformal.predict_interval(test_preds)
>>> bool(0.0 <= intervals.coverage(test_actuals) <= 1.0)
True
"""

from __future__ import annotations

__version__ = "2.5.0"

# Gates module exports
# Bagging exports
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

# Changepoint detection exports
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

# Conformal prediction exports
from temporalcv.conformal import (
    AdaptiveConformalPredictor,
    BellmanConformalPredictor,
    BootstrapUncertainty,
    CoverageDiagnostics,
    PredictionInterval,
    SplitConformalPredictor,
    compute_coverage_diagnostics,
    evaluate_interval_quality,
    walk_forward_conformal,
)

# Conformance suite (the seam contract, executable — see conformance.py / STYLE.md)
from temporalcv.conformance import (
    check_bootstrap_strategy,
    check_forecast_adapter,
    check_temporal_estimator,
    check_temporal_splitter,
)

# Cross-validation exports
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

# Financial CV exports
from temporalcv.cv_financial import (
    CombinatorialPurgedCV,
    PurgedKFold,
    PurgedSplit,
    PurgedWalkForward,
    compute_label_overlap,
    estimate_purge_gap,
)

# Diagnostics exports
from temporalcv.diagnostics import (
    GapSensitivityResult,
    InfluenceDiagnostic,
    compute_dm_influence,
    gap_sensitivity_analysis,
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

# Guardrails exports (unified validation)
from temporalcv.guardrails import (
    GuardrailResult,
    check_forecast_horizon_consistency,
    check_minimum_sample_size,
    check_residual_autocorrelation,
    check_stratified_sample_size,
    check_suspicious_improvement,
    run_all_guardrails,
)

# HAC exports (kernels, bandwidth, long-run covariance, Newey-West SEs)
from temporalcv.hac import (
    HACResult,
    bartlett_kernel,
    long_run_covariance,
    newey_west_covariance,
    newey_west_se,
    optimal_bandwidth,
    parzen_kernel,
    quadratic_spectral_kernel,
)

# Inference exports
from temporalcv.inference import (
    WildBootstrapResult,
    wild_cluster_bootstrap,
)

# Lag selection exports
from temporalcv.lag_selection import (
    LagSelectionResult,
    auto_select_lag,
    select_lag_aic,
    select_lag_bic,
    select_lag_pacf,
    suggest_cv_gap,
)

# Core metrics exports
# Quantile/interval metrics exports
# Financial/trading metrics exports
# Asymmetric loss exports
# Volatility-weighted metrics exports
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

# High-persistence metrics exports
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

# Typed seams (static @runtime_checkable Protocols — see protocols.py / STYLE.md)
from temporalcv.protocols import (
    CrossFitter,
    Splitter,
    SupportsBootstrap,
    SupportsFitPredict,
    SupportsForecast,
)

# Regime classification exports
from temporalcv.regimes import (
    StratifiedMetricsResult,
    classify_direction_regime,
    classify_volatility_regime,
    compute_stratified_metrics,
    get_combined_regimes,
    get_regime_counts,
    mask_low_n_regimes,
)

# Simulators exports (generic AR/ARMA path generators)
from temporalcv.simulators import (
    simulate_ar,
    simulate_arma,
)

# Stationarity tests exports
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

# Statistical tests exports
from temporalcv.statistical_tests import (
    BidirectionalEncompassingResult,
    CWTestResult,
    DMTestResult,
    EncompassingTestResult,
    GWTestResult,
    MultiHorizonResult,
    MultiModelComparisonResult,
    MultiModelHorizonResult,
    PTTestResult,
    RealityCheckResult,
    SPATestResult,
    compare_horizons,
    compare_models_horizons,
    compare_multiple_models,
    compute_hac_variance,
    cw_test,
    dm_test,
    forecast_encompassing_bidirectional,
    forecast_encompassing_test,
    gw_test,
    pt_test,
    reality_check_test,
    spa_test,
)
from temporalcv.tags import TemporalTags

# Validators exports (theoretical bounds + numeric output guards)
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
