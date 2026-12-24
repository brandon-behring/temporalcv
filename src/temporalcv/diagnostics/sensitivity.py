"""
Gap sensitivity analysis for temporal cross-validation.

Assesses how sensitive model performance is to the gap parameter,
helping detect potential data leakage and understand model robustness.

Knowledge Tier: [T2] - Gap sensitivity is empirical best practice in
time series validation; theoretical guidance on "correct" gap is domain-specific.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._serialization import result_to_dict
from temporalcv._typing import ArrayLike
from temporalcv._validation import check_option, fresh_copy
from temporalcv.cv import WalkForwardCV


@dataclass(frozen=True, slots=True, eq=False)
class GapSensitivityResult:
    """
    Result of gap sensitivity analysis.

    Attributes
    ----------
    gap_values : np.ndarray
        Tested gap values
    metrics : np.ndarray
        Metric value (e.g., MAE) at each gap
    metric_name : str
        Name of the metric used ("mae", "rmse", or "mse")
    break_even_gap : int | None
        First gap where performance degrades > degradation_threshold.
        None if no significant degradation detected.
    sensitivity_score : float
        Coefficient of variation: std(metrics) / mean(metrics).
        Higher values indicate more sensitivity to gap parameter.
    degradation_threshold : float
        Threshold used for break-even detection (for reference)
    baseline_metric : float
        Metric value at the baseline gap (typically gap=0)
    baseline_gap : int
        The gap value used as baseline

    Notes
    -----
    **Interpretation**:
    - High sensitivity_score (> 0.1): Performance varies substantially with gap
    - Low break_even_gap: Model may be exploiting near-term information
    - No break_even_gap: Model is robust to gap choices (or gap range too small)

    **Warning signs**:
    - Sharp improvement at gap=0 vs gap>0 suggests possible leakage
    - Monotonically decreasing performance as gap increases is expected
    - Non-monotonic patterns may indicate data irregularities
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    gap_values: np.ndarray
    metrics: np.ndarray
    metric_name: str
    break_even_gap: int | None
    sensitivity_score: float
    degradation_threshold: float
    baseline_metric: float
    baseline_gap: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this sensitivity result."""
        return result_to_dict(self)


@keyword_only_after(3)
def gap_sensitivity_analysis(
    model: Any,  # sklearn-compatible with fit/predict
    X: ArrayLike,
    y: ArrayLike,
    gap_range: Sequence[int] = range(0, 10),
    n_splits: int = 5,
    metric: Literal["mae", "rmse", "mse"] = "mae",
    window_type: Literal["expanding", "sliding"] = "expanding",
    window_size: int | None = None,
    degradation_threshold: float = 0.10,
) -> GapSensitivityResult:
    """
    Analyze how model performance changes with gap parameter.

    Runs walk-forward cross-validation at multiple gap values to assess
    sensitivity. This helps detect potential leakage (sharp improvement
    at gap=0) and understand model robustness to temporal separation.

    Knowledge Tier: [T2] - Empirical best practice for time series validation.

    Parameters
    ----------
    model : sklearn estimator
        Model with fit(X, y) and predict(X) methods. Each fold is fitted on a
        fresh copy (``sklearn.base.clone``, or ``copy.deepcopy`` for an object
        without ``get_params``); the object passed in is never fitted. A model
        that can be neither cloned nor copied raises ``TypeError``.

        .. versionchanged:: 2.5.0
           Through 2.4.1 an object that ``clone`` refused was fitted itself,
           fold after fold, so its state carried from one gap to the next and a
           gap's metric depended on its place in ``gap_range``. An error raised
           by the model was also turned into NaN; it propagates now.
    X : ArrayLike
        Features array of shape (n_samples, n_features)
    y : ArrayLike
        Target array of shape (n_samples,)
    gap_range : Sequence[int], default=range(0, 10)
        Gap values to test. Each gap is the number of samples between
        training end and test start. A gap at which the data do not hold
        ``n_splits`` folds gets NaN.

        .. versionchanged:: 2.5.0
           Through 2.4.1 such a gap was scored on the folds that fitted.
    n_splits : int, default=5
        Number of CV splits at each gap value
    metric : {"mae", "rmse", "mse"}, default="mae"
        Evaluation metric:
        - "mae": Mean Absolute Error
        - "rmse": Root Mean Squared Error
        - "mse": Mean Squared Error
    window_type : {"expanding", "sliding"}, default="expanding"
        Type of training window for WalkForwardCV
    window_size : int, optional
        Training window size. Required for sliding window.
    degradation_threshold : float, default=0.10
        Fraction above baseline metric that triggers break-even gap.
        0.10 = 10% degradation from baseline (gap=0 or min gap).

    Returns
    -------
    GapSensitivityResult
        Contains metrics at each gap and sensitivity statistics.

    Notes
    -----
    The function fits a fresh copy of the model in every fold of every gap.
    For models with random state, results may vary slightly.

    Example
    -------
    >>> import numpy as np
    >>> from sklearn.linear_model import Ridge
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((120, 3))
    >>> y = X @ np.array([1.0, -0.5, 0.25]) + 0.1 * rng.standard_normal(120)
    >>> result = gap_sensitivity_analysis(
    ...     Ridge(alpha=1.0), X, y,
    ...     gap_range=range(0, 8),
    ...     metric="mae",
    ... )
    >>> result.metric_name
    'mae'
    >>> result.gap_values.tolist()
    [0, 1, 2, 3, 4, 5, 6, 7]
    >>> bool(result.sensitivity_score >= 0.0)
    True

    Complexity: O(|gap_range| × n_splits × model_fit_time)

    See Also
    --------
    WalkForwardCV : CV strategy used internally.
    compute_dm_influence : Complementary influence diagnostics.
    gate_temporal_boundary : Verify gap meets requirements.
    """
    check_option("metric", metric, ("mae", "rmse", "mse"))
    check_option("window_type", window_type, ("expanding", "sliding"))

    X = np.asarray(X)
    y = np.asarray(y)
    gap_values = np.array(list(gap_range))

    if len(gap_values) == 0:
        raise ValueError("gap_range must contain at least one value")

    metrics_list = []

    for gap in gap_values:
        # An invalid gap or window is the caller's error and raises here.
        cv = WalkForwardCV(
            n_splits=n_splits,
            window_type=window_type,
            window_size=window_size,
            extra_gap=int(gap),
            test_size=1,
        )
        try:
            folds = list(cv.split(X))
        except ValueError:
            # The data do not hold n_splits folds at this gap. Only the splitter's
            # error is turned into NaN; an error raised by the model propagates.
            metrics_list.append(np.nan)
            continue

        errors: list[float] = []
        for train_idx, test_idx in folds:
            # A fresh copy per fold: the caller's object is never fitted, so a gap's
            # metric does not depend on the gaps scored before it.
            fold_model = fresh_copy(model)
            fold_model.fit(X[train_idx], y[train_idx])
            preds = fold_model.predict(X[test_idx])
            errors.extend(y[test_idx] - preds)

        errors_arr = np.array(errors)

        if metric == "mae":
            metric_value = float(np.mean(np.abs(errors_arr)))
        elif metric == "rmse":
            metric_value = float(np.sqrt(np.mean(errors_arr**2)))
        else:  # mse
            metric_value = float(np.mean(errors_arr**2))

        metrics_list.append(metric_value)

    metrics = np.array(metrics_list)

    # Find baseline (first non-NaN metric)
    valid_mask = ~np.isnan(metrics)
    if not np.any(valid_mask):
        raise ValueError("Could not compute metrics for any gap value")

    first_valid_idx = np.argmax(valid_mask)
    baseline_gap = int(gap_values[first_valid_idx])
    baseline_metric = float(metrics[first_valid_idx])

    # Find break-even gap
    break_even_gap: int | None = None
    threshold_metric = baseline_metric * (1 + degradation_threshold)

    for i, (gap, m) in enumerate(zip(gap_values, metrics)):
        if i <= first_valid_idx:
            continue  # Skip up to and including baseline
        if not np.isnan(m) and m > threshold_metric:
            break_even_gap = int(gap)
            break

    # Compute sensitivity score (coefficient of variation)
    valid_metrics = metrics[valid_mask]
    if len(valid_metrics) > 1 and np.mean(valid_metrics) > 0:
        sensitivity_score = float(np.std(valid_metrics) / np.mean(valid_metrics))
    else:
        sensitivity_score = 0.0

    return GapSensitivityResult(
        gap_values=gap_values,
        metrics=metrics,
        metric_name=metric,
        break_even_gap=break_even_gap,
        sensitivity_score=sensitivity_score,
        degradation_threshold=degradation_threshold,
        baseline_metric=baseline_metric,
        baseline_gap=baseline_gap,
    )


__all__ = [
    "GapSensitivityResult",
    "gap_sensitivity_analysis",
]
