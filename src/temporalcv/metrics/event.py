"""
Event-Aware Metrics Module.

Novel metrics for direction prediction with proper calibration.

Key concepts:
- **Brier score**: Probabilistic direction accuracy (2 and 3-class)
- **PR-AUC**: Area under precision-recall curve (for imbalanced classes)
- **Direction Brier**: Brier with confidence calibration

Note: MC-SS and move-only MAE already exist in persistence.py.

Example
-------
>>> import numpy as np
>>> from temporalcv.metrics.event import (
...     compute_direction_brier,
...     compute_pr_auc,
...     compute_calibrated_direction_brier,
... )
>>> pred_probs = np.array([0.7, 0.3, 0.8, 0.2])  # P(UP) per sample
>>> actual_directions = np.array([1, 0, 1, 0])   # 1=UP, 0=DOWN
>>>
>>> # Basic Brier score for direction
>>> brier = compute_direction_brier(pred_probs=pred_probs, actual_directions=actual_directions)
>>> bool(0.0 <= brier.brier_score <= 1.0)
True
>>>
>>> # PR-AUC for imbalanced UP/DOWN classification
>>> prauc = compute_pr_auc(pred_probs=pred_probs, actual_binary=actual_directions)
>>> bool(prauc.pr_auc >= prauc.baseline)
True

References
----------
- Brier (1950). Verification of forecasts expressed in terms of probability.
- Murphy (1973). A new vector partition of the probability score.
- Davis & Goadrich (2006). The relationship between PR and ROC curves.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._stacklevel import find_stack_level
from temporalcv._typing import ArrayLike
from temporalcv._validation import as_vector, require_finite


class UndefinedMetricWarning(UserWarning):
    """
    Warning for mathematically undefined metrics.

    Raised when a metric cannot be computed meaningfully due to
    degenerate input (e.g., all samples belong to one class).
    Similar to sklearn.exceptions.UndefinedMetricWarning.
    """

    pass


@dataclass(frozen=True, slots=True)
class BrierScoreResult:
    """
    Result from Brier score computation.

    Attributes
    ----------
    brier_score : float
        Mean squared error of probability forecasts (0 = perfect, 1 = worst)
    reliability : float
        Calibration component (lower is better), from ten probability bins
    resolution : float
        Refinement component (higher is better), from ten probability bins
    uncertainty : float
        Base rate uncertainty
    n_samples : int
        Number of samples
    n_classes : int
        Number of classes (2 or 3)

    Notes
    -----
    ``brier_score`` is computed from the forecasts as given. ``reliability``
    and ``resolution`` are computed after the forecasts are grouped into ten
    equal-width probability bins, so the components are approximate:
    ``reliability - resolution + uncertainty`` equals ``brier_score`` only
    when all forecasts in a bin are equal. Otherwise it leaves out the spread
    of the forecasts within a bin and their covariance with the outcomes
    there. The difference is small for forecasts spread over the unit
    interval (0.1664 against a score of 0.1654 for 5,000 calibrated uniform
    forecasts) and large when different forecasts share a bin: probabilities
    ``[0.01, 0.09]`` with outcomes ``[0, 1]`` have a score of 0.4141 and
    components that add up to 0.4525.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    brier_score: float
    reliability: float
    resolution: float
    uncertainty: float
    n_samples: int
    n_classes: int

    @property
    def skill_score(self) -> float:
        """
        Brier skill score relative to climatology.

        Returns
        -------
        float
            BSS = 1 - (BS / uncertainty)
            Positive values indicate skill over climatology.
        """
        if self.uncertainty == 0 or np.isnan(self.uncertainty):
            return 0.0
        return 1.0 - (self.brier_score / self.uncertainty)

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "brier_score": self.brier_score,
            "reliability": self.reliability,
            "resolution": self.resolution,
            "uncertainty": self.uncertainty,
            "skill_score": self.skill_score,
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
        }


@dataclass(frozen=True, slots=True)
class PRAUCResult:
    """
    Result from PR-AUC computation.

    Attributes
    ----------
    pr_auc : float
        Area under the precision-recall curve, as average precision (equal to
        ``sklearn.metrics.average_precision_score``; see ``compute_pr_auc``)
    baseline : float
        Baseline PR-AUC (positive class rate)
    precision_at_50_recall : float
        Precision at 50% recall
    n_positive : int
        Number of positive samples
    n_negative : int
        Number of negative samples
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    pr_auc: float
    baseline: float
    precision_at_50_recall: float
    n_positive: int
    n_negative: int

    @property
    def lift_over_baseline(self) -> float:
        """
        PR-AUC lift over baseline.

        Returns
        -------
        float
            Ratio of PR-AUC to baseline (random classifier).
        """
        if self.baseline == 0 or np.isnan(self.baseline):
            return float("nan")
        return self.pr_auc / self.baseline

    @property
    def n_total(self) -> int:
        """Total number of samples."""
        return self.n_positive + self.n_negative

    @property
    def imbalance_ratio(self) -> float:
        """
        Class imbalance ratio.

        Returns
        -------
        float
            Ratio of majority to minority class.
        """
        if self.n_positive == 0 or self.n_negative == 0:
            return float("inf")
        return max(self.n_positive, self.n_negative) / min(self.n_positive, self.n_negative)

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "pr_auc": self.pr_auc,
            "baseline": self.baseline,
            "lift_over_baseline": self.lift_over_baseline,
            "precision_at_50_recall": self.precision_at_50_recall,
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "n_total": self.n_total,
            "imbalance_ratio": self.imbalance_ratio,
        }


def _compute_brier_decomposition(
    pred_probs: np.ndarray,
    actual_binary: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float, float]:
    """
    Compute Brier score decomposition (Murphy 1973).

    Parameters
    ----------
    pred_probs : np.ndarray
        Predicted probabilities for positive class (1D)
    actual_binary : np.ndarray
        Actual binary outcomes (0 or 1)
    n_bins : int, default=10
        Number of probability bins

    Returns
    -------
    tuple[float, float, float]
        (reliability, resolution, uncertainty)

    Notes
    -----
    Murphy (1973) decomposition:
        BS = Reliability - Resolution + Uncertainty

    The identity is exact when all forecasts in a bin are equal. With
    different forecasts in a bin it is approximate: the components leave out
    the within-bin variance of the forecasts and twice their within-bin
    covariance with the outcomes.

    Where:
        Reliability = (1/N) * sum_k n_k * (f_k - o_k)^2  (calibration error)
        Resolution = (1/N) * sum_k n_k * (o_k - o_bar)^2  (refinement)
        Uncertainty = o_bar * (1 - o_bar)  (inherent uncertainty)

    f_k = mean forecast probability in bin k
    o_k = observed frequency (positive rate) in bin k
    o_bar = overall positive rate
    n_k = number of samples in bin k
    """
    n = len(pred_probs)
    if n == 0:
        return float("nan"), float("nan"), float("nan")

    # Overall positive rate
    o_bar = float(np.mean(actual_binary))

    # Uncertainty is base rate variance
    uncertainty = o_bar * (1 - o_bar)

    # Create bins
    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(pred_probs, bins) - 1
    # Clip to valid range [0, n_bins-1]
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    reliability = 0.0
    resolution = 0.0

    for b in range(n_bins):
        mask = bin_indices == b
        n_b = mask.sum()

        if n_b == 0:
            continue

        # Mean forecast probability in bin
        f_b = float(np.mean(pred_probs[mask]))
        # Observed positive rate in bin
        o_b = float(np.mean(actual_binary[mask]))

        # Reliability contribution: weighted squared calibration error
        reliability += n_b * (f_b - o_b) ** 2
        # Resolution contribution: weighted squared deviation from climatology
        resolution += n_b * (o_b - o_bar) ** 2

    # Normalize by total samples
    reliability /= n
    resolution /= n

    return reliability, resolution, uncertainty


@keyword_only_after(0)
def compute_direction_brier(
    pred_probs: ArrayLike,
    actual_directions: ArrayLike,
    n_classes: Literal[2, 3] = 2,
) -> BrierScoreResult:
    """
    Compute Brier score for direction prediction.

    Parameters
    ----------
    pred_probs : np.ndarray
        Predicted probabilities. Shape depends on n_classes:
        - n_classes=2: (n_samples,) probability of positive direction
        - n_classes=3: (n_samples, 3) probabilities for [DOWN, FLAT, UP]
    actual_directions : np.ndarray
        Actual directions as integers:
        - n_classes=2: 0 = negative, 1 = positive
        - n_classes=3: 0 = DOWN, 1 = FLAT, 2 = UP

    Returns
    -------
    BrierScoreResult
        Brier score with an approximate decomposition: the components come
        from ten probability bins and need not add up to the score (see
        :class:`BrierScoreResult`)

    Raises
    ------
    ValueError
        If ``n_classes`` is not 2 or 3, if the arrays have mismatched shapes,
        are empty or contain NaN, or if the probabilities are invalid.

    Notes
    -----
    Brier score = (1/N) * sum((p_i - o_i)^2)

    where p_i is predicted probability and o_i is actual outcome (0 or 1).

    For 3-class, we compute multiclass Brier:
    BS = (1/N) * sum_i sum_k (p_ik - o_ik)^2

    Examples
    --------
    >>> import numpy as np
    >>> # 2-class: predict probability of UP
    >>> probs = np.array([0.7, 0.3, 0.8, 0.2])  # P(UP)
    >>> actuals = np.array([1, 0, 1, 0])  # 1=UP, 0=DOWN
    >>> result = compute_direction_brier(pred_probs=probs, actual_directions=actuals, n_classes=2)
    >>> f"{result.brier_score:.4f}"
    '0.0650'

    >>> # 3-class: predict probability vector [P(DOWN), P(FLAT), P(UP)]
    >>> probs_3 = np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]])
    >>> actuals_3 = np.array([2, 0])  # 2=UP, 0=DOWN
    >>> result_3 = compute_direction_brier(
    ...     pred_probs=probs_3, actual_directions=actuals_3, n_classes=3
    ... )
    >>> result_3.n_classes
    3

    >>> # The components are binned: two different forecasts in one bin
    >>> # do not add up to the score
    >>> r = compute_direction_brier(
    ...     pred_probs=np.array([0.01, 0.09]), actual_directions=np.array([0, 1])
    ... )
    >>> f"{r.brier_score:.4f}", f"{r.reliability - r.resolution + r.uncertainty:.4f}"
    ('0.4141', '0.4525')
    """
    is_integer = isinstance(n_classes, (int, np.integer)) and not isinstance(n_classes, bool)
    if not is_integer or n_classes not in (2, 3):
        raise ValueError(f"n_classes must be one of 2, 3; got {n_classes!r}.")

    pred_probs = np.asarray(pred_probs, dtype=np.float64)
    actual_directions = as_vector(actual_directions, "actual_directions")
    n = len(actual_directions)

    if n_classes == 2:
        # Binary Brier score
        if pred_probs.ndim > 1:
            raise ValueError(
                f"For n_classes=2, pred_probs should be 1D (P(positive)). "
                f"Got shape {pred_probs.shape}"
            )
        pred_probs = as_vector(pred_probs, "pred_probs")

        if len(pred_probs) != n:
            raise ValueError(
                f"Length mismatch: pred_probs has {len(pred_probs)}, actual_directions has {n}"
            )

        # Validate probability range
        if np.any(pred_probs < 0) or np.any(pred_probs > 1):
            raise ValueError("Probabilities must be in [0, 1]")

        actual_onehot: np.ndarray = actual_directions
        brier = float(np.mean((pred_probs - actual_onehot) ** 2))

        # Decomposition (Murphy 1973)
        base_rate = float(np.mean(actual_onehot))
        uncertainty = base_rate * (1 - base_rate)

        # Murphy (1973) binned decomposition
        reliability, resolution, _ = _compute_brier_decomposition(
            pred_probs, actual_onehot, n_bins=10
        )

    else:  # n_classes == 3
        if pred_probs.ndim != 2 or pred_probs.shape[1] != 3:
            raise ValueError(
                f"For n_classes=3, pred_probs should be (n_samples, 3). "
                f"Got shape {pred_probs.shape}"
            )

        if pred_probs.shape[0] != n:
            raise ValueError(
                f"Length mismatch: pred_probs has {pred_probs.shape[0]} samples, "
                f"actual_directions has {n}"
            )
        require_finite(pred_probs=pred_probs)

        # Validate probability sums
        prob_sums = np.sum(pred_probs, axis=1)
        if not np.allclose(prob_sums, 1.0, atol=1e-6):
            raise ValueError(
                f"Probability vectors must sum to 1.0. "
                f"Got sums ranging from {prob_sums.min():.4f} to {prob_sums.max():.4f}"
            )

        # One-hot encode actuals
        actual_onehot = np.zeros((n, 3), dtype=np.float64)
        for i, a in enumerate(actual_directions):
            if not 0 <= a <= 2:
                raise ValueError(
                    f"For n_classes=3, actual_directions must be 0, 1, or 2. Got {a} at index {i}"
                )
            actual_onehot[i, int(a)] = 1.0

        # Multiclass Brier score
        brier = float(np.mean(np.sum((pred_probs - actual_onehot) ** 2, axis=1)))

        # Base rates per class
        class_rates = np.mean(actual_onehot, axis=0)
        uncertainty = float(np.sum(class_rates * (1 - class_rates)))

        # Murphy (1973) decomposition per class (one-vs-rest), then aggregate
        reliability = 0.0
        resolution = 0.0
        for k in range(3):
            rel_k, res_k, _ = _compute_brier_decomposition(
                pred_probs[:, k], actual_onehot[:, k], n_bins=10
            )
            reliability += rel_k
            resolution += res_k

    return BrierScoreResult(
        brier_score=brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
        n_samples=n,
        n_classes=n_classes,
    )


@keyword_only_after(0)
def compute_pr_auc(
    pred_probs: ArrayLike,
    actual_binary: ArrayLike,
) -> PRAUCResult:
    """
    Compute the area under the precision-recall curve as average precision.

    PR-AUC is preferred over ROC-AUC for imbalanced classification,
    which is common in direction prediction (moves are rare). The area is
    average precision, the number ``sklearn.metrics.average_precision_score``
    returns.

    Parameters
    ----------
    pred_probs : np.ndarray
        Predicted probabilities of positive class
    actual_binary : np.ndarray
        Actual binary labels (0 or 1)

    Returns
    -------
    PRAUCResult
        PR-AUC with baseline comparison

    Raises
    ------
    ValueError
        If an array is not one-dimensional, is empty or contains NaN, if the
        arrays have different lengths, or if a label is neither 0 nor 1.

    Notes
    -----
    For direction classification where moves (UP/DOWN) are rare
    compared to FLAT periods, PR-AUC provides a more informative
    metric than accuracy or ROC-AUC.

    Baseline PR-AUC equals the positive class rate (random classifier).

    **Average precision.** Each distinct probability is a threshold that
    selects every observation at or above it. The area is the sum, over these
    thresholds, of the recall that the positives at the threshold add times
    the precision of everything the threshold selects:
    ``sum_t (R_t - R_{t-1}) * P_t``, with no interpolation between thresholds.
    It equals ``sklearn.metrics.average_precision_score(actual_binary,
    pred_probs)``. Tied probabilities form one threshold, so the result does
    not depend on the order of the rows. A perfect ranking scores 1.0, and
    probabilities that are all equal score the baseline.

    ``precision_at_50_recall`` is read from a finer curve, unchanged since
    2.5.0: the observations are taken in order of decreasing probability and
    each true positive adds a point (recall, precision); a run of tied
    probabilities with k positives adds k points, with the run's false
    positives spread evenly over them, and a run with no positives adds one
    point. It is the precision at the point whose recall is closest to 0.5; of
    two equally close points, the one with the lower recall.

    .. versionchanged:: 2.6.0
       The area was the trapezoidal integral of that finer curve, starting from
       the point (recall 0, precision = baseline). It was lower than average
       precision in general: on one case of 40 rows with 9 distinct
       probabilities, 0.5244 against 0.5979 (#130).

    Examples
    --------
    >>> import numpy as np
    >>> probs = np.array([0.9, 0.8, 0.3, 0.1, 0.7])
    >>> actuals = np.array([1, 0, 1, 0, 1])
    >>> result = compute_pr_auc(pred_probs=probs, actual_binary=actuals)
    >>> f"PR-AUC: {result.pr_auc:.3f} (baseline: {result.baseline:.3f})"
    'PR-AUC: 0.806 (baseline: 0.600)'
    >>> from sklearn.metrics import average_precision_score
    >>> bool(np.isclose(result.pr_auc, average_precision_score(actuals, probs)))
    True

    See Also
    --------
    compute_direction_brier : Brier score for probabilistic forecasts.
    compute_move_conditional_metrics : MC-SS for high-persistence series.
    """
    pred_probs = as_vector(pred_probs, "pred_probs")
    actual_binary = as_vector(actual_binary, "actual_binary")

    if len(pred_probs) != len(actual_binary):
        raise ValueError(
            f"Length mismatch: pred_probs has {len(pred_probs)}, "
            f"actual_binary has {len(actual_binary)}"
        )

    if not np.isin(actual_binary, (0.0, 1.0)).all():
        raise ValueError("actual_binary must contain only 0 and 1")

    n_positive = int(np.sum(actual_binary))
    n_negative = len(actual_binary) - n_positive

    # Handle degenerate cases with explicit warnings (NEVER FAIL SILENTLY)
    if n_positive == 0:
        warnings.warn(
            "PR-AUC undefined: no positive samples. Returning 0.0 as skill-equivalent fallback.",
            UndefinedMetricWarning,
            stacklevel=find_stack_level(),
        )
        return PRAUCResult(
            pr_auc=0.0,
            baseline=0.0,
            precision_at_50_recall=float("nan"),
            n_positive=0,
            n_negative=n_negative,
        )

    if n_negative == 0:
        warnings.warn(
            "PR-AUC degenerate: all positive samples. Returning 1.0 (trivially correct).",
            UndefinedMetricWarning,
            stacklevel=find_stack_level(),
        )
        return PRAUCResult(
            pr_auc=1.0,
            baseline=1.0,
            precision_at_50_recall=1.0,
            n_positive=n_positive,
            n_negative=0,
        )

    # One run per distinct probability, highest first. The observations of a
    # run are all selected by the same threshold, so no order among them is
    # realizable: the curve may depend only on how many of each class it holds.
    order = np.argsort(-pred_probs, kind="stable")
    ranked = pred_probs[order]
    starts = np.flatnonzero(np.append(True, ranked[1:] != ranked[:-1]))
    run_size = np.diff(np.append(starts, len(order)))
    run_pos = np.add.reduceat(actual_binary[order], starts)
    run_neg = run_size - run_pos
    tp_before = np.cumsum(run_pos) - run_pos
    fp_before = np.cumsum(run_neg) - run_neg

    # A run with k positives gives k points, one per true positive, with the
    # run's false positives spread evenly over them. A run without positives
    # gives one point: precision falls and recall stays. For a run of one
    # observation these are the points of the untied curve.
    n_points = np.where(run_pos > 0, run_pos, 1).astype(np.intp)
    run = np.repeat(np.arange(len(starts)), n_points)
    step = np.arange(len(run)) - np.repeat(np.cumsum(n_points) - n_points, n_points) + 1
    has_pos = run_pos[run] > 0
    true_positives = tp_before[run] + np.where(has_pos, step, 0)
    false_positives = fp_before[run] + run_neg[run] * np.where(
        has_pos, step / np.maximum(run_pos[run], 1), 1.0
    )

    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / n_positive

    # Baseline is positive class rate (random classifier precision)
    baseline = n_positive / (n_positive + n_negative)

    # Average precision: each threshold, one per run, adds the recall of its
    # positives times the precision of everything selected at or above it.
    tp_through = np.cumsum(run_pos)
    precision_through = tp_through / (tp_through + np.cumsum(run_neg))
    pr_auc = float(np.sum(run_pos * precision_through) / n_positive)

    # Precision at the threshold whose recall is closest to 50%
    recall_50_idx = np.argmin(np.abs(recall - 0.5))
    precision_at_50 = float(precision[recall_50_idx])

    return PRAUCResult(
        pr_auc=pr_auc,
        baseline=baseline,
        precision_at_50_recall=precision_at_50,
        n_positive=n_positive,
        n_negative=n_negative,
    )


@keyword_only_after(0)
def compute_calibrated_direction_brier(
    pred_probs: ArrayLike,
    actual_directions: ArrayLike,
    n_bins: int = 10,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Compute Brier score with reliability diagram data.

    Returns Brier score along with binned calibration data
    for plotting reliability diagrams.

    Parameters
    ----------
    pred_probs : np.ndarray
        Predicted probabilities (1D, for positive class)
    actual_directions : np.ndarray
        Actual binary outcomes (0 or 1)
    n_bins : int, default=10
        Number of bins for calibration

    Returns
    -------
    tuple[float, np.ndarray, np.ndarray]
        (brier_score, bin_means, bin_true_fractions)
        NaN values indicate empty bins.

    Raises
    ------
    ValueError
        If an array is not one-dimensional, is empty or contains NaN, if the
        arrays have different lengths, or if ``n_bins`` is less than 1.

    Notes
    -----
    Reliability diagrams show calibration:
    - X-axis: Mean predicted probability in each bin
    - Y-axis: Fraction of positives in each bin
    - Perfect calibration: diagonal line

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> pred_probs = rng.uniform(0, 1, 50)
    >>> actuals = (rng.uniform(0, 1, 50) < pred_probs).astype(int)
    >>> brier, bin_means, bin_fracs = compute_calibrated_direction_brier(
    ...     pred_probs=pred_probs, actual_directions=actuals, n_bins=10
    ... )
    >>> bool(0.0 <= brier <= 1.0)
    True
    >>> bin_means.shape
    (10,)
    >>> # Plot a reliability diagram (bin_means vs bin_fracs) against the y=x
    >>> # diagonal; empty bins are NaN and simply leave gaps in the curve:
    >>> import matplotlib.pyplot as plt
    >>> _ = plt.plot(bin_means, bin_fracs, 'o-')
    >>> _ = plt.plot([0, 1], [0, 1], 'k--')  # perfect calibration
    """
    pred_probs = as_vector(pred_probs, "pred_probs")
    actual_directions = as_vector(actual_directions, "actual_directions")

    if len(pred_probs) != len(actual_directions):
        raise ValueError(
            f"Length mismatch: pred_probs has {len(pred_probs)}, "
            f"actual_directions has {len(actual_directions)}"
        )

    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    # Compute Brier score
    brier = float(np.mean((pred_probs - actual_directions) ** 2))

    # Bin predictions
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_means = np.full(n_bins, np.nan)
    bin_true_fractions = np.full(n_bins, np.nan)

    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (pred_probs >= bin_edges[i]) & (pred_probs < bin_edges[i + 1])
        else:
            # Include right edge for last bin
            mask = (pred_probs >= bin_edges[i]) & (pred_probs <= bin_edges[i + 1])

        if np.sum(mask) > 0:
            bin_means[i] = float(np.mean(pred_probs[mask]))
            bin_true_fractions[i] = float(np.mean(actual_directions[mask]))

    return brier, bin_means, bin_true_fractions


@keyword_only_after(0)
def convert_predictions_to_direction_probs(
    point_predictions: ArrayLike,
    prediction_std: ArrayLike,
    threshold: float = 0.0,
) -> np.ndarray:
    """
    Convert point predictions with uncertainty to direction probabilities.

    Useful for converting regression predictions to probabilistic
    direction forecasts for Brier score computation.

    Parameters
    ----------
    point_predictions : np.ndarray
        Point predictions (typically changes)
    prediction_std : np.ndarray
        Prediction standard deviation (from ensemble or conformal)
    threshold : float, default=0.0
        Threshold for UP/DOWN classification

    Returns
    -------
    np.ndarray
        Probability of UP direction (value > threshold), one per prediction.
        An empty input returns an empty array, and a NaN prediction or
        standard deviation gives NaN at the same position.

    Raises
    ------
    ValueError
        If an array is not one-dimensional, if the arrays have different
        lengths, or if a standard deviation is negative.

    Notes
    -----
    For zero standard deviation the probability is 1 if the point prediction
    strictly exceeds the threshold and 0 otherwise. For positive standard
    deviations, assume a Gaussian prediction distribution:
    P(UP) = P(X > threshold) = 1 - Phi((threshold - mean) / std)

    Examples
    --------
    >>> import numpy as np
    >>> # mean, std typically come from an ensemble or conformal predictor,
    >>> # e.g. mean, std = bagger.predict_with_uncertainty(X_test)
    >>> mean = np.array([0.02, -0.01, 0.0, 0.05])
    >>> std = np.array([0.01, 0.01, 0.02, 0.03])
    >>> p_up = convert_predictions_to_direction_probs(
    ...     point_predictions=mean, prediction_std=std, threshold=0.01
    ... )
    >>> np.round(p_up, 4).tolist()
    [0.8413, 0.0228, 0.3085, 0.9088]
    """
    from scipy import stats

    # One probability per prediction: an empty input has an empty answer, and
    # a missing prediction stays missing at its position.
    point_predictions = as_vector(
        point_predictions, "point_predictions", allow_empty=True, allow_nan=True
    )
    prediction_std = as_vector(prediction_std, "prediction_std", allow_empty=True, allow_nan=True)

    if len(point_predictions) != len(prediction_std):
        raise ValueError(
            f"Length mismatch: point_predictions has {len(point_predictions)}, "
            f"prediction_std has {len(prediction_std)}"
        )

    if np.any(prediction_std < 0):
        raise ValueError("prediction_std must be non-negative")

    # A point mass at the threshold does not strictly exceed it. Use a
    # placeholder denominator only for those entries with zero spread.
    deterministic = prediction_std == 0
    distance = threshold - point_predictions
    z_scores = distance / np.where(deterministic, 1.0, prediction_std)
    # The survival function avoids cancellation when the CDF rounds to one.
    p_up: np.ndarray = np.where(
        deterministic, np.heaviside(-distance, 0.0), stats.norm.sf(z_scores)
    )

    return p_up


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Warnings
    "UndefinedMetricWarning",
    # Dataclasses
    "BrierScoreResult",
    "PRAUCResult",
    # Functions
    "compute_direction_brier",
    "compute_pr_auc",
    "compute_calibrated_direction_brier",
    "convert_predictions_to_direction_probs",
]
