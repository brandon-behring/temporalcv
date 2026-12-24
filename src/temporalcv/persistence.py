"""
High-Persistence Series Metrics Module.

Specialized tools for evaluating forecasts on high-persistence time series
where the persistence baseline (predict no change) is trivially good.

Key concepts:
- **Move threshold**: Separates "significant" moves from noise (FLAT)
- **MC-SS**: Move-Conditional Skill Score relative to persistence. It is not a
  proper score: report it beside MAE or MASE, never in their place (see
  :func:`compute_move_conditional_metrics`)
- **3-class direction**: UP/DOWN/FLAT makes persistence a fair baseline

Knowledge Tiers
---------------
[T1] Persistence baseline = predict no change (standard in forecasting literature)
[T1] Skill score formula: SS = 1 - (model_error / baseline_error) (Murphy 1988)
[T1] Directional accuracy testing framework (Pesaran & Timmermann 1992)
[T2] MC-SS = skill score computed on moves only (myga-forecasting-v2 Phase 11)
[T2] 70th percentile threshold defines "significant" moves (v2 empirical finding)
[T2] Threshold MUST come from training data only (BUG-003 fix in v2)
[T3] 10 samples per direction for reliability (rule of thumb, not validated)
[T3] Scale-aware epsilon for numerical stability (implementation choice)

Example
-------
>>> import numpy as np
>>> from temporalcv.persistence import (
...     compute_move_threshold,
...     compute_move_conditional_metrics,
... )
>>> rng = np.random.default_rng(0)
>>> train_actuals = rng.standard_normal(150) * 0.02  # changes/returns
>>> actuals = rng.standard_normal(100) * 0.02
>>> predictions = actuals * 0.5 + rng.standard_normal(100) * 0.01
>>>
>>> # Compute threshold from training data (CRITICAL: training only!)
>>> threshold = compute_move_threshold(train_actuals, percentile=70.0)
>>>
>>> # Evaluate on test data
>>> mc = compute_move_conditional_metrics(
...     predictions=predictions, actuals=actuals, threshold=threshold
... )
>>> bool(mc.skill_score > 0)  # model beats persistence on moves
True
>>> mc.is_reliable
True

References
----------
[T1] Tashman, L.J. (2000). Out-of-sample tests of forecasting accuracy:
     An analysis and review. International Journal of Forecasting, 16(4), 437-450.
[T1] Pesaran, M.H. & Timmermann, A. (1992). A simple nonparametric test of
     predictive performance. Journal of Business & Economic Statistics, 10(4), 461-465.
[T1] Murphy, A.H. (1988). Skill scores based on the mean square error and their
     relationships to the correlation coefficient. Monthly Weather Review, 116, 2417-2424.
[T2] Move-conditional evaluation: myga-forecasting-v2 Phase 11 analysis.
     Rationale: Overall MAE is dominated by FLAT periods where persistence trivially wins.
     Conditioning on moves isolates genuine forecasting skill.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from temporalcv._keyword_only import keyword_only_after
from temporalcv._stacklevel import find_stack_level
from temporalcv._typing import ArrayLike
from temporalcv._validation import DEPRECATED, as_vector, check_option, checked_threshold

# Type alias for target mode
TargetMode = Literal["change", "level"]


def _finite_vector(
    values: ArrayLike, name: str, *, allow_empty: bool = False
) -> NDArray[np.float64]:
    """Reject infinities before deriving a move threshold or filtering observations."""
    vector = as_vector(values, name, allow_empty=allow_empty)
    if np.isinf(vector).any():
        raise ValueError(f"{name} contains infinite values.")
    return vector


class MoveDirection(Enum):
    """Direction of value change."""

    UP = "up"
    DOWN = "down"
    FLAT = "flat"


@dataclass(frozen=True, slots=True)
class MoveConditionalResult:
    """
    Move-conditional evaluation results.

    Evaluates performance conditional on actual movement:
    - UP: actual > threshold
    - DOWN: actual < -threshold
    - FLAT: |actual| <= threshold

    Attributes
    ----------
    mae_up : float
        MAE for upward moves
    mae_down : float
        MAE for downward moves
    mae_flat : float
        MAE for flat periods
    n_up : int
        Count of upward moves
    n_down : int
        Count of downward moves
    n_flat : int
        Count of flat periods
    skill_score : float
        MC-SS = 1 - (model_mae_moves / persistence_mae_moves). Not a proper
        score: an inflated forecast can score higher while its MAE gets
        worse, so read it beside the MAE (see
        :func:`compute_move_conditional_metrics`).
    move_threshold : float
        Threshold used for classification
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    mae_up: float
    mae_down: float
    mae_flat: float
    n_up: int
    n_down: int
    n_flat: int
    skill_score: float
    move_threshold: float

    @property
    def n_total(self) -> int:
        """Total sample count."""
        return self.n_up + self.n_down + self.n_flat

    @property
    def n_moves(self) -> int:
        """Count of significant moves (UP + DOWN)."""
        return self.n_up + self.n_down

    @property
    def is_reliable(self) -> bool:
        """
        Check if results are statistically reliable.

        Requires at least 10 samples per move direction.
        """
        return self.n_up >= 10 and self.n_down >= 10

    @property
    def move_fraction(self) -> float:
        """Fraction of samples that are moves (not FLAT)."""
        if self.n_total == 0:
            return 0.0
        return self.n_moves / self.n_total

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "mae_up": self.mae_up,
            "mae_down": self.mae_down,
            "mae_flat": self.mae_flat,
            "n_up": self.n_up,
            "n_down": self.n_down,
            "n_flat": self.n_flat,
            "n_moves": self.n_moves,
            "n_total": self.n_total,
            "skill_score": self.skill_score,
            "move_threshold": self.move_threshold,
            "is_reliable": self.is_reliable,
            "move_fraction": self.move_fraction,
        }


@keyword_only_after(1)
def compute_move_threshold(
    actuals: ArrayLike,
    percentile: float = 70.0,
    target_mode: TargetMode = "change",
) -> float:
    """
    Compute move threshold from historical changes.

    Default: 70th percentile of |actuals|.

    Parameters
    ----------
    actuals : np.ndarray
        Historical actual values (from training data).
        Should be *changes* (returns/differences), not raw levels.
    percentile : float, default=70.0
        Percentile of |actuals| to use as threshold
    target_mode : {"change", "level"}, default="change"
        Whether actuals are changes/returns ("change") or raw levels ("level").
        - "change": Data already represents differences (recommended)
        - "level": Will raise ValueError; convert to changes first

    Returns
    -------
    float
        Move threshold

    Raises
    ------
    ValueError
        If actuals is not one-dimensional, is empty or contains NaN or infinity, if the
        percentile is invalid, or if target_mode is "level" or unknown

    Notes
    -----
    CRITICAL: The threshold MUST be computed from training data only
    to prevent regime threshold leakage (BUG-003 in myga-forecasting).

    Using 70th percentile means ~30% of historical changes are "moves"
    and ~70% are "flat". This provides a meaningful signal-to-noise ratio.

    **Why target_mode="level" raises an error:**
    Persistence metrics assume the baseline predicts "no change" (zero).
    This only makes sense when data represents changes/returns, not raw levels.
    If you have level data, convert to changes first:
    ``changes = np.diff(levels)``

    Examples
    --------
    >>> import numpy as np
    >>> train_actuals = np.array([-0.1, -0.05, 0.0, 0.02, 0.05, 0.1])
    >>> threshold = compute_move_threshold(train_actuals, percentile=70)
    >>> f"{threshold:.4f}"
    '0.0750'

    See Also
    --------
    compute_move_conditional_metrics : Main MC-SS computation using threshold.
    classify_moves : Classify values into UP/DOWN/FLAT using threshold.
    """
    check_option("target_mode", target_mode, ("change", "level"))
    if target_mode == "level":
        raise ValueError(
            "target_mode='level' not supported for persistence metrics. "
            "Persistence baseline assumes data represents changes/returns. "
            "Convert levels to changes first: changes = np.diff(levels)"
        )

    actuals = _finite_vector(actuals, "actuals")

    if not 0 < percentile <= 100:
        raise ValueError(f"percentile must be in (0, 100], got {percentile}")

    return float(np.percentile(np.abs(actuals), percentile))


@keyword_only_after(1)
def classify_moves(
    values: ArrayLike,
    threshold: float,
) -> np.ndarray:
    """
    Classify values into UP, DOWN, FLAT categories.

    Parameters
    ----------
    values : np.ndarray
        Values to classify (typically actuals or predictions)
    threshold : float
        Threshold for flat classification

    Returns
    -------
    np.ndarray
        Array of MoveDirection enums, one per value (empty for an empty input)

    Raises
    ------
    TypeError
        If threshold is not a real number (a boolean included)
    ValueError
        If threshold is negative, NaN or infinite, or if values is not
        one-dimensional or contains NaN or infinity

    Examples
    --------
    >>> import numpy as np
    >>> values = np.array([0.1, -0.1, 0.02, -0.02, 0.0])
    >>> moves = classify_moves(values, threshold=0.05)
    >>> [m.value for m in moves]
    ['up', 'down', 'flat', 'flat', 'flat']
    """
    # One label per value, so an empty input has an empty answer. A NaN is
    # neither above nor below the threshold and would be labelled FLAT.
    values = _finite_vector(values, "values", allow_empty=True)
    threshold = checked_threshold(threshold, "threshold")

    classifications: list[MoveDirection] = []
    for v in values:
        if v > threshold:
            classifications.append(MoveDirection.UP)
        elif v < -threshold:
            classifications.append(MoveDirection.DOWN)
        else:
            classifications.append(MoveDirection.FLAT)

    result: np.ndarray = np.array(classifications)
    return result


def _compute_mae(predictions: np.ndarray, actuals: np.ndarray) -> float:
    """Compute MAE (internal helper)."""
    if len(predictions) == 0:
        return float("nan")
    return float(np.mean(np.abs(actuals - predictions)))


def _get_scale_aware_epsilon(values: np.ndarray) -> float:
    """
    Compute scale-aware epsilon for division safety.

    Uses median absolute value to determine appropriate epsilon,
    avoiding issues with very small magnitude data where fixed
    thresholds like 1e-10 may be inappropriate.

    Parameters
    ----------
    values : np.ndarray
        Array of values to determine scale from

    Returns
    -------
    float
        Scale-appropriate epsilon (min 1e-10)
    """
    nonzero = values[values != 0]
    if len(nonzero) > 0:
        scale = float(np.median(np.abs(nonzero)))
        return max(1e-10, scale * 1e-8)
    return 1e-10


def _threshold_of_call(
    threshold: float | None,
    threshold_percentile: float,
    actuals: ArrayLike,
    caller: str,
) -> float:
    """
    Return the move threshold of a call, warning where it is taken from the actuals scored.

    Parameters
    ----------
    threshold : float or None
        The ``threshold`` the caller was given. ``None`` takes the threshold from ``actuals``
        with a ``FutureWarning``: which rows count as moves then depends on the outcomes
        being evaluated (#153).
    threshold_percentile : float
        The caller's ``threshold_percentile``, or ``DEPRECATED`` if it was not given (then
        70). Given at all, it warns with ``FutureWarning``.
    actuals : array-like
        The actual changes the caller scores.
    caller : str
        The public function's name, for the warnings.

    Returns
    -------
    float
        ``threshold`` as checked by ``checked_threshold``, or, if it is ``None``, the
        ``threshold_percentile`` percentile of ``|actuals|``.

    Raises
    ------
    TypeError, ValueError
        As ``checked_threshold`` for a given threshold, and as ``compute_move_threshold``
        for the actuals and the percentile when ``threshold`` is ``None``.

    Examples
    --------
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     value = _threshold_of_call(None, DEPRECATED, [1.0, -2.0, 3.0], "caller")
    >>> float(value), [w.category.__name__ for w in caught]
    (2.4, ['FutureWarning'])
    >>> _threshold_of_call(0.5, DEPRECATED, [1.0, -2.0, 3.0], "caller")
    0.5
    """
    given_percentile = threshold_percentile is not DEPRECATED
    if threshold is not None:
        if given_percentile:
            warnings.warn(
                f"{caller}: threshold_percentile has no effect when threshold is given, and "
                "will be removed in temporalcv 3.0.0 (#153).",
                FutureWarning,
                stacklevel=find_stack_level(),
            )
        return checked_threshold(threshold, "threshold")
    percentile = threshold_percentile if given_percentile else 70.0
    value = compute_move_threshold(actuals, percentile=percentile)
    how = f"compute_move_threshold(train_actuals, percentile={percentile!r})"
    if not given_percentile:
        how = "compute_move_threshold(train_actuals)"
    warnings.warn(
        f"{caller} was called without threshold, so it took the move threshold from the "
        f"actuals it scores: percentile {percentile!r} of their absolute values. Which rows "
        "count as moves then depends on the outcomes being evaluated. Compute the threshold "
        f"on the training data and pass it: threshold={how}. threshold will be required, "
        "and threshold_percentile removed, in temporalcv 3.0.0 (#153).",
        FutureWarning,
        stacklevel=find_stack_level(),
    )
    return value


@keyword_only_after(0)
def compute_move_conditional_metrics(
    predictions: ArrayLike,
    actuals: ArrayLike,
    threshold: float | None = None,
    threshold_percentile: float = DEPRECATED,
    target_mode: TargetMode = "change",
) -> MoveConditionalResult:
    """
    Compute move-conditional evaluation metrics.

    Evaluates model performance separately for:
    - UP moves: actual > threshold
    - DOWN moves: actual < -threshold
    - FLAT periods: |actual| <= threshold

    Parameters
    ----------
    predictions : np.ndarray
        Model predictions (should be predicted changes, not levels)
    actuals : np.ndarray
        Actual values (should be actual changes, not levels)
    threshold : float, optional
        Move threshold, computed on the training data with
        :func:`compute_move_threshold`. If None, it is computed from the
        ``actuals`` being scored, with a ``FutureWarning``: which rows count as
        moves then depends on the outcomes evaluated. Required from 3.0.0.
    threshold_percentile : float, optional
        Deprecated. The percentile of ``|actuals|`` taken when ``threshold``
        is None; 70 when not given. Passing it warns with ``FutureWarning``,
        also where ``threshold`` is given and it has no effect. Removed in
        3.0.0.
    target_mode : {"change", "level"}, default="change"
        Whether data represents changes/returns ("change") or raw levels ("level").
        - "change": Data already represents differences (recommended)
        - "level": Will raise ValueError; convert to changes first

    Returns
    -------
    MoveConditionalResult
        Move-conditional metrics including MC-SS

    Raises
    ------
    TypeError
        If a given threshold is not a real number (a boolean included)
    ValueError
        If an array is not one-dimensional, is empty or contains NaN or infinity, if the
        arrays have different lengths, if a given threshold is negative, NaN
        or infinite, or if target_mode is "level" or unknown

    Warns
    -----
    FutureWarning
        If ``threshold`` is None, or if ``threshold_percentile`` is given
        (#153). Both arguments change in 3.0.0: ``threshold`` is required,
        and ``threshold_percentile`` removed.

    Notes
    -----
    MC-SS (Move-Conditional Skill Score) formula:
        MC-SS = 1 - (model_mae_on_moves / persistence_mae_on_moves)

    Where:
    - model_mae_on_moves = MAE of predictions on UP and DOWN only
    - persistence_mae_on_moves = mean(|actual|) on UP and DOWN only
      (because persistence predicts 0, its error equals |actual|)

    CRITICAL: For walk-forward evaluation, `threshold` should be computed
    from training data only to prevent leakage. Computed from the actuals
    scored, the threshold depends on the outcomes being evaluated: at the
    default percentile the moves are always their largest 30%, however
    volatile the test period is.

    **MC-SS is not a proper score.** It is computed on the rows where the
    actual moved, and those rows are chosen by the outcome. On them the
    actual is larger in size than a forecast could expect beforehand, so a
    forecast scaled up beyond its best fit gets a higher MC-SS while its MAE
    over all rows gets worse. With changes ``0.5 * signal + noise`` (unit
    variances, 10,000 test rows, a training threshold), doubling the best
    forecast ``0.5 * signal`` raises MC-SS from 0.191 to 0.319 and the MAE
    from 0.809 to 0.900, which is the MAE of predicting no change (0.901).
    Report MC-SS beside MAE or MASE, never in their place, and do not select
    or tune a model on it. The API page shows the run; the finding is E8 of
    the 2026-12-08 audit's cross-audit synthesis, where MC-SS was largest
    for an inflated forecast in all seven simulated designs.

    **Why target_mode="level" raises an error:**
    The persistence baseline assumes predicting "no change" (zero).
    This only makes sense when data represents changes/returns.
    If you have level data, convert first:
    ``changes = np.diff(levels)``

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> train_actuals = rng.standard_normal(150) * 0.02
    >>> actuals = rng.standard_normal(100) * 0.02
    >>> preds = actuals * 0.5 + rng.standard_normal(100) * 0.01
    >>>
    >>> # Compute threshold from training, then evaluate on test
    >>> threshold = compute_move_threshold(train_actuals)
    >>> mc = compute_move_conditional_metrics(
    ...     predictions=preds, actuals=actuals, threshold=threshold
    ... )
    >>> bool(mc.skill_score > 0)
    True
    >>> mc.n_moves == mc.n_up + mc.n_down
    True
    """
    check_option("target_mode", target_mode, ("change", "level"))
    if target_mode == "level":
        raise ValueError(
            "target_mode='level' not supported for persistence metrics. "
            "Persistence baseline assumes data represents changes/returns. "
            "Convert levels to changes first: changes = np.diff(levels)"
        )

    predictions = _finite_vector(predictions, "predictions")
    actuals = _finite_vector(actuals, "actuals")

    if len(predictions) != len(actuals):
        raise ValueError(
            f"Arrays must have same length. "
            f"predictions: {len(predictions)}, actuals: {len(actuals)}"
        )

    threshold = _threshold_of_call(
        threshold, threshold_percentile, actuals, "compute_move_conditional_metrics"
    )

    # Classify moves based on ACTUALS
    classifications = classify_moves(actuals, threshold=threshold)

    # Create masks
    up_mask = np.array([c == MoveDirection.UP for c in classifications])
    down_mask = np.array([c == MoveDirection.DOWN for c in classifications])
    flat_mask = np.array([c == MoveDirection.FLAT for c in classifications])

    # Counts
    n_up = int(np.sum(up_mask))
    n_down = int(np.sum(down_mask))
    n_flat = int(np.sum(flat_mask))

    # Conditional MAEs with warnings for empty subsets
    if n_up > 0:
        mae_up = _compute_mae(predictions[up_mask], actuals[up_mask])
    else:
        warnings.warn(
            "No UP moves in sample (all values at or below threshold). "
            f"mae_up will be NaN. Total samples: {len(actuals)}, "
            f"threshold: {threshold:.4g}. Consider lowering the move threshold.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        mae_up = float("nan")

    if n_down > 0:
        mae_down = _compute_mae(predictions[down_mask], actuals[down_mask])
    else:
        warnings.warn(
            "No DOWN moves in sample (all values at or above negative threshold). "
            f"mae_down will be NaN. Total samples: {len(actuals)}, "
            f"threshold: {threshold:.4g}. Consider lowering the move threshold.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        mae_down = float("nan")

    if n_flat > 0:
        mae_flat = _compute_mae(predictions[flat_mask], actuals[flat_mask])
    else:
        warnings.warn(
            "No FLAT periods in sample (all values outside threshold). "
            f"mae_flat will be NaN. Total samples: {len(actuals)}, "
            f"threshold: {threshold:.4g}. This is unusual - check threshold.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        mae_flat = float("nan")

    # Compute MC-SS on moves only (UP + DOWN)
    move_mask = up_mask | down_mask
    n_moves = n_up + n_down

    if n_moves > 0:
        # Model MAE on moves
        model_mae_moves = _compute_mae(predictions[move_mask], actuals[move_mask])

        # Persistence MAE on moves
        # Persistence predicts 0, so error = |actual|
        persistence_mae_moves = float(np.mean(np.abs(actuals[move_mask])))

        # Guard against division by zero (scale-aware epsilon)
        epsilon = _get_scale_aware_epsilon(actuals[move_mask])
        if persistence_mae_moves > epsilon:
            skill_score = 1.0 - (model_mae_moves / persistence_mae_moves)
        else:
            warnings.warn(
                "Persistence MAE on moves is near zero (all moves are negligibly small). "
                f"skill_score will be NaN. persistence_mae_moves={persistence_mae_moves:.4e}, "
                f"epsilon={epsilon:.4e}. Consider raising the move threshold.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
            skill_score = float("nan")
    else:
        warnings.warn(
            "No moves (UP or DOWN) in sample - all observations are FLAT. "
            f"skill_score will be NaN. Total samples: {len(actuals)}, n_flat: {n_flat}. "
            "Consider lowering the move threshold or checking data scale.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        skill_score = float("nan")

    return MoveConditionalResult(
        mae_up=mae_up,
        mae_down=mae_down,
        mae_flat=mae_flat,
        n_up=n_up,
        n_down=n_down,
        n_flat=n_flat,
        skill_score=skill_score,
        move_threshold=threshold,
    )


@keyword_only_after(0)
def compute_direction_accuracy(
    predictions: ArrayLike,
    actuals: ArrayLike,
    move_threshold: float | None = None,
) -> float:
    """
    Compute directional accuracy.

    Parameters
    ----------
    predictions : np.ndarray
        Model predictions
    actuals : np.ndarray
        Actual values
    move_threshold : float, optional
        If provided, uses 3-class (UP/DOWN/FLAT) comparison.
        If None, uses 2-class (positive/negative sign) comparison.

    Returns
    -------
    float
        Direction accuracy as fraction (0-1)

    Raises
    ------
    TypeError
        If a given move_threshold is not a real number (a boolean included)
    ValueError
        If an array is not one-dimensional, is empty or contains NaN or infinity, if the
        arrays have different lengths, or if a given move_threshold is
        negative, NaN or infinite

    Notes
    -----
    **Without threshold (2-class)**:
    - Compares signs: both positive OR both negative = correct
    - Zero actuals are excluded
    - Persistence (predicts 0) gets 0% accuracy

    **With threshold (3-class)**:
    - UP: value > threshold
    - DOWN: value < -threshold
    - FLAT: |value| <= threshold
    - Correct if both have same class (including both FLAT)
    - Persistence (predicts 0 = FLAT) gets credit when actual is also FLAT

    The 3-class version provides a meaningful baseline for persistence model
    comparison. Without it, persistence trivially gets 0% making all
    comparisons "significant".

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> train_actuals = rng.standard_normal(150) * 0.02
    >>> actuals = rng.standard_normal(100) * 0.02
    >>> preds = actuals * 0.5 + rng.standard_normal(100) * 0.01
    >>>
    >>> # 2-class (sign-based)
    >>> acc = compute_direction_accuracy(predictions=preds, actuals=actuals)
    >>> bool(0.0 <= acc <= 1.0)
    True
    >>>
    >>> # 3-class (with threshold)
    >>> threshold = compute_move_threshold(train_actuals)
    >>> acc3 = compute_direction_accuracy(
    ...     predictions=preds, actuals=actuals, move_threshold=threshold
    ... )
    >>> bool(0.0 <= acc3 <= 1.0)
    True

    See Also
    --------
    pt_test : Statistical test for directional accuracy significance.
    compute_move_conditional_metrics : Full move-conditional evaluation.
    """
    predictions = _finite_vector(predictions, "predictions")
    actuals = _finite_vector(actuals, "actuals")

    if len(predictions) != len(actuals):
        raise ValueError(
            f"Arrays must have same length. "
            f"predictions: {len(predictions)}, actuals: {len(actuals)}"
        )

    if move_threshold is not None:
        # 3-class comparison
        move_threshold = checked_threshold(move_threshold, "move_threshold")
        pred_dirs = classify_moves(predictions, threshold=move_threshold)
        actual_dirs = classify_moves(actuals, threshold=move_threshold)

        correct = np.array([p == a for p, a in zip(pred_dirs, actual_dirs)])
        return float(np.mean(correct))

    # 2-class (sign) comparison
    # Exclude near-zero actuals to avoid floating-point issues
    epsilon = 1e-10
    nonzero_mask = np.abs(actuals) > epsilon

    if np.sum(nonzero_mask) == 0:
        return 0.0

    pred_signs = np.sign(predictions[nonzero_mask])
    actual_signs = np.sign(actuals[nonzero_mask])

    return float(np.mean(pred_signs == actual_signs))


@keyword_only_after(0)
def compute_move_only_mae(
    predictions: ArrayLike,
    actuals: ArrayLike,
    threshold: float,
) -> tuple[float, int]:
    """
    Compute MAE only on moves (excluding FLAT).

    Parameters
    ----------
    predictions : np.ndarray
        Model predictions
    actuals : np.ndarray
        Actual values
    threshold : float
        Move threshold

    Returns
    -------
    tuple
        (mae, n_moves) - MAE on moves and count of moves. When no actual
        exceeds the threshold the result is ``(nan, 0)``.

    Raises
    ------
    TypeError
        If threshold is not a real number (a boolean included)
    ValueError
        If an array is not one-dimensional, is empty or contains NaN or infinity, if the
        arrays have different lengths, or if threshold is negative, NaN or
        infinite

    Notes
    -----
    This isolates model performance on "significant" moves,
    excluding periods where nothing happened (FLAT).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> actuals = rng.standard_normal(100) * 0.1
    >>> preds = actuals * 0.5 + rng.standard_normal(100) * 0.02
    >>> mae, n = compute_move_only_mae(predictions=preds, actuals=actuals, threshold=0.05)
    >>> n
    64
    >>> bool(mae > 0)
    True
    """
    predictions = _finite_vector(predictions, "predictions")
    actuals = _finite_vector(actuals, "actuals")
    threshold = checked_threshold(threshold, "threshold")

    if len(predictions) != len(actuals):
        raise ValueError(
            f"Arrays must have same length. "
            f"predictions: {len(predictions)}, actuals: {len(actuals)}"
        )

    # Identify moves (UP or DOWN, not FLAT)
    move_mask = np.abs(actuals) > threshold
    n_moves = int(np.sum(move_mask))

    if n_moves == 0:
        return float("nan"), 0

    mae = _compute_mae(predictions[move_mask], actuals[move_mask])
    return mae, n_moves


@keyword_only_after(1)
def compute_persistence_mae(
    actuals: ArrayLike,
    threshold: float | None = None,
) -> float:
    """
    Compute MAE of persistence baseline.

    Persistence predicts 0 (no change), so MAE = mean(|actual|).

    Parameters
    ----------
    actuals : np.ndarray
        Actual values
    threshold : float, optional
        If provided, computes MAE only on moves

    Returns
    -------
    float
        Persistence baseline MAE. NaN when a threshold is given and no actual
        exceeds it.

    Raises
    ------
    TypeError
        If a given threshold is not a real number (a boolean included)
    ValueError
        If actuals is not one-dimensional, is empty or contains NaN or infinity, or if a
        given threshold is negative, NaN or infinite

    Examples
    --------
    >>> import numpy as np
    >>> actuals = np.array([0.1, -0.1, 0.02, -0.02, 0.0])
    >>> float(round(compute_persistence_mae(actuals), 4))
    0.048
    >>> float(round(compute_persistence_mae(actuals, threshold=0.05), 4))
    0.1
    """
    actuals = _finite_vector(actuals, "actuals")

    if threshold is not None:
        move_mask = np.abs(actuals) > checked_threshold(threshold, "threshold")
        if np.sum(move_mask) == 0:
            return float("nan")
        return float(np.mean(np.abs(actuals[move_mask])))

    return float(np.mean(np.abs(actuals)))


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Type aliases
    "TargetMode",
    # Enums and dataclasses
    "MoveDirection",
    "MoveConditionalResult",
    # Functions
    "compute_move_threshold",
    "classify_moves",
    "compute_move_conditional_metrics",
    "compute_direction_accuracy",
    "compute_move_only_mae",
    "compute_persistence_mae",
]
