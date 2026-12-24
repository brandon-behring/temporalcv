"""
Conformal Prediction Module.

Distribution-free prediction intervals with finite-sample coverage guarantees.

Key concepts:
- **Split Conformal**: Calibrate on holdout, apply to test
- **Adaptive Conformal**: Dynamic adjustment for distribution shift
- **Bellman Conformal**: Optimal DP-based adaptation (multi-horizon)
- **Coverage guarantee**: P(Y ∈ interval) ≥ 1 - α

Knowledge Tiers
---------------
[T1] Split conformal prediction (Lei et al. 2018)
[T1] Finite-sample coverage guarantee: P(Y ∈ Ĉ) ≥ 1 - α (Vovk et al. 2005)
[T1] Adaptive conformal inference for distribution shift (Gibbs & Candès 2021)
[T1] Bellman conformal inference for optimal adaptation (Yang, Candès & Lei 2024, arXiv v2)
[T1] Split conformal cutoff: the k-th smallest calibration score, with
     k = ceil((n+1)(1-α)); when k > n the interval is unbounded (Lei et al. 2018)
[T1] BootstrapUncertainty: the residuals of ranks a and a + k among n exchangeable
     signed residuals bound a new one with probability at least k/(n+1), the rank
     argument of split conformal prediction (Lei et al. 2018; Vovk et al. 2005)
[T1] Default gamma=0.005 for adaptive conformal, the step of Gibbs & Candès's experiments
[T3] Calibration fraction=0.3 as default split (implementation choice)
[T3] Default n_grid=50 for Bellman DP discretization (tradeoff: finer = slower)

Example
-------
>>> import numpy as np
>>> from temporalcv.conformal import (
...     SplitConformalPredictor,
...     walk_forward_conformal,
... )
>>>
>>> rng = np.random.default_rng(0)
>>> cal_predictions = rng.standard_normal(100)
>>> cal_actuals = cal_predictions + rng.standard_normal(100) * 0.5
>>> test_predictions = rng.standard_normal(50)
>>> test_actuals = test_predictions + rng.standard_normal(50) * 0.5
>>>
>>> # Calibrate on held-out predictions
>>> conformal = SplitConformalPredictor(alpha=0.05)
>>> _ = conformal.calibrate(predictions=cal_predictions, actuals=cal_actuals)
>>>
>>> # Generate intervals for new predictions
>>> intervals = conformal.predict_interval(test_predictions)
>>> bool(0.0 <= intervals.coverage(test_actuals) <= 1.0)
True

References
----------
[T1] Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R.J. & Wasserman, L. (2018).
     Distribution-free predictive inference for regression. JASA 113(523),
     1094-1111. doi:10.1080/01621459.2017.1307116
[T1] Gibbs, I. & Candès, E.J. (2021). Adaptive conformal inference under
     distribution shift. NeurIPS.
[T1] Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic Learning in
     a Random World. Springer.
"""

from __future__ import annotations

import bisect
import logging
import math
import numbers
import operator
import sys
import warnings
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, ClassVar, Literal, cast

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import renamed_keywords
from temporalcv._serialization import result_to_dict
from temporalcv._stacklevel import find_stack_level
from temporalcv._typing import ArrayLike
from temporalcv._validation import DEPRECATED

logger = logging.getLogger(__name__)

# Guards ceil() against floating-point error in (n + 1) * (1 - alpha): for example
# 10 * (1 - 0.7) evaluates to 3.0000000000000004, whose ceiling is 4 and not 3.
_RANK_TOLERANCE = 1e-9


def _split_conformal_rank(n: int, alpha: float) -> int:
    """
    Rank of the split conformal cutoff among ``n`` calibration scores.

    The rank is ``k = ceil((n + 1) * (1 - alpha))``: with exchangeable scores, a
    new score is at most the k-th smallest calibration score with probability at
    least ``1 - alpha`` (Lei et al. 2018, Algorithm 2 and Theorem 2.2). ``k`` can
    exceed ``n``; no finite cutoff then gives the guarantee.

    Parameters
    ----------
    n : int
        Number of calibration scores
    alpha : float
        Miscoverage rate in (0, 1)

    Returns
    -------
    int
        The rank k, at least 1; ``k == n + 1`` means the cutoff is unbounded

    Examples
    --------
    >>> _split_conformal_rank(19, 0.1), _split_conformal_rank(99, 0.1)
    (18, 90)
    >>> _split_conformal_rank(10, 0.05)  # exceeds n = 10
    11
    """
    # float(): a NumPy float16 or float32 alpha would keep the product in its own precision.
    return max(1, math.ceil((n + 1) * (1 - float(alpha)) - _RANK_TOLERANCE))


def _min_calibration_size(alpha: float) -> int:
    """
    Smallest calibration size whose split conformal cutoff is finite.

    ``ceil((n + 1) * (1 - alpha)) <= n`` holds exactly when ``n >= (1 - alpha) / alpha``.

    Examples
    --------
    >>> _min_calibration_size(0.05), _min_calibration_size(0.1)
    (19, 9)
    """
    alpha = float(alpha)
    return max(1, math.ceil((1 - alpha) / alpha - _RANK_TOLERANCE))


def _signed_conformal_ranks(n: int, alpha: float) -> tuple[int, int]:
    """
    Ranks of the lower and upper bound among ``n`` signed calibration residuals.

    With ``k`` the split conformal rank, the interval between the ``a``-th and
    ``b``-th smallest residuals, ``b - a = k``, covers a new exchangeable
    residual with probability at least ``k / (n + 1) >= 1 - alpha``. The
    ``n + 1 - k`` ranks left out are split between the tails, the lower tail
    taking the smaller half. ``a == 0`` means no lower bound, and
    ``b == n + 1`` no upper bound.

    Parameters
    ----------
    n : int
        Number of calibration residuals
    alpha : float
        Miscoverage rate in (0, 1)

    Returns
    -------
    tuple[int, int]
        The ranks ``(a, b)``, with ``0 <= a < b <= n + 1``

    Examples
    --------
    >>> _signed_conformal_ranks(100, 0.05)  # 5 ranks left out: 2 below, 3 above
    (2, 98)
    >>> _signed_conformal_ranks(20, 0.05)  # 1 rank left out: no lower bound
    (0, 20)
    >>> _signed_conformal_ranks(10, 0.05)  # none left out: no bound
    (0, 11)
    """
    k = _split_conformal_rank(n, alpha)
    lower = (n + 1 - k) // 2
    return lower, lower + k


def _min_signed_calibration_size(alpha: float) -> int:
    """
    Smallest number of residuals for which both signed bounds are finite.

    Both are finite when at least two ranks are left out, ``n + 1 - k >= 2``. With the
    tolerance ``tol`` of ``_split_conformal_rank``, ``ceil((n + 1)(1 - alpha) - tol) <= n - 1``
    holds exactly when ``n >= (2 - tol) / alpha - 1``, so this size and
    ``_signed_conformal_ranks`` agree. Two finite ranks ``1 <= a < b <= n`` need at least
    two residuals.

    Parameters
    ----------
    alpha : float
        Miscoverage rate in (0, 1)

    Returns
    -------
    int
        The smallest such number of residuals, at least 2

    Examples
    --------
    >>> _min_signed_calibration_size(0.05), _min_signed_calibration_size(0.1)
    (39, 19)
    >>> _min_signed_calibration_size(0.9)  # residuals 1 and 2 of 2 bound 1/3 of new ones
    2
    """
    alpha = float(alpha)
    needed = (2 - _RANK_TOLERANCE) / alpha - 1
    if not needed < 2.0**53:  # beyond any array; also an overflow to inf
        return math.ceil(Fraction(2) / Fraction(alpha) - 1)
    return max(2, math.ceil(needed))


def _real_vector(values: ArrayLike, name: str) -> np.ndarray:
    """
    ``values`` as a one-dimensional array of finite floats.

    Parameters
    ----------
    values : array-like
        The values to check
    name : str
        The argument's name, for the messages

    Returns
    -------
    np.ndarray
        ``values`` as ``float64``

    Raises
    ------
    TypeError
        If ``values`` holds complex numbers, durations or dates, which a cast to float
        would change.
    ValueError
        If ``values`` is not one-dimensional, or holds NaN or an infinity.

    Examples
    --------
    >>> _real_vector([1, 2.5], "predictions")
    array([1. , 2.5])
    """
    array = np.asarray(values)
    if array.dtype.kind in "cmM":
        raise TypeError(f"{name} must hold real numbers, got dtype {array.dtype}")
    vector = np.asarray(array, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return vector


def _split_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """
    Split conformal cutoff: the k-th smallest score, ``k = ceil((n + 1)(1 - alpha))``.

    Parameters
    ----------
    scores : np.ndarray
        Nonconformity scores of the calibration set, shape (n,)
    alpha : float
        Miscoverage rate in (0, 1)

    Returns
    -------
    float
        The k-th smallest score, or ``inf`` when k exceeds n (the caller warns)

    Examples
    --------
    >>> import numpy as np
    >>> _split_conformal_quantile(np.arange(1.0, 100.0), 0.1)  # scores 1..99
    90.0
    >>> _split_conformal_quantile(np.arange(1.0, 11.0), 0.05)  # rank 11 > n = 10
    inf
    """
    n = len(scores)
    k = _split_conformal_rank(n, alpha)
    if k > n:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


@dataclass(frozen=True, slots=True, eq=False)
class PredictionInterval:
    """
    Container for prediction intervals.

    Attributes
    ----------
    point : np.ndarray
        Point predictions
    lower : np.ndarray
        Lower bound of interval
    upper : np.ndarray
        Upper bound of interval
    confidence : float
        Nominal confidence level (1 - alpha)
    method : str
        Method used for interval construction

    Examples
    --------
    >>> import numpy as np
    >>> interval = PredictionInterval(
    ...     point=np.array([1.0, 2.0]),
    ...     lower=np.array([0.5, 1.5]),
    ...     upper=np.array([1.5, 2.5]),
    ...     confidence=0.95,
    ...     method="split_conformal"
    ... )
    >>> print(f"Mean width: {interval.mean_width:.3f}")
    Mean width: 1.000
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    confidence: float
    method: str

    @property
    def width(self) -> np.ndarray:
        """Interval width at each point."""
        result: np.ndarray = self.upper - self.lower
        return result

    @property
    def mean_width(self) -> float:
        """Mean interval width."""
        return float(np.mean(self.width))

    def coverage(self, actuals: ArrayLike) -> float:
        """
        Compute empirical coverage.

        Parameters
        ----------
        actuals : np.ndarray
            Actual values

        Returns
        -------
        float
            Fraction of actuals within intervals
        """
        actuals = np.asarray(actuals)
        within = (actuals >= self.lower) & (actuals <= self.upper)
        return float(np.mean(within))

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "point": self.point.tolist(),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "confidence": self.confidence,
            "method": self.method,
            "mean_width": self.mean_width,
        }


class SplitConformalPredictor:
    """
    Split Conformal Prediction for regression.

    Uses a calibration set to compute nonconformity scores,
    then applies to new predictions for valid prediction intervals.

    [T1] Distribution-free finite-sample coverage guarantee (Lei et al. 2018)

    Parameters
    ----------
    alpha : float, default=0.05
        Miscoverage rate (1 - confidence). For 95% intervals, use alpha=0.05.

    Attributes
    ----------
    alpha : float
        Miscoverage rate
    quantile_ : float or None
        Calibrated cutoff (set after calibrate()): the k-th smallest absolute
        calibration residual, k = ceil((n+1)(1-alpha)); ``inf`` when k > n

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> cal_preds = rng.standard_normal(100)
    >>> cal_actuals = cal_preds + rng.standard_normal(100) * 0.5
    >>> test_preds = rng.standard_normal(50)
    >>> scp = SplitConformalPredictor(alpha=0.10)  # 90% intervals
    >>> _ = scp.calibrate(predictions=cal_preds, actuals=cal_actuals)
    >>> intervals = scp.predict_interval(test_preds)
    >>> bool(scp.quantile_ > 0)
    True

    References
    ----------
    Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R.J. & Wasserman, L. (2018).
    "Distribution-Free Predictive Inference for Regression." JASA 113(523), 1094-1111.

    See Also
    --------
    AdaptiveConformalPredictor : Dynamic adaptation for distribution shift.
    BootstrapUncertainty : Alternative bootstrap-based intervals.
    walk_forward_conformal : Convenience function for walk-forward results.
    """

    def __init__(self, alpha: float = 0.05):
        """
        Initialize conformal predictor.

        Parameters
        ----------
        alpha : float
            Miscoverage rate (default: 0.05 for 95% intervals)

        Raises
        ------
        ValueError
            If alpha not in (0, 1)
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        self.alpha = alpha
        self.quantile_: float | None = None

    @keyword_only_after(0)
    def calibrate(
        self,
        predictions: ArrayLike,
        actuals: ArrayLike,
    ) -> SplitConformalPredictor:
        """
        Calibrate conformal predictor on held-out data.

        CRITICAL: Calibration data MUST be separate from test data
        to maintain the coverage guarantee.

        Parameters
        ----------
        predictions : np.ndarray
            Predictions on calibration set
        actuals : np.ndarray
            Actual values on calibration set

        Returns
        -------
        SplitConformalPredictor
            Calibrated predictor (self)

        Raises
        ------
        ValueError
            If fewer than 10 calibration samples

        Warns
        -----
        UserWarning
            Always, that exchangeability is assumed; for fewer than 50
            calibration samples, that the cutoff is unstable; and when the
            rank ceil((n+1)(1-alpha)) exceeds n, that the intervals are
            unbounded.

        Notes
        -----
        The cutoff ``quantile_`` is the k-th smallest absolute calibration
        residual, with k = ceil((n+1)(1-alpha)). Under exchangeability this
        gives coverage of at least 1 - alpha, and at most 1 - alpha + 1/(n+1)
        when ties among the residuals have probability zero (Lei et al. 2018,
        Algorithm 2 and Theorem 2.2, with n the calibration size). With
        residuals 1, 2, ..., n the cutoff is 18 at n=19, alpha=0.1; 90 at
        n=99, alpha=0.1; and 38 at n=39, alpha=0.05.

        When k exceeds n, which happens for n < (1-alpha)/alpha (n < 19 at
        alpha=0.05, n < 9 at alpha=0.1), no finite cutoff gives the guarantee:
        ``quantile_`` is ``inf``, ``predict_interval`` returns (-inf, inf) for
        every point, and a UserWarning says so. Use more calibration data or a
        larger alpha for a finite interval.

        Warning
        -------
        SplitConformalPredictor assumes exchangeability (i.i.d. data).
        For time series with autocorrelation, this assumption is violated
        and coverage guarantees may not hold. Consider AdaptiveConformalPredictor
        or walk_forward_conformal for temporal data.
        """
        warnings.warn(
            "SplitConformalPredictor assumes exchangeability (i.i.d. data). "
            "For time series, consider AdaptiveConformalPredictor instead.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

        predictions = np.asarray(predictions)
        actuals = np.asarray(actuals)

        # Validate no NaN values
        if np.any(np.isnan(predictions)):
            raise ValueError(
                "predictions contains NaN values. Clean data before processing. "
                "Use np.nan_to_num() or dropna() to handle missing values."
            )
        if np.any(np.isnan(actuals)):
            raise ValueError(
                "actuals contains NaN values. Clean data before processing. "
                "Use np.nan_to_num() or dropna() to handle missing values."
            )

        if len(predictions) != len(actuals):
            raise ValueError(
                f"predictions ({len(predictions)}) and actuals ({len(actuals)}) "
                "must have same length"
            )

        if len(predictions) < 10:
            raise ValueError(f"Need at least 10 calibration samples, got {len(predictions)}")

        # Tiered sample size warnings [T2]
        # n>=10: allowed (minimum for quantile estimation)
        # n>=30: recommended (CLT threshold)
        # n>=50: reliable (stable quantile estimation)
        n_cal = len(predictions)
        if n_cal < 30:
            warnings.warn(
                f"Calibration set size n={n_cal} is below recommended minimum of 30. "
                f"Coverage guarantee holds but quantile estimation may be unstable. "
                f"n>=50 recommended for reliable inference. "
                f"See SPECIFICATION.md Section 5.2 for guidance.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
        elif n_cal < 50:
            warnings.warn(
                f"Calibration set size n={n_cal} is adequate but below optimal. "
                f"n>=50 recommended for stable quantile estimation.",
                UserWarning,
                stacklevel=find_stack_level(),
            )

        # Nonconformity scores: absolute residuals
        scores = np.abs(actuals - predictions)

        # Cutoff for the coverage guarantee: the k-th smallest score,
        # k = ceil((n+1)(1-alpha)). When k > n the cutoff is infinite.
        self.quantile_ = _split_conformal_quantile(scores, self.alpha)
        if np.isinf(self.quantile_):
            warnings.warn(
                f"Calibration set size n={n_cal} is too small for alpha={self.alpha}: "
                f"the conformal rank ceil((n+1)(1-alpha)) = "
                f"{_split_conformal_rank(n_cal, self.alpha)} exceeds n, so the prediction "
                f"intervals are unbounded (-inf, inf). A finite interval at this alpha "
                f"needs at least {_min_calibration_size(self.alpha)} calibration samples.",
                UserWarning,
                stacklevel=find_stack_level(),
            )

        return self

    def predict_interval(
        self,
        predictions: ArrayLike,
    ) -> PredictionInterval:
        """
        Construct prediction intervals.

        Parameters
        ----------
        predictions : np.ndarray
            Point predictions

        Returns
        -------
        PredictionInterval
            Prediction intervals with coverage guarantee

        Raises
        ------
        RuntimeError
            If predictor not calibrated
        """
        if self.quantile_ is None:
            raise RuntimeError("Predictor not calibrated. Call calibrate() first.")

        predictions = np.asarray(predictions)

        lower = predictions - self.quantile_
        upper = predictions + self.quantile_

        return PredictionInterval(
            point=predictions,
            lower=lower,
            upper=upper,
            confidence=1 - self.alpha,
            method="split_conformal",
        )


def _real_number(value: Any, name: str) -> float:
    """
    ``value`` as one finite float: a real number, or an array of shape () or (1,) that holds one.

    The value is converted to float64 as it stands, so an integer beyond 2**53 can lose its
    last digits.

    Parameters
    ----------
    value : Any
        A Python or NumPy real number, or an array that holds one
    name : str
        The argument's name, for the messages

    Returns
    -------
    float
        The number, as a Python float

    Raises
    ------
    TypeError
        If ``value`` is complex, a duration or a date.
    ValueError
        If ``value`` is not one number (an array of more or fewer, or of two or more
        dimensions, or a ragged sequence), or is NaN or an infinity.

    Examples
    --------
    >>> _real_number(np.float32(0.5), "actual"), _real_number([2], "actual")
    (0.5, 2.0)
    >>> _real_number([[1.0]], "actual")
    Traceback (most recent call last):
    ...
    ValueError: actual must be one number, got an array of shape (1, 1)
    """
    try:
        array = np.asarray(value)
    except ValueError as error:  # a ragged sequence
        raise ValueError(f"{name} must be one number, got {value!r}") from error
    if array.ndim > 1 or array.size != 1:
        raise ValueError(f"{name} must be one number, got an array of shape {array.shape}")
    return float(_real_vector(array.reshape(1), name)[0])


def _level(value: Any, name: str) -> float:
    """
    ``value`` as a Python float in (0, 1).

    Parameters
    ----------
    value : Any
        A real number: a Python or NumPy number, or a ``Fraction``; not a boolean, a
        duration or an array
    name : str
        The argument's name, for the messages

    Returns
    -------
    float
        ``value`` as a Python float

    Raises
    ------
    TypeError
        If ``value`` is not a real number, or is a boolean or a duration.
    ValueError
        If ``value``, as a float, is not in (0, 1), or is NaN.

    Examples
    --------
    >>> _level(np.float32(0.25), "alpha"), _level(Fraction(1, 8), "gamma")
    (0.25, 0.125)
    >>> _level(1, "alpha")
    Traceback (most recent call last):
    ...
    ValueError: alpha must be in (0, 1), got 1
    """
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    try:
        level = float(value)
    except OverflowError:  # an integer or a fraction beyond the largest float
        level = math.inf
    if not 0.0 < level < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {value!r}")
    return level


_LEAST_LEVEL_STEP = 2.0**-50
"""The least step of ``alpha_t``: below it, a step taken near ``alpha_t = 1`` could round away."""


def _window_size(window: object) -> int | None:
    """
    The number of errors a window keeps: None for every error (``"all"``), else a whole number.

    None keeps as many as ``initialize`` is given; the caller decides that case.

    Parameters
    ----------
    window : object
        None, ``"all"``, or a Python or NumPy integer from 1 to ``sys.maxsize``

    Returns
    -------
    int or None
        The size as a Python integer; None for None and for ``"all"``

    Raises
    ------
    ValueError
        If ``window`` is none of these (a boolean, a float and a duration included).

    Examples
    --------
    >>> _window_size(np.int64(7)), _window_size("all"), _window_size(None)
    (7, None, None)
    """
    if window is None or (isinstance(window, str) and window == "all"):
        return None
    if isinstance(window, (int, np.integer)) and not isinstance(
        window, (bool, np.bool_, np.timedelta64)
    ):
        size = operator.index(window)  # a Python integer: NumPy 1 compares uint64 as a float
        if 1 <= size <= sys.maxsize:
            return size
    raise ValueError(
        f"window must be None, 'all' or a positive integer of at most sys.maxsize; got {window!r}."
    )


class AdaptiveConformalPredictor:
    """
    Adaptive conformal inference for a stream of forecasts (Gibbs and Candès 2021).

    Each interval is the prediction plus or minus a quantile of recent absolute errors, taken
    at the level ``1 - alpha_t``. The working level ``alpha_t`` moves with the misses:

        alpha_{t+1} = alpha_t + gamma * (alpha - err_t),    alpha_1 = alpha,

    where ``err_t`` is 1 if the actual value fell outside the interval and 0 if inside (their
    equation 2). A miss lowers ``alpha_t``, which can widen the next interval; a hit raises it,
    which can narrow it. ``alpha_t`` has no units, so the same series in other units gives the
    same intervals in those units, up to rounding (see Notes). Whatever the data, the share of
    misses over ``T`` steps is within ``(max(alpha, 1 - alpha) + gamma) / (gamma * T)`` of
    ``alpha`` (their Proposition 4.1).

    [T1] Gibbs & Candès (2021), adaptive conformal inference under distribution shift

    Parameters
    ----------
    alpha : float, default=0.05
        Target miscoverage rate, in (0, 1).
    gamma : float, default=0.005
        Step of ``alpha_t``, in (0, 1). The paper's experiments take 0.005. A larger step
        follows a change faster, with intervals that vary more and are more often unbounded.
        ``gamma * min(alpha, 1 - alpha)`` must be at least ``2**-50``: a smaller step could
        round away.
    window : int, "all" or None, default=None
        How many of the most recent absolute errors the quantile is taken over. None: as many
        as ``initialize`` was given, as MAPIE keeps them and as the paper's experiments take
        them, so that the quantile also follows a change. An int from 1 to ``sys.maxsize``:
        that many. ``"all"``: every error so far, as conformalForecast does by default.
        Keyword-only; added in 2.6.0.

    Attributes
    ----------
    alpha : float
        Target miscoverage rate
    gamma : float
        Step of ``alpha_t``
    window : int, "all" or None
        As given
    alpha_history : list[float]
        ``alpha_t`` before each step: one after ``initialize``, one more per ``update``
    quantile_history : list[float]
        The half-width of the interval before each step, in the same order: ``inf`` where
        the interval is unbounded, ``-inf`` where it is empty. A record only: changing it
        changes no interval.

    Notes
    -----
    The quantile is split conformal's: the k-th smallest of the n absolute errors in the
    window, ``k = ceil((n + 1) * (1 - alpha_t))``, as ``SplitConformalPredictor`` takes it and
    as R's conformalForecast does. The paper's equation (1) takes ``ceil(n * (1 - alpha_t))``,
    at most one rank lower: the (n + 1) rank is this library's finite-sample correction, and
    the paper's guarantee holds for both. At the first step ``alpha_t = alpha``, so the first
    interval is split conformal's.

    - When ``k > n``, which includes every ``alpha_t <= 0``, the interval is unbounded,
      ``(-inf, inf)``, and the step cannot be a miss: ``k > n`` where ``alpha_t < 1 / (n + 1)``.
      The paper's method has such steps, more of them the larger ``gamma`` and the smaller the
      window. From ``alpha_t = alpha = 0.1`` with 200 errors in the window, 22 misses in a row
      make the interval unbounded at ``gamma = 0.005``, 6 at 0.02 and 3 at 0.05. In the
      evidence for #55 (``docs/audits/evidence_2.6.0/aci/units.py``: windows of 200 errors,
      alpha = 0.1, the variance of the errors rising ninefold), none of the intervals in the
      first 100 steps after the rise is unbounded at ``gamma = 0.005``, and 26.7% at
      ``gamma = 0.05``. A window shorter than ``(1 - alpha) / alpha`` errors gives an
      unbounded interval from the start.
    - When ``alpha_t >= 1`` the interval is empty: ``predict_interval`` returns
      ``(inf, -inf)``, whose lower bound is above its upper, so that no value lies in it, and
      ``update`` counts the step as a miss. ``quantile_history`` records ``-inf``, the
      paper's quantile at a level of 0 or below.

    A step is a miss when the actual value lies outside the interval ``predict_interval``
    returns for the step's prediction, its bounds included in the interval. The errors and the
    bounds are rounded to float64, so a value on a bound in one unit can fall outside it in
    another: the same series in units that differ by a power of two gives the same path,
    exactly, and in other units the same path except where such a value parts them. Every
    value is converted to float64 first, so integers beyond 2**53 lose their last digits.

    ``alpha_t`` stays within ``[-gamma, 1 + gamma]`` (their Lemma 4.1).

    Each update adds the new error to a sorted list of the window's errors and takes out the
    oldest, which costs ``O(log n)`` comparisons and a move of up to ``n`` references, ``n``
    the size of the window. With ``window="all"`` the window grows with the stream.

    Until 2.6.0 this class added ``gamma * (err_t - alpha)`` to the cutoff itself, so that
    ``gamma`` was in the units of ``y`` and the coverage after a change depended on them (#55).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> initial_preds = rng.standard_normal(100)
    >>> initial_actuals = initial_preds + rng.standard_normal(100) * 0.5
    >>> acp = AdaptiveConformalPredictor(alpha=0.10)
    >>> _ = acp.initialize(predictions=initial_preds, actuals=initial_actuals)
    >>>
    >>> # Online updates over a stream of (prediction, actual) pairs
    >>> stream_preds = rng.standard_normal(20)
    >>> stream_actuals = stream_preds + rng.standard_normal(20) * 0.5
    >>> for pred, actual in zip(stream_preds, stream_actuals):
    ...     lower, upper = acp.predict_interval(pred)
    ...     _ = acp.update(prediction=pred, actual=actual)
    >>> bool(len(acp.quantile_history) == 21)  # 1 initial + 20 updates
    True
    >>>
    >>> # The same errors in other units give the same intervals in those units
    >>> scaled = AdaptiveConformalPredictor(alpha=0.10)
    >>> _ = scaled.initialize(
    ...     predictions=1024 * initial_preds, actuals=1024 * initial_actuals
    ... )
    >>> for pred, actual in zip(stream_preds, stream_actuals):
    ...     _ = scaled.update(prediction=1024 * pred, actual=1024 * actual)
    >>> scaled.quantile_history == [1024 * q for q in acp.quantile_history]
    True

    References
    ----------
    Gibbs, I. & Candès, E.J. (2021). Adaptive conformal inference under distribution
    shift. NeurIPS 34. arXiv:2106.00170.

    See Also
    --------
    SplitConformalPredictor : Static conformal for i.i.d. data.
    BootstrapUncertainty : Alternative bootstrap-based intervals.
    """

    @keyword_only_after(0)
    def __init__(
        self,
        alpha: float = 0.05,
        gamma: float = 0.005,
        *,
        window: int | Literal["all"] | None = None,
    ) -> None:
        """
        Initialize adaptive conformal predictor.

        Parameters
        ----------
        alpha : float
            Target miscoverage rate
        gamma : float
            Step of ``alpha_t``
        window : int, "all" or None
            How many of the most recent absolute errors the quantile is taken over

        Raises
        ------
        TypeError
            If alpha or gamma is not a real number, or is a boolean or a duration
        ValueError
            If alpha or gamma is not in (0, 1), if ``gamma * min(alpha, 1 - alpha)`` is
            below ``2**-50``, or if window is not None, "all" or a positive integer of at
            most ``sys.maxsize``
        """
        alpha = _level(alpha, "alpha")
        gamma = _level(gamma, "gamma")
        if gamma * min(alpha, 1.0 - alpha) < _LEAST_LEVEL_STEP:
            raise ValueError(
                f"gamma={gamma!r} is too small for alpha={alpha!r}: alpha_t moves by "
                f"gamma * alpha after a hit and by gamma * (1 - alpha) after a miss, and a "
                f"step below 2**-50 could round away."
            )
        _window_size(window)

        self.alpha = alpha
        self.gamma = gamma
        self.window = window
        self.alpha_history: list[float] = []
        self.quantile_history: list[float] = []
        self._errors: deque[float] | None = None  # the window's absolute errors, oldest first
        self._sorted_errors: list[float] = []  # the same errors, in increasing order
        self._alpha_t: float | None = None
        self._half_width_now: float | None = None  # of the next interval

    @staticmethod
    def _half_width(sorted_errors: list[float], alpha_t: float) -> float:
        """
        The half-width at level ``alpha_t``: ``-inf`` at or above 1, ``inf`` at or below 0.

        Between, the split conformal cutoff of the errors; see the class Notes.

        Parameters
        ----------
        sorted_errors : list[float]
            The absolute errors in the window, in increasing order
        alpha_t : float
            The working level

        Returns
        -------
        float
            The k-th smallest error, ``inf`` where the rank k exceeds their number, and
            ``-inf`` (an empty interval) where ``alpha_t >= 1``

        Examples
        --------
        >>> half_width = AdaptiveConformalPredictor._half_width
        >>> errors = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        >>> half_width(errors, 0.2), half_width(errors, 0.05)  # ranks 8, and 10 > 9
        (8.0, inf)
        >>> half_width(errors, 1.0), half_width(errors, -0.001)  # empty, unbounded
        (-inf, inf)
        """
        if alpha_t >= 1:
            return -math.inf
        if alpha_t <= 0:
            return math.inf
        n = len(sorted_errors)
        k = _split_conformal_rank(n, alpha_t)
        return math.inf if k > n else sorted_errors[k - 1]

    @staticmethod
    def _bounds(prediction: float, half_width: float) -> tuple[float, float]:
        """
        The interval around ``prediction``: ``(inf, -inf)``, empty, when the half-width is -inf.

        Examples
        --------
        >>> bounds = AdaptiveConformalPredictor._bounds
        >>> bounds(1.0, 2.0), bounds(1.0, float("inf")), bounds(1.0, float("-inf"))
        ((-1.0, 3.0), (-inf, inf), (inf, -inf))
        """
        return prediction - half_width, prediction + half_width

    @renamed_keywords(initial_predictions="predictions", initial_actuals="actuals")
    @keyword_only_after(0)
    def initialize(
        self,
        predictions: ArrayLike,
        actuals: ArrayLike,
    ) -> AdaptiveConformalPredictor:
        """
        Initialize with calibration data, and set ``alpha_t`` to ``alpha``.

        The window keeps the last ``window`` absolute errors where ``window`` is an int
        smaller than their number, and later errors join it up to that number. A call starts
        the stream again; if it raises, or its warning is made an error, the predictor is
        left as it was.

        Parameters
        ----------
        predictions : array-like
            Initial predictions, one-dimensional
        actuals : array-like
            Initial actuals, of the same length

        Returns
        -------
        AdaptiveConformalPredictor
            Initialized predictor (self)

        Raises
        ------
        TypeError
            If either holds complex numbers, durations or dates
        ValueError
            If the two are empty, of different lengths, or not one-dimensional; if either
            holds NaN or an infinity; or if an error ``actual - prediction`` overflows

        Warns
        -----
        UserWarning
            When the first interval is unbounded: fewer than ``(1 - alpha) / alpha`` errors in
            the window, as split conformal's cutoff is then infinite.
        """
        predictions = _real_vector(predictions, "predictions")
        actuals = _real_vector(actuals, "actuals")
        if len(predictions) != len(actuals):
            raise ValueError(
                f"predictions and actuals have different lengths: "
                f"{len(predictions)} and {len(actuals)}"
            )
        if len(predictions) == 0:
            raise ValueError("Cannot initialize with empty data")
        with np.errstate(over="ignore"):
            scores = np.abs(actuals - predictions)
        if not np.all(np.isfinite(scores)):
            i = int(np.argmin(np.isfinite(scores)))
            raise ValueError(
                f"actuals[{i}] - predictions[{i}] = {float(actuals[i])!r} - "
                f"{float(predictions[i])!r} overflows: the error is beyond the largest float."
            )

        size = _window_size(self.window)
        if self.window is None:
            size = len(scores)
        errors = deque(scores.tolist(), maxlen=size)
        sorted_errors = sorted(errors)
        alpha_t = self.alpha
        half_width = self._half_width(sorted_errors, alpha_t)
        if math.isinf(half_width):
            n = len(errors)
            kept = f" (the last {n} of {len(scores)}, as window={self.window!r})"
            warnings.warn(
                f"With {n} absolute errors{kept if n < len(scores) else ''} and "
                f"alpha={self.alpha}, the rank ceil((n+1)(1-alpha)) = "
                f"{_split_conformal_rank(n, self.alpha)} exceeds n, so the first interval is "
                f"unbounded (-inf, inf), and so is each later one until alpha_t or the number "
                f"of errors in the window has grown enough. A finite first interval needs at "
                f"least {_min_calibration_size(self.alpha)} errors in the window.",
                UserWarning,
                stacklevel=find_stack_level(),
            )

        self._errors = errors
        self._sorted_errors = sorted_errors
        self._alpha_t = alpha_t
        self._half_width_now = half_width
        self.alpha_history = [alpha_t]
        self.quantile_history = [half_width]
        return self

    @keyword_only_after(0)
    def update(
        self,
        prediction: float | ArrayLike,
        actual: float | ArrayLike,
    ) -> float:
        """
        Record one step: count a miss, move ``alpha_t``, and add the absolute error.

        The step is a miss when ``actual`` lies outside ``predict_interval(prediction)``, its
        bounds included in the interval. If the call raises, the predictor is left as it was.

        Parameters
        ----------
        prediction : float
            The prediction the last interval was built around: a real number, or an array
            that holds one
        actual : float
            Actual value, likewise

        Returns
        -------
        float
            The half-width of the next interval: ``inf`` where it is unbounded, ``-inf``
            where it is empty

        Raises
        ------
        RuntimeError
            If predictor not initialized
        TypeError
            If prediction or actual is complex, a duration or a date
        ValueError
            If prediction or actual is not one number, is NaN or infinite, or if
            ``actual - prediction`` overflows
        """
        if self._errors is None or self._alpha_t is None or self._half_width_now is None:
            raise RuntimeError("Predictor not initialized. Call initialize() first.")
        prediction = _real_number(prediction, "prediction")
        actual = _real_number(actual, "actual")
        error = abs(actual - prediction)
        if not math.isfinite(error):
            raise ValueError(
                f"actual - prediction = {actual!r} - {prediction!r} overflows: the error is "
                f"beyond the largest float."
            )

        lower, upper = self._bounds(prediction, self._half_width_now)
        missed = not (lower <= actual <= upper)
        alpha_t = self._alpha_t + self.gamma * (self.alpha - float(missed))
        # Nothing below raises: every check is above.
        if len(self._errors) == self._errors.maxlen:
            oldest = self._errors[0]
            del self._sorted_errors[bisect.bisect_left(self._sorted_errors, oldest)]
        self._errors.append(error)
        bisect.insort(self._sorted_errors, error)
        half_width = self._half_width(self._sorted_errors, alpha_t)
        self._alpha_t = alpha_t
        self._half_width_now = half_width
        self.alpha_history.append(alpha_t)
        self.quantile_history.append(half_width)

        return half_width

    def predict_interval(
        self,
        prediction: float | ArrayLike,
    ) -> tuple[float, float]:
        """
        Construct prediction interval for single prediction.

        Parameters
        ----------
        prediction : float
            Point prediction: a real number, or an array that holds one

        Returns
        -------
        tuple[float, float]
            (lower, upper) bounds: ``(-inf, inf)`` when the interval is unbounded, and
            ``(inf, -inf)`` when it is empty, so that no value lies in it

        Raises
        ------
        RuntimeError
            If predictor not initialized
        TypeError
            If prediction is complex, a duration or a date
        ValueError
            If prediction is not one number, or is NaN or infinite
        """
        if self._half_width_now is None:
            raise RuntimeError("Predictor not initialized. Call initialize() first.")
        prediction = _real_number(prediction, "prediction")

        return self._bounds(prediction, self._half_width_now)

    @property
    def current_quantile(self) -> float | None:
        """
        The half-width of the next interval, or None before ``initialize``.

        ``inf`` where the interval is unbounded, ``-inf`` where it is empty.
        """
        return self._half_width_now

    @property
    def current_alpha(self) -> float | None:
        """``alpha_t`` for the next interval, or None before ``initialize``."""
        return self._alpha_t


class BellmanConformalPredictor:
    """
    Bellman Conformal Inference for optimal adaptive prediction intervals.

    Uses dynamic programming to solve the Bellman equation for optimal
    quantile selection, preventing interval explosion during distribution
    shifts while minimizing expected interval width.

    [T1] Yang, Candès & Lei (2024) - Bellman Conformal Inference

    Key Advantages Over AdaptiveConformalPredictor
    -----------------------------------------------
    1. **Proactive**: Uses multi-step forecast information, not just past
    2. **Optimal**: Minimizes expected width subject to coverage constraint
    3. **Bounded**: Prevents intervals from growing unboundedly
    4. **Horizon-aware**: Explicitly models forecast horizon uncertainty

    Parameters
    ----------
    alpha : float, default=0.05
        Target miscoverage rate.
    horizon : int, default=5
        Number of steps to look ahead in DP optimization.
    n_grid : int, default=50
        Grid size for quantile discretization (finer = more accurate, slower).
    gamma : float, default=0.1
        Learning rate for quantile updates.
    lambda_reg : float, default=0.01
        Regularization to penalize extreme quantile values.

    Attributes
    ----------
    alpha : float
        Target miscoverage rate.
    horizon : int
        Lookahead horizon for DP.
    quantile_history : list[float]
        History of optimal quantiles.
    value_function : np.ndarray or None
        Computed DP value function.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> cal_preds = rng.standard_normal(100)
    >>> cal_actuals = cal_preds + rng.standard_normal(100) * 0.5
    >>> test_preds = rng.standard_normal(50)
    >>> bcp = BellmanConformalPredictor(alpha=0.10, horizon=10)
    >>> _ = bcp.initialize(predictions=cal_preds, actuals=cal_actuals)
    >>>
    >>> # Get optimal quantile sequence for test predictions
    >>> quantiles = bcp.solve_optimal_sequence(test_preds, n_steps=20)
    >>> bool(len(quantiles) == 20)
    True
    >>>
    >>> # Or use online mode over a stream of (prediction, actual) pairs
    >>> for pred, actual in zip(test_preds[:5], cal_actuals[:5]):
    ...     lower, upper = bcp.predict_interval(pred)
    ...     _ = bcp.update(prediction=pred, actual=actual)

    References
    ----------
    Yang, Z., Candès, E.J. & Lei, L. (2024). "Bellman Conformal Inference:
    Calibrating Prediction Intervals For Time Series." arXiv:2402.05203 (v2;
    v3 of 2026 adds a fourth author).

    See Also
    --------
    AdaptiveConformalPredictor : Simpler gradient-based adaptation.
    SplitConformalPredictor : Static conformal for i.i.d. data.

    Notes
    -----
    The Bellman equation solved is:

        V(q_t) = min_{q_{t+1}} { E[width(q_{t+1})] + V(q_{t+1}) }
                 s.t. E[coverage(q_{t+1})] >= 1 - alpha

    This is discretized over a grid of quantile values and solved via
    backward induction.

    .. versionadded:: 1.2.0
    """

    @keyword_only_after(0)
    def __init__(
        self,
        alpha: float = 0.05,
        horizon: int = 5,
        n_grid: int = 50,
        gamma: float = 0.1,
        lambda_reg: float = 0.01,
    ):
        """
        Initialize Bellman conformal predictor.

        Parameters
        ----------
        alpha : float
            Target miscoverage rate.
        horizon : int
            Number of steps to look ahead.
        n_grid : int
            Grid size for quantile discretization.
        gamma : float
            Learning rate for quantile updates.
        lambda_reg : float
            Regularization strength.

        Raises
        ------
        ValueError
            If parameters are out of valid ranges.
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if n_grid < 10:
            raise ValueError(f"n_grid must be >= 10, got {n_grid}")
        if not 0 < gamma < 1:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        if lambda_reg < 0:
            raise ValueError(f"lambda_reg must be >= 0, got {lambda_reg}")

        self.alpha = alpha
        self.horizon = horizon
        self.n_grid = n_grid
        self.gamma = gamma
        self.lambda_reg = lambda_reg

        # State
        self._current_quantile: float | None = None
        self.quantile_history: list[float] = []
        self.value_function: np.ndarray | None = None
        self._residual_distribution: np.ndarray | None = None
        self._quantile_grid: np.ndarray | None = None

    @keyword_only_after(0)
    def initialize(
        self,
        predictions: ArrayLike,
        actuals: ArrayLike,
    ) -> BellmanConformalPredictor:
        """
        Initialize with calibration data and solve initial DP.

        Parameters
        ----------
        predictions : np.ndarray
            Calibration predictions.
        actuals : np.ndarray
            Calibration actuals.

        Returns
        -------
        BellmanConformalPredictor
            Initialized predictor (self).

        Raises
        ------
        ValueError
            If calibration data is insufficient.
        """
        predictions = np.asarray(predictions)
        actuals = np.asarray(actuals)

        if len(predictions) < 10:
            raise ValueError(f"Need at least 10 calibration samples, got {len(predictions)}")

        # Compute residual distribution (nonconformity scores)
        residuals = np.abs(actuals - predictions)
        self._residual_distribution = np.sort(residuals)

        # Build quantile grid from residuals
        q_min = float(np.percentile(residuals, 5))
        q_max = float(np.percentile(residuals, 99))
        # Ensure non-negative and reasonable range
        q_min = max(0.0, q_min * 0.5)
        q_max = max(q_max * 2.0, float(np.std(residuals)) * 5)

        self._quantile_grid = np.linspace(q_min, q_max, self.n_grid)

        # Solve initial Bellman recursion
        self._solve_bellman()

        # Initialize current quantile using split conformal formula
        n = len(residuals)
        q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        q_level = min(q_level, 1.0)
        self._current_quantile = float(np.quantile(residuals, q_level, method="higher"))
        self.quantile_history = [self._current_quantile]

        return self

    def _solve_bellman(self) -> None:
        """
        Solve Bellman equation via backward induction.

        Computes optimal value function V(q) for each quantile in the grid.
        The value function represents the minimum expected future cost
        (interval width) starting from quantile q.
        """
        if self._quantile_grid is None or self._residual_distribution is None:
            raise RuntimeError("Must initialize before solving Bellman equation.")

        n_grid = len(self._quantile_grid)
        residuals = self._residual_distribution

        # Value function: V[h, i] = value at horizon h, quantile index i
        # Backward induction from horizon to 0
        V = np.zeros((self.horizon + 1, n_grid))

        # Terminal cost: zero at end
        V[self.horizon, :] = 0.0

        # Expected coverage probability for each quantile
        # P(|residual| <= q) estimated from calibration distribution
        def coverage_prob(q: float) -> float:
            """Estimate P(residual <= q) from calibration distribution."""
            return float(np.mean(residuals <= q))

        # Expected width cost (just 2*q for symmetric intervals)
        def width_cost(q: float) -> float:
            """Cost of interval width."""
            return 2.0 * q

        # Backward induction
        for h in range(self.horizon - 1, -1, -1):
            for i, q_current in enumerate(self._quantile_grid):
                # Find optimal next quantile
                best_value = float("inf")

                for j, q_next in enumerate(self._quantile_grid):
                    # Check coverage constraint
                    cov = coverage_prob(q_next)
                    if cov < 1 - self.alpha - 0.01:  # Small slack for numerical stability
                        continue  # Skip infeasible actions

                    # Compute cost
                    immediate_cost = width_cost(q_next)

                    # Regularization: penalize large changes
                    transition_cost = self.lambda_reg * (q_next - q_current) ** 2

                    # Total cost
                    total = immediate_cost + transition_cost + V[h + 1, j]

                    if total < best_value:
                        best_value = total

                # If no feasible action, use highest coverage quantile
                if best_value == float("inf"):
                    best_value = width_cost(float(self._quantile_grid[-1])) + V[h + 1, -1]

                V[h, i] = best_value

        self.value_function = V

    def _get_optimal_quantile(self, current_q: float) -> float:
        """
        Get optimal next quantile given current quantile.

        Parameters
        ----------
        current_q : float
            Current quantile value.

        Returns
        -------
        float
            Optimal next quantile.
        """
        if self._quantile_grid is None or self.value_function is None:
            raise RuntimeError("Must initialize before getting optimal quantile.")

        if self._residual_distribution is None:
            raise RuntimeError("Must initialize before getting optimal quantile.")

        residuals = self._residual_distribution

        # Find closest index in grid
        i_current = int(np.argmin(np.abs(self._quantile_grid - current_q)))

        # Find optimal next quantile (greedy from value function at h=0)
        best_j = i_current  # Default to staying
        best_value = float("inf")

        for j, q_next in enumerate(self._quantile_grid):
            # Check coverage constraint
            cov = float(np.mean(residuals <= q_next))
            if cov < 1 - self.alpha - 0.01:
                continue

            # Cost
            immediate = 2.0 * q_next
            transition = self.lambda_reg * (q_next - current_q) ** 2

            # Use value function from horizon 1
            future = float(self.value_function[1, j]) if self.horizon >= 1 else 0.0

            total = immediate + transition + future

            if total < best_value:
                best_value = total
                best_j = j

        return float(self._quantile_grid[best_j])

    @keyword_only_after(0)
    def update(
        self,
        prediction: float,
        actual: float,
    ) -> float:
        """
        Update quantile based on coverage feedback using Bellman-optimal policy.

        Parameters
        ----------
        prediction : float
            Latest prediction.
        actual : float
            Actual value.

        Returns
        -------
        float
            Updated quantile.

        Raises
        ------
        RuntimeError
            If predictor not initialized.
        """
        if self._current_quantile is None:
            raise RuntimeError("Predictor not initialized. Call initialize() first.")

        # Check coverage
        error = abs(actual - prediction)
        covered = error <= self._current_quantile

        # Get Bellman-optimal quantile
        optimal_q = self._get_optimal_quantile(self._current_quantile)

        # Blend with adaptive update for responsiveness
        # If not covered, move toward optimal but also increase
        if covered:
            # Covered: move toward optimal (which may be tighter)
            adaptive_update = -self.gamma * self.alpha
        else:
            # Not covered: move toward optimal but also widen
            adaptive_update = self.gamma * (1 - self.alpha)

        # Blend: 50% Bellman optimal, 50% adaptive
        bellman_component = 0.5 * (optimal_q - self._current_quantile)
        adaptive_component = 0.5 * adaptive_update

        self._current_quantile = max(
            0.0, self._current_quantile + bellman_component + adaptive_component
        )
        self.quantile_history.append(self._current_quantile)

        # Periodically update residual distribution for online learning
        if len(self.quantile_history) % 50 == 0 and self._residual_distribution is not None:
            # Add new residual to distribution (with forgetting)
            new_residuals = np.append(self._residual_distribution[-100:], error)
            self._residual_distribution = np.sort(new_residuals)

        return self._current_quantile

    def predict_interval(
        self,
        prediction: float,
    ) -> tuple[float, float]:
        """
        Construct prediction interval using current optimal quantile.

        Parameters
        ----------
        prediction : float
            Point prediction.

        Returns
        -------
        tuple[float, float]
            (lower, upper) bounds.

        Raises
        ------
        RuntimeError
            If predictor not initialized.
        """
        if self._current_quantile is None:
            raise RuntimeError("Predictor not initialized. Call initialize() first.")

        lower = prediction - self._current_quantile
        upper = prediction + self._current_quantile

        return lower, upper

    @keyword_only_after(1)
    def solve_optimal_sequence(
        self,
        predictions: ArrayLike,
        n_steps: int | None = None,
    ) -> np.ndarray:
        """
        Solve for optimal quantile sequence for given predictions.

        Uses forward simulation with Bellman-optimal policy to compute
        the sequence of quantiles that minimizes expected width while
        maintaining coverage.

        Parameters
        ----------
        predictions : np.ndarray
            Future predictions to construct intervals for.
        n_steps : int, optional
            Number of steps to optimize. If None, uses len(predictions).

        Returns
        -------
        np.ndarray
            Optimal quantile sequence.

        Raises
        ------
        RuntimeError
            If predictor not initialized.

        Notes
        -----
        This is useful for batch interval construction where you have
        access to all future predictions upfront.
        """
        if self._current_quantile is None:
            raise RuntimeError("Predictor not initialized. Call initialize() first.")

        predictions = np.asarray(predictions)
        if n_steps is None:
            n_steps = len(predictions)
        n_steps = min(n_steps, len(predictions))

        # Forward simulation with optimal policy
        quantiles = np.zeros(n_steps)
        q = self._current_quantile

        for t in range(n_steps):
            q = self._get_optimal_quantile(q)
            quantiles[t] = q

        return cast(np.ndarray, quantiles)

    def predict_intervals_batch(
        self,
        predictions: ArrayLike,
    ) -> PredictionInterval:
        """
        Construct prediction intervals for a batch of predictions.

        Uses solve_optimal_sequence to get optimal quantiles, then
        constructs intervals.

        Parameters
        ----------
        predictions : np.ndarray
            Batch of predictions.

        Returns
        -------
        PredictionInterval
            Prediction intervals with optimal widths.
        """
        predictions = np.asarray(predictions)
        quantiles = self.solve_optimal_sequence(predictions)

        lower = predictions - quantiles
        upper = predictions + quantiles

        return PredictionInterval(
            point=predictions,
            lower=lower,
            upper=upper,
            confidence=1 - self.alpha,
            method="bellman_conformal",
        )

    @property
    def current_quantile(self) -> float | None:
        """Return current adaptive quantile."""
        return self._current_quantile


class BootstrapUncertainty:
    """
    Prediction intervals from the ranks of signed calibration residuals.

    The bounds are order statistics of the calibration residuals
    ``actual - prediction``, chosen so that a new exchangeable residual falls
    between them with probability at least ``k / (n + 1) >= 1 - alpha``, where
    ``k = ceil((n + 1) * (1 - alpha))``: the finite-sample guarantee of split
    conformal prediction, with bounds that follow the residuals' asymmetry. The
    probability is exactly ``k / (n + 1)`` when residuals cannot tie.

    [T1] Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018), the split
    conformal guarantee; Vovk, Gammerman & Shafer (2005).

    Parameters
    ----------
    n_bootstrap : int, optional
        Deprecated since 2.6.0, and without effect: no residuals are drawn.
        Passing it, even as ``None``, issues a ``FutureWarning``; it will be removed
        in 3.0.0. A value below 1 still raises ``ValueError``.
    alpha : float, default=0.05
        Miscoverage rate
    random_state : int, optional
        Deprecated since 2.6.0, and without effect: the intervals involve no
        randomness. Passing it, even as ``None``, issues a ``FutureWarning``; it
        will be removed in 3.0.0.

    Notes
    -----
    With ``n`` residuals sorted, ``r_(1) <= ... <= r_(n)``, the interval
    ``[r_(a), r_(b)]`` covers a new exchangeable residual with probability at
    least ``(b - a) / (n + 1)``. The ``n + 1 - k`` ranks left out are split
    between the tails, the lower tail taking the smaller half:
    ``a = (n + 1 - k) // 2`` and ``b = a + k``. With 100 residuals and
    ``alpha=0.05``, ``k = 96`` and the bounds are the 2nd and 98th smallest
    residuals, which cover 96 / 101 = 95.05%. When ``a`` is 0 the lower bound
    is ``-inf``, and when ``b`` is ``n + 1`` the upper bound is ``inf``. Both
    bounds are finite from ``n >= 2 / alpha - 1`` (39 residuals at
    ``alpha=0.05``); from ``1 / alpha - 1`` (19) up to that, the lower bound
    alone is infinite, and below it both are. ``fit`` issues a ``UserWarning``
    when a bound is infinite.

    The guarantee needs exchangeable residuals, which the forecast errors of a
    time series in general are not: errors that drift or cluster break it.
    ``AdaptiveConformalPredictor`` adjusts its cutoff to the coverage it
    observes and needs no exchangeability for its long-run coverage;
    ``walk_forward_conformal`` recalibrates as time passes but keeps the
    assumption.

    .. versionchanged:: 2.6.0
       The bounds were the ``alpha / 2`` and ``1 - alpha / 2`` percentiles of
       residuals drawn with replacement, ``n_bootstrap`` draws per prediction.
       With 100 calibration residuals and 100 test points, i.i.d. N(0, 1), and
       a 95% target, they covered 94.14% at the default of 10,000 draws and
       92.45% at 100 (2,000 replications): the draws approach the plain
       percentiles of the residuals, which carry no finite-sample correction.
       The ranks cover 95.05% on that design (#129). The class keeps its name
       and ``PredictionInterval.method`` stays ``"bootstrap"``; ``n_bootstrap``
       and ``random_state`` are stored as ``None`` when not given (they defaulted
       to 10,000 and 42).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> cal_preds = rng.standard_normal(100)
    >>> cal_actuals = cal_preds + rng.standard_normal(100) * 0.5
    >>> boot = BootstrapUncertainty(alpha=0.10).fit(predictions=cal_preds, actuals=cal_actuals)
    >>> interval = boot.predict_interval(np.array([0.0, 1.0]))
    >>> residuals = np.sort(cal_actuals - cal_preds)
    >>> bool(interval.lower[0] == residuals[4] and interval.upper[0] == residuals[95])
    True
    >>> bool(np.allclose(interval.upper - interval.lower, residuals[95] - residuals[4]))
    True
    """

    @keyword_only_after(0)
    def __init__(
        self,
        n_bootstrap: int | None = DEPRECATED,
        alpha: float = 0.05,
        random_state: int | None = DEPRECATED,
    ):
        """
        Initialize the estimator.

        Parameters
        ----------
        n_bootstrap : int, optional
            Deprecated, without effect; see the class docstring
        alpha : float
            Miscoverage rate
        random_state : int, optional
            Deprecated, without effect; see the class docstring
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        given_draws = n_bootstrap is not DEPRECATED
        if given_draws and n_bootstrap is not None and n_bootstrap < 1:
            raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")
        if given_draws:
            warnings.warn(
                "n_bootstrap has no effect since temporalcv 2.6.0: the bounds are ranks of "
                "the calibration residuals, and no residuals are drawn (#129). It will be "
                "removed in temporalcv 3.0.0.",
                FutureWarning,
                stacklevel=find_stack_level(),
            )
        if random_state is not DEPRECATED:
            warnings.warn(
                "random_state has no effect since temporalcv 2.6.0: the bounds are ranks of "
                "the calibration residuals, which involve no randomness (#129). It will be "
                "removed in temporalcv 3.0.0.",
                FutureWarning,
                stacklevel=find_stack_level(),
            )

        self.n_bootstrap = n_bootstrap if given_draws else None
        self.alpha = alpha
        self.random_state = None if random_state is DEPRECATED else random_state
        self.residuals_: np.ndarray | None = None

    @keyword_only_after(0)
    def fit(
        self,
        predictions: ArrayLike,
        actuals: ArrayLike,
    ) -> BootstrapUncertainty:
        """
        Store the calibration residuals ``actuals - predictions``.

        Parameters
        ----------
        predictions : np.ndarray
            Predictions
        actuals : np.ndarray
            Actuals

        Returns
        -------
        BootstrapUncertainty
            Fitted estimator (self)

        Raises
        ------
        TypeError
            If an array holds complex numbers, durations or dates.
        ValueError
            If the arrays are not one-dimensional, have different lengths or are
            empty, if a value is NaN or infinite, or if a residual overflows.

        Warns
        -----
        UserWarning
            If fewer than ``2 / alpha - 1`` residuals leave a bound infinite. The
            estimator is fitted only after the warning, so a warning turned into an
            error leaves it as it was.
        """
        predictions = _real_vector(predictions, "predictions")
        actuals = _real_vector(actuals, "actuals")
        if len(predictions) != len(actuals):
            raise ValueError(
                f"predictions ({len(predictions)}) and actuals ({len(actuals)}) "
                "must have same length"
            )
        if len(predictions) == 0:
            raise ValueError("fit needs at least one calibration residual, got none")
        with np.errstate(over="ignore"):
            residuals = actuals - predictions
        if not np.all(np.isfinite(residuals)):
            raise ValueError(
                "actuals - predictions overflows float64; rescale the data before fitting"
            )

        n_cal = len(residuals)
        lower_rank, upper_rank = _signed_conformal_ranks(n_cal, self.alpha)
        if lower_rank == 0:  # the upper tail never has fewer ranks than the lower one
            unbounded = (
                "both bounds are infinite" if upper_rank == n_cal + 1 else "the lower bound is -inf"
            )
            warnings.warn(
                f"{n_cal} calibration residuals are too few for alpha={self.alpha}: "
                f"{unbounded}. Both bounds are finite from "
                f"{_min_signed_calibration_size(self.alpha)} residuals.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
        self.residuals_ = residuals
        return self

    def predict_interval(
        self,
        predictions: ArrayLike,
    ) -> PredictionInterval:
        """
        Construct prediction intervals from the calibration residuals.

        Parameters
        ----------
        predictions : np.ndarray
            Point predictions, one-dimensional and finite

        Returns
        -------
        PredictionInterval
            ``predictions`` plus the residuals of ranks ``a`` and ``b``; see the
            class Notes

        Raises
        ------
        RuntimeError
            If the estimator is not fitted.
        TypeError
            If ``predictions`` holds complex numbers, durations or dates.
        ValueError
            If ``predictions`` is not one-dimensional, or holds NaN or an infinity.
        """
        if self.residuals_ is None:
            raise RuntimeError("Estimator not fitted. Call fit() first.")

        predictions = _real_vector(predictions, "predictions")
        n_cal = len(self.residuals_)
        lower_rank, upper_rank = _signed_conformal_ranks(n_cal, self.alpha)
        # Two order statistics need a partition, not a sort.
        finite = [rank - 1 for rank in (lower_rank, upper_rank) if 1 <= rank <= n_cal]
        ordered = np.partition(self.residuals_, finite) if finite else self.residuals_
        lower_offset = -np.inf if lower_rank == 0 else float(ordered[lower_rank - 1])
        upper_offset = np.inf if upper_rank == n_cal + 1 else float(ordered[upper_rank - 1])

        return PredictionInterval(
            point=predictions,
            lower=predictions + lower_offset,
            upper=predictions + upper_offset,
            confidence=1 - self.alpha,
            method="bootstrap",
        )


@keyword_only_after(0)
def evaluate_interval_quality(
    intervals: PredictionInterval,
    actuals: ArrayLike,
) -> dict[str, object]:
    """
    Evaluate prediction interval quality.

    Parameters
    ----------
    intervals : PredictionInterval
        Prediction intervals
    actuals : np.ndarray
        Actual values

    Returns
    -------
    dict
        Quality metrics:
        - coverage: empirical coverage
        - target_coverage: nominal coverage (1 - alpha)
        - coverage_gap: coverage - target
        - mean_width: average interval width
        - interval_score: proper scoring rule (lower is better)
        - conditional_gap: difference in coverage by prediction magnitude

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> cal_preds = rng.standard_normal(100)
    >>> cal_actuals = cal_preds + rng.standard_normal(100) * 0.5
    >>> test_preds = rng.standard_normal(50)
    >>> test_actuals = test_preds + rng.standard_normal(50) * 0.5
    >>> scp = SplitConformalPredictor(alpha=0.05)
    >>> _ = scp.calibrate(predictions=cal_preds, actuals=cal_actuals)
    >>> intervals = scp.predict_interval(test_preds)
    >>> quality = evaluate_interval_quality(intervals=intervals, actuals=test_actuals)
    >>> bool(0.0 <= quality["coverage"] <= 1.0)
    True
    >>> "coverage_gap" in quality
    True

    See Also
    --------
    PredictionInterval.coverage : Simple coverage computation.
    walk_forward_conformal : Integrated calibration and evaluation.
    """
    actuals = np.asarray(actuals)

    coverage = intervals.coverage(actuals)
    mean_width = intervals.mean_width
    target_coverage = intervals.confidence

    # Coverage deviation
    coverage_gap = coverage - target_coverage

    # Conditional coverage: check if coverage varies with prediction magnitude
    n = len(actuals)
    if n >= 20:
        # Split into low/high prediction magnitude
        median_pred: float = float(np.median(np.abs(intervals.point)))
        low_mask = np.abs(intervals.point) < median_pred
        high_mask = ~low_mask

        def _cond_coverage(mask: np.ndarray) -> float:
            if mask.sum() == 0:
                return float("nan")
            masked_actuals = actuals[mask]
            masked_lower = intervals.lower[mask]
            masked_upper = intervals.upper[mask]
            within = (masked_actuals >= masked_lower) & (masked_actuals <= masked_upper)
            return float(np.mean(within))

        low_coverage = _cond_coverage(low_mask)
        high_coverage = _cond_coverage(high_mask)
        if not np.isnan(low_coverage) and not np.isnan(high_coverage):
            conditional_gap = abs(low_coverage - high_coverage)
        else:
            conditional_gap = float("nan")
    else:
        low_coverage = float("nan")
        high_coverage = float("nan")
        conditional_gap = float("nan")

    # Interval score (proper scoring rule for intervals)
    # Lower is better
    alpha = 1 - intervals.confidence
    width = intervals.upper - intervals.lower
    # np.where, not a 0/1 mask: an unbounded interval has lower = -inf and
    # upper = inf, and (-inf) * 0 is NaN. Its score is inf (infinite width).
    below_by = np.where(actuals < intervals.lower, intervals.lower - actuals, 0.0)
    above_by = np.where(actuals > intervals.upper, actuals - intervals.upper, 0.0)
    interval_score = float(np.mean(width + (2 / alpha) * below_by + (2 / alpha) * above_by))

    return {
        "coverage": coverage,
        "target_coverage": target_coverage,
        "coverage_gap": coverage_gap,
        "mean_width": mean_width,
        "interval_score": interval_score,
        "low_coverage": low_coverage,
        "high_coverage": high_coverage,
        "conditional_gap": conditional_gap,
        "method": intervals.method,
    }


@keyword_only_after(0)
def walk_forward_conformal(
    predictions: ArrayLike,
    actuals: ArrayLike,
    calibration_fraction: float = 0.3,
    alpha: float = 0.05,
) -> tuple[PredictionInterval, dict[str, object]]:
    """
    Apply conformal prediction to walk-forward results.

    CRITICAL: Coverage is computed ONLY on post-calibration holdout
    to avoid inflated coverage from calibration points.

    Parameters
    ----------
    predictions : np.ndarray
        Walk-forward predictions (all splits)
    actuals : np.ndarray
        Corresponding actuals
    calibration_fraction : float, default=0.3
        Fraction of data for calibration (default: 30%)
    alpha : float, default=0.05
        Miscoverage rate (default: 0.05 for 95% intervals)

    Returns
    -------
    tuple[PredictionInterval, dict]
        (intervals_on_holdout, quality_metrics)

    Raises
    ------
    ValueError
        If insufficient calibration or holdout points

    Notes
    -----
    [T1] Lei et al. (2018), "Distribution-Free Predictive Inference for Regression":
    split conformal calibrates on data held out from fitting.

    The key insight is that coverage must be evaluated on data NOT used
    for calibration. Using calibration data in coverage computation
    inflates the reported coverage.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> predictions = rng.standard_normal(200)
    >>> actuals = predictions + rng.standard_normal(200) * 0.5
    >>> intervals, quality = walk_forward_conformal(predictions=predictions, actuals=actuals)
    >>> bool(0.0 <= quality["coverage"] <= 1.0)
    True
    >>> quality["calibration_size"]
    60

    See Also
    --------
    SplitConformalPredictor : Underlying conformal predictor used.
    evaluate_interval_quality : Quality metrics computed on holdout.
    WalkForwardCV : CV strategy that produces the input predictions.
    """
    predictions = np.asarray(predictions)
    actuals = np.asarray(actuals)
    n = len(predictions)

    if len(actuals) != n:
        raise ValueError(f"predictions ({n}) and actuals ({len(actuals)}) must have same length")

    cal_size = int(n * calibration_fraction)

    if cal_size < 10:
        raise ValueError(
            f"Need >= 10 calibration points, got {cal_size}. "
            f"Either increase data size or reduce calibration_fraction."
        )

    holdout_size = n - cal_size
    if holdout_size < 10:
        raise ValueError(
            f"Need >= 10 holdout points, got {holdout_size}. "
            f"Either increase data size or reduce calibration_fraction."
        )

    # Calibrate on first portion
    conformal = SplitConformalPredictor(alpha=alpha)
    conformal.calibrate(predictions=predictions[:cal_size], actuals=actuals[:cal_size])

    # Intervals on holdout ONLY
    holdout_preds = predictions[cal_size:]
    holdout_actuals = actuals[cal_size:]

    intervals = conformal.predict_interval(holdout_preds)
    quality = evaluate_interval_quality(intervals=intervals, actuals=holdout_actuals)

    # Add metadata for transparency
    quality["calibration_size"] = cal_size
    quality["holdout_size"] = holdout_size
    quality["calibration_fraction"] = calibration_fraction
    quality["quantile"] = conformal.quantile_

    return intervals, quality


# =============================================================================
# Coverage Diagnostics
# =============================================================================


@dataclass(frozen=True, slots=True, eq=False)
class CoverageDiagnostics:
    """
    Detailed coverage diagnostics for conformal prediction intervals.

    Attributes
    ----------
    overall_coverage : float
        Empirical coverage across all observations.
    target_coverage : float
        Nominal coverage level (1 - alpha).
    coverage_gap : float
        ``empirical - target`` coverage. Positive when over-covering, negative
        when under-covering. (Sign matches ``evaluate_interval_quality``.)
    undercoverage_warning : bool
        True if coverage is significantly below target
        (``coverage_gap < -undercoverage_threshold``).
    coverage_by_window : Dict[str, float]
        Coverage computed in rolling windows.
    coverage_by_regime : Optional[Dict[str, float]]
        Coverage by regime (if regimes provided).
    n_observations : int
        Total number of observations.

    .. versionadded:: 1.0.0
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    overall_coverage: float
    target_coverage: float
    coverage_gap: float
    undercoverage_warning: bool
    coverage_by_window: dict[str, float]
    coverage_by_regime: dict[str, float] | None
    n_observations: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of these coverage diagnostics."""
        return result_to_dict(self)


@keyword_only_after(0)
def compute_coverage_diagnostics(
    intervals: PredictionInterval,
    actuals: ArrayLike,
    *,
    target_coverage: float | None = None,
    window_size: int = 50,
    regimes: ArrayLike | None = None,
    undercoverage_threshold: float = 0.05,
) -> CoverageDiagnostics:
    """
    Compute detailed coverage diagnostics for prediction intervals.

    Analyzes empirical coverage overall, by time window, and optionally by
    regime. Warns if coverage falls significantly below target.

    Parameters
    ----------
    intervals : PredictionInterval
        Prediction intervals to evaluate.
    actuals : np.ndarray
        Actual values for coverage computation.
    target_coverage : float, optional
        Target coverage level (1 - alpha). If None, uses ``intervals.confidence``.
    window_size : int, default=50
        Size of rolling windows for time-based coverage analysis.
    regimes : np.ndarray, optional
        Integer or string array of regime labels for each observation.
        If provided, coverage is also computed per regime.
    undercoverage_threshold : float, default=0.05
        Trigger warning if ``empirical_coverage < target_coverage - threshold``
        (equivalently, ``coverage_gap < -threshold``).

    Returns
    -------
    CoverageDiagnostics
        Detailed coverage diagnostics.

    Warns
    -----
    UserWarning
        If empirical coverage is significantly below target (gap > threshold).

    Examples
    --------
    >>> import numpy as np
    >>> from temporalcv.conformal import (
    ...     SplitConformalPredictor,
    ...     compute_coverage_diagnostics,
    ... )
    >>> rng = np.random.default_rng(0)
    >>> cal_preds = rng.standard_normal(100)
    >>> cal_actuals = cal_preds + rng.standard_normal(100) * 0.5
    >>> test_preds = rng.standard_normal(50)
    >>> test_actuals = test_preds + rng.standard_normal(50) * 0.5
    >>> conformal = SplitConformalPredictor(alpha=0.05)
    >>> _ = conformal.calibrate(predictions=cal_preds, actuals=cal_actuals)
    >>> intervals = conformal.predict_interval(test_preds)
    >>> diag = compute_coverage_diagnostics(intervals=intervals, actuals=test_actuals)
    >>> bool(0.0 <= diag.overall_coverage <= 1.0)
    True
    >>> diag.target_coverage
    0.95

    Notes
    -----
    This function is useful for:

    1. Detecting coverage degradation in production
    2. Identifying time periods with poor coverage
    3. Regime-specific performance analysis

    .. versionadded:: 1.0.0
    """
    actuals = np.asarray(actuals)
    n = len(actuals)

    if len(intervals.lower) != n or len(intervals.upper) != n:
        raise ValueError(
            f"Interval length ({len(intervals.lower)}) doesn't match actuals length ({n})"
        )

    # Use interval's confidence if target not specified
    if target_coverage is None:
        target_coverage = intervals.confidence

    # Compute overall coverage
    covered = (actuals >= intervals.lower) & (actuals <= intervals.upper)
    overall_coverage = float(np.mean(covered))

    # Coverage by time window
    coverage_by_window: dict[str, float] = {}
    n_windows = max(1, n // window_size)

    for i in range(n_windows):
        start = i * window_size
        end = min((i + 1) * window_size, n)
        window_covered = covered[start:end]
        window_name = f"window_{i + 1}_{start}_{end}"
        coverage_by_window[window_name] = float(np.mean(window_covered))

    # Handle last partial window if exists
    if n % window_size != 0 and n_windows * window_size < n:
        start = n_windows * window_size
        window_covered = covered[start:]
        window_name = f"window_{n_windows + 1}_{start}_{n}"
        coverage_by_window[window_name] = float(np.mean(window_covered))

    # Coverage by regime (if provided)
    coverage_by_regime: dict[str, float] | None = None
    if regimes is not None:
        regimes = np.asarray(regimes)
        if len(regimes) != n:
            raise ValueError(f"Regimes length ({len(regimes)}) doesn't match actuals length ({n})")

        coverage_by_regime = {}
        unique_regimes = np.unique(regimes)
        for regime in unique_regimes:
            mask = regimes == regime
            regime_coverage = float(np.mean(covered[mask]))
            coverage_by_regime[str(regime)] = regime_coverage

    # Check for undercoverage. Convention (matches evaluate_interval_quality):
    # coverage_gap = empirical - target, so gap < 0 means under-covering.
    coverage_gap = overall_coverage - target_coverage
    undercoverage_warning = coverage_gap < -undercoverage_threshold

    if undercoverage_warning:
        logger.warning(
            "Coverage undercoverage detected: empirical=%.3f, target=%.3f, gap=%.3f. "
            "Consider recalibrating or investigating distribution shift.",
            overall_coverage,
            target_coverage,
            coverage_gap,
        )

    return CoverageDiagnostics(
        overall_coverage=overall_coverage,
        target_coverage=target_coverage,
        coverage_gap=coverage_gap,
        undercoverage_warning=undercoverage_warning,
        coverage_by_window=coverage_by_window,
        coverage_by_regime=coverage_by_regime,
        n_observations=n,
    )


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Dataclasses
    "PredictionInterval",
    "CoverageDiagnostics",
    # Predictors
    "SplitConformalPredictor",
    "AdaptiveConformalPredictor",
    "BellmanConformalPredictor",
    "BootstrapUncertainty",
    # Functions
    "evaluate_interval_quality",
    "walk_forward_conformal",
    "compute_coverage_diagnostics",
]
