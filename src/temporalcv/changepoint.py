"""
Changepoint Detection for Time Series.

Detects structural breaks in time series, useful for:
1. Identifying regime boundaries (e.g., LOW → HIGH volatility)
2. Training models on the data after the last changepoint of the training rows
3. Creating regime indicators as features, from the training rows of each fold
4. Understanding when series behavior changed

Detection is offline
--------------------
Both detectors use the rows after a changepoint to find it. The variance detector compares
the ``window`` rows on either side of each row and sets its threshold from the first
differences of the whole series; PELT minimizes a penalized cost over the whole series. The
changepoints found on the first rows of a series can therefore differ from those found on all
of it, and indicators built from the changepoints of the whole series give each row
information from later rows. As features, detect on the training rows of each fold and pass
``train_size`` to ``create_regime_indicators``: every indicator of a row then depends on the
training rows and on the position of the row alone, and the rows after the training rows carry
the regime known when training ends (``docs/audits/evidence_2.6.0/regime_indicators/``).

Algorithms
----------
- Variance-based: Simple rolling variance threshold (always available)
- PELT: Pruned Exact Linear Time (requires optional ruptures package)

References
----------
- Killick, Fearnhead & Eckley (2012). "Optimal Detection of Changepoints
  with a Linear Computational Cost." JASA 107(500), 1590-1598.
- Truong, Oudre & Vayer (2020). "Selective review of offline change point
  detection methods." Signal Processing 167, 107299.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._serialization import result_to_dict
from temporalcv._typing import ArrayLike
from temporalcv._validation import check_option, check_option_or

# Optional pandas import
try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    pd = None

# Optional ruptures import
try:
    import ruptures as rpt

    HAS_RUPTURES = True
except ImportError:
    HAS_RUPTURES = False
    rpt = None


@dataclass(frozen=True, slots=True)
class Changepoint:
    """Detected changepoint in time series.

    Attributes
    ----------
    index : int
        Index position in series.
    cost_reduction : float
        Cost reduction from adding this changepoint (model fit improvement).
    regime_before : str | None
        Regime classification before changepoint.
    regime_after : str | None
        Regime classification after changepoint.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    index: int
    cost_reduction: float
    regime_before: str | None = None
    regime_after: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this changepoint."""
        return result_to_dict(self)


@dataclass(frozen=True, slots=True)
class ChangepointResult:
    """Result of changepoint detection.

    Attributes
    ----------
    changepoints : tuple[Changepoint, ...]
        Detected changepoints (immutable tuple).
    n_segments : int
        Number of segments (changepoints + 1).
    method : str
        Detection method used.
    penalty : float
        Penalty parameter used.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    changepoints: tuple[Changepoint, ...]
    n_segments: int
    method: str
    penalty: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping (nests each changepoint)."""
        return result_to_dict(self)


@keyword_only_after(1)
def detect_changepoints_variance(
    series: ArrayLike,
    penalty: float = 3.0,
    min_segment_length: int = 4,
    window: int = 8,
) -> ChangepointResult:
    """Detect changepoints using rolling variance threshold.

    Detects points where the level difference between adjacent windows
    exceeds a threshold relative to local volatility.

    Parameters
    ----------
    series : array-like
        Time series data (1D).
    penalty : float
        Threshold multiplier for detecting changes. Higher = fewer changepoints.
        Default 3.0 means detect changes > 3x baseline volatility.
    min_segment_length : int
        Minimum observations between changepoints.
    window : int
        Rolling window size for computing statistics.

    Returns
    -------
    ChangepointResult
        Detected changepoints with metadata.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> # Noisy series with a level shift at index 30 (3.0 -> 5.0)
    >>> series = np.concatenate([np.ones(30) * 3.0, np.ones(30) * 5.0])
    >>> series = series + rng.normal(0, 0.1, 60)
    >>> result = detect_changepoints_variance(series, penalty=2.0)
    >>> len(result.changepoints)
    1
    >>> result.changepoints[0].index  # Should be around 30
    30

    Notes
    -----
    [T2] Variance-based detection is a heuristic. For optimal detection,
    use PELT algorithm via `detect_changepoints_pelt()`.

    The robust MAD-of-first-differences baseline requires some idiosyncratic
    noise to be informative; a perfectly noise-free step has zero baseline MAD
    and falls back to the (shift-contaminated) global standard deviation.

    Detection is offline: a changepoint at row ``i`` is found from the rows up to
    ``i + window + min_segment_length - 2``, against a threshold from the differences of
    the whole series, so that one found on the first rows of a series can vanish or move
    when rows are added (module docstring).
    """
    arr = np.asarray(series).ravel()
    n = len(arr)

    if n < 2 * window + min_segment_length:
        raise ValueError(
            f"Series too short for changepoint detection: n={n}, "
            f"need >= {2 * window + min_segment_length}"
        )

    # Use robust baseline: median absolute deviation of first differences
    # This is not affected by the level shift itself
    diffs = np.diff(arr)
    baseline_mad: float = float(np.median(np.abs(diffs - np.median(diffs))))
    # Convert MAD to approximate std: std ≈ MAD * 1.4826
    baseline_std = baseline_mad * 1.4826

    if baseline_std < 1e-10:
        baseline_std = float(np.std(arr))  # Fallback for constant series
    if baseline_std < 1e-10:
        # Truly constant series - no changepoints
        return ChangepointResult(
            changepoints=(),
            n_segments=1,
            method="variance",
            penalty=penalty,
        )

    threshold = penalty * baseline_std

    # Compute level difference between adjacent non-overlapping windows
    # This detects sharp level changes more reliably
    level_changes = np.zeros(n)
    for i in range(window, n - window + 1):
        left_mean = np.mean(arr[i - window : i])
        right_mean = np.mean(arr[i : i + window])
        level_changes[i] = abs(right_mean - left_mean)

    # Find potential changepoints
    changepoints: list[Changepoint] = []
    for i in range(window, n - window + 1):
        if level_changes[i] > threshold:
            # Check if this is a local maximum (peak of the change)
            is_peak = True
            for j in range(max(window, i - min_segment_length), i):
                if level_changes[j] >= level_changes[i]:
                    is_peak = False
                    break
            for j in range(i + 1, min(n - window + 1, i + min_segment_length)):
                if level_changes[j] > level_changes[i]:
                    is_peak = False
                    break

            if is_peak:
                # Check minimum segment length constraint
                if not changepoints or (i - changepoints[-1].index) >= min_segment_length:
                    cp = Changepoint(
                        index=i,
                        cost_reduction=float(level_changes[i]),
                    )
                    changepoints.append(cp)

    return ChangepointResult(
        changepoints=tuple(changepoints),
        n_segments=len(changepoints) + 1,
        method="variance",
        penalty=penalty,
    )


# What a changepoint adds to a piecewise-constant model: its position and the
# level of the segment it opens.
_PARAMETERS_PER_CHANGEPOINT = 2

# What a penalty may be besides the keywords.
_NUMBER = (int, float, np.integer, np.floating)


def _noise_scale(arr: np.ndarray) -> float:
    """
    The standard deviation of the noise, estimated from first differences.

    ``MAD(diff) / 0.6745 / sqrt(2)``: a difference of two independent noise
    terms has ``sqrt(2)`` times their standard deviation, and the median
    absolute deviation ignores the few differences that span a level shift.
    Where more than half the differences are equal the MAD is 0, and the
    standard deviation of the differences is used.
    """
    diffs = np.diff(arr)
    if len(diffs) == 0:
        return 0.0
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    scale = mad / 0.6745 if mad > 0 else float(np.std(diffs))
    return scale / float(np.sqrt(2.0))


@keyword_only_after(1)
def detect_changepoints_pelt(
    series: ArrayLike,
    penalty: Literal["bic", "aic"] | float = "bic",
    min_size: int = 2,
    cost_model: Literal["l2", "l1", "rbf"] = "l2",
    jump: int = 1,
) -> ChangepointResult:
    """Detect changepoints using PELT algorithm (Pruned Exact Linear Time).

    PELT provides optimal changepoint detection with O(n) complexity.
    Requires the optional `ruptures` package.

    Parameters
    ----------
    series : array-like
        Time series data (1D).
    penalty : {'bic', 'aic'} | float
        Penalty for adding a changepoint, in the units of the cost:
        - 'bic': ``log(n)`` per parameter - recommended
        - 'aic': ``2`` per parameter
        - float: the penalty itself, used as given

        With ``'l2'`` and ``'l1'`` a changepoint adds two parameters, its
        position and the level of the segment it opens, and the penalty is
        multiplied by the scale of the cost: the noise variance for ``'l2'``
        (a sum of squares) and the noise standard deviation for ``'l1'`` (a
        sum of absolute deviations). So ``'bic'`` is ``2 * log(n) * variance``
        for ``'l2'``. The noise standard deviation is estimated from the first
        differences of the series, so the same changepoints are found whatever
        the units of the series. With ``'rbf'`` the cost is a kernel cost,
        bounded per row and free of the units, and the penalty is ``log(n)``
        or ``2`` as it stands. ``'aic'`` does not grow with ``n`` and reports
        changepoints in pure noise (see Notes).
    min_size : int
        Minimum segment length.
    cost_model : {'l2', 'l1', 'rbf'}
        Cost function model:
        - 'l2': Squared error (default, good for mean shifts)
        - 'l1': Absolute error (robust to outliers)
        - 'rbf': Radial basis function (nonparametric)
    jump : int, default=1
        Spacing of the rows at which a changepoint may be placed. 1 allows
        every row, and the search is then exact. ``ruptures`` itself defaults
        to 5, which allows a changepoint only at a multiple of 5.

    Returns
    -------
    ChangepointResult
        Detected changepoints with metadata.

    Raises
    ------
    ImportError
        If ruptures package is not installed.

    Examples
    --------
    >>> import numpy as np
    >>> # Series with two level shifts
    >>> rng = np.random.default_rng(42)
    >>> series = np.concatenate([
    ...     rng.normal(0, 1, 50),
    ...     rng.normal(3, 1, 50),
    ...     rng.normal(1, 1, 50),
    ... ])
    >>> result = detect_changepoints_pelt(series, penalty='bic')  # doctest: +SKIP
    >>> len(result.changepoints)  # Should detect ~2 changepoints  # doctest: +SKIP
    2

    Notes
    -----
    [T1] Killick, Fearnhead & Eckley (2012). "Optimal Detection of Changepoints
    with a Linear Computational Cost." JASA 107(500), 1590-1598.

    PELT is exact and optimal - it finds the changepoints that minimize
    the total cost (sum of segment costs + penalty * n_changepoints).

    Detection is offline: the cost is that of the whole series, and the penalty
    scales with its length and with the noise of all its rows, so that the
    changepoints found on the first rows of a series can move or vanish when rows
    are added (module docstring).

    Minus twice the Gaussian log-likelihood of a mean-shift model is the sum
    of squared deviations divided by the noise variance, so a penalty of
    ``log(n)`` per parameter on the likelihood is ``variance * log(n)`` per
    parameter on the ``'l2'`` cost. For ``'l1'`` the scaling by the standard
    deviation is a convention, not a likelihood.

    Measured on 200 series of 200 rows, with ``jump=1`` and ``min_size=2``:

    ==========  =======  ==================  ====================
    cost_model  penalty  changepoints found  a shift of 1 standard
                         in white noise      deviation at row 100
                         (mean per series)   found within 10 rows
    ==========  =======  ==================  ====================
    ``'l2'``    'bic'    0.11                93%
    ``'l1'``    'bic'    0.00                86%
    ``'rbf'``   'bic'    0.00                89%
    ``'l2'``    'aic'    6.12                (not measured)
    ==========  =======  ==================  ====================

    The squared-error cost is not robust: on noise from a t distribution with
    3 degrees of freedom ``'l2'`` with ``'bic'`` reports 3.0 changepoints per
    series, and ``'l1'`` and ``'rbf'`` report none.

    .. versionchanged:: 2.5.0
       For ``'l2'`` and ``'l1'``, ``'bic'`` and ``'aic'`` are scaled by the
       noise scale of the series and count two parameters per changepoint.
       Through 2.4.1 they were ``log(n)`` and ``2`` on a cost in the squared
       units of the series: white noise of standard deviation 100 gave 38
       changepoints out of a possible 39 in 200 rows, and a shift of three
       standard deviations at a scale of 0.01 gave none. ``jump`` is new; the
       search used ``ruptures``' default of 5. A constant series has no
       changepoint. The option strings are checked: a misspelled ``penalty``
       or ``cost_model`` raises ``ValueError``.
    """
    check_option_or("penalty", penalty, ("bic", "aic"), "a number", _NUMBER)
    check_option("cost_model", cost_model, ("l2", "l1", "rbf"))
    if jump < 1:
        raise ValueError(f"jump must be >= 1, got {jump}")

    if not HAS_RUPTURES:
        raise ImportError(
            "ruptures package required for PELT algorithm. Install with: pip install ruptures"
        )

    arr = np.asarray(series).ravel()
    n = len(arr)

    if n < 2 * min_size:
        raise ValueError(f"Series too short for PELT: n={n}, need >= {2 * min_size}")

    if isinstance(penalty, str):
        per_parameter = float(np.log(n)) if penalty == "bic" else 2.0
        if cost_model == "rbf":
            # A kernel cost is bounded per row and free of the series' units.
            pen_value = per_parameter
        else:
            # In the units of the cost, for the two parameters a changepoint adds.
            sigma = _noise_scale(arr.astype(float))
            cost_scale = sigma**2 if cost_model == "l2" else sigma
            pen_value = _PARAMETERS_PER_CHANGEPOINT * per_parameter * cost_scale
    else:
        pen_value = float(penalty)

    # A constant series has no changepoint, and no noise to scale a penalty by.
    if np.ptp(arr) == 0:
        return ChangepointResult(changepoints=(), n_segments=1, method="pelt", penalty=pen_value)

    algo = rpt.Pelt(model=cost_model, min_size=min_size, jump=jump)
    algo.fit(arr)

    # Detect changepoints
    # ruptures returns list ending with n (series length)
    breakpoints = algo.predict(pen=pen_value)

    # Remove the final index (series end)
    cp_indices = [bp for bp in breakpoints if bp < n]

    # Compute cost reductions for each changepoint
    changepoints: list[Changepoint] = []
    for idx in cp_indices:
        # Approximate cost reduction as local variance change
        left_start = max(0, idx - min_size)
        right_end = min(n, idx + min_size)
        left_var = np.var(arr[left_start:idx]) if idx > left_start else 0
        right_var = np.var(arr[idx:right_end]) if right_end > idx else 0
        cost_reduction = float(abs(left_var - right_var))

        cp = Changepoint(
            index=idx,
            cost_reduction=cost_reduction,
        )
        changepoints.append(cp)

    return ChangepointResult(
        changepoints=tuple(changepoints),
        n_segments=len(changepoints) + 1,
        method="pelt",
        penalty=pen_value,
    )


@keyword_only_after(1)
def detect_changepoints(
    series: ArrayLike,
    method: Literal["variance", "pelt", "auto"] = "auto",
    penalty: Literal["bic", "aic"] | float = "bic",
    min_segment_length: int = 4,
    **kwargs: Any,
) -> ChangepointResult:
    """Unified changepoint detection interface.

    Convenience function that selects the best available algorithm. Both
    algorithms are offline: they find a changepoint with the rows after it
    (module docstring).

    Parameters
    ----------
    series : array-like
        Time series data.
    method : {'variance', 'pelt', 'auto'}
        Detection method:
        - 'variance': Rolling variance threshold
        - 'pelt': PELT algorithm (requires ruptures)
        - 'auto': Use PELT if available, else variance
    penalty : {'bic', 'aic'} | float
        Penalty parameter (passed to underlying method). The variance method
        has no information criterion and reads a keyword as its default, 3.0.
    min_segment_length : int
        Minimum observations between changepoints.
    **kwargs
        Additional arguments passed to detection function.

    Returns
    -------
    ChangepointResult
        Detected changepoints.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> series = np.concatenate([np.ones(30), np.ones(30) * 5])
    >>> series = series + rng.normal(0, 0.1, 60)
    >>> result = detect_changepoints(series, method='auto')
    >>> len(result.changepoints) >= 1
    True
    """
    check_option("method", method, ("variance", "pelt", "auto"))
    check_option_or("penalty", penalty, ("bic", "aic"), "a number", _NUMBER)

    if method == "auto":
        method = "pelt" if HAS_RUPTURES else "variance"

    if method == "pelt":
        return detect_changepoints_pelt(
            series,
            penalty=penalty,
            min_size=min_segment_length,
            **kwargs,
        )
    # The variance method has no information criterion: a keyword means its default.
    penalty_val = 3.0 if isinstance(penalty, str) else float(penalty)
    return detect_changepoints_variance(
        series,
        penalty=penalty_val,
        min_segment_length=min_segment_length,
        **kwargs,
    )


def _check_train_size(train_size: object, n: int, indices: list[int]) -> int:
    """
    Check ``train_size``, the number of training rows, for a series of ``n`` rows and
    changepoints at rows ``indices``.

    Returns
    -------
    int
        ``train_size``.

    Raises
    ------
    TypeError
        If ``train_size`` is not an integer (a ``bool`` is not one).
    ValueError
        If it is not between 1 and ``n``, or a changepoint lies at or after it.

    Examples
    --------
    >>> _check_train_size(40, 60, [10, 30])
    40
    """
    if isinstance(train_size, bool) or not isinstance(train_size, (int, np.integer)):
        raise TypeError(f"train_size must be an integer, got {train_size!r}.")
    if not 1 <= train_size <= n:
        raise ValueError(
            f"train_size must be between 1 and the {n} rows of the series, got {train_size}."
        )
    later = sorted(i for i in indices if i >= train_size)
    if later:
        raise ValueError(
            f"train_size={train_size}, but changepoints lie at rows {later}: with train_size "
            "the changepoints must come from the training rows, the first train_size, or the "
            "indicators of a row use later rows."
        )
    return int(train_size)


@keyword_only_after(1)
def classify_regimes_from_changepoints(
    series: ArrayLike,
    changepoints: list[Changepoint] | ChangepointResult,
    method: Literal["volatility", "level", "trend"] = "volatility",
    thresholds: tuple[float, float] | None = None,
    *,
    train_size: int | None = None,
) -> np.ndarray:
    """Assign regime labels to segments between changepoints.

    Parameters
    ----------
    series : array-like
        Original time series.
    changepoints : list[Changepoint] | ChangepointResult
        Detected changepoints.
    method : {'volatility', 'level', 'trend'}
        Classification method:
        - 'volatility': Classify by segment volatility (diff std)
        - 'level': Classify by segment mean level
        - 'trend': Classify by segment trend direction
    thresholds : tuple[float, float] | None
        Custom thresholds for LOW/MEDIUM/HIGH classification.
        If None, uses data-driven thresholds: the 33rd and 67th percentiles of
        the segment values, or, with fewer than three segments, their mean
        minus and plus half its absolute value.

        .. versionchanged:: 2.5.0
           With fewer than three segments the thresholds were ``0.5 * mean``
           and ``1.5 * mean``, which change places for a negative mean: one
           segment at -10 was LOW where one at +10 was MEDIUM.
    train_size : int | None
        The number of training rows, the first ones. Where given, the changepoints
        must lie in them, the segment values and the thresholds come from them alone,
        and every later row takes the label of the last training segment, the regime
        known when training ends. Where None, the default, every row is used: the label
        of a row then depends on the later rows of its segment and, through the
        thresholds, on later segments. That describes a series; it is not a feature.

        .. versionadded:: 2.6.0

    Returns
    -------
    np.ndarray
        Array of regime labels ('LOW', 'MEDIUM', 'HIGH') for each observation.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> series = np.concatenate([np.ones(30) * 1, np.ones(30) * 5])
    >>> series = series + rng.normal(0, 0.1, 60)
    >>> result = detect_changepoints_variance(series, penalty=2.0)
    >>> regimes = classify_regimes_from_changepoints(series, changepoints=result, method='level')
    >>> regimes[0]  # First segment is the low-level regime
    'LOW'

    With ``train_size``, the rows after the training rows carry the last training label,
    whatever their values:

    >>> later = series.copy()
    >>> later[45:] = 100.0
    >>> found = detect_changepoints_variance(series[:45], penalty=2.0)
    >>> a = classify_regimes_from_changepoints(
    ...     series, changepoints=found, method="level", train_size=45
    ... )
    >>> b = classify_regimes_from_changepoints(
    ...     later, changepoints=found, method="level", train_size=45
    ... )
    >>> bool((a == b).all()), str(a[-1])
    (True, 'HIGH')
    """
    check_option("method", method, ("volatility", "level", "trend"))
    arr = np.asarray(series).ravel()
    n = len(arr)

    # Extract changepoint list
    if isinstance(changepoints, ChangepointResult):
        cp_list = list(changepoints.changepoints)
    else:
        cp_list = list(changepoints)

    if train_size is not None:
        known = _check_train_size(train_size, n, [cp.index for cp in cp_list])
        labels = classify_regimes_from_changepoints(
            arr[:known], changepoints=cp_list, method=method, thresholds=thresholds
        )
        return np.concatenate([labels, np.full(n - known, labels[-1], dtype=object)])

    # Get segment boundaries
    cp_indices = [0] + [cp.index for cp in cp_list] + [n]

    # Compute segment characteristics
    segment_values: list[float] = []
    for start, end in zip(cp_indices[:-1], cp_indices[1:]):
        segment = arr[start:end]
        if method == "volatility":
            val = float(np.std(np.diff(segment))) if len(segment) > 1 else 0.0
        elif method == "level":
            val = float(np.mean(segment))
        elif len(segment) > 1:  # trend
            val = float(np.polyfit(np.arange(len(segment)), segment, 1)[0])
        else:
            val = 0.0
        segment_values.append(val)

    # Determine thresholds
    if thresholds is not None:
        low_thresh, high_thresh = thresholds
    else:
        # Data-driven: use 33rd and 67th percentiles
        if len(segment_values) >= 3:
            low_thresh = float(np.percentile(segment_values, 33))
            high_thresh = float(np.percentile(segment_values, 67))
        else:
            # Not enough segments for percentiles: a band of half the mean's
            # size around the mean. The absolute value keeps low below high
            # for a negative mean.
            overall_val = float(np.mean(segment_values))
            half_width = 0.5 * abs(overall_val)
            low_thresh = overall_val - half_width
            high_thresh = overall_val + half_width

    # Assign regime labels
    regimes: np.ndarray = np.empty(n, dtype=object)
    for i, (start, end) in enumerate(zip(cp_indices[:-1], cp_indices[1:])):
        val = segment_values[i]
        if val < low_thresh:
            regime = "LOW"
        elif val > high_thresh:
            regime = "HIGH"
        else:
            regime = "MEDIUM"
        regimes[start:end] = regime

    # Cast to satisfy mypy (object arrays are typed as Any)
    result: np.ndarray = np.asarray(regimes)
    return result


@keyword_only_after(1)
def create_regime_indicators(
    series: ArrayLike,
    changepoints: list[Changepoint] | ChangepointResult,
    recent_window: int = 4,
    *,
    train_size: int | None = None,
) -> dict[str, np.ndarray]:
    """Create regime indicators: features where ``train_size`` is given.

    Parameters
    ----------
    series : array-like
        Time series data.
    changepoints : list[Changepoint] | ChangepointResult
        Detected changepoints.
    recent_window : int
        Number of observations to consider as "recent" regime change.
    train_size : int | None
        The number of training rows, the first ones, from which ``changepoints`` were
        detected. Where given, the changepoints must lie in them, and the labels come from
        them alone (``classify_regimes_from_changepoints``): every indicator of a row then
        depends on the training rows and on the position of the row, and the later rows
        carry the regime known when training ends. Where None, the default, the labels
        use every row.

        .. versionadded:: 2.6.0

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with indicator arrays:
        - 'is_regime_change': 1 for the ``recent_window`` rows that follow a
          changepoint; 0 everywhere in a series without one
        - 'periods_since_change': Periods since the last changepoint; before
          the first one, periods since the start of the series
        - 'regime_labels': Regime labels ('LOW', 'MEDIUM', 'HIGH')
        - 'regime_LOW', 'regime_MEDIUM', 'regime_HIGH': One-hot encoded

    Examples
    --------
    >>> import numpy as np
    >>> series = np.concatenate([np.ones(30), np.ones(30) * 5])
    >>> result = detect_changepoints_variance(series)
    >>> indicators = create_regime_indicators(series, changepoints=result)
    >>> 'is_regime_change' in indicators
    True
    >>> 'regime_labels' in indicators
    True

    As features for the 15 rows after 45 training rows, from those rows alone:

    >>> rng = np.random.default_rng(42)
    >>> noisy = series + rng.normal(0, 0.1, 60)
    >>> found = detect_changepoints_variance(noisy[:45])
    >>> features = create_regime_indicators(noisy, changepoints=found, train_size=45)
    >>> [cp.index for cp in found.changepoints], int(features["periods_since_change"][59])
    ([30], 29)

    Notes
    -----
    The changepoints of a whole series are found with its later rows (module
    docstring). Indicators built from them describe the series; as features they give
    each row information from later rows. Detect on the training rows and pass
    ``train_size``.

    .. versionchanged:: 2.5.0
       Rows before the first changepoint are not flagged. Through 2.4.1 the
       distance from the start of the series stood in for the distance from a
       changepoint, so rows 1 to ``recent_window`` of every series were
       flagged, also in a series with no changepoint.
    """
    arr = np.asarray(series).ravel()
    n = len(arr)

    # Extract changepoint indices
    if isinstance(changepoints, ChangepointResult):
        cp_list = list(changepoints.changepoints)
    else:
        cp_list = list(changepoints)

    cp_indices = [cp.index for cp in cp_list]
    if train_size is not None:
        _check_train_size(train_size, n, cp_indices)

    # Periods since last changepoint
    periods_since: np.ndarray = np.zeros(n, dtype=int)
    after_a_change: np.ndarray = np.zeros(n, dtype=bool)
    cp_set = set(cp_indices)
    last_cp = -1  # Before series start
    for i in range(n):
        if i in cp_set:
            last_cp = i
        if last_cp >= 0:
            periods_since[i] = i - last_cp
            after_a_change[i] = True
        else:
            periods_since[i] = i  # Distance from start

    # Recent regime change: only where a changepoint precedes the row
    is_recent = after_a_change & (periods_since <= recent_window) & (periods_since > 0)

    # Regime labels: from the training rows alone where train_size is given
    regime_labels = classify_regimes_from_changepoints(
        arr, changepoints=cp_list, train_size=train_size
    )

    # One-hot encoding
    regime_low = (regime_labels == "LOW").astype(int)
    regime_medium = (regime_labels == "MEDIUM").astype(int)
    regime_high = (regime_labels == "HIGH").astype(int)

    return {
        "is_regime_change": is_recent.astype(int),
        "periods_since_change": periods_since,
        "regime_labels": regime_labels,
        "regime_LOW": regime_low,
        "regime_MEDIUM": regime_medium,
        "regime_HIGH": regime_high,
    }


@keyword_only_after(0)
def get_segment_boundaries(
    n: int,
    changepoints: list[Changepoint] | ChangepointResult,
) -> list[tuple[int, int]]:
    """Get segment start/end indices from changepoints.

    Parameters
    ----------
    n : int
        Series length.
    changepoints : list[Changepoint] | ChangepointResult
        Detected changepoints.

    Returns
    -------
    list[tuple[int, int]]
        List of (start, end) index pairs for each segment.

    Examples
    --------
    >>> cps = [Changepoint(index=30, cost_reduction=1.0)]
    >>> get_segment_boundaries(n=60, changepoints=cps)
    [(0, 30), (30, 60)]
    """
    if isinstance(changepoints, ChangepointResult):
        cp_list = list(changepoints.changepoints)
    else:
        cp_list = list(changepoints)

    cp_indices = [0] + [cp.index for cp in cp_list] + [n]

    return [(cp_indices[i], cp_indices[i + 1]) for i in range(len(cp_indices) - 1)]


__all__ = [
    "Changepoint",
    "ChangepointResult",
    "classify_regimes_from_changepoints",
    "create_regime_indicators",
    "detect_changepoints",
    "detect_changepoints_pelt",
    "detect_changepoints_variance",
    "get_segment_boundaries",
]
