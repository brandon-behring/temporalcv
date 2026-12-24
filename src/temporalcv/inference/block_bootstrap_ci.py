"""
Block Bootstrap Confidence Intervals.

Moving Block Bootstrap (MBB) for computing confidence intervals on statistics
from time series data while preserving temporal dependence structure.

Knowledge Tiers
---------------
[T1] Moving Block Bootstrap theory (Kunsch 1989, Liu & Singh 1992)
[T1] A block length of order n^(1/3) minimizes the mean squared error of a block
     bootstrap's bias or variance (Kunsch 1989; Hall, Horowitz & Jing 1995); of order
     n^(1/4), of a one-sided distribution function, and n^(1/5), of a symmetric
     two-sided one, P(|T| <= t) (Hall, Horowitz & Jing 1995)
[T3] The constant 1 of ``block_length="auto"``, ``floor(n ** (1/3))``: the optimal
     constant depends on the dependence of the data
[T1] ``block_length="politis_white"``: Politis & White (2004), corrected by Patton,
     Politis & White (2009)
[T1] Percentile CI method (Efron & Tibshirani 1993)
[T3] Gate-specific adaptations are implementation choices

References
----------
[T1] Kunsch, H.R. (1989). The jackknife and the bootstrap for general
     stationary observations. Annals of Statistics, 17(3), 1217-1241.
[T1] Liu, R.Y. & Singh, K. (1992). Moving blocks jackknife and bootstrap
     capture weak dependence. Exploring the limits of bootstrap.
[T1] Hall, P., Horowitz, J.L. & Jing, B.-Y. (1995). On blocking rules for the
     bootstrap with dependent data. Biometrika, 82(3), 561-574.
[T1] Politis, D.N. & Romano, J.P. (1995). Bias-corrected nonparametric spectral
     estimation. Journal of Time Series Analysis, 16, 67-103.
[T1] Politis, D.N. & White, H. (2004). Automatic block-length selection for the
     dependent bootstrap. Econometric Reviews, 23(1), 53-70.
[T1] Patton, A., Politis, D.N. & White, H. (2009). Correction to "Automatic
     block-length selection for the dependent bootstrap". Econometric Reviews,
     28(4), 372-375.
[T1] Lahiri, S.N. (2003). Resampling Methods for Dependent Data. Springer.

Example
-------
>>> import numpy as np
>>> from temporalcv.inference import moving_block_bootstrap
>>>
>>> # Time series data (fixed seed for a reproducible doctest)
>>> data = np.arange(100, dtype=float)
>>> result = moving_block_bootstrap(
...     data,
...     statistic_fn=np.mean,
...     n_bootstrap=200,
...     alpha=0.05,
...     rng=42,
... )
>>> round(result.estimate, 1)  # mean of 0..99 is exactly 49.5
49.5
>>> bool(result.ci_lower < result.estimate < result.ci_upper)
True
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from temporalcv._integer import floor_cuberoot
from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import renamed_keywords
from temporalcv._rng import generator
from temporalcv._serialization import result_to_dict
from temporalcv._stacklevel import find_stack_level
from temporalcv._validation import InvalidOptionError, check_option_or


@dataclass(frozen=True, slots=True, eq=False)
class BlockBootstrapResult:
    """
    Result of block bootstrap confidence interval estimation.

    Attributes
    ----------
    estimate : float
        Point estimate of the statistic on original data
    ci_lower : float
        Lower confidence interval bound
    ci_upper : float
        Upper confidence interval bound
    alpha : float
        Significance level used (default 0.05 for 95% CI)
    std_error : float
        Bootstrap standard error
    n_bootstrap : int
        Number of bootstrap replications performed
    block_length : int
        Block length used for resampling
    bootstrap_distribution : np.ndarray
        Full bootstrap sample distribution (for diagnostics)

    Notes
    -----
    The CI is computed using the percentile method, which is appropriate
    for most statistics. For statistics with known bias, consider
    bias-corrected accelerated (BCa) intervals (not implemented here).
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    estimate: float
    ci_lower: float
    ci_upper: float
    alpha: float
    std_error: float
    n_bootstrap: int
    block_length: int
    bootstrap_distribution: NDArray[np.float64]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this bootstrap result."""
        return result_to_dict(self)


def compute_block_length(n: int) -> int:
    """
    The block length ``floor(n ** (1/3))``, exactly: the default of the moving block bootstrap.

    ``n ** (1/3)`` is the rate at which the block length that minimizes the mean squared
    error of a block bootstrap variance grows with ``n`` (Kunsch 1989; Hall, Horowitz and
    Jing 1995). The constant that makes it optimal depends on the dependence of the data,
    and grows with persistence; the constant 1 used here is a convention, not that
    optimum. ``moving_block_bootstrap(block_length="politis_white")`` estimates the
    optimal length from the data.

    Knowledge Tier: [T1] for the rate, [T3] for the constant 1.

    Parameters
    ----------
    n : int
        Sample size (length of time series)

    Returns
    -------
    int
        ``floor(n ** (1/3))``, at least 1

    References
    ----------
    Kunsch, H.R. (1989). The jackknife and the bootstrap for general
    stationary observations. Annals of Statistics, 17(3), 1217-1241.

    Hall, P., Horowitz, J.L. & Jing, B.-Y. (1995). On blocking rules for the
    bootstrap with dependent data. Biometrika, 82(3), 561-574.

    Examples
    --------
    >>> compute_block_length(200), compute_block_length(1000)
    (5, 10)
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return floor_cuberoot(n)


#: The critical value ``c`` of footnote c of Politis and White (2004): an autocorrelation
#: within ``c * sqrt(log10(n) / n)`` of zero counts as zero.
_POLITIS_WHITE_C = 2.0


def _real_numbers(values: Any, name: str) -> NDArray[np.float64]:
    """
    ``values`` as an array of floats, refusing complex numbers, durations and dates.

    A cast to float drops the imaginary part of a complex number with only a warning, and
    reads a duration or a date as a count of its unit.

    Raises
    ------
    TypeError
        If ``values`` holds complex numbers, durations or dates.

    Examples
    --------
    >>> _real_numbers([1, 2.5], "data")
    array([1. , 2.5])
    """
    array = np.asarray(values)
    if array.dtype.kind in "cmM":
        raise TypeError(f"{name} must hold real numbers, got dtype {array.dtype}.")
    return np.asarray(array, dtype=np.float64)


def _politis_white_block_length(data: NDArray[np.floating]) -> int:
    """
    The block length of Politis and White (2004), as Patton, Politis and White (2009) correct
    it, for the moving block bootstrap: the largest over the columns of ``data`` that vary.

    The rule estimates the block length that minimizes the mean squared error of the block
    bootstrap variance of a column's mean (``_politis_white_estimate``), and rounds it to the
    nearest whole number, as equation (14) of the 2004 paper does, at least 1 and at most
    ``ceil(min(3 * sqrt(n), n / 3))``, the bound of the authors' code. A column that does
    not vary has no dependence to keep; where no column varies, the length is 1.

    Raises
    ------
    ValueError
        If ``data`` has fewer than 9 rows, so that the lags the rule searches do not fit, or a
        value that is not finite.

    Examples
    --------
    Independent draws, and an AR(1) series with coefficient 0.9 made from them:

    >>> import numpy as np
    >>> from scipy.signal import lfilter
    >>> noise = np.random.default_rng(0).standard_normal(500)
    >>> persistent = lfilter([1.0], [1.0, -0.9], noise)
    >>> _politis_white_block_length(noise), _politis_white_block_length(persistent)
    (1, 30)
    >>> _politis_white_block_length(np.column_stack([noise, persistent, np.ones(500)]))
    30
    """
    values = np.asarray(data, dtype=np.float64)
    n = values.shape[0] if values.ndim else 0
    if n < 9:  # the lags searched, to ceil(sqrt(n)) + 5, must be below n
        raise ValueError(
            f'block_length="politis_white" needs at least 9 observations, got {n}: it '
            "searches the autocorrelations up to lag ceil(sqrt(n)) + 5."
        )
    columns = values.reshape(n, -1)
    if columns.shape[1] == 0:
        raise ValueError('block_length="politis_white" needs at least one column, got none.')
    if not np.all(np.isfinite(columns)):
        raise ValueError('block_length="politis_white" needs finite data.')
    largest = math.ceil(min(3 * math.sqrt(n), n / 3))
    lengths = []
    for column in columns.T:
        if np.all(column == column[0]):
            continue  # no dependence to keep
        estimate = _politis_white_estimate(column)
        if math.isnan(estimate):  # finite data cannot give one; min() would hide it
            raise RuntimeError(
                'block_length="politis_white": the estimate of a column is not a number.'
            )
        lengths.append(max(1, math.floor(min(largest, estimate) + 0.5)))
    return max(lengths, default=1)


def _politis_white_estimate(column: NDArray[np.floating]) -> float:
    """
    Politis and White's estimate of the optimal block length for the moving block bootstrap
    of the mean of ``column``, a series of finite values that vary, before rounding and
    without the upper bound.

    ``M = min(2 m, m_max)``, where ``m_max = ceil(sqrt(n)) + K``,
    ``K = max(5, ceil(sqrt(log10 n)))``, and ``m`` is the first lag from which ``K``
    autocorrelations in a row lie within ``2 * sqrt(log10(n) / n)`` of zero: ``c = 2`` and
    ``K`` of footnote c of the 2004 paper. Footnote c takes ``m`` to be the lag before that
    run; the authors' R code takes the first lag of the run, as here. Only the second comes
    near Table 3 of the 2009 correction: at coefficient -0.4 and 200 rows the mean ratio of
    the estimate to the optimal length is 1.115, and 2.277 with the lag before the run, where
    the table has 1.135 (``docs/audits/evidence_2.6.0/block_length/``). Where no run starts
    by lag ``m_max - K + 1``, ``m`` is the largest lag whose autocorrelation is outside the
    band, as in the R code; that lag is then at least ``m_max - K + 1``, so that ``M`` is
    ``m_max``. The autocovariances to lag ``M`` then give the length
    (``_flat_top_block_length``).

    The series is first divided by the power of two above its largest absolute value. That
    changes no autocorrelation, and keeps the products from overflowing or underflowing.
    Its mean is then taken out twice, the second time the mean of what the first left: one
    subtraction of a rounded mean leaves an offset of the size of the variation where the
    values vary little about a large level, ``x + 2**52`` for draws of 0 and 1, which would
    raise every autocorrelation.

    Examples
    --------
    For independent draws ``G`` is small, and so is the length:

    >>> import numpy as np
    >>> round(_politis_white_estimate(np.random.default_rng(0).standard_normal(500)), 3)
    1.126
    """
    n = column.size
    run = max(5, math.ceil(math.sqrt(math.log10(n))))
    m_max = math.ceil(math.sqrt(n)) + run
    _, exponent = np.frexp(np.max(np.abs(column)))
    centred = np.ldexp(column, -int(exponent))
    centred -= centred.mean()
    centred -= centred.mean()  # what the rounding of the first mean left
    covariances = np.array([centred[: n - k] @ centred[k:] for k in range(m_max + 1)]) / n
    band = _POLITIS_WHITE_C * math.sqrt(math.log10(n) / n)
    inside = np.abs(covariances[1:] / covariances[0]) < band
    runs = np.lib.stride_tricks.sliding_window_view(inside, run).all(axis=1)
    if runs.any():
        bandwidth = min(2 * (int(np.argmax(runs)) + 1), m_max)  # m: the first lag of the run
    else:
        # The R code's m, the last lag outside the band, is then at least m_max - K + 1, and
        # 2 m at least m_max: ceil(sqrt(n)) + 2 >= K for n >= 9.
        bandwidth = m_max
    return _flat_top_block_length(covariances[: bandwidth + 1], n)


def _flat_top_block_length(covariances: NDArray[np.floating], n: int) -> float:
    """
    ``(2 G**2 / D)**(1/3) * n**(1/3)`` from the autocovariances ``R`` at lags ``0, ..., M``,
    ``M = len(covariances) - 1``: equation (14) of Politis and White (2004), before rounding.

    ``G = sum_{|k| <= M} lam(k / M) |k| R(k)`` and ``D = (4/3) g**2`` with
    ``g = sum_{|k| <= M} lam(k / M) R(k)``: equations (8) and (13), where ``D`` is that of
    the circular bootstrap, which is the moving block bootstrap's (page 61). ``lam`` is the
    flat-top window of Politis and Romano (1995): 1 up to 1/2, falling linearly to 0 at 1. The
    correction of Patton, Politis and White (2009) changes the ``D`` of the stationary
    bootstrap, not this one. ``inf`` where ``g`` is zero and ``G`` is not; 0 where ``G`` is zero.

    Examples
    --------
    Table 1 of Patton, Politis and White (2009) gives 13.12 for an AR(1) series with
    coefficient 0.7 and 200 rows. Its autocovariances are ``0.7**k / (1 - 0.49)``:

    >>> import numpy as np
    >>> round(_flat_top_block_length(0.7 ** np.arange(2001) / 0.51, 200), 2)
    13.12
    """
    bandwidth = covariances.size - 1
    lags = np.arange(1, bandwidth + 1)
    weights = np.clip(2.0 * (1.0 - lags / bandwidth), 0.0, 1.0)
    g = covariances[0] + 2.0 * float(weights @ covariances[1:])
    big_g = 2.0 * float((weights * lags) @ covariances[1:])
    if big_g == 0.0:
        return 0.0
    if g == 0.0:
        return math.inf
    if abs(big_g) < 1e150 * abs(float(g)):  # the square of G / g is finite
        return float((1.5 * (big_g / g) ** 2) ** (1 / 3) * n ** (1 / 3))
    # The same in logarithms, without the quotient or its square, which overflow. The
    # length is then far above any bound; past e**700, near the largest float, infinite.
    log_length = (math.log(1.5 * n) + 2.0 * (math.log(abs(big_g)) - math.log(abs(g)))) / 3.0
    return math.inf if log_length > 700.0 else math.exp(log_length)  # NaN stays NaN


def _create_block_indices(
    n: int,
    block_length: int,
    rng: np.random.Generator,
) -> NDArray[np.intp]:
    """
    Create bootstrap sample indices using moving block bootstrap.

    Samples overlapping blocks with replacement and concatenates them
    to form a bootstrap sample of approximately length n.

    Parameters
    ----------
    n : int
        Original sample size
    block_length : int
        Length of each block
    rng : np.random.Generator
        Random number generator

    Returns
    -------
    np.ndarray
        Indices for bootstrap sample (length may be slightly > n)
    """
    # Number of blocks we can form
    n_blocks = n - block_length + 1
    if n_blocks < 1:
        # Block length >= n, use entire series
        return np.arange(n)

    # Number of blocks needed to cover n observations
    n_blocks_needed = int(np.ceil(n / block_length))

    # Sample block start positions
    block_starts = rng.integers(0, n_blocks, size=n_blocks_needed)

    # Create indices by concatenating blocks
    indices: list[int] = []
    for start in block_starts:
        indices.extend(range(start, start + block_length))

    # Truncate to exactly n observations
    return np.array(indices[:n], dtype=np.intp)


@renamed_keywords(random_state="rng")
@keyword_only_after(2)
def moving_block_bootstrap(
    data: NDArray[np.floating],
    statistic_fn: Callable[[NDArray[np.floating]], float],
    n_bootstrap: int = 100,
    block_length: int | Literal["auto", "politis_white"] = "auto",
    alpha: float = 0.05,
    rng: np.random.Generator | int | None = None,
) -> BlockBootstrapResult:
    """
    Compute block bootstrap confidence interval for a statistic.

    Uses the Moving Block Bootstrap (MBB) to preserve temporal dependence
    when computing confidence intervals. Blocks of consecutive observations
    are sampled with replacement and concatenated.

    Knowledge Tier: [T1] - MBB is established for stationary time series. [T3] - the
    constant of the default block length.

    Parameters
    ----------
    data : np.ndarray
        Time series data. Shape: (n,) for 1D or (n, d) for multivariate.
        For 2D data, blocks are sampled along axis 0.
    statistic_fn : callable
        Function that computes a scalar statistic from data.
        Signature: fn(data) -> float
    n_bootstrap : int, default=100
        Number of bootstrap replications.
    block_length : int, "auto" or "politis_white", default="auto"
        Rows per block. ``"auto"`` is ``floor(n ** (1/3))`` (``compute_block_length``), a
        convention: the rate of the optimal length, with a constant of 1. It is too short for
        persistent data (see Notes). ``"politis_white"`` estimates the length from the data:
        Politis and White (2004), as Patton, Politis and White (2009) correct it, for the
        variance of the mean of the data; for 2D data, the largest over the columns that
        vary. It needs at least 9 rows of finite values.
    alpha : float, default=0.05
        Significance level for confidence interval (1 - alpha CI).
    rng : numpy.random.Generator, int or None, optional
        Seed of the bootstrap: an int gives the same interval at every call, a Generator
        is drawn from and advances, and None draws new resamples.

    Returns
    -------
    BlockBootstrapResult
        Bootstrap CI result including estimate, bounds, and diagnostics.

    Raises
    ------
    ValueError
        If data has fewer than 2 elements
        If n_bootstrap < 1
        If alpha not in (0, 1)
        If block_length < 1 (when an integer)
        If block_length is neither an integer nor one of "auto" and "politis_white". This
        error is also a ``TypeError``, which release 2.5.0 raised for such a value, though it
        took ``True`` for 1
        If block_length is "politis_white" and data has fewer than 9 rows, no column, or
        a value that is not finite
    TypeError
        If data holds complex numbers, durations or dates, which a cast to float would
        change without an error

    Notes
    -----
    **Algorithm** (Kunsch 1989):

    1. Compute original statistic: theta_hat = statistic_fn(data)
    2. Determine block length l (default: floor(n ** (1/3)))
    3. Form overlapping blocks: B_i = (data[i], ..., data[i+l-1])
    4. For b = 1 to n_bootstrap:
       - Sample k = ceil(n/l) blocks with replacement
       - Concatenate to form bootstrap sample
       - Compute theta_b* = statistic_fn(bootstrap_sample)
    5. CI from percentiles: [percentile(alpha/2), percentile(1-alpha/2)]

    **When to use**:

    - Time series with temporal dependence
    - Statistics computed on full series (mean, variance, quantiles)
    - Gate metrics where blocks preserve local structure

    **Caveats**:

    - Assumes approximate stationarity
    - Block length selection affects performance
    - For non-stationary data, consider tapered block bootstrap

    **Block length**: a block length of order ``n ** (1/3)`` minimizes the mean squared
    error of a block bootstrap variance; of order ``n ** (1/4)``, that of a one-sided
    distribution function, such as each end of the percentile interval here; and of order
    ``n ** (1/5)``, that of a symmetric two-sided one, ``P(|T| <= t)`` (Hall, Horowitz and
    Jing 1995). The constant depends on the dependence of the data. Neither rule here is
    shown to give this interval its best coverage; the coverage that follows is measured.
    For the mean of an AR(1) series of 200 rows (1,000 series, 500 replications
    each), the 95% interval covers 93.5%, 90.4% and 61.4% at coefficients 0, 0.5 and 0.9
    with the default, 5 rows, and 93.4%, 90.8% and 79.3% with ``"politis_white"``, which
    took 18 rows on average at 0.9. At 0.9 none of the fixed lengths 5, 10, 15, 20, 30, 40,
    50 and 60 covered more than 79.2%: there the percentile interval falls short of its level
    at every block length tried. With 800 rows, 71.0% and 85.1% at 0.9
    (``docs/audits/evidence_2.6.0/block_length/``).

    ``"politis_white"`` divides by an estimate of the spectral density at frequency zero.
    For a series whose density there is near zero, strongly negatively autocorrelated or
    differenced once too often, the estimate can be large, up to the upper bound
    ``ceil(min(3 * sqrt(n), n / 3))``: 43 rows, the bound, for ``[1, -1] * 100``, and 18
    rows of a bound of 30 for ``[1, -1] * 50``. It costs
    ``O(n ** 1.5)`` for each column, the autocovariances to lag ``ceil(sqrt(n)) + 5``.

    Example
    -------
    >>> import numpy as np
    >>> # AR(1) process (fixed seed for a reproducible doctest)
    >>> rng = np.random.default_rng(42)
    >>> n = 200
    >>> phi = 0.7
    >>> data = np.zeros(n)
    >>> for t in range(1, n):
    ...     data[t] = phi * data[t - 1] + rng.standard_normal()
    >>> result = moving_block_bootstrap(data, np.mean, n_bootstrap=500, rng=0)
    >>> bool(result.std_error > 0)
    True
    >>> bool(result.ci_lower < result.estimate < result.ci_upper)
    True

    References
    ----------
    Kunsch, H.R. (1989). The jackknife and the bootstrap for general
    stationary observations. Annals of Statistics, 17(3), 1217-1241.

    Hall, P., Horowitz, J.L. & Jing, B.-Y. (1995). On blocking rules for the
    bootstrap with dependent data. Biometrika, 82(3), 561-574.

    Politis, D.N. & White, H. (2004). Automatic block-length selection for the
    dependent bootstrap. Econometric Reviews, 23(1), 53-70; corrected by Patton, A.,
    Politis, D.N. & White, H. (2009), Econometric Reviews, 28(4), 372-375.

    Complexity: O(n_bootstrap * n * statistic_fn_complexity)

    See Also
    --------
    wild_cluster_bootstrap : For CV fold-level inference.
    """
    data = _real_numbers(data, "data")

    # Validate data shape
    if data.ndim == 0:
        raise ValueError("data must be at least 1-dimensional")

    n = data.shape[0]

    if n < 2:
        raise ValueError(f"data must have at least 2 elements, got {n}")

    # Validate n_bootstrap
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")

    # Validate alpha
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    # Determine block length
    check_option_or(
        "block_length",
        block_length,
        ("auto", "politis_white"),
        "an integer",
        (int, np.integer),
        error=InvalidOptionError,  # a TypeError too, as through 2.5.0
    )
    if isinstance(block_length, str):
        if block_length == "auto":
            bl = compute_block_length(n)
        else:
            bl = _politis_white_block_length(data)
    else:
        bl = int(block_length)
        if bl < 1:
            raise ValueError(f"block_length must be >= 1, got {block_length}")

    # Warn if block length is very large relative to n
    if bl > n // 2:
        import warnings

        warnings.warn(
            f"Block length ({bl}) is more than half the sample size ({n}). "
            f"Consider using a smaller block length for more bootstrap variability.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    # Initialize RNG
    rng = generator(rng)

    # Compute original estimate
    try:
        original_estimate = float(statistic_fn(data))
    except Exception as e:
        raise ValueError(f"statistic_fn failed on original data: {e}") from e

    # Bootstrap loop
    bootstrap_samples = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        # Create bootstrap indices
        indices = _create_block_indices(n, bl, rng)

        # Get bootstrap sample
        bootstrap_data = data[indices] if data.ndim == 1 else data[indices, :]

        # Compute statistic
        try:
            bootstrap_samples[b] = statistic_fn(bootstrap_data)
        except Exception:
            # If statistic fails on bootstrap sample, use NaN
            bootstrap_samples[b] = np.nan

    # Remove any failed bootstrap samples
    valid_samples = bootstrap_samples[~np.isnan(bootstrap_samples)]

    if len(valid_samples) < n_bootstrap * 0.5:
        import warnings

        warnings.warn(
            f"More than 50% of bootstrap samples failed. "
            f"Only {len(valid_samples)}/{n_bootstrap} valid samples.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    if len(valid_samples) < 2:
        raise ValueError(
            "Fewer than 2 valid bootstrap samples. Check that statistic_fn works on resampled data."
        )

    # Compute standard error
    std_error = float(np.std(valid_samples, ddof=1))

    # Compute confidence interval (percentile method)
    ci_lower = float(np.percentile(valid_samples, 100 * alpha / 2))
    ci_upper = float(np.percentile(valid_samples, 100 * (1 - alpha / 2)))

    return BlockBootstrapResult(
        estimate=original_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=alpha,
        std_error=std_error,
        n_bootstrap=n_bootstrap,
        block_length=bl,
        bootstrap_distribution=valid_samples,
    )


# =============================================================================
# Convenience functions for common statistics
# =============================================================================


@renamed_keywords(random_state="rng")
@keyword_only_after(1)
def bootstrap_ci_mean(
    data: NDArray[np.floating],
    n_bootstrap: int = 100,
    block_length: int | Literal["auto", "politis_white"] = "auto",
    alpha: float = 0.05,
    rng: np.random.Generator | int | None = None,
) -> BlockBootstrapResult:
    """
    Compute block bootstrap CI for the mean.

    Convenience wrapper around moving_block_bootstrap for the sample mean.

    Parameters
    ----------
    data : np.ndarray
        Time series data. Shape: (n,) for 1D.
    n_bootstrap : int, default=100
        Number of bootstrap replications.
    block_length : int, "auto" or "politis_white", default="auto"
        Block length for MBB, as in ``moving_block_bootstrap``.
    alpha : float, default=0.05
        Significance level (1 - alpha CI).
    rng : numpy.random.Generator, int or None, optional
        Seed of the bootstrap: an int gives the same interval at every call, a Generator
        is drawn from and advances, and None draws new resamples.

    Returns
    -------
    BlockBootstrapResult
        Bootstrap CI result for the mean.
    """
    return moving_block_bootstrap(
        data=data,
        statistic_fn=lambda x: float(np.mean(x)),
        n_bootstrap=n_bootstrap,
        block_length=block_length,
        alpha=alpha,
        rng=rng,
    )


@renamed_keywords(random_state="rng")
@keyword_only_after(1)
def bootstrap_ci_mae(
    errors: NDArray[np.floating],
    n_bootstrap: int = 100,
    block_length: int | Literal["auto", "politis_white"] = "auto",
    alpha: float = 0.05,
    rng: np.random.Generator | int | None = None,
) -> BlockBootstrapResult:
    """
    Compute block bootstrap CI for Mean Absolute Error.

    Convenience wrapper for MAE, commonly used in forecast evaluation.

    Parameters
    ----------
    errors : np.ndarray
        Forecast errors (actual - predicted). Shape: (n,)
    n_bootstrap : int, default=100
        Number of bootstrap replications.
    block_length : int, "auto" or "politis_white", default="auto"
        Block length for MBB, as in ``moving_block_bootstrap``. ``"politis_white"`` is
        estimated on the absolute errors, whose mean is the statistic.
    alpha : float, default=0.05
        Significance level (1 - alpha CI).
    rng : numpy.random.Generator, int or None, optional
        Seed of the bootstrap: an int gives the same interval at every call, a Generator
        is drawn from and advances, and None draws new resamples.

    Returns
    -------
    BlockBootstrapResult
        Bootstrap CI result for MAE.
    """
    # The MAE of resampled errors is the mean of the resampled absolute errors, so that the
    # absolute errors are the data, validated before any block length is chosen.
    return moving_block_bootstrap(
        data=np.abs(_real_numbers(errors, "errors")),
        statistic_fn=lambda x: float(np.mean(x)),
        n_bootstrap=n_bootstrap,
        block_length=block_length,
        alpha=alpha,
        rng=rng,
    )


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    "BlockBootstrapResult",
    "compute_block_length",
    "moving_block_bootstrap",
    "bootstrap_ci_mean",
    "bootstrap_ci_mae",
]
