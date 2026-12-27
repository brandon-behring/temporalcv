"""
Statistical Tests Module.

Implements statistical tests for forecast evaluation:

- **Diebold-Mariano test** (DM 1995): Compare predictive accuracy of two models
- **Giacomini-White test** (GW 2006): Test conditional predictive ability
- **Clark-West test** (CW 2007): Compare nested models (bias-corrected)
- **Pesaran-Timmermann test** (PT 1992): Test directional accuracy
- **HAC variance** (Newey-West 1987): Correct for serial correlation in h>1 forecasts
- **Self-normalized variance** (Shao 2010): Bandwidth-free variance estimation

Knowledge Tiers
---------------
[T1] DM test core methodology (Diebold & Mariano 1995)
[T1] GW test conditional predictive ability (Giacomini & White 2006)
[T1] CW test for nested models (Clark & West 2007)
[T1] Harvey small-sample adjustment (Harvey et al. 1997)
[T1] HAC variance with Bartlett kernel (Newey & West 1987)
[T1] Self-normalized variance (Shao 2010, Lobato 2001)
[T1] PT test, 2-class (section 1) and 3-class (section 2) statistics (Pesaran & Timmermann 1992)
[T1] Automatic bandwidth selection (Andrews 1991)
[T2] Self-normalized critical values (simulation-derived)
[T2] Minimum sample size n >= 30 for DM, CW and PT (30 non-zero actual values in PT's
     2-class mode), n >= 50 effective observations for GW

Example
-------
>>> import numpy as np
>>> from temporalcv.statistical_tests import dm_test, gw_test, pt_test
>>> rng = np.random.default_rng(0)
>>> n = 100
>>> # Model has smaller errors than the baseline (lower loss)
>>> model_errors = rng.normal(0.0, 1.0, n)
>>> baseline_errors = rng.normal(0.0, 1.5, n)
>>>
>>> # Compare model to baseline (unconditional)
>>> result = dm_test(errors_1=model_errors, errors_2=baseline_errors, horizon=2)
>>> isinstance(result.statistic, float) and 0.0 <= result.pvalue <= 1.0
True
>>>
>>> # Test conditional predictive ability
>>> gw_result = gw_test(errors_1=model_errors, errors_2=baseline_errors, n_lags=1)
>>> 0.0 <= gw_result.r_squared <= 1.0 and 0.0 <= gw_result.pvalue <= 1.0
True
>>>
>>> # Test directional accuracy
>>> actual_changes = rng.normal(0.0, 1.0, n)
>>> predicted_changes = actual_changes + rng.normal(0.0, 0.5, n)
>>> pt_result = pt_test(actuals=actual_changes, predictions=predicted_changes, move_threshold=0.01)
>>> 0.0 <= pt_result.accuracy <= 1.0
True

References
----------
[T1] Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy.
     Journal of Business & Economic Statistics, 13(3), 253-263.
[T1] Giacomini, R. & White, H. (2006). Tests of Conditional Predictive Ability.
     Econometrica, 74(6), 1545-1578.
[T1] Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality
     of prediction mean squared errors. International Journal of Forecasting,
     13(2), 281-291.
[T1] Pesaran, M.H. & Timmermann, A. (1992). A simple nonparametric test
     of predictive performance. Journal of Business & Economic Statistics,
     10(4), 461-465.
[T1] Newey, W.K. & West, K.D. (1987). A simple, positive semi-definite,
     heteroskedasticity and autocorrelation consistent covariance matrix.
     Econometrica, 55(3), 703-708.
[T1] Andrews, D.W.K. (1991). Heteroskedasticity and autocorrelation consistent
     covariance matrix estimation. Econometrica, 59(3), 817-858.
"""

from __future__ import annotations

import functools
import itertools
import math
import numbers
import sys
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, ClassVar, Literal, NamedTuple, SupportsInt, TypeVar, cast

import numpy as np
from scipy import stats
from scipy.linalg import solve_triangular

from temporalcv._keyword_only import keyword_only_after
from temporalcv._optional import arch_scale, import_arch
from temporalcv._renamed import renamed_fields, renamed_keywords
from temporalcv._rng import check_seed
from temporalcv._serialization import _jsonify, result_to_dict
from temporalcv._stacklevel import find_stack_level
from temporalcv._typing import ArrayLike, as_array
from temporalcv._validation import as_vector, checked_threshold
from temporalcv._validation import check_option as _check_option

# =============================================================================
# Result dataclasses
# =============================================================================


@renamed_fields(h="horizon")
@dataclass(frozen=True, slots=True)
class DMTestResult:
    """
    Result from Diebold-Mariano test.

    Attributes
    ----------
    statistic : float
        DM test statistic (asymptotically N(0,1) under H0 for HAC;
        non-standard distribution for self-normalized)
    pvalue : float
        P-value for the test
    horizon : int
        Forecast horizon used
    n : int
        Number of observations
    loss : str
        Loss function used ("squared" or "absolute")
    alternative : str
        Alternative hypothesis ("two-sided", "less", "greater")
    harvey_adjusted : bool
        Whether Harvey et al. (1997) small-sample adjustment was applied
    mean_loss_diff : float
        Mean loss differential (positive = model 1 has higher loss)
    variance_method : str
        Variance estimation method ("hac" or "self_normalized")
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    statistic: float
    pvalue: float
    horizon: int
    n: int
    loss: str
    alternative: str
    harvey_adjusted: bool
    mean_loss_diff: float
    variance_method: str = "hac"  # Default for backward compatibility

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)

    def __str__(self) -> str:
        """Format result as string."""
        sig = (
            "***"
            if self.pvalue < 0.01
            else "**"
            if self.pvalue < 0.05
            else "*"
            if self.pvalue < 0.10
            else ""
        )
        return f"DM({self.horizon}): {self.statistic:.3f} (p={self.pvalue:.4f}){sig}"

    @property
    def significant_at_05(self) -> bool:
        """Is result significant at alpha=0.05?"""
        return self.pvalue < 0.05

    @property
    def significant_at_01(self) -> bool:
        """Is result significant at alpha=0.01?"""
        return self.pvalue < 0.01


@dataclass(frozen=True, slots=True)
class PTTestResult:
    """
    Result from Pesaran-Timmermann directional accuracy test.

    Attributes
    ----------
    statistic : float
        PT test statistic (z-score, asymptotically N(0,1) under H0)
    pvalue : float
        P-value (one-sided: testing if better than random)
    accuracy : float
        Observed directional accuracy
    expected : float
        Expected accuracy under null hypothesis (independence)
    n : int
        Number of observations
    n_classes : int
        Number of direction classes (2 or 3)
    variance_method : str
        The variance of the statistic: "independence", or with three classes
        "observed" (``pt_test``). ``SCHEMA_VERSION`` is 2 since 2.6.0, when this
        field was added as the last.
    """

    SCHEMA_VERSION: ClassVar[int] = 2

    statistic: float
    pvalue: float
    accuracy: float
    expected: float
    n: int
    n_classes: int
    variance_method: str = "independence"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)

    def __str__(self) -> str:
        """Format result as string."""
        sig = (
            "***"
            if self.pvalue < 0.01
            else "**"
            if self.pvalue < 0.05
            else "*"
            if self.pvalue < 0.10
            else ""
        )
        return f"PT: {self.accuracy:.1%} vs {self.expected:.1%} expected (z={self.statistic:.3f}, p={self.pvalue:.4f}){sig}"

    @property
    def significant_at_05(self) -> bool:
        """Is directional accuracy significantly better than random?"""
        return self.pvalue < 0.05

    @property
    def skill(self) -> float:
        """Directional skill = accuracy - expected."""
        return self.accuracy - self.expected


@dataclass(frozen=True, slots=True)
class GWTestResult:
    """
    Result from Giacomini-White test for conditional predictive ability.

    The GW test examines whether past loss differentials can predict which
    forecast will be more accurate in the future. Unlike the DM test which
    tests *unconditional* equal predictive ability (average performance),
    the GW test examines *conditional* predictive ability.

    Attributes
    ----------
    statistic : float
        GW test statistic, asymptotically χ²(q) under H0. At ``horizon = 1`` it is
        n × R²; at a longer horizon it is the Wald statistic with a covariance
        that allows for correlation up to lag ``horizon - 1``.
    pvalue : float
        P-value for the test
    r_squared : float
        Uncentered R-squared of the regression of one on the products of the
        instruments and the loss differential. The statistic is ``n * r_squared``
        only at ``horizon = 1``.
    n : int
        Effective sample size: the observations that have all their instruments
    n_lags : int
        Number of lagged loss differentials among the instruments
    q : int
        Degrees of freedom: the number of products of instruments and loss
        differential, 1 + n_lags, less those that are combinations of the others
        in the sample, and 0 where the loss differential is zero in every period
        tested (since 2.6.0; 1 + n_lags in every case before)
    loss : str
        Loss function used ("squared" or "absolute")
    alternative : str
        Alternative hypothesis ("two-sided", "less", "greater")
    mean_loss_diff : float
        Mean loss differential over the ``n`` periods tested (positive = model 1
        has higher loss), of the differentials as the test forms them: each is
        rounded in the unit of its period, and is zero where it is within the
        precision of the losses. It is computed relative to the largest
        differential, in two passes, and is within ``(n + 2) * eps`` times the
        root mean square of the differentials about their mean, and ``eps`` of
        itself, of their exact mean; a differential below ``2**-1022`` of the
        largest may first lose its last digits. Where the exact mean may be below
        ``2**-1021``, or is within its precision of zero, it is that mean rounded
        once: below the smallest normal float, ``2**-1022``, a subnormal float or
        a zero of the mean's sign. The one-sided alternatives take their
        direction from the mean, where it is beyond its precision. Through 2.5.0
        it included the first ``n_lags`` periods, which are instruments only.
    horizon : int
        Forecast horizon the test was run for. The instruments are the loss
        differentials known ``horizon`` periods before each observation.

    Notes
    -----
    **Interpretation**:

    - If GW rejects but DM does not: Models have equal *average* accuracy,
      but one is conditionally superior given recent performance.
    - If both reject: One model is unconditionally and conditionally better.
    - If neither rejects: No detectable difference in predictive ability.

    **Key insight**: R² measures how predictable the loss differential is.
    High R² means forecasters could improve by switching between models
    based on recent relative performance.

    References
    ----------
    [T1] Giacomini, R. & White, H. (2006). Tests of Conditional Predictive
         Ability. Econometrica, 74(6), 1545-1578.
    """

    SCHEMA_VERSION: ClassVar[int] = 2

    statistic: float
    pvalue: float
    r_squared: float
    n: int
    n_lags: int
    q: int
    loss: str
    alternative: str
    mean_loss_diff: float
    horizon: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)

    def __str__(self) -> str:
        """Format result as string."""
        sig = (
            "***"
            if self.pvalue < 0.01
            else "**"
            if self.pvalue < 0.05
            else "*"
            if self.pvalue < 0.10
            else ""
        )
        horizon = "" if self.horizon == 1 else f", h={self.horizon}"
        return (
            f"GW({self.n_lags}{horizon}): {self.statistic:.3f} "
            f"(p={self.pvalue:.4f}, R²={self.r_squared:.3f}){sig}"
        )

    @property
    def significant_at_05(self) -> bool:
        """Is result significant at alpha=0.05?"""
        return self.pvalue < 0.05

    @property
    def significant_at_01(self) -> bool:
        """Is result significant at alpha=0.01?"""
        return self.pvalue < 0.01

    @property
    def conditional_predictability(self) -> bool:
        """Is there evidence of conditional predictability at 5% level?"""
        return self.significant_at_05


@renamed_fields(h="horizon")
@dataclass(frozen=True, slots=True)
class CWTestResult:
    """
    Result from Clark-West test for nested model comparison.

    The CW test adjusts the DM test for the bias caused by estimating
    extra parameters in the unrestricted model that have true value zero.
    This bias makes the unrestricted model appear worse than it truly is.

    For nested models (where the restricted model is a special case of the
    unrestricted model), use cw_test() instead of dm_test().

    Attributes
    ----------
    statistic : float
        CW test statistic (asymptotically N(0,1) under H0)
    pvalue : float
        P-value for the test
    horizon : int
        Forecast horizon used
    n : int
        Number of observations
    loss : str
        Loss function used ("squared", the only one supported)
    alternative : str
        Alternative hypothesis ("two-sided", "less", "greater")
    harvey_adjusted : bool
        Whether Harvey et al. (1997) small-sample adjustment was applied
    mean_loss_diff : float
        Mean unadjusted loss differential E[d_t]
        (positive = unrestricted model has higher loss)
    mean_loss_diff_adjusted : float
        Mean adjusted loss differential E[d*_t] after CW correction
        (removes parameter estimation noise)
    adjustment_magnitude : float
        Mean of (ŷ_restricted - ŷ_unrestricted)² — the noise removed
    variance_method : str
        Variance estimation method ("hac", "self_normalized" or "clark_west")

    Notes
    -----
    **When to use CW vs DM**:

    - Use DM test for non-nested models (e.g., ARIMA vs Random Forest)
    - Use CW test for nested models (e.g., AR(2) vs AR(1), Full vs Reduced)

    **The adjustment**: d*_t = d_t - (ŷ_r - ŷ_u)²

    The term (ŷ_r - ŷ_u)² captures the noise cost of estimating extra
    parameters with true value zero. When the restriction is true (extra
    parameters don't help), E[d_t] > 0 spuriously, but E[d*_t] ≈ 0.

    References
    ----------
    [T1] Clark, T.E. & West, K.D. (2007). Approximately normal tests for
         equal predictive accuracy in nested models. Journal of Econometrics,
         138(1), 291-311.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    statistic: float
    pvalue: float
    horizon: int
    n: int
    loss: str
    alternative: str
    harvey_adjusted: bool
    mean_loss_diff: float
    mean_loss_diff_adjusted: float
    adjustment_magnitude: float
    variance_method: str = "hac"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)

    def __str__(self) -> str:
        """Format result as string."""
        sig = (
            "***"
            if self.pvalue < 0.01
            else "**"
            if self.pvalue < 0.05
            else "*"
            if self.pvalue < 0.10
            else ""
        )
        return (
            f"CW({self.horizon}): {self.statistic:.3f} (p={self.pvalue:.4f}, "
            f"adj={self.adjustment_magnitude:.4f}){sig}"
        )

    @property
    def significant_at_05(self) -> bool:
        """Is result significant at alpha=0.05?"""
        return self.pvalue < 0.05

    @property
    def significant_at_01(self) -> bool:
        """Is result significant at alpha=0.01?"""
        return self.pvalue < 0.01

    @property
    def adjustment_ratio(self) -> float:
        """Ratio of adjustment to unadjusted loss differential magnitude."""
        if abs(self.mean_loss_diff) < 1e-10:
            return float("inf") if self.adjustment_magnitude > 0 else 0.0
        return self.adjustment_magnitude / abs(self.mean_loss_diff)


# =============================================================================
# HAC Variance Estimation
# =============================================================================


def _bartlett_kernel(j: int, bandwidth: int) -> float:
    """
    Bartlett kernel weight for lag j.

    Parameters
    ----------
    j : int
        Lag index (non-negative)
    bandwidth : int
        Kernel bandwidth

    Returns
    -------
    float
        Kernel weight in [0, 1]
    """
    if abs(j) <= bandwidth:
        return 1.0 - abs(j) / (bandwidth + 1)
    return 0.0


def _dm_hac_variance(
    d: ArrayLike,
    bandwidth: int | None = None,
) -> float:
    """
    Variance of the mean of ``d`` with Bartlett weights and ``n - j`` divisors.

    Uses Newey-West estimator with Bartlett kernel.

    Parameters
    ----------
    d : np.ndarray
        Series (typically loss differential for DM test)
    bandwidth : int, optional
        Kernel bandwidth. If None, uses ``floor(4 * (n/100)^(2/9))`` lags,
        at least 1. Newey and West (1994, eq. 2.2) use this formula as the
        pilot lag of their data-driven bandwidth; here, as in statsmodels,
        it is used directly as the number of lags.

    Returns
    -------
    float
        HAC variance estimate

    Notes
    -----
    ``cw_test`` and the deprecated ``compute_hac_variance`` use this estimator.
    ``dm_test`` and ``compute_dm_influence`` used it until 2.5.0; they now use unit
    weights (``_dm_variance_of_mean``).

    Complexity: O(n × bandwidth)

    See Also
    --------
    temporalcv.hac : The general HAC module (kernels, matrix-accepting
        long-run covariance, sandwich SEs, prewhitening). This function does
        not delegate to it: it uses sum/(n-j) autocovariances and
        4*(n/100)^(2/9) lags (Newey and West's 1994 pilot lag, used directly).
    """
    d = as_array(d)
    n = len(d)
    d_demeaned = d - np.mean(d)

    # Automatic lag count: Newey and West's (1994) pilot lag, used directly
    if bandwidth is None:
        bandwidth = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))

    # Compute autocovariances
    gamma = np.zeros(bandwidth + 1)
    for j in range(bandwidth + 1):
        if j == 0:
            gamma[j] = np.mean(d_demeaned**2)
        else:
            gamma[j] = np.mean(d_demeaned[j:] * d_demeaned[:-j])

    # Apply Bartlett kernel weights
    variance = gamma[0]
    for j in range(1, bandwidth + 1):
        weight = _bartlett_kernel(j, bandwidth)
        variance += 2 * weight * gamma[j]

    return float(variance / n)


def _whole_number(value: object, name: str) -> int:
    """
    Return ``value`` as an ``int`` when it is a whole number; raise naming ``name`` if not.

    A count that arrives as ``2.0`` or as a NumPy integer is accepted and becomes a
    Python ``int``, which cannot overflow in later arithmetic as ``np.int8`` can.
    Whether the number is whole is decided in its own type, so a fraction that only
    rounds to a whole number is refused. ``True`` and ``False`` are not counts.

    Parameters
    ----------
    value : object
        What the caller passed.
    name : str
        The name of the argument, for the message.

    Returns
    -------
    int
        The same number.

    Raises
    ------
    TypeError
        If ``value`` is not a real number, or is a boolean or a time difference.
    ValueError
        If it is not finite or has a fractional part.

    Examples
    --------
    >>> import numpy as np
    >>> from fractions import Fraction
    >>> _whole_number(np.int8(100), "h"), _whole_number(2.0, "h"), _whole_number(Fraction(6, 2), "h")
    (100, 2, 3)
    >>> _whole_number(2.5, "h")
    Traceback (most recent call last):
        ...
    ValueError: h must be a whole number, got 2.5
    >>> _whole_number(True, "h")
    Traceback (most recent call last):
        ...
    TypeError: h must be a whole number, got bool
    >>> with np.errstate(invalid="raise"):
    ...     _whole_number(np.float64("inf"), "h")
    Traceback (most recent call last):
        ...
    ValueError: h must be a whole number, got np.float64(inf)
    """
    not_a_count = isinstance(value, (bool, np.bool_, np.timedelta64))
    if not_a_count or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a whole number, got {type(value).__name__}")
    if isinstance(value, numbers.Integral):
        return int(value)
    try:
        finite = math.isfinite(value)
    except OverflowError:  # a Fraction too large for a float is finite
        finite = True
    # The remainder is taken in the value's own type, and only of a finite value: the
    # remainder of a NumPy infinity raises under np.errstate(invalid="raise").
    if not finite or value % 1 != 0:
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(cast(SupportsInt, value))


_F = TypeVar("_F", bound=Callable[..., Any])


def _underflow_ignored(function: _F) -> _F:
    """
    Run ``function`` with NumPy's floating-point underflow ignored, as is NumPy's default.

    Values that fall below the smallest float are part of the arithmetic of this module:
    the bounds on its rounding allow for them. A caller's ``np.errstate(under="raise")``
    should not turn them into errors. The frame it adds is the package's, so a warning of
    the function still names the caller's line (``find_stack_level``).
    """

    @functools.wraps(function)
    def ignoring_underflow(*args: Any, **kwargs: Any) -> Any:
        with np.errstate(under="ignore"):
            return function(*args, **kwargs)

    return cast(_F, ignoring_underflow)


_InputSteps = tuple[np.ndarray | None, np.ndarray | None]


def _loss_input(values: ArrayLike, name: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Return a double vector and its original last-place widths if it was less precise."""
    source = as_array(values)
    vector = as_vector(source, name, allow_empty=True, allow_nan=True)
    if source.dtype.kind == "f" and source.itemsize < vector.itemsize:
        info = np.finfo(source.dtype)
        # Below the smallest normal value the spacing stops shrinking.
        return vector, np.maximum(float(info.eps) * np.abs(vector), float(info.smallest_subnormal))
    return vector, None


class _Differential(NamedTuple):
    """
    A loss differential divided by a power of two, and how precisely its values are known.

    Each error is taken as known to one unit in its last place. For doubles the uncertainty
    bounds how far the value can move, together with the rounding of the arithmetic
    that formed it: ``6 * eps * (e1**2 + e2**2)`` for squared loss and
    ``2 * eps * (|e1| + |e2|)`` for absolute loss, in the unit of the losses, and that
    divided by ``2 ** exponent`` in the unit of ``values``. Below ``2**-1022`` the last
    place of a float is ``q = 2**-1074`` whatever its size, which exceeds ``eps * |e|`` by
    ``x = q - eps * |e|``. A subnormal error therefore adds ``x`` (absolute loss) or
    ``x * ((2 + 2 * eps) * |e| + q)`` (squared loss). Both are zero at ``2**-1022``, so the
    precision does not jump there. For half and single precision inputs, the effect of
    their original last place is added to this double precision bound.
    The uncertainty is zero where ``|e1| = |e2|``: a change
    of units moves two errors of the same size alike, and their losses stay equal.

    Attributes
    ----------
    values : np.ndarray
        ``(L(e1) - L(e2)) / 2 ** exponent``. The largest absolute value is at least 1/2 and
        below 1, unless every value is zero.
    exponent : int
        The power of two that restores the unit of the losses.
    uncertainty_sum, uncertainty_max : float
        Upper bounds on the sum and on the largest of the uncertainties, found without
        computing them one by one. They may count the periods where ``|e1| = |e2|``, and
        may be infinite.
    uncertainty : callable
        Returns the uncertainty of each value.

    Examples
    --------
    >>> import numpy as np
    >>> differential = _Differential(np.array([0.5, -0.25]), 3, 0.0, 0.0, lambda: np.zeros(2))
    >>> differential.in_loss_units(0.5)  # 0.5 * 2 ** 3
    4.0
    """

    values: np.ndarray
    exponent: int
    uncertainty_sum: float
    uncertainty_max: float
    uncertainty: Callable[[], np.ndarray]

    def in_loss_units(self, value: float) -> float:
        """
        Return ``value * 2 ** exponent``, rounded once: to 0 or to infinity beyond the floats.

        Examples
        --------
        >>> import numpy as np
        >>> _Differential(np.zeros(1), -1080, 0.0, 0.0, lambda: np.zeros(1)).in_loss_units(0.75)
        0.0
        """
        with np.errstate(over="ignore", under="ignore"):
            return float(np.ldexp(value, self.exponent))


_NOT_FINITE = (
    "The loss differential is not finite: the errors are so large that a difference of "
    "their losses overflows (for squared loss, above about 1.3e154). Rescale the errors."
)


def _largest_magnitude(errors: np.ndarray, name: str) -> float:
    """
    Return the largest ``|error|``, and raise ``ValueError`` naming ``name`` if one is not finite.

    Examples
    --------
    >>> import numpy as np
    >>> _largest_magnitude(np.array([1.0, -3.0]), "errors_1")
    3.0
    >>> _largest_magnitude(np.array([1.0, np.nan]), "errors_1")
    Traceback (most recent call last):
        ...
    ValueError: errors_1 must be finite: it holds NaN or an infinity.
    """
    high, low = float(errors.max(initial=0.0)), float(errors.min(initial=0.0))
    if not (math.isfinite(high) and math.isfinite(low)):  # max and min carry NaN through
        raise ValueError(f"{name} must be finite: it holds NaN or an infinity.")
    return max(high, -low)


def _each_uncertainty(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    loss: str,
    exponent: int,
    exact: np.ndarray | None = None,
    steps: _InputSteps = (None, None),
) -> np.ndarray:
    """
    The uncertainty of each value of the differential, in the unit ``2 ** exponent``.

    Zero where the loss difference is exact: by default where ``|e1| = |e2|``, or where
    ``exact`` says. The errors are divided by a power of two near the largest error of the
    other periods first, so that their squares neither overflow nor vanish.

    Examples
    --------
    >>> import numpy as np
    >>> u = _each_uncertainty(np.array([3.0, 1.0]), np.array([1.0, -1.0]), "squared", 0)
    >>> (u / np.finfo(float).eps).tolist()  # 6 * (9 + 1), and 0 where |e1| = |e2|
    [60.0, 0.0]
    """
    eps = float(np.finfo(float).eps)
    first, second = np.abs(errors_1), np.abs(errors_2)
    equal = first == second if exact is None else exact
    any_equal = bool(equal.any())
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if loss == "squared":
            largest = np.maximum(first, second)
            if any_equal:
                np.copyto(largest, 0.0, where=equal)
            unit = math.frexp(float(largest.max(initial=0.0)))[1]
            excess_1, excess_2 = _subnormal_excess(first, unit), _subnormal_excess(second, unit)
            last = math.ldexp(1.0, -1074 - unit)  # 2**-1074 in the unit 2**unit
            _times_power_of_two(first, -unit)
            _times_power_of_two(second, -unit)
            size = 6.0 * eps * (first * first + second * second)
            # An error known to d = eps |e| + x, x <= q, has a square known to
            # 2 d |e| + d**2 = 2 eps e**2 + (eps e)**2 + x (2 |e| + 2 eps |e| + x)
            size += excess_1 * ((2.0 + 2.0 * eps) * first + last)
            size += excess_2 * ((2.0 + 2.0 * eps) * second + last)
            _times_power_of_two(size, 2 * unit - exponent)
            uncertainty = size
        else:
            excess = _subnormal_excess(first, exponent) + _subnormal_excess(second, exponent)
            # 2 * eps = 2**-51, applied with the change of unit so that nothing overflows
            # or vanishes before the sum
            _times_power_of_two(first, -exponent - 51)
            _times_power_of_two(second, -exponent - 51)
            uncertainty = first + second
            uncertainty += excess
        # A step s in an input e changes its square by at most s * (2 |e| + s).
        # Even the smallest float16 or float32 step can be squared in double
        # precision before the change of unit.
        for error, step in zip((errors_1, errors_2), steps):
            if step is not None:
                change = step * (2.0 * np.abs(error) + step) if loss == "squared" else step
                uncertainty += np.ldexp(change, -exponent)
        if any_equal:
            np.copyto(uncertainty, 0.0, where=equal)  # also where the scaling overflowed
    return np.asarray(uncertainty)


def _subnormal_excess(sizes: np.ndarray, unit: int) -> np.ndarray:
    """
    ``(2**-1074 - eps * size) / 2**unit`` for sizes below ``2**-1022``, and 0 for the rest.

    A float below ``2**-1022`` is known to its last place, ``2**-1074``, which exceeds
    ``eps`` times its size by this much. At ``2**-1022`` the excess is zero, so the
    precision of the errors has no jump there. A size times ``2**1022`` is exact and below
    one.

    Examples
    --------
    >>> import numpy as np
    >>> sizes = np.array([0.0, 2.0**-1023, 2.0**-1022, 1.0])
    >>> (_subnormal_excess(sizes, -1074)).tolist()  # in units of 2**-1074
    [1.0, 0.5, 0.0, 0.0]
    """
    small = sizes < 2.0**-1022
    if not small.any():  # the common case, without the arithmetic below
        return np.zeros(sizes.shape)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        excess = np.ldexp(1.0 - np.ldexp(sizes, 1022), -1074 - unit)
    return np.where(small, excess, 0.0)


def _quick_squared_differential(
    errors_1: np.ndarray, errors_2: np.ndarray, top: float
) -> _Differential | None:
    """
    The squared-loss differential of errors between ``2**-480`` and ``2**480`` in size.

    ``e1 - e2`` and ``e1 + e2`` neither overflow nor lose digits to underflow: a sum or a
    difference that falls among the subnormal floats is exact. Both are divided by
    ``2**u``, the power of two just above the largest error ``top``, before their product
    is taken, so that no product overflows. Returns ``None`` where a product falls below
    ``2**-1022`` while ``|e1| != |e2|`` and every error whose loss differs is below
    ``2**(u - 1)``: that product lost digits to underflow, and
    ``_rescaled_squared_differential``, which divides by the largest of the errors whose
    losses differ, keeps them. Where this function returns values, they are those of that
    function, bit for bit. Also returns ``None`` where the largest value is below
    ``2**(2u - 900)``.

    The bounds on the uncertainties come from ``(e1 - e2)**2 + (e1 + e2)**2``, which is
    ``2 * (e1**2 + e2**2)``: a sum of squares in one pass, and the largest factors.
    """
    n = errors_1.size
    eps = float(np.finfo(float).eps)
    u = math.frexp(top)[1]  # from -479 to 481, so 2**-u is a normal float
    with np.errstate(under="ignore"):
        raw = errors_1 - errors_2
        total = errors_1 + errors_2
        raw *= 2.0**-u
        total *= 2.0**-u
        # Squares that underflow are each below 2**-1022.
        squares = float(np.einsum("i,i->", raw, raw)) + float(np.einsum("i,i->", total, total))
        squares = squares * (1.0 + 2.0 * n * eps) + n * 2.0**-1022
        largest_square = _largest_magnitude(raw, "e1 - e2") ** 2
        largest_square += _largest_magnitude(total, "e1 + e2") ** 2
        raw *= total
    largest = _largest_magnitude(raw, "the differential")
    if largest == 0.0 and np.array_equal(np.abs(errors_1), np.abs(errors_2)):
        return _Differential(raw, 0, 0.0, 0.0, lambda: np.zeros(n))
    if largest < 2.0**-900:  # also every product vanished where |e1| != |e2|
        return None
    np.abs(raw, out=total)  # the sums are no longer needed
    if total.min() < 2.0**-1022:
        # Products below the normal floats: zeros where |e1| = |e2|, which are exact, or
        # products that lost digits. Those matter only where _rescaled_squared_differential
        # divides by a smaller power of two, where every error whose loss differs is below
        # 2**(u - 1); otherwise its arithmetic is this one.
        small = np.flatnonzero(total < 2.0**-1022)
        if np.any(np.abs(errors_1[small]) != np.abs(errors_2[small])):
            first, second = np.abs(errors_1), np.abs(errors_2)
            differ = first != second
            np.maximum(first, second, out=first)
            if np.max(first, where=differ, initial=0.0) < 2.0 ** (u - 1):
                return None
    scale = math.frexp(largest)[1]
    with np.errstate(under="ignore"):
        raw *= 2.0**-scale
    exponent = 2 * u + scale  # the values are the products over 2**exponent
    # 6 * eps * (e1**2 + e2**2) is 3 * eps * 2**(2u) times the sum of squares of raw and
    # total as divided here: in the unit 2**exponent, 3 * eps * 2**-scale times it
    unit = 3.0 * eps * 2.0**-scale
    return _Differential(
        raw,
        exponent,
        unit * squares,
        unit * largest_square,
        lambda: _each_uncertainty(errors_1, errors_2, "squared", exponent),
    )


def _rescaled_squared_differential(errors_1: np.ndarray, errors_2: np.ndarray) -> _Differential:
    """
    The squared-loss differential of errors of any size.

    The errors of the periods where ``|e1| != |e2|`` are divided by a power of two near the
    largest of them, which is exact unless a value falls among the subnormal floats: their
    products are then below 1 and at least ``2**-55`` for the largest. The periods where
    ``|e1| = |e2|`` have a differential of exactly zero.
    """
    first, second = np.abs(errors_1), np.abs(errors_2)
    equal = first == second
    largest = np.maximum(first, second)
    np.copyto(largest, 0.0, where=equal)
    unit = math.frexp(float(largest.max(initial=0.0)))[1]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        one, two = np.ldexp(errors_1, -unit), np.ldexp(errors_2, -unit)
        raw = (one - two) * (one + two)
        np.copyto(raw, 0.0, where=equal)  # also where the scaling overflowed
        scale = math.frexp(_largest_magnitude(raw, "the differential"))[1]
        values = np.ldexp(raw, -scale)
    exponent = 2 * unit + scale
    uncertainty = _each_uncertainty(errors_1, errors_2, "squared", exponent)
    return _Differential(
        values,
        exponent,
        float(uncertainty.sum()),
        float(uncertainty.max(initial=0.0)),
        lambda: uncertainty,
    )


def _times_power_of_two(x: np.ndarray, k: int) -> None:
    """
    Multiply ``x`` by ``2**k`` in place: exact, unless a value falls among the subnormal floats.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([3.0, 2.0**-1074])
    >>> _times_power_of_two(x, 1074)
    >>> float(x[1])
    1.0
    """
    with np.errstate(over="ignore", under="ignore"):
        if -1022 <= k <= 1023:
            x *= 2.0**k
        else:
            np.ldexp(x, k, out=x)


def _ldexp_or_infinity(x: float, k: int) -> float:
    """
    ``x * 2**k`` for ``x >= 0``, infinite where it overflows.

    Examples
    --------
    >>> _ldexp_or_infinity(1.0, 2000), _ldexp_or_infinity(3.0, -1)
    (inf, 1.5)
    """
    try:
        return math.ldexp(x, k)
    except OverflowError:
        return math.inf


def _absolute_differential(errors_1: np.ndarray, errors_2: np.ndarray) -> _Differential:
    """
    The absolute-loss differential: ``|e1| - |e2|``, exactly zero where they are equal.

    The subtraction cannot overflow, and is exact where its result is subnormal.
    """
    n = errors_1.size
    eps = float(np.finfo(float).eps)
    raw = np.abs(errors_1)
    second = np.abs(errors_2)
    top_1, top_2 = float(raw.max(initial=0.0)), float(second.max(initial=0.0))
    # Errors below 2**-1022 are known to 2**-1074, which exceeds eps times their size by
    # 2**-1074 - eps * |e|. In units of 2**-1074 the sizes are whole numbers below 2**52.
    small_1, small_2 = raw < 2.0**-1022, second < 2.0**-1022
    count = int(np.count_nonzero(small_1) + np.count_nonzero(small_2))
    excess = float(count)  # the sum of the excesses, in units of 2**-1074: 1 for a zero
    if count and count > n * 2 - np.count_nonzero(raw) - np.count_nonzero(second):
        # Errors that are subnormal and not zero: gathered only where there are some
        multiples = float(
            np.ldexp(raw[small_1], 1074).sum() + np.ldexp(second[small_2], 1074).sum()
        )
        excess = max(count - math.ldexp(multiples, -52) * (1.0 - 2.0 * n * eps), 0.0)
    # The sum of the sizes, in a unit 2**unit where it cannot overflow
    unit = 0
    if n * max(top_1, top_2) >= 2.0**1000:
        unit = math.frexp(max(top_1, top_2))[1]
        with np.errstate(under="ignore"):  # the smallest sizes may vanish: they are added below
            sizes = float(np.ldexp(raw, -unit).sum()) + float(np.ldexp(second, -unit).sum())
        sizes += n * 2.0**-1074
    else:
        sizes = float(raw.sum()) + float(second.sum())
    sizes *= 1.0 + 2.0 * n * eps
    raw -= second
    largest = _largest_magnitude(raw, "the differential")
    scale = math.frexp(largest)[1]
    _times_power_of_two(raw, -scale)
    # 2 * eps = 2**-51, applied with the change of unit; at most 2**-1074 more for each of
    # the two errors of a period
    largest_size = _ldexp_or_infinity(top_1, -scale - 51) + _ldexp_or_infinity(top_2, -scale - 51)
    if count:
        largest_size += _ldexp_or_infinity(2.0, -1074 - scale)
    return _Differential(
        raw,
        scale,
        _ldexp_or_infinity(sizes, unit - scale - 51) + _ldexp_or_infinity(excess, -1074 - scale),
        largest_size * (1.0 + eps),
        lambda: _each_uncertainty(errors_1, errors_2, "absolute", scale),
    )


@_underflow_ignored
def _scaled_loss_differential(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    loss: str,
    names: tuple[str, str] = ("errors_1", "errors_2"),
    steps: _InputSteps = (None, None),
) -> _Differential:
    """
    Loss differential of two error series, divided by a power of two near its largest value.

    For squared loss the differential is computed as ``(e1 - e2) * (e1 + e2)``. Each factor
    is one rounded operation, so the product is correct to a few units in its last place,
    where ``e1**2 - e2**2`` loses every digit the two squares share. Errors between
    ``2**-480`` and ``2**480`` are used as they are (``_quick_squared_differential``);
    others are first divided by a power of two (``_rescaled_squared_differential``).
    Where ``|e1| = |e2|`` the differential is exactly zero.

    The statistics built on the differential are ratios: they can be computed from
    ``values`` alone. The uncertainty says how many of its digits the data determine.

    Parameters
    ----------
    errors_1, errors_2 : np.ndarray
        Forecast errors, one-dimensional, of the same length.
    loss : {"squared", "absolute"}
        The loss function.
    names : tuple of str
        The names of the two arguments, for the message of an error.
    steps : tuple
        Last-place widths of inputs less precise than double, ``None`` for the others.

    Returns
    -------
    _Differential
        The values, the exponent and the precision of the values.

    Raises
    ------
    ValueError
        If an error is NaN or infinite, or if the differential is beyond the largest
        float in the unit of the losses.

    Examples
    --------
    >>> import numpy as np
    >>> differential = _scaled_loss_differential(
    ...     np.array([3.0, 1.0]), np.array([1.0, 1.0]), "squared"
    ... )
    >>> differential.values.tolist(), differential.exponent  # 9 - 1 = 8 = 0.5 * 2**4
    ([0.5, 0.0], 4)

    The squares of errors of 2**600 overflow, and those of 2**-600 vanish. The differences
    of the squares are found all the same:

    >>> big, small = 2.0**600, 2.0**-600
    >>> differential = _scaled_loss_differential(
    ...     np.array([big, 3 * small]), np.array([big, small]), "squared"
    ... )
    >>> differential.values.tolist(), differential.exponent  # 8 * 2**-1200 = 0.5 * 2**-1196
    ([0.0, 0.5], -1196)
    """
    top = max(_largest_magnitude(errors_1, names[0]), _largest_magnitude(errors_2, names[1]))
    if loss == "absolute":
        differential = _absolute_differential(errors_1, errors_2)
    else:
        quick = None
        if 2.0**-480 <= top <= 2.0**480:
            quick = _quick_squared_differential(errors_1, errors_2, top)
        differential = quick or _rescaled_squared_differential(errors_1, errors_2)
    try:
        math.ldexp(float(np.abs(differential.values).max(initial=0.0)), differential.exponent)
    except OverflowError:
        raise ValueError(_NOT_FINITE) from None
    if any(step is not None for step in steps):
        # The quick bounds assume both inputs are doubles. Use the individual
        # uncertainties for both the variance test and the influence scores.
        each = _each_uncertainty(errors_1, errors_2, loss, differential.exponent, steps=steps)
        with np.errstate(over="ignore"):  # an infinite bound cannot certify variation
            total = float(each.sum())
        return _Differential(
            differential.values,
            differential.exponent,
            total,
            float(each.max()),
            lambda: each,
        )
    return differential


class _Centring(NamedTuple):
    """
    A series minus its mean, as ``_centred`` computes it.

    Attributes
    ----------
    values : np.ndarray
        The series minus the mean that was subtracted.
    mean : float
        The mean of the series.
    shift : float
        A bound on the difference between the mean subtracted and the exact mean.
    sum_of_squares : float
        The sum of squares of ``values``.
    mean_error : float
        A bound on the difference between ``mean`` and the exact mean.
    """

    values: np.ndarray
    mean: float
    shift: float
    sum_of_squares: float
    mean_error: float


@_underflow_ignored
def _centred(d: np.ndarray) -> _Centring:
    """
    ``d`` minus its mean, in two passes.

    The second pass subtracts the mean of what the first left over, so that the error of
    the mean subtracted is of the order of ``n * eps`` times the variation of ``d``, not
    times its size. Where the values cancel so far that this does not fix the mean to
    four digits, the mean reported is the exactly rounded sum (``math.fsum``) over ``n``,
    given its values 65,536 at a time so that no list of all of them is built.

    Examples
    --------
    >>> import numpy as np
    >>> centring = _centred(np.array([0.125, 0.25, 0.375, 0.75]))
    >>> centring.values.tolist(), centring.mean, centring.sum_of_squares
    ([-0.25, -0.125, 0.0, 0.375], 0.375, 0.21875)
    """
    n = d.size
    eps = float(np.finfo(float).eps)
    first = float(np.mean(d))
    centred = d - first
    second = float(np.mean(centred))
    centred -= second
    sum_of_squares = float(np.einsum("i,i->", centred, centred))
    # The first mean is off by some e: the values d - first sum to -n * e plus their own
    # rounding (eps/2 of each), and their mean is computed within n * eps of their sizes,
    # whose mean is at most sqrt(sum_of_squares / n) + |second|. The second subtraction
    # rounds each value by at most eps/2 of |second| more than of the value itself.
    shift = (n + 2) * eps * (math.sqrt(sum_of_squares / n) + abs(second))
    mean = first + second
    mean_error = shift + eps * abs(mean)  # the mean subtracted, and the sum of its parts
    if sum_of_squares == 0.0 and not centred.any():
        mean = float(d[0])  # every value is the mean
        mean_error = eps * abs(mean)
    elif sum_of_squares == 0.0 or abs(mean) <= 1e4 * shift:
        # One sum, exactly rounded, in whatever order the values come: where they cancel,
        # and where the squares of the centred values fall below the floats
        values = itertools.chain.from_iterable(
            d[i : i + 65536].tolist() for i in range(0, n, 65536)
        )
        mean = math.fsum(values) / n
        mean_error = eps * abs(mean)  # the sum rounded once, and the division
    return _Centring(centred, mean, shift, sum_of_squares, mean_error)


def _precision_bounds(
    n: int, h: int, centring: _Centring, uncertainty_squares: float
) -> tuple[float, float]:
    """
    Two bounds for a sum of autocovariances ``S = c' K c`` up to lag ``h - 1``.

    ``c`` is the centred series and ``K`` a band matrix within ``h - 1`` of the diagonal
    whose entries are at most 1 (unit or Bartlett weights). Its rows sum to at most
    ``L = 2h - 1``, so its eigenvalues are at most ``L`` in absolute value.

    The first bound, the threshold, is how far ``S`` can move when each value of the
    series moves by at most ``u_i``. A change ``delta`` of the series changes ``S`` by
    ``2 delta' P K c + delta' P K P delta``, with ``P`` the centring, an orthogonal
    projection. The first term is at most ``2 * |u| * L * |c|`` by Cauchy-Schwarz, and
    the second at most ``L * |u|**2``. ``_gradient_threshold`` is a closer bound, for
    when this one does not settle the sign.

    The second bound is how far the computed ``S`` can be from the exact ``S`` of the
    given series: the rounding of the sums of products (each within ``n * eps * S_0``),
    and the error of the mean, ``shift``, which moves every centred value alike. A
    common shift ``s`` changes ``S`` by ``2 * s * 1'Kc + s**2 * 1'K1``. Since the centred
    values sum to zero, ``1'Kc`` involves only the ``h - 1`` values at each end, where the
    series cuts lags off: ``|1'Kc| <= 2 * (h - 1) * sum(|c|)``. A factor of 2 covers what
    the bound leaves out of second order.

    Parameters
    ----------
    n : int
        The number of values.
    h : int
        The number of lags, counting lag 0.
    centring : _Centring
        The centred series, the bound on the error of its mean, and its sum of squares.
    uncertainty_squares : float
        An upper bound on ``sum(u**2)``.

    Returns
    -------
    threshold : float
        How far the precision of the data moves ``S``; infinity where it is not finite.
    rounding : float
        How far the computed ``S`` can be from the exact one.

    Examples
    --------
    Centred values of 1 and -1, each known to 0.01, one lag:

    >>> import numpy as np
    >>> centring = _Centring(np.array([1.0, -1.0]), 0.0, 0.0, 2.0, 0.0)
    >>> threshold, _ = _precision_bounds(2, 1, centring, 2e-4)
    >>> round(threshold, 6)  # 2 * sqrt(2e-4) * sqrt(2) + 2e-4
    0.0402
    """
    eps = float(np.finfo(float).eps)
    lags = 2 * h - 1
    shift = centring.shift
    s0 = centring.sum_of_squares
    # The exact centred values are within shift + eps * |c_i| of the computed ones.
    norm = math.sqrt(s0) * (1.0 + (n + 1) * eps) + math.sqrt(n) * shift
    total = math.sqrt(n) * norm
    threshold = lags * (2.0 * math.sqrt(uncertainty_squares) * norm + uncertainty_squares)
    rounding = 2.0 * (
        lags * (n + 2 * h + 3) * eps * s0
        + 4.0 * (h - 1) * shift * (total + n * shift)
        + lags * shift * (n * shift + 2.0 * eps * total)
    )
    return (threshold if math.isfinite(threshold) else math.inf), rounding


def _band_sums(c: np.ndarray, h: int, bartlett: bool) -> np.ndarray:
    """
    ``K @ c`` for the band matrix ``K`` of the long-run variance, without forming ``K``.

    ``(K c)_i`` is the sum of ``w_{i-j} * c_j`` over ``|i - j| < h``, with unit weights
    or Bartlett's ``1 - |i - j| / h``: a convolution with ``2h - 1`` weights. Each value
    is a sum of at most ``2h - 1`` products, so its rounding error is at most
    ``2h * eps`` times the sum of their magnitudes, in whatever order they are added.

    Examples
    --------
    >>> import numpy as np
    >>> c = np.array([1.0, -1.0, 2.0, 0.0])
    >>> _band_sums(c, 2, False).tolist()  # c_{i-1} + c_i + c_{i+1}
    [0.0, 2.0, 1.0, 2.0]
    >>> _band_sums(c, 2, True).tolist()  # c_{i-1} / 2 + c_i + c_{i+1} / 2
    [0.5, 0.5, 1.5, 1.0]
    """
    weights = np.ones(2 * h - 1) if not bartlett else 1.0 - np.abs(np.arange(1 - h, h)) / h
    full = np.convolve(c, weights)  # n + 2h - 2 values; (K c)_i is at i + h - 1
    return np.asarray(full[h - 1 : h - 1 + c.size])


def _gradient_threshold(
    centring: _Centring, uncertainty: np.ndarray, h: int, bartlett: bool
) -> float:
    """
    How far ``S = c' K c`` can fall when each value of the series moves by ``u_i``.

    The change is ``2 delta' P K c + delta' P K P delta`` exactly (``_precision_bounds``).
    The first term is at least ``-2 * sum(u_i * |(P K c)_i|)``, by the gradient itself,
    which is far below the bound by Cauchy-Schwarz where ``K c`` is small: for a series
    that alternates, Bartlett's ``K c`` is zero but at the ends. The second term is at
    least ``-(2h - 1) * sum(u**2)`` with unit weights at ``h > 1``. At ``h = 1`` ``K``
    is the identity, and with Bartlett's weights it is a section of Fejer's kernel: both
    are positive semidefinite, so there the second term can raise the sum but not lower
    it. The bound allows for the rounding of ``K c`` and for the error of the mean in
    ``c``.

    Examples
    --------
    Values alternating between -1 and 1, each known to 0.01, at ``h = 2``:

    >>> import numpy as np
    >>> c = np.tile([-1.0, 1.0], 50)
    >>> centring = _Centring(c, 0.0, 0.0, 100.0, 0.0)
    >>> u = np.full(100, 0.01)
    >>> round(_gradient_threshold(centring, u, 2, True), 4)  # K c is -0.5 and 0.5 at the ends
    0.02
    >>> round(_gradient_threshold(centring, u, 2, False), 4)  # 2 * 0.01 * 98 + 3 * 100 * 1e-4
    1.99
    """
    c = centring.values
    n = c.size
    eps = float(np.finfo(float).eps)
    with np.errstate(over="ignore", invalid="ignore"):
        band = _band_sums(c, h, bartlett)
        gradient = band - band.mean()
        first = 2.0 * float(np.einsum("i,i->", uncertainty, np.abs(gradient)))
        squares = float(np.einsum("i,i->", uncertainty, uncertainty))
        total_u = float(uncertainty.sum())
    norm = h if bartlett else 2 * h - 1  # the largest sum of the weights in a row of K
    second = 0.0 if bartlett or h == 1 else norm * squares
    # Each computed (K c)_i is within 4h eps norm max|c| of the exact one, and their mean
    # within that and n eps max|K c|; the exact centred values are within shift + eps |c_i|
    # of the computed ones, which moves P K c by at most twice norm times that.
    largest = float(np.abs(c).max(initial=0.0))
    rounding = 4.0 * h * eps * norm * largest
    slack = (
        2.0 * rounding
        + n * eps * float(np.abs(band).max(initial=0.0))
        + 2.0 * norm * (centring.shift + eps * largest)
    )
    threshold = (first + second) * (1.0 + 4.0 * (n + 2) * eps) + 2.0 * slack * total_u
    return threshold if math.isfinite(threshold) else math.inf


def _exact_long_run_sums(d: np.ndarray, h: int) -> tuple[Fraction, Fraction]:
    """
    ``S_0 + 2 * sum(w_k * S_k)`` for unit and for Bartlett weights, without any rounding.

    Every float is a whole number over a power of two. With one common denominator the
    values are integers, and so are ``n * (d_i - mean)`` and the sums of their products.
    Both sums take time in proportion to ``n``, from the running totals ``P`` of the
    centred values ``c``: with unit weights, ``sum_s c_s (P[s + h] - P[s - h + 1])``; with
    Bartlett weights, the sum of the squares of the sums of ``h`` consecutive values (the
    series padded with zeros at both ends) over ``h``, since two values ``k < h`` apart
    lie together in ``h - k`` such windows.

    Parameters
    ----------
    d : np.ndarray
        The series, finite.
    h : int
        The number of lags, counting lag 0.

    Returns
    -------
    unit : Fraction
        With ``w_k = 1``.
    bartlett : Fraction
        With ``w_k = 1 - k / h``.

    Examples
    --------
    Centred, ``[4, 3, -4, 1]`` is ``[3, 2, -5, 0]``: the sums of products at lags 0, 1
    and 2 are 38, -4 and -15.

    >>> import numpy as np
    >>> _exact_long_run_sums(np.array([4.0, 3.0, -4.0, 1.0]), 3)
    (Fraction(0, 1), Fraction(68, 3))
    """
    ratios = [float(x).as_integer_ratio() for x in d]
    denominator = max(den for _, den in ratios)
    values = [num * (denominator // den) for num, den in ratios]
    n, total = len(values), sum(values)
    centred = [n * v - total for v in values]
    running = [0, *itertools.accumulate(centred)]
    unit_sum = sum(
        c * (running[min(n, s + h)] - running[max(0, s - h + 1)]) for s, c in enumerate(centred)
    )
    window_squares = sum(
        (running[min(n, t + h)] - running[max(0, t)]) ** 2 for t in range(1 - h, n)
    )
    scale = (n * denominator) ** 2
    return Fraction(unit_sum, scale), Fraction(window_squares, h * scale)


# An accepted sum must be known to this relative accuracy; otherwise it is computed exactly.
_ACCURACY = 2.0**-20


def _above_the_precision(
    value: float, threshold: float, rounding: float, exact: Callable[[], Fraction]
) -> float | None:
    """
    Return the sum when it is above ``threshold``, and ``None`` when it is not.

    ``value`` was computed in floating point and is within ``rounding`` of the exact sum.
    The exact sum is computed where that does not settle the comparison, or where
    ``rounding`` is more than ``_ACCURACY`` of ``value``, so that a sum that is used is
    known to six digits; it is then the value returned.

    Parameters
    ----------
    value : float
        The sum, as computed.
    threshold : float
        What the sum must exceed.
    rounding : float
        A bound on the rounding error of ``value``.
    exact : callable
        Returns the exact sum.

    Returns
    -------
    float or None
        The sum to use, or ``None``.

    Examples
    --------
    >>> from fractions import Fraction
    >>> _above_the_precision(5.0, 1.0, 0.5, lambda: Fraction(5))
    5.0
    >>> _above_the_precision(1.2, 1.0, 0.5, lambda: Fraction(3, 4)) is None
    True
    >>> _above_the_precision(5.0, 1.0, 0.5, lambda: Fraction(21, 4))  # 0.5 is 10% of 5
    5.25
    """
    if value - rounding > threshold and rounding <= _ACCURACY * value:
        return value
    if value + rounding <= threshold:
        return None
    exact_value = exact()
    return float(exact_value) if exact_value > threshold else None


@_underflow_ignored
def _dm_variance_of_mean(
    d: np.ndarray,
    h: int,
    differential: _Differential | None = None,
    centring: _Centring | None = None,
    bartlett_only: bool = False,
) -> tuple[float, bool]:
    """
    Variance of the mean of ``d`` for a comparison of ``h``-step forecasts.

    The long-run variance of ``d`` is ``gamma_0 + 2 * (gamma_1 + ... + gamma_{h-1})``:
    the autocovariances up to lag ``h - 1`` enter with weight one, and each divides
    its sum of products by ``n``. This is the default of R's ``forecast::dm.test``
    (``varestimator = "acf"``). At ``h = 1`` it is the variance of ``d`` over ``n``.

    Unit weights do not guarantee a positive estimate. When the estimate is not
    positive and ``d`` varies, the Bartlett weights ``1 - k / h`` are used instead,
    which cannot give a negative one, and the second returned value is ``True``.

    "Positive" means more than a positive float. The sum must exceed how far it can fall
    when every value of ``d`` moves within its uncertainty (``_precision_bounds``):
    below that, the data do not tell it from zero. A threshold from bounds on the sum
    and the largest of the uncertainties settles nearly every case; where it does not,
    the threshold is computed again from the uncertainty of each value and the gradient
    of the sum (``_gradient_threshold``). Where the sum computed in floating point is
    within its own rounding error of the threshold, or that error is more than
    ``_ACCURACY`` of the sum, it is computed again in exact arithmetic: the rounding of
    this function neither decides nor shows in the variance. If even the sum with
    Bartlett weights is not above the threshold, the variation of ``d`` is within its
    precision, and the variance returned is zero.

    Parameters
    ----------
    d : np.ndarray
        The loss differential, one-dimensional and finite, with at least ``h`` values,
        in a unit in which its squares neither overflow nor vanish.
    h : int
        The forecast horizon, at least 1.
    differential : _Differential, optional
        The precision of the values. By default each value is known to ``2 * eps`` of
        itself.
    centring : _Centring, optional
        ``_centred(d)``, if the caller has it.
    bartlett_only : bool, default False
        Use the Bartlett weights ``1 - k / h`` from the start, without unit weights: the
        estimator of Newey and West (1987) with ``h - 1`` lags. The second returned value
        is then ``False``.

    Returns
    -------
    variance : float
        The estimated variance of ``mean(d)``. Zero when ``d`` is constant, or varies
        by no more than its precision.
    used_bartlett_weights : bool
        Whether the estimate with unit weights was not positive in the sense above, so
        that Bartlett weights replaced them. Always ``False`` with ``bartlett_only``.

    Examples
    --------
    >>> import numpy as np
    >>> d = np.array([1.0, 3.0, 2.0, 6.0])  # centred: -2, 0, -1, 3
    >>> _dm_variance_of_mean(d, 1)  # gamma_0 = 14/4
    (0.875, False)
    >>> _dm_variance_of_mean(d, 2)  # gamma_1 = (0 + 0 - 3)/4, so (14 - 6)/4 over 4
    (0.5, False)
    >>> alternating = np.array([1.0, -1.0, 1.0, -1.0])  # gamma_1 = -3/4: 1 - 6/4 < 0
    >>> _dm_variance_of_mean(alternating, 2)  # Bartlett: (1 - 3/4) over 4
    (0.0625, True)
    >>> _dm_variance_of_mean(alternating, 2, bartlett_only=True)
    (0.0625, False)

    The sums of products of ``[3, 2, -5, 0]`` are 38, -4 and -15, and 38 - 8 - 30 is
    exactly zero: the Bartlett weights give 38 - 2 * (2/3) * 4 - 2 * (1/3) * 15, over 16.

    >>> exact_zero = np.array([4.0, 3.0, -4.0, 1.0])  # mean 1
    >>> variance, used_bartlett = _dm_variance_of_mean(exact_zero, 3)
    >>> round(variance * 16 * 3), used_bartlett  # 3 * 38 - 16 - 30 = 68
    (68, True)

    A constant has no variance, also when its mean is not a binary fraction:

    >>> _dm_variance_of_mean(np.full(30, 0.1), 3)
    (0.0, False)
    """
    n = d.size
    if np.ptp(d) == 0.0:
        return 0.0, False
    eps = float(np.finfo(float).eps)
    if centring is None:
        centring = _centred(d)
    if differential is None:
        each = 2.0 * eps * np.abs(d)
        differential = _Differential(d, 0, float(each.sum()), float(each.max()), lambda: each)
    centred = centring.values
    # einsum multiplies and adds in one pass. np.dot would start the threads of the
    # linear algebra library at every lag, which costs milliseconds for each call.
    sums = np.array(
        [centring.sum_of_squares]
        + [float(np.einsum("i,i->", centred[k:], centred[: n - k])) for k in range(1, h)]
    )
    # A bound on the sum of squares of the uncertainties: sum(u**2) is at most
    # max(u) * sum(u), and a little more is allowed for the rounding of the largest.
    largest = differential.uncertainty_max * (1.0 + 8.0 * eps)
    with np.errstate(over="ignore", invalid="ignore"):
        squares = largest * differential.uncertainty_sum
    quick, rounding = _precision_bounds(n, h, centring, squares)
    found: dict[str, Any] = {}

    def threshold(bartlett: bool) -> float:
        key = f"threshold, bartlett={bartlett}"
        if key not in found:
            if "each" not in found:
                found["each"] = differential.uncertainty()
            closer = _gradient_threshold(centring, found["each"], h, bartlett)
            found[key] = min(quick, closer)  # both bound the same change
        return float(found[key])

    def exact_sums() -> tuple[Fraction, Fraction]:
        if "exact" not in found:
            found["exact"] = _exact_long_run_sums(d, h)
        return cast(tuple[Fraction, Fraction], found["exact"])

    def positive(value: float, bartlett: bool, exact: Callable[[], Fraction]) -> float | None:
        if value - rounding > quick:  # positive; exact only if the rounding is too large
            return _above_the_precision(value, quick, rounding, exact)
        if value + rounding <= 0.0:  # not positive, whatever the threshold
            return None
        return _above_the_precision(value, threshold(bartlett), rounding, exact)

    if not bartlett_only:
        unit_weighted = float(sums[0] + 2.0 * sums[1:].sum())
        chosen = positive(unit_weighted, False, lambda: exact_sums()[0])
        if chosen is not None:
            return chosen / (n * n), False
        if h == 1:
            return 0.0, False  # the variation of d is within its precision
    bartlett = float(sums[0] + 2.0 * ((1.0 - np.arange(1, h) / h) * sums[1:]).sum())
    chosen = positive(bartlett, True, lambda: exact_sums()[1])
    if chosen is not None:
        return chosen / (n * n), not bartlett_only
    return 0.0, False  # even the Bartlett estimate is within the precision of d


def _harvey_factor(n: int, h: int) -> float:
    """
    The factor of Harvey, Leybourne and Newbold (1997) for ``n`` forecasts at horizon ``h``.

    ``sqrt((n + 1 - 2h + h(h - 1)/n) / n)``, computed as ``sqrt((n - h)(n - h + 1)) / n``,
    which is the same number: the product is a whole number, so nothing cancels when ``h``
    is close to ``n``.

    Examples
    --------
    >>> _harvey_factor(100, 4) == math.sqrt((100 + 1 - 8 + 12 / 100) / 100)
    True
    >>> _harvey_factor(10**9, 10**9 - 1) == math.sqrt(2) / 10**9
    True
    """
    n, h = int(n), int(h)  # whole numbers in Python, so that the product cannot wrap around
    return math.sqrt((n - h) * (n - h + 1)) / n


def compute_hac_variance(
    d: ArrayLike,
    bandwidth: int | None = None,
) -> float:
    """
    HAC variance of the mean of a series (deprecated).

    .. deprecated:: 2.5.0
       ``compute_hac_variance`` will be removed in temporalcv 3.0.0. Use
       :func:`temporalcv.long_run_covariance`, which returns the long-run
       variance itself; divide it by ``n`` for the variance of the mean::

           omega = long_run_covariance(d, bandwidth=m)[0, 0]
           variance_of_mean = omega / len(d)

       The two differ by design. This function divides the lag-``j``
       autocovariance by ``n - j`` and can return a negative value (it did for
       621 of 24,000 white-noise series of 8 to 40 rows with 2 to 6 lags);
       ``long_run_covariance`` divides by ``n`` and cannot. On one MA(1) series
       of 200 rows with 3 lags, this function's value is 1.003 times the
       other's. The default number of lags differs too:
       ``floor(4 * (n/100)^(2/9))`` here, the ``"newey_west"`` rule of
       :func:`temporalcv.hac.optimal_bandwidth` there.

    Parameters
    ----------
    d : array-like
        Series, typically a loss differential.
    bandwidth : int, optional
        Number of lags with non-zero Bartlett weight. Default
        ``floor(4 * (n/100)^(2/9))``, at least 1.

    Returns
    -------
    float
        Estimate of the variance of the mean of ``d``.

    Warns
    -----
    FutureWarning
        On every call.

    See Also
    --------
    temporalcv.long_run_covariance : The replacement.
    """
    warnings.warn(
        "compute_hac_variance is deprecated and will be removed in temporalcv 3.0.0. "
        "Use long_run_covariance(d, bandwidth=m)[0, 0] / len(d). The two differ slightly: "
        "this function divides the lag-j autocovariance by n - j, long_run_covariance by n, "
        "and their default numbers of lags differ.",
        FutureWarning,
        stacklevel=find_stack_level(),
    )
    return _dm_hac_variance(d, bandwidth=bandwidth)


# =============================================================================
# Option checks and tail probabilities
# =============================================================================


_ALTERNATIVES = ("two-sided", "less", "greater")
_LOSSES = ("squared", "absolute")
_VARIANCE_METHODS = ("hac", "self_normalized")


def _tail_pvalue(statistic: float, alternative: str, dist: Any, **shape: float) -> float:
    """
    P-value of ``statistic`` under the symmetric null distribution ``dist``.

    ``dist`` is a scipy distribution such as ``stats.norm`` or ``stats.t``, and
    ``shape`` its shape arguments (``df`` for Student's t). The distribution is
    not frozen: freezing costs several times the test itself.

    Upper tails come from the survival function. ``1 - cdf`` cannot represent a
    tail below about 1e-16 and returns 0 there.
    """
    if alternative == "two-sided":
        return float(2 * dist.sf(abs(statistic), **shape))
    if alternative == "less":
        return float(dist.cdf(statistic, **shape))
    if alternative == "greater":
        return float(dist.sf(statistic, **shape))
    raise ValueError(
        f"alternative must be one of 'two-sided', 'less', 'greater'; got {alternative!r}."
    )


# =============================================================================
# Self-Normalized Variance Estimation
# =============================================================================


# Critical values for the self-normalized statistic t = sqrt(n) * mean(d) / sqrt(V_n) [T1]
# Its limit is W(1) / sqrt(∫₀¹ B(r)² dr), with B a Brownian bridge (Lobato 2001; Shao 2010).
# - Two-sided: the square roots of Lobato's (2001, Table 1) values 28.31, 45.40 and 99.76
#   for the squared statistic.
# - One-sided: a recorded simulation, 400,000 paths of 2,000 steps, with 95% Monte Carlo
#   intervals 3.856-3.897, 5.303-5.358 and 8.516-8.636
#   (docs/audits/2026-12-08/evidence/resolve/r3_sn_critical_values.py). The limit is symmetric,
#   so the one-sided value at alpha is the two-sided value at 2 * alpha.
_SN_CRITICAL_VALUES = {
    # (alternative, alpha): critical_value
    ("two-sided", 0.01): 9.988,
    ("two-sided", 0.05): 6.738,
    ("two-sided", 0.10): 5.321,
    ("one-sided", 0.01): 8.572,
    ("one-sided", 0.05): 5.331,
    ("one-sided", 0.10): 3.876,
}

# Points of the same tail below 1%, used only to interpolate p-values. Keys are two-sided
# levels; the one-sided level is half. From a simulation of 4,000,000 paths of 2,000 steps
# (tests/known_answer/test_sn_critical_values.py, _simulate_limit with seed 20261221), with
# 95% Monte Carlo intervals 11.39-11.45, 13.20-13.30 and 14.56-14.68. The same run gives
# 5.323, 6.749 and 10.019 at 10%, 5% and 1%, against Lobato's 5.321, 6.738 and 9.988.
_SN_FAR_TAIL = {0.005: 11.42, 0.002: 13.25, 0.001: 14.62}


def _sn_tail_points(sided: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Statistics, ascending, and their tail probabilities for one alternative.

    The limit is symmetric, so ``P(|t| > x) = 2 P(t > x)`` and each table lends its
    values to the other: the one-sided value at level a is a two-sided point at 2a.
    Where both tables give the same level, the alternative's own value is used, so
    its tabulated critical values are reproduced exactly.
    """
    two_sided = sided == "two-sided"
    value_at: dict[float, float] = {1.0 if two_sided else 0.5: 0.0}
    for (kind, alpha), value in _SN_CRITICAL_VALUES.items():
        if kind != sided:
            value_at[2.0 * alpha if two_sided else alpha / 2.0] = value
    for (kind, alpha), value in _SN_CRITICAL_VALUES.items():
        if kind == sided:
            value_at[alpha] = value
    for alpha, value in _SN_FAR_TAIL.items():
        value_at[alpha if two_sided else alpha / 2.0] = value

    levels = np.array(sorted(value_at, reverse=True))
    return np.array([value_at[level] for level in levels]), levels


_SN_TAIL_POINTS = {sided: _sn_tail_points(sided) for sided in ("two-sided", "one-sided")}


@_underflow_ignored
def _self_normalizer(centred: np.ndarray) -> float:
    """
    ``(1/n**2) * sum_k S_k**2`` for values already centred, as ``_centred`` gives them.

    ``dm_test`` calls it on the scaled loss differential, whose values are at most one:
    a partial sum that underflows there is negligible beside the largest.

    Examples
    --------
    >>> import numpy as np
    >>> _self_normalizer(np.array([1.0, -1.0, 1.0, -1.0]))  # S = 1, 0, 1, 0
    0.125
    """
    partial_sums = np.cumsum(centred)
    return float(np.sum(partial_sums**2)) / centred.size**2


@_underflow_ignored
def _self_normalizer_in_a_unit(d: np.ndarray) -> tuple[float, int]:
    """
    The self-normalizer of ``d`` divided by ``4**exponent``, and ``exponent``.

    ``d`` is divided by ``2**exponent``, the power of two just above its largest value:
    exact, but for values below ``2**-1022`` of it. The values are then below 1 and the
    partial sums below ``2n``, so that no square overflows. The arithmetic is in the type
    of ``d``; the result, below ``4n``, is returned in double precision.

    Examples
    --------
    Divided by 4, [3, -3, 3, -3] has partial sums 0.75 and 0 in turn: 2 * 0.5625 / 16.

    >>> import numpy as np
    >>> _self_normalizer_in_a_unit(np.array([3.0, -3.0, 3.0, -3.0]))
    (0.0703125, 2)
    """
    n = len(d)
    top = np.max(np.abs(d))
    exponent = int(np.frexp(top)[1]) if np.isfinite(top) and top > 0 else 0
    scaled = np.ldexp(d, -exponent)

    # The mean is removed in two passes: the second removes what the rounding of the first
    # left, which decides the partial sums when the values hardly vary.
    d_demeaned = scaled - np.mean(scaled)
    d_demeaned -= np.mean(d_demeaned)
    partial_sums = np.cumsum(d_demeaned)

    # V_n^SN = (1/n²) Σ S_k², in the unit 2**exponent
    return float(np.sum(partial_sums**2) / (n**2)), exponent


def compute_self_normalized_variance(d: ArrayLike) -> float:
    """
    Compute the self-normalizer of a series from its partial sums.

    The self-normalizer needs no bandwidth and cannot be negative, unlike HAC
    estimators. It is not a consistent variance estimate: it converges to
    the long-run variance times a random variable, so the statistic built on it,
    ``sqrt(n) * mean(d) / sqrt(V)``, has a non-normal limit with its own critical
    values (two-sided 5.321, 6.738 and 9.988 at 10%, 5% and 1%).

    Parameters
    ----------
    d : np.ndarray
        Series (typically loss differential for DM test)

    Returns
    -------
    float
        The self-normalizer V (always >= 0). It is of the order of the long-run
        variance, not of the variance of the mean: do not divide by its root
        without the factor ``sqrt(n)``.

    Notes
    -----
    The self-normalized variance is computed as:

    .. math::

        V_n^{SN} = \\frac{1}{n^2} \\sum_{k=1}^{n} S_k^2

    where :math:`S_k = \\sum_{t=1}^{k} (d_t - \\bar{d})` are partial sums.

    The test statistic is :math:`\\sqrt{n}\\,\\bar{d} / \\sqrt{V_n^{SN}}`, whose limit is
    :math:`W(1) / \\sqrt{\\int_0^1 B(r)^2 dr}` with :math:`B` a Brownian bridge.

    Compared with HAC [T1]:
    1. No bandwidth selection required
    2. Cannot produce negative variance
    3. Less size distortion under strong autocorrelation

    Trade-off: lower power than a well-chosen HAC bandwidth (Shao 2010).

    Complexity: O(n)

    .. versionchanged:: 2.6.0
       The mean is removed in two passes, in double precision at least (a wider type,
       such as ``np.longdouble``, is kept), after ``d`` is divided by a power of two near
       its largest value. Through 2.5.0 the rounding of a mean computed in one pass
       decided the result for values that agree in most digits, float32 values of
       ``±1e-23`` gave 0, and values of ``±1e154`` gave ``inf``. A result beyond the range
       of floats overflows or underflows as NumPy's settings say (``np.errstate``); values
       that vanish on the way are ignored.

    References
    ----------
    [T1] Shao, X. (2010). A self-normalized approach to confidence interval
         construction in time series. JRSSB, 72(3), 343-366.
    [T1] Lobato, I.N. (2001). Testing that a dependent process is uncorrelated.
         JASA, 96(455), 1066-1076.

    See Also
    --------
    compute_hac_variance : HAC variance estimator (bandwidth-dependent).
    dm_test : Primary consumer of variance estimation.
    """
    d = as_array(d)
    # In double precision at least: in single precision the squares of the partial sums
    # of values near 1e-23 vanish. A wider floating type keeps its digits.
    wider = np.issubdtype(d.dtype, np.floating) and np.finfo(d.dtype).eps < np.finfo(float).eps
    d = np.asarray(d, dtype=d.dtype if wider else np.float64)
    if len(d) == 0:
        return 0.0
    variance, exponent = _self_normalizer_in_a_unit(d)
    # Back in the unit of d, in double precision. Only here can the result overflow or
    # underflow, and NumPy reports it as the caller's np.errstate says.
    return float(np.ldexp(np.float64(variance), 2 * exponent))


def _sn_tail(abs_stat: float, sided: str) -> float:
    """
    Interpolate the upper-tail probability of the self-normalized statistic.

    Linear in the statistic between the points of ``_SN_TAIL_POINTS``, from 1 (or
    0.5 for a one-sided test) at a statistic of 0. Beyond the last point it stays
    at that point's level, the smallest tabulated.
    """
    statistics, levels = _SN_TAIL_POINTS[sided]
    return float(np.interp(abs_stat, statistics, levels))


def _sn_pvalue(statistic: float, alternative: str) -> float:
    """
    Compute an approximate p-value for the self-normalized statistic.

    The statistic is ``sqrt(n) * mean(d) / sqrt(V)``. Its limit has no closed
    form, so the p-value is interpolated linearly between tabulated points of
    the tail. It is exact at the tabulated critical values, so decisions at 10%,
    5% and 1% are exact. Elsewhere it is an upper bound on the tail probability,
    because the tail of the limit is convex: at a statistic of 2.5 the true
    two-sided p-value is about 0.38 and this function reports 0.48.

    The table ends at a two-sided level of 0.001. A two-sided p-value is never
    reported below 0.001, nor a one-sided one below 0.0005 or above 0.9995.

    A one-sided p-value is half the two-sided one for a statistic on the side of
    the alternative. Between 3.876 and 6.738 the two differ by up to 0.7%, because
    the tables record one quantile as 5.321 and as 5.331.

    Parameters
    ----------
    statistic : float
        Self-normalized test statistic
    alternative : str
        "two-sided", "less", or "greater"

    Returns
    -------
    float
        Approximate p-value
    """
    abs_stat = abs(statistic)

    if alternative == "two-sided":
        return _sn_tail(abs_stat, "two-sided")

    # One-sided. The limit is symmetric about zero, so the p-value is 0.5 at a
    # statistic of zero, and 1 - p for a statistic of the opposite sign.
    tail = _sn_tail(abs_stat, "one-sided")
    toward_alternative = statistic <= 0 if alternative == "less" else statistic >= 0
    return tail if toward_alternative else 1.0 - tail


# =============================================================================
# Diebold-Mariano Test
# =============================================================================


@renamed_keywords(h="horizon")
@keyword_only_after(0)
def dm_test(
    errors_1: ArrayLike,
    errors_2: ArrayLike,
    horizon: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    harvey_correction: bool = True,
    variance_method: Literal["hac", "self_normalized"] = "hac",
) -> DMTestResult:
    """
    Diebold-Mariano test for equal predictive accuracy.

    Tests H0: E[d_t] = 0 where d_t = L(e1_t) - L(e2_t) is the loss differential.

    Parameters
    ----------
    errors_1 : array-like
        Forecast errors from model 1 (actual - prediction)
    errors_2 : array-like
        Forecast errors from model 2 (baseline)
    horizon : int, default=1
        Forecast horizon h: a whole number, at least 1 and below the number of
        observations. The errors of an ``h``-step forecast are correlated up to
        lag ``h - 1``, so the autocovariances of the loss differential up to that
        lag enter the variance. ``horizon`` also sets the Harvey adjustment.
    loss : {"squared", "absolute"}, default="squared"
        Loss function for comparing forecasts
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis:
        - "two-sided": Models have different accuracy
        - "less": Model 1 more accurate (lower loss)
        - "greater": Model 2 more accurate (model 1 has higher loss)
    harvey_correction : bool, default=True
        Apply Harvey et al. (1997) small-sample adjustment.
        Recommended for n < 100 or h > 1. Only applies when variance_method="hac".
    variance_method : {"hac", "self_normalized"}, default="hac"
        Method for variance estimation:

        - "hac": the long-run variance from the autocovariances up to lag
          ``h - 1``, each with weight one and divisor ``n``. This is the default
          of R's ``forecast::dm.test``. At ``h > 1`` the estimate can be
          non-positive; Bartlett weights are then used, with a warning.
        - "self_normalized": Bandwidth-free, always positive variance [T1].
          Uses non-standard distribution for p-values. It ignores ``h``. At
          ``h > 1`` it does not hold the level better than "hac" where there
          are few observations for each step, and is far worse when ``h``
          nears the sample size (see Notes).

    Returns
    -------
    DMTestResult
        Test results including statistic, p-value, and diagnostics

    Raises
    ------
    ValueError
        If inputs are invalid (not one-dimensional, different lengths, NaN,
        too few observations); if ``horizon`` is not a whole number, is below 1 or is
        not below the number of observations; if a loss is not finite (the
        square of an error above about 1e154 overflows).
    TypeError
        If ``horizon`` is not a number.

    Warns
    -----
    UserWarning
        If ``h - 1`` exceeds a quarter of the observations (HAC variance only);
        if the variance with unit weights is not positive and Bartlett weights
        are used instead; if the loss differential is constant, in which case
        the statistic is ``nan`` and the p-value 1.0.

    Notes
    -----
    The variance of the mean loss differential is
    ``(gamma_0 + 2 * (gamma_1 + ... + gamma_{h-1})) / n``, where ``gamma_k`` is the
    lag-``k`` autocovariance with divisor ``n``. The weights are one, not Bartlett's:
    with the Bartlett weights ``1 - k/h`` that 2.5.0 used, the test rejected a true
    hypothesis in 7 to 14% of samples at the 5% level, and still in 7 to 11% of
    samples of 1,000 observations.

    Harvey adjustment: DM_adj = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)

    Rejection rates at the 5% level under the hypothesis, with the adjustment and a
    loss differential that is a moving average of order ``h - 1`` (20,000 samples
    per cell; three designs, two of them at n = 1,000):

    ====  ==============  ==============  ==============  ==============
    h     n = 50          n = 100         n = 200         n = 1,000
    ====  ==============  ==============  ==============  ==============
    2     0.053 to 0.057  0.048 to 0.054  0.050 to 0.051  0.050
    4     0.070 to 0.075  0.057 to 0.065  0.053 to 0.055  0.049 to 0.050
    8     0.105 to 0.121  0.079 to 0.081  0.060 to 0.063  0.053
    ====  ==============  ==============  ==============  ==============

    The test is therefore too liberal when there are few observations for each
    step of the horizon. ``variance_method="self_normalized"`` does not repair
    this. In the same designs (10,000 samples per cell) it rejected in 0.066 to
    0.101 of samples at h = 8 and n = 50, against 0.110 to 0.123 with the HAC
    variance, and in 0.39 of samples at h = 29 and n = 30, against 0.16.

    The arithmetic uses double precision. Each error series is known to the
    precision of its own dtype, at most double. Multiplying every error by a
    power of two leaves the statistic unchanged except where errors are
    subnormal before or after the multiplication. Their spacing is fixed
    (``2**-1074`` for doubles), so a variation they leave unresolved (``nan``)
    can be resolved in a larger unit.

    .. warning::

       **Important Limitations** (Diebold 2015 retrospective):

       1. **Designed for forecasts, not models**: The DM test compares two sets of
          *forecasts* under the assumption of a fixed data-generating process.
          It was NOT designed for comparing *models* (e.g., in nested model comparison
          or model selection contexts). See Clark & West (2007) for nested models.

       2. **Non-positive variance estimates**: at h > 1 the variance with unit
          weights can be zero or negative (in up to 1.3% of samples of 50
          observations at h = 8 in the study above, and in none of 200). The
          function then warns and uses Bartlett weights, which cannot give a
          negative variance but make the test reject more often. R's
          ``dm.test`` repeats the test at h = 1 in that case.

       3. **Size distortions in small samples**: see the table above. With
          fewer than about 25 observations for each step of the horizon, a
          rejection is weak evidence under either variance method.

       4. **Low power with strong autocorrelation**: When loss differentials are
          highly persistent, the test has low power to detect real differences.

       5. **The lag is fixed at h - 1**: an optimal h-step forecast has errors
          correlated up to lag h - 1 and no further. If the loss differential
          is correlated at longer lags, the variance leaves that out.

    References
    ----------
    Diebold, F.X. & Mariano, R.S. (1995). Comparing Predictive Accuracy.
        Journal of Business & Economic Statistics, 13(3), 253-263.
    Diebold, F.X. (2015). Comparing Predictive Accuracy, Twenty Years Later:
        A Personal Perspective. Journal of Business & Economic Statistics, 33(1), 1-8.
    Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the Equality of
        Prediction Mean Squared Errors. International Journal of Forecasting, 13(2), 281-291.
    Clark, T.E. & West, K.D. (2007). Approximately Normal Tests for Equal Predictive
        Accuracy in Nested Models. Journal of Econometrics, 138(1), 291-311.
    Coroneo, L. & Iacone, F. (2016). Comparing Predictive Accuracy in Small Samples.
        Journal of Forecasting, 35(7), 608-625.
    Shao, X. (2010). A self-normalized approach to confidence interval construction
        in time series. Journal of the Royal Statistical Society: Series B, 72(3), 343-366.
    Lobato, I.N. (2001). Testing that a dependent process is uncorrelated.
        Journal of the American Statistical Association, 96(455), 1066-1076.

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> # Model errors are smaller than the persistence baseline's
    >>> model_errors = rng.normal(0.0, 1.0, n)
    >>> persistence_errors = rng.normal(0.0, 1.5, n)
    >>> # Test if model beats persistence baseline (using HAC variance)
    >>> result = dm_test(
    ...     errors_1=model_errors, errors_2=persistence_errors, horizon=2, alternative="less"
    ... )
    >>> result.significant_at_05  # model has lower loss
    True

    >>> # Use self-normalized variance for robustness
    >>> baseline_errors = persistence_errors
    >>> result = dm_test(
    ...     errors_1=model_errors, errors_2=baseline_errors, variance_method="self_normalized"
    ... )
    >>> isinstance(result.statistic, float) and 0.0 <= result.pvalue <= 1.0
    True

    See Also
    --------
    pt_test : Complementary test for directional accuracy.
    compute_dm_influence : Identify high-influence observations in DM test.
    """
    _check_option("alternative", alternative, _ALTERNATIVES)
    _check_option("loss", loss, _LOSSES)
    _check_option("variance_method", variance_method, _VARIANCE_METHODS)

    # A float of more precision than double can fall below 2**-1022 when converted: that
    # rounding is part of the arithmetic, under any error setting of the caller.
    with np.errstate(under="ignore"):
        errors_1, step_1 = _loss_input(errors_1, "errors_1")
        errors_2, step_2 = _loss_input(errors_2, "errors_2")

    # Validate no NaN values
    if np.any(np.isnan(errors_1)):
        raise ValueError(
            "errors_1 contains NaN values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )
    if np.any(np.isnan(errors_2)):
        raise ValueError(
            "errors_2 contains NaN values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )

    if len(errors_1) != len(errors_2):
        raise ValueError(
            f"Error arrays must have same length. Got {len(errors_1)} and {len(errors_2)}"
        )

    n = len(errors_1)

    if n < 30:
        raise ValueError(
            f"Insufficient samples for reliable DM test. Need >= 30, got {n}. "
            f"For n < 30, consider bootstrap-based tests or qualitative comparison."
        )

    horizon = _whole_number(horizon, "horizon")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if horizon >= n:
        raise ValueError(
            f"horizon must be below the number of observations. Got horizon={horizon} with n={n}."
        )

    # The loss differential divided by a power of two, which is exact, and the precision
    # of each value. The statistic is a ratio and does not depend on the unit.
    # Positive = model 1 has higher loss (worse).
    differential = _scaled_loss_differential(errors_1, errors_2, loss, steps=(step_1, step_2))
    d = differential.values
    # The mean in two passes (_centred), accurate where the values cancel.
    centring = _centred(d)
    scaled_mean = centring.mean
    d_bar = differential.in_loss_units(scaled_mean)

    # Branch variance computation based on method
    if variance_method == "self_normalized":
        # Self-normalized variance: bandwidth-free, always positive [T1]. A differential
        # that varies by no more than its precision has none: its rounding must not pass
        # for variation.
        varies = _dm_variance_of_mean(d, 1, differential, centring)[0] > 0.0
        # The partial sums of the values centred in two passes: with the mean of one pass
        # they are rounding where the values hardly vary.
        var_d = _self_normalizer(centring.values) if varies else 0.0

        # Handle degenerate case (constant loss differential)
        if var_d <= 0:
            warnings.warn(
                f"DM test self-normalized variance is zero (var_d={var_d:.2e}). "
                "Loss differences are constant, or differ only in the last digits of the "
                "losses. Returning pvalue=1.0. Check that predictions differ.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
            return DMTestResult(
                statistic=float("nan"),
                pvalue=1.0,
                horizon=horizon,
                n=n,
                loss=loss,
                alternative=alternative,
                harvey_adjusted=False,  # Not applicable for self-normalized
                mean_loss_diff=d_bar,
                variance_method=variance_method,
            )

        # Self-normalized DM statistic: sqrt(n) * mean / sqrt(V). V is of the order of
        # the long-run variance, so without sqrt(n) the statistic shrinks like n^(-1/2).
        dm_stat = math.sqrt(n) * scaled_mean / math.sqrt(var_d)

        # Use non-standard distribution for p-value [T1]
        # Note: Harvey correction not applicable for self-normalized
        pvalue = _sn_pvalue(dm_stat, alternative)

        return DMTestResult(
            statistic=float(dm_stat),
            pvalue=float(pvalue),
            horizon=horizon,
            n=n,
            loss=loss,
            alternative=alternative,
            harvey_adjusted=False,  # Not applicable for self-normalized
            mean_loss_diff=d_bar,
            variance_method=variance_method,
        )

    # Long-run variance: the errors of an h-step forecast are MA(h-1), so the
    # autocovariances up to lag h-1 enter, with unit weights (as in R's dm.test).
    if horizon - 1 > n / 4:
        warnings.warn(
            f"DM test: horizon={horizon} needs {horizon - 1} autocovariances, more than n/4 "
            f"({n / 4:g}) for n={n}. Each of them then rests on few observations, and "
            "the test can reject a true hypothesis far more often than its level. "
            "Consider a larger sample or a shorter horizon.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    var_d, used_bartlett_weights = _dm_variance_of_mean(d, horizon, differential, centring)
    if used_bartlett_weights:
        warnings.warn(
            f"DM test: the long-run variance with unit weights to lag {horizon - 1} is not "
            "positive, or is too close to zero to be told from it at the precision of the "
            "losses. Bartlett weights are used instead; with them the test tends to reject "
            "more often than its nominal level. variance_method='self_normalized' cannot "
            "give a negative variance.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    # Handle degenerate case - warn instead of failing silently
    if var_d <= 0:
        warnings.warn(
            f"DM test variance is non-positive, or too small to be told from zero at the "
            f"precision of the losses (var_d={var_d:.2e}). This occurs when loss "
            "differences are constant, or differ only in the last digits of the losses. "
            "Returning pvalue=1.0 (cannot reject null). "
            "Consider checking for identical predictions.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        return DMTestResult(
            statistic=float("nan"),
            pvalue=1.0,
            horizon=horizon,
            n=n,
            loss=loss,
            alternative=alternative,
            harvey_adjusted=harvey_correction,
            mean_loss_diff=d_bar,
            variance_method=variance_method,
        )

    # DM statistic
    dm_stat = scaled_mean / math.sqrt(var_d)

    # Harvey et al. (1997) small-sample adjustment
    if harvey_correction:
        adjustment = _harvey_factor(n, horizon)
        dm_stat = dm_stat * adjustment

    # Compute p-value
    # When harvey_correction=True, use t-distribution (Harvey et al. 1997)
    # Otherwise use normal distribution (Diebold & Mariano 1995)
    if harvey_correction:
        # t-distribution with df = n - 1 for small-sample inference
        pvalue = _tail_pvalue(float(dm_stat), alternative, stats.t, df=n - 1)
    else:
        # Normal distribution for large-sample asymptotic inference
        pvalue = _tail_pvalue(float(dm_stat), alternative, stats.norm)

    return DMTestResult(
        statistic=float(dm_stat),
        pvalue=float(pvalue),
        horizon=horizon,
        n=n,
        loss=loss,
        alternative=alternative,
        harvey_adjusted=harvey_correction,
        mean_loss_diff=d_bar,
        variance_method=variance_method,
    )


# =============================================================================
# Giacomini-White Test
# =============================================================================


def _products_over_largest_power(
    a: np.ndarray, a_powers: np.ndarray, b: np.ndarray, b_powers: np.ndarray
) -> np.ndarray:
    """
    ``(a * 2**a_powers) * (b * 2**b_powers)`` divided by the power of two above its largest.

    ``a`` and ``b`` are at most 1 in magnitude and, where not zero, at least ``2**-55``, as
    the values of ``_gw_differential`` and the constant 1 are: ``a * b`` is then a normal
    float, and the powers carry the scale. No product is lost below the smallest float or
    beyond the largest, and a product loses digits only where it is below ``2**-1022`` of
    the largest. Zeros where every product is zero.

    Examples
    --------
    Products of ``0.5 * 2**1200`` and ``0.5 * 2**-2000`` with 1, which the floats give as
    infinity and 0:

    >>> import numpy as np
    >>> halves, ones = np.full(2, 0.5), np.ones(2)
    >>> powers, zeros = np.array([1200, -2000], dtype=np.int32), np.zeros(2, dtype=np.int32)
    >>> _products_over_largest_power(halves, powers, ones, zeros).tolist()
    [0.5, 0.0]
    """
    product = a * b  # at least 2**-110 in magnitude, or zero
    shift = _shift_below_largest(product, a_powers + b_powers)
    if shift is None:
        return np.zeros(product.shape)
    return np.asarray(np.ldexp(product, shift))


def _shift_below_largest(product: np.ndarray, exponent: np.ndarray) -> np.ndarray | None:
    """
    The powers of two that take ``product * 2**exponent`` below the power above its largest.

    ``None`` where every product is zero.

    Examples
    --------
    >>> import numpy as np
    >>> _shift_below_largest(np.array([0.75, 0.5]), np.array([3, 1])).tolist()
    [0, -2]
    """
    largest = _largest_power(product, exponent)
    if largest is None:
        return None
    return np.asarray(exponent - largest)


def _largest_power(product: np.ndarray, exponent: np.ndarray) -> int | None:
    """
    The power of two above the largest of ``product * 2**exponent``; ``None`` where all are 0.

    Examples
    --------
    >>> import numpy as np
    >>> _largest_power(np.array([0.75, 0.5]), np.array([3, 1]))
    3
    """
    nonzero = product != 0.0
    if not np.any(nonzero):
        return None
    return int(np.max(exponent[nonzero] + np.frexp(product[nonzero])[1]))


def _significands(values: np.ndarray, powers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    ``values * 2**powers`` as Python integers ``m`` and powers of two ``e``, ``m * 2**e``,
    exactly: each nonzero value keeps its 53 bits, and a zero is 0.

    Examples
    --------
    >>> import numpy as np
    >>> m, e = _significands(np.array([0.75, 0.0]), np.array([2, 5]))
    >>> [int(x) * 2.0 ** int(p) for x, p in zip(m, e)]
    [3.0, 0.0]
    """
    fractions, exponents = np.frexp(values)
    integers = np.ldexp(fractions, 53).astype(np.int64).astype(object)
    return integers, exponents.astype(np.int64) - 53 + powers.astype(np.int64)


@_underflow_ignored
def _gw_differential(
    errors_1: np.ndarray, errors_2: np.ndarray, loss: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    The loss differential of each period as ``values * 2**powers``, its uncertainty in
    the same unit, and the periods taken as zero for their precision. A period whose
    differential is within its uncertainty of zero, an exact tie included, has equal
    losses, and its uncertainty is returned as zero.

    Each period's two errors are divided by the power of two above the larger of them, an
    exact step, so that its differential neither overflows nor vanishes whatever the sizes
    of the other periods; ``values`` are below 1 in magnitude. For squared loss the
    differential is ``(e1 - e2) * (e1 + e2)``, as in ``_scaled_loss_differential``, whose
    values are these divided by other powers of two. Each error is taken as known to one
    unit in its last place, as in ``dm_test``: a period whose differential is not above
    the uncertainty that this gives it is zero.

    Raises
    ------
    ValueError
        If an error is NaN or infinite, or if the differential of a period is beyond the
        largest float in the unit of the losses.

    Examples
    --------
    Squared errors of 3 and 1, of 2**-600 and 0, and of 1 and 1 + eps: 8, 2**-1200, and
    a difference within the precision of the losses.

    >>> import numpy as np
    >>> values, powers, uncertainty, rounded = _gw_differential(
    ...     np.array([3.0, 2.0**-600, 1.0]), np.array([1.0, 0.0, 1.0 + 2.0**-52]), "squared"
    ... )
    >>> values.tolist(), powers.tolist(), rounded.tolist()
    ([0.5, 0.25, 0.0], [4, -1198, 2], [False, False, True])
    >>> bool(uncertainty[0] > 0.0), float(uncertainty[2])  # the third is taken as zero
    (True, 0.0)
    """
    _largest_magnitude(errors_1, "errors_1")
    _largest_magnitude(errors_2, "errors_2")
    first, second = np.abs(errors_1), np.abs(errors_2)
    unit = np.frexp(np.maximum(first, second))[1]  # 0 where both errors are zero
    a, b = np.ldexp(first, -unit), np.ldexp(second, -unit)
    eps = float(np.finfo(float).eps)
    if loss == "absolute":
        values, powers = a - b, unit
        uncertainty = 2.0 * eps * (a + b)
    else:
        # (|e1| - |e2|)(|e1| + |e2|) has the factors of (e1 - e2)(e1 + e2), rounded alike
        values, powers = (a - b) * (a + b), 2 * unit
        uncertainty = 6.0 * eps * (a * a + b * b)
        large = (unit > 512) & (values != 0.0)  # only these can overflow
        if np.any(large) and np.max(powers[large] + np.frexp(values[large])[1]) > 1024:
            raise ValueError(_NOT_FINITE)
    # Below 2**-1022 an error is known to 2**-1074, more than eps times its size (see
    # _Differential). Where the larger error of a period is at least 2**-961 that excess
    # is below half a unit in the last place of the uncertainty, which it cannot change.
    tiny = np.flatnonzero(unit < -960)
    if tiny.size:
        _add_subnormal_excess(uncertainty, tiny, first, second, unit, loss)
    rounded = (values != 0.0) & (np.abs(values) <= uncertainty)
    equal = np.abs(values) <= uncertainty
    return np.where(rounded, 0.0, values), powers, np.where(equal, 0.0, uncertainty), rounded


def _add_subnormal_excess(
    uncertainty: np.ndarray,
    periods: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    unit: np.ndarray,
    loss: str,
) -> None:
    """
    Add, in the given periods, what errors below ``2**-1022`` add to the uncertainty.

    As in ``_each_uncertainty``: an error known to ``eps |e| + x``, with ``x`` at most
    ``2**-1074``, has an absolute loss known to that, and a square known to
    ``2 eps e**2 + (eps e)**2 + x (2 |e| + 2 eps |e| + x)``. Each period is in its own unit
    ``2**unit``.

    Examples
    --------
    Errors of ``2**-1074`` and 0, in the unit ``2**-1073``: each is known to ``2**-1074``,
    half the unit.

    >>> import numpy as np
    >>> uncertainty = np.zeros(1)
    >>> sizes, unit = np.array([2.0**-1074]), np.array([-1073])
    >>> _add_subnormal_excess(uncertainty, np.array([0]), sizes, np.zeros(1), unit, "absolute")
    >>> uncertainty.round(12).tolist()
    [1.0]
    """
    sizes_1, sizes_2, small = first[periods], second[periods], unit[periods]
    excess_1, excess_2 = _subnormal_excess(sizes_1, small), _subnormal_excess(sizes_2, small)
    if loss == "absolute":
        uncertainty[periods] += excess_1 + excess_2
        return
    eps = float(np.finfo(float).eps)
    a, b = np.ldexp(sizes_1, -small), np.ldexp(sizes_2, -small)
    last = np.ldexp(1.0, -1074 - small)  # 2**-1074 in the unit of the period
    uncertainty[periods] += excess_1 * ((2.0 + 2.0 * eps) * a + last)
    uncertainty[periods] += excess_2 * ((2.0 + 2.0 * eps) * b + last)


def _exact_mean_as_float(values: np.ndarray, powers: np.ndarray) -> float:
    """
    The mean of ``values * 2**powers``, rounded once to the nearest float.

    Each value is an integer times a power of two: the integers of each power are added
    exactly, the sums are combined at the lowest power, and the quotient by the number of
    values is rounded once (a zero takes the sign of the mean).

    Examples
    --------
    Thirty differentials of ``2**-1074`` and thirty of ``2**-1130``: the mean is just
    above half the smallest float, and rounds up to it.

    >>> import numpy as np
    >>> values = np.full(60, 0.5)
    >>> powers = np.repeat(np.array([-1073, -1129], dtype=np.int32), 30)
    >>> _exact_mean_as_float(values, powers) == 2.0**-1074
    True
    """
    nonzero = values != 0.0
    if not np.any(nonzero):
        return 0.0
    fractions, exponents = np.frexp(values[nonzero])
    mantissas = np.ldexp(fractions, 53).astype(np.int64)
    exponents = exponents.astype(np.int64) - 53 + powers[nonzero].astype(np.int64)
    order = np.argsort(exponents, kind="stable")
    unique, starts = np.unique(exponents[order], return_index=True)
    lowest = int(unique[0])
    total = 0
    for exponent, group in zip(unique.tolist(), np.split(mantissas[order], starts[1:])):
        total += sum(group.tolist()) << (exponent - lowest)
    return float(Fraction(total, values.size) * Fraction(2) ** lowest)


@_underflow_ignored
def _mean_over_largest_power(
    values: np.ndarray, powers: np.ndarray, uncertainty: np.ndarray
) -> tuple[float, int, float]:
    """
    The mean of ``values * 2**powers``, as a float and a power of two, and its precision.

    The values are first taken relative to the power of two above the largest of them, so
    that the sign and the digits of the mean survive where the mean itself is beyond the
    floats; a value below ``2**-1074`` of the largest is lost. The precision is the mean
    of the uncertainties of the values (``uncertainty``, in the unit of each value), the
    error of the mean that ``_centred`` reports, and what the scaling can lose, in the same
    unit as the mean: a mean within it of zero has a sign that the data do not decide. It is
    infinite where an uncertainty is beyond the floats in that unit. ``(0.0, 0, 0.0)``
    where every value is zero.

    Examples
    --------
    Three differentials of ``2**-1076``, which the floats give as 0, and one of 0, each
    known to ``2**-1080``: a mean of ``0.375 * 2**-1075``, known to about ``2**-5`` in
    that unit.

    >>> import numpy as np
    >>> mean, power, precision = _mean_over_largest_power(
    ...     np.array([0.25, 0.25, 0.25, 0.0]), np.full(4, -1074), np.full(4, 2.0**-6)
    ... )
    >>> mean, power, round(precision, 6)
    (0.375, -1075, 0.03125)
    """
    nonzero = values != 0.0
    if not np.any(nonzero):
        return 0.0, 0, 0.0
    largest = int(np.max(powers[nonzero] + np.frexp(values[nonzero])[1]))
    centring = _centred(np.ldexp(values, powers - largest))
    n, eps = values.size, float(np.finfo(float).eps)
    with np.errstate(over="ignore"):  # an uncertainty beyond the floats: no direction
        known = float(np.sum(np.ldexp(uncertainty, powers - largest))) * (1 + n * eps) / n
    # The scaled values and uncertainties lose at most 2**-1074 each below the floats.
    precision = known + centring.mean_error + 2.0**-1073
    return centring.mean, largest, precision


@_underflow_ignored
def _gw_products(values: np.ndarray, powers: np.ndarray, n_lags: int, horizon: int) -> np.ndarray:
    """
    Products of the instruments and the loss differential, for the Giacomini-White test.

    The loss differential is ``d = values * 2**powers`` (see ``_gw_differential``). Row
    ``s`` is ``d[s] * [1, d[s - horizon], ..., d[s - horizon - n_lags + 1]]``. The
    instruments are the constant and the loss differentials that were known when the
    forecast for period ``s`` was made, ``horizon`` periods earlier. The first
    ``horizon + n_lags - 1`` periods lack an instrument and give no row.

    Each column is then divided by its root mean square. In exact arithmetic that changes
    neither the R-squared of the regression of one on the columns nor the Wald statistic,
    and it makes both independent of the unit of ``d``; the division rounds each product
    by up to half a unit in its last place. A column of zeros stays as it is.
    Before that, each column is taken relative to the power of two above its largest
    product, formed from the values of the factors and their powers of two
    (``_products_over_largest_power``): no product vanishes unless it is below
    ``2**-1022`` of its column's largest, and no square of the root mean square
    overflows. ``_gw_exact_products`` gives the products exactly, none of them lost.

    Parameters
    ----------
    values, powers : np.ndarray
        The loss differential, one-dimensional, indexed by the period forecast.
    n_lags : int
        The number of lagged loss differentials among the instruments, at least 1.
    horizon : int
        The forecast horizon, at least 1.

    Returns
    -------
    np.ndarray
        Shape ``(len(values) - horizon - n_lags + 1, 1 + n_lags)``.

    Examples
    --------
    Periods 2 and 3 of four, two steps ahead: 3 * [1, 1] and 4 * [1, 2]. The columns
    have mean squares 12.5 and 36.5.

    >>> import numpy as np
    >>> values, powers = np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4, dtype=np.int32)
    >>> products = _gw_products(values, powers, n_lags=1, horizon=2)
    >>> np.round(products * np.sqrt([12.5, 36.5]), 12)
    array([[3., 3.],
           [4., 8.]])
    """
    products = _gw_unscaled_products(values, powers, n_lags, horizon)
    return np.asarray(products / _root_mean_squares(products))


def _gw_unscaled_products(
    values: np.ndarray, powers: np.ndarray, n_lags: int, horizon: int
) -> np.ndarray:
    """
    The products of ``_gw_products`` before their division by their root mean square: each
    column relative to the power of two above its largest product.

    Examples
    --------
    Responses 3 and 4; the constant and the loss differentials 1 and 2 two periods earlier.
    The first column, 3 and 4, is in units of 8, and the second, 3 and 8, in units of 16.

    >>> import numpy as np
    >>> values, powers = np.array([1.0, 2.0, 3.0, 4.0]), np.zeros(4, dtype=np.int32)
    >>> (_gw_unscaled_products(values, powers, n_lags=1, horizon=2) * 16).tolist()
    [[6.0, 3.0], [8.0, 8.0]]
    """
    current, instruments = _gw_factors(values, powers, n_lags, horizon)
    return np.column_stack(
        [_products_over_largest_power(*current, *instrument) for instrument in instruments]
    )


def _root_mean_squares(products: np.ndarray) -> np.ndarray:
    """
    The root mean square of each column of ``products``, and 1 for a column of zeros.

    Examples
    --------
    >>> import numpy as np
    >>> _root_mean_squares(np.array([[3.0, 0.0], [-4.0, 0.0]])).round(12).tolist()
    [3.535533905933, 1.0]
    """
    scale = np.sqrt(np.mean(products**2, axis=0))
    return np.asarray(np.where(scale > 0.0, scale, 1.0))


def _gw_exact_products(
    values: np.ndarray, powers: np.ndarray, n_lags: int, horizon: int
) -> tuple[np.ndarray, list[int]]:
    """
    The products of ``_gw_products`` exactly, as Python integers, and the largest absolute
    integer of each column (1 for a column of zeros).

    Each column of integers is the column of products times a power of two. The factors of
    each product are multiplied as integers and their powers of two added (``_significands``),
    so that no product is lost, however far apart the sizes of the products of a column are.
    A column divided by its largest absolute integer is the column of products divided by
    its largest absolute product: the same for the loss differentials in any unit into which
    they convert exactly, such as ``7 d`` where every ``7 d[t]`` is a float.

    Examples
    --------
    Loss differentials of 1, 1, ``2**600`` and ``2**-600``, one step ahead with one lag:
    the first column holds the last three, of which floating point loses the smallest.

    >>> import numpy as np
    >>> from fractions import Fraction
    >>> values, powers = np.full(4, 0.5), np.array([1, 1, 601, -599])
    >>> integers, largest = _gw_exact_products(values, powers, n_lags=1, horizon=1)
    >>> [Fraction(int(x), largest[0]) for x in integers[:, 0]] == [
    ...     Fraction(1, 2**600), 1, Fraction(1, 2**1200)
    ... ]
    True
    >>> float(_gw_products(values, powers, n_lags=1, horizon=1)[2, 0])
    0.0
    """
    current, instruments = _gw_factors(values, powers, n_lags, horizon)
    a, a_exponents = _significands(*current)
    columns, largest = [], []
    for b_values, b_powers in instruments:
        b, b_exponents = _significands(b_values, b_powers)
        products, exponents = a * b, a_exponents + b_exponents
        nonzero = products != 0
        if not np.any(nonzero):
            columns.append(np.zeros(products.size, dtype=object))
            largest.append(1)
            continue
        lowest = int(np.min(exponents[nonzero]))
        column = products << np.where(nonzero, exponents - lowest, 0).astype(object)
        columns.append(column)
        largest.append(max(abs(int(x)) for x in column))
    return np.column_stack(columns), largest


def _gw_factors(
    values: np.ndarray, powers: np.ndarray, n_lags: int, horizon: int
) -> tuple[tuple[np.ndarray, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """
    The responses and the instruments of ``_gw_products``, each as values and powers of two.

    The responses are the periods from ``horizon + n_lags - 1`` on; the instruments the
    constant and the loss differentials ``horizon`` to ``horizon + n_lags - 1`` periods
    earlier.

    Examples
    --------
    >>> import numpy as np
    >>> current, instruments = _gw_factors(np.arange(4.0), np.zeros(4, dtype=np.int32), 1, 2)
    >>> current[0].tolist(), [values.tolist() for values, _ in instruments]
    ([2.0, 3.0], [[1.0, 1.0], [0.0, 1.0]])
    """
    first = horizon + n_lags - 1
    end = values.size
    current = (values[first:], powers[first:])
    instruments: list[tuple[np.ndarray, np.ndarray]] = [
        (np.ones(end - first), np.zeros(end - first, dtype=powers.dtype))
    ]
    for k in range(n_lags):
        lagged = slice(first - horizon - k, end - horizon - k)
        instruments.append((values[lagged], powers[lagged]))
    return current, instruments


@_underflow_ignored
def _uncentred_r_squared(products: np.ndarray) -> tuple[float, int]:
    """
    Uncentered R-squared of the regression of a column of ones on ``products``, and the rank.

    ``1 - SSR / n``: the share of the ``n`` ones that the columns reproduce. At
    horizon 1 the Giacomini-White statistic is ``n`` times this number (Giacomini and
    White, working paper of April 2003, Corollary 2), with as many degrees of freedom
    as the columns have independent directions: the rank that the least-squares
    routine found.

    Parameters
    ----------
    products : np.ndarray
        Shape ``(n, q)``.

    Returns
    -------
    r_squared : float
        Between 0 and 1.
    rank : int
        The rank of ``products``, at most ``q``.

    Examples
    --------
    One column equal to 2 reproduces the ones exactly; a column that sums to zero
    reproduces nothing.

    >>> import numpy as np
    >>> _uncentred_r_squared(np.full((4, 1), 2.0))
    (1.0, 1)
    >>> _uncentred_r_squared(np.array([[1.0], [-1.0], [1.0], [-1.0]]))
    (0.0, 1)
    """
    ones = np.ones(products.shape[0])
    beta, _, rank, _ = np.linalg.lstsq(products, ones, rcond=None)
    residual = ones - products @ beta
    r_squared = 1.0 - float(np.sum(residual**2)) / products.shape[0]
    return float(np.clip(r_squared, 0.0, 1.0)), int(rank)


@_underflow_ignored
def _gw_wald(
    products: np.ndarray,
    horizon: int,
    exact: Callable[[], tuple[np.ndarray, list[int]]] | None = None,
) -> tuple[float, bool, int, float]:
    """
    Wald statistic of Giacomini and White for forecasts ``horizon`` steps ahead.

    The statistic is ``n * zbar' Omega^-1 zbar``. ``zbar`` is the mean of the rows
    ``z_s`` of ``products``, and
    ``Omega = Gamma_0 + sum_{j=1}^{horizon-1} (Gamma_j + Gamma_j')`` with
    ``Gamma_j = (1/n) * sum_s z_s z_{s-j}'``. The rows are not centred and every lag
    has weight one: equation (8) of the working paper of April 2003, which asks for
    weights that tend to one. At ``horizon = 1`` this is ``n`` times the uncentered
    R-squared of the regression of one on the columns.

    Directions in which the products do not vary, combinations of the columns that are
    zero in every row (instruments that are collinear in the sample), are left out
    first: the right singular vectors of ``products`` whose singular values are not
    above ``eps * max(n, q)`` times the largest, the rank that ``np.linalg.lstsq`` finds
    at horizon 1. The statistic is that of the products along the directions kept, with
    one degree of freedom for each.

    With unit weights ``Omega`` need not be positive definite. Where it is not, the
    Bartlett weights ``1 - j / horizon`` are used, which give a positive definite matrix
    on the directions kept, and the second returned value is ``True``.

    The decision and the statistic are those of exact arithmetic on the products as formed
    (``exact``), along the directions kept. Where every direction is kept, the coordinates
    do not matter. Where some are left out, which are depends on the coordinates, and the
    directions are chosen again in coordinates shared by the loss differentials in every
    unit into which they convert exactly: each column of exact products divided by its
    largest, rounded once, then by its root mean square as computed. Such a change of unit
    then changes neither the directions, nor the decision, nor the statistic. Both are first
    computed in floating point (``_gw_weighed``), in coordinates of mean square one along
    the directions kept, with a bound on each rounding: of the products, of the change of
    coordinates and of the sums. Where that bound does not settle the weights, or does not
    put the statistic within ``2**-30`` of its own size of exact, or the statistic is near
    the largest float, both are computed in exact arithmetic (``_gw_exact_wald``): on the
    products as integers, along the basis taken exactly into their coordinates
    (``_integer_basis``), and rounded once.

    Parameters
    ----------
    products : np.ndarray
        Shape ``(n, q)``, columns of root mean square one or zero (see ``_gw_products``).
    horizon : int
        The forecast horizon, at least 1.
    exact : callable, optional
        Returns the products exactly, as integers, and the largest absolute integer of each
        column (see ``_gw_exact_products``). Without it the products are taken as exact.

    Returns
    -------
    statistic : float
        Chi-squared with ``rank`` degrees of freedom under the hypothesis, for large ``n``.
    used_bartlett_weights : bool
        Whether the unit weights gave a matrix that is not positive definite.
    rank : int
        The number of directions in the statistic, at most ``q``.
    r_squared : float
        The uncentered R-squared of the regression of one on the columns,
        ``zbar' Gamma_0^-1 zbar`` on the directions kept.

    Examples
    --------
    Rows (1, 1), (1, -1), (1, 1), (1, -1): the mean is (1, 0) and ``Gamma_0`` is the
    identity, so at horizon 1 the statistic is 4 * 1, with two degrees of freedom.

    >>> import numpy as np
    >>> rows = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, -1.0]])
    >>> statistic, used_bartlett, rank, r_squared = _gw_wald(rows, 1)
    >>> round(statistic, 12), used_bartlett, rank, round(r_squared, 12)
    (4.0, False, 2, 1.0)

    At horizon 2, ``Gamma_1`` adds 3/4 twice to the first diagonal entry and takes
    3/4 twice from the second, which becomes negative: Bartlett weights (one half
    at lag 1) give a diagonal of 1.75 and 0.25, and the statistic 4 / 1.75.

    >>> statistic, used_bartlett, rank, _ = _gw_wald(rows, 2)
    >>> round(statistic * 1.75, 12), used_bartlett, rank
    (4.0, True, 2)

    A second column of zeros is no direction: one degree of freedom.

    >>> statistic, _, rank, _ = _gw_wald(np.column_stack([np.ones(4), np.zeros(4)]), 1)
    >>> round(statistic, 12), rank
    (4.0, 1)
    """
    n, q = products.shape
    eps = float(np.finfo(float).eps)
    _, singular, rows = np.linalg.svd(products, full_matrices=False)
    cutoff = max(n, q) * eps * singular[0]
    varying = singular > cutoff
    if not np.any(varying):
        return 0.0, False, 0, 0.0  # a loss differential of zero: nothing to weigh
    integers: np.ndarray | None = None
    units: list[Fraction] | None = None
    if exact is not None and not np.all(singular > _GW_RECHOOSE * cutoff):
        # A direction is left out, or nearly: choose the directions again in coordinates that
        # every unit into which the data convert exactly shares. Each quotient is rounded once.
        integers, largest = exact()
        products = (integers / np.array(largest, dtype=object)).astype(float)
        scale = _root_mean_squares(products)
        products = products / scale
        units = [Fraction(1, m) / Fraction(float(s)) for m, s in zip(largest, scale)]
        _, singular, rows = np.linalg.svd(products, full_matrices=False)
        varying = singular > max(n, q) * eps * singular[0]
    kept = singular[varying]
    rank = int(kept.size)
    # Along the directions kept, each of mean square one: there Gamma_0 is the identity.
    basis = rows[varying].T * (np.sqrt(n) / kept)
    # The coordinates are those of the exact products, each column divided exactly by its
    # root mean square as computed (and first by its largest, where the directions were
    # chosen again), along the basis: the coordinates of the exact arithmetic below. The
    # error of each, entry by entry: eps of each product where they were rounded twice
    # (when formed or divided by the largest, and when divided by the root mean square),
    # gamma_q of the sum of the magnitudes of the terms of the matrix product, and for a
    # product below the normal floats 2**-1074 times 2 sqrt(n) (it lost 2**-1075 in each
    # rounding, and its column was divided by a root mean square of at least
    # 1 / (2 sqrt(n))), with 2q * 2**-1074 for the underflow of the terms. The division by
    # 1 - 2 gamma_q covers the rounding of the bound itself.
    unit = eps / 2
    gamma_q = q * unit / (1 - q * unit)
    relative = gamma_q if exact is None else eps * (1 + eps) + gamma_q
    size = np.abs(basis)
    error = (np.abs(products) @ size) * (relative / (1 - 2 * gamma_q)) + 2.0**-1074 * (
        2 * np.sqrt(n) * size.sum(axis=0) + 2 * q
    )
    weighing = _gw_weighed(products @ basis, error, horizon)
    if weighing is not None and weighing.statistic <= _GW_LARGEST:
        return weighing.statistic, weighing.used_bartlett, rank, weighing.r_squared
    if integers is None:
        integers = _as_integers(products) if exact is None else exact()[0]
    # Where every direction is kept, a basis changes neither the statistic nor the decision.
    weights = None if rank == q else _integer_basis(basis, units)
    statistic, used_bartlett, r_squared = _gw_exact_wald(integers, weights, horizon)
    return statistic, used_bartlett, rank, r_squared


def _integer_basis(basis: np.ndarray, units: list[Fraction] | None) -> np.ndarray:
    """
    ``diag(units) @ basis`` in exact arithmetic, each column times the positive integer that
    clears its denominators: the basis in the coordinates of integers whose column ``c``
    times ``units[c]`` is column ``c`` of the coordinates of ``basis``.

    The products along it are ``integers @ diag(units) @ basis``, each column times a
    positive factor; such factors change neither the directions, nor the statistic, nor the
    decision of ``_gw_exact_wald``. Without ``units`` the basis is taken as it is.

    Examples
    --------
    >>> import numpy as np
    >>> from fractions import Fraction
    >>> basis = np.array([[0.5, 1.0], [0.25, 0.5]])
    >>> _integer_basis(basis, [Fraction(1, 3), Fraction(2)]).tolist()
    [[1, 1], [3, 3]]
    """
    q, r = basis.shape
    integer = np.zeros((q, r), dtype=object)
    for j in range(r):
        entries = [
            Fraction(float(basis[c, j])) * (1 if units is None else units[c]) for c in range(q)
        ]
        denominator = math.lcm(*(entry.denominator for entry in entries))
        integer[:, j] = [int(entry * denominator) for entry in entries]
    return integer


class _GWWeighing(NamedTuple):
    """
    The Wald statistic of ``_gw_wald`` in floating point, where its bounds settle it.

    Attributes
    ----------
    statistic : float
        ``n * zbar' Omega^-1 zbar``, within ``2**-30`` of its own size of exact.
    used_bartlett : bool
        Whether Bartlett weights replaced the unit weights.
    r_squared : float
        The uncentered R-squared of the regression of one on the columns.
    """

    statistic: float
    used_bartlett: bool
    r_squared: float


# How close to exact the statistic of ``_gw_weighed`` must be shown to be, relative to its
# size; where it cannot be shown, ``_gw_wald`` computes it in exact arithmetic.
_GW_ACCURACY = 2.0**-30

# A form, or a bound on the smallest eigenvalue, below this goes to exact arithmetic: nearer
# the smallest floats an underflow in the arithmetic of the bound could exceed it.
_GW_SMALLEST = 2.0**-500

# A statistic of floating point above this goes to exact arithmetic: within 2**-30 of its
# own size of exact, it does not show whether the exact one is beyond the largest float.
_GW_LARGEST = sys.float_info.max * (1 - 2.0**-28)

# Where a singular value of the products is within this factor of the cutoff below which
# its direction is left out, ``_gw_wald`` chooses the directions again in coordinates that
# every exact change of unit shares. The products of two units differ from those
# coordinates by a few units in the last place of each entry and of each column's scale,
# far less than the margin: no unit keeps all directions where those coordinates leave
# one out.
_GW_RECHOOSE = 16


def _gw_weighed(white: np.ndarray, error: np.ndarray, horizon: int) -> _GWWeighing | None:
    """
    The Wald statistic of ``_gw_wald`` in floating point, or ``None`` where not settled.

    ``white`` (``W``) holds the products along the directions kept, and ``error`` bounds
    the error of each of its entries; ``b`` is the sum of its rows. With unit weights
    ``n * Omega`` is ``M = W'W + W'P + P'W``, where row ``s`` of ``P`` is the sum of the
    ``horizon - 1`` rows before row ``s``, and the statistic is ``b' M^-1 b``. With
    Bartlett weights ``n * Omega`` is ``S'S / horizon``, where row ``t`` of ``S`` is the
    sum of the ``horizon`` rows up to row ``t``, the rows outside ``W`` taken as zero, and
    the statistic is ``horizon * b' (S'S)^-1 b``.

    The error of each entry of these matrices is bounded by ``gamma`` of the sum of the
    magnitudes of its terms, for the rounding of the sums of rows (``_window_sums``) and of
    the sums over rows (``_blockwise_gram``), with the errors of the coordinates carried
    through each sum. No eigenvalue moves by more than the norm of the errors (Weyl's
    inequality), at most the largest row sum of their bounds. ``_certified_form`` shows
    that a matrix is positive definite, and the statistic within ``2**-30`` of its own size
    of exact, from Cholesky factorizations; ``_not_positive_definite`` shows that a matrix
    is not, from a direction of negative curvature. ``None`` where neither shows the
    choice of weights, or where the statistic of the weights chosen is not shown so close.

    Parameters
    ----------
    white : np.ndarray
        Shape ``(n, k)``, columns of root mean square near one.
    error : np.ndarray
        Shape ``(n, k)``, a bound on the error of each entry of ``white``.
    horizon : int
        The forecast horizon, at least 1.

    Returns
    -------
    _GWWeighing or None
        The statistic and its decisions, or ``None`` where the bounds do not settle them.

    Examples
    --------
    The rows of ``_gw_wald``'s example at horizon 2, already of mean square one: unit
    weights give a negative eigenvalue, and Bartlett weights a diagonal of 1.75 and 0.25.

    >>> import numpy as np
    >>> rows = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, -1.0]])
    >>> weighing = _gw_weighed(rows, np.zeros((4, 2)), 2)
    >>> round(weighing.statistic * 1.75, 12), weighing.used_bartlett
    (4.0, True)

    Rows that cancel to within the rounding of their sums leave the weights open:

    >>> rows = np.array([[1.0], [-1.0 + 2.0**-40], [0.0], [0.0]])
    >>> _gw_weighed(rows, np.zeros((4, 1)), 2) is None
    True
    """
    n, k = white.shape
    unit = float(np.finfo(float).eps) / 2
    w, a, e = slice(0, k), slice(k, 2 * k), slice(2 * k, 3 * k)
    # The coordinates, their magnitudes and their errors side by side, so that one sum over
    # rows gives the sums of z z, |z| |z|, |z| |dz| and |dz| |dz|; a column of ones gives
    # the sums of the rows.
    columns = np.hstack([white, np.abs(white), error])
    own, own_depth = _blockwise_gram(np.hstack([columns, np.ones((n, 1))]))
    total = own[w, 3 * k]
    gamma = own_depth * unit / (1 - own_depth * unit)
    deviation = (own[e, 3 * k] + gamma * own[a, 3 * k]) / (1 - 2 * gamma)

    def bounded(
        matrix: np.ndarray, magnitudes: np.ndarray, errors: np.ndarray, depth: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The matrix made symmetric from its lower triangle, and a bound on its error."""
        g = depth * unit / (1 - depth * unit)
        bound = (g * magnitudes + (1 + g) * errors) / (1 - 2 * g)
        return _lower_mirrored(matrix), np.maximum(bound, bound.T)

    if horizon > 1:
        before = np.vstack([np.zeros((1, 3 * k)), _window_sums(columns, horizon - 1)[: n - 1]])
        cross, cross_depth = _blockwise_gram(columns, before)
        window_depth = 2 * (horizon - 1).bit_length()
    else:
        cross, cross_depth, window_depth = np.zeros((3 * k, 3 * k)), 0, 0
    flow = cross[w, w]
    matrix, bound = bounded(
        own[w, w] + flow + flow.T,
        own[a, a] + cross[a, a] + cross[a, a].T,
        own[a, e]
        + own[e, a]
        + own[e, e]
        + (cross[a, e] + cross[e, a] + cross[e, e])
        + (cross[a, e] + cross[e, a] + cross[e, e]).T,
        max(own_depth, cross_depth) + 2 * window_depth + 16,
    )
    form = _certified_form(matrix, bound, total, deviation)
    used_bartlett = False
    if form is None:
        if horizon == 1 or not _not_positive_definite(matrix, bound):
            return None
        windows = _window_sums(columns, horizon)
        grams, depth = _blockwise_gram(windows)
        matrix, bound = bounded(
            grams[w, w],
            grams[a, a],
            grams[a, e] + grams[e, a] + grams[e, e],
            depth + 4 * horizon.bit_length() + 16,
        )
        form = _certified_form(matrix, bound, total, deviation)
        if form is None:
            return None
        form, used_bartlett = horizon * form, True
    # The R-squared, b' (W'W)^-1 b / n: informative, and not part of the decision
    try:
        lower = np.linalg.cholesky(_lower_mirrored(own[w, w]))
    except np.linalg.LinAlgError:
        return None
    solved = solve_triangular(lower, total, lower=True)
    r_squared = float(np.clip(solved @ solved / n, 0.0, 1.0))
    return _GWWeighing(float(form), used_bartlett, r_squared)


def _lower_mirrored(matrix: np.ndarray) -> np.ndarray:
    """
    The symmetric matrix whose lower triangle is that of ``matrix``.

    Examples
    --------
    >>> import numpy as np
    >>> _lower_mirrored(np.array([[1.0, 9.0], [2.0, 3.0]])).tolist()
    [[1.0, 2.0], [2.0, 3.0]]
    """
    lower = np.tril(matrix)
    return np.asarray(lower + np.tril(matrix, -1).T)


# Rows in each block of the sums over rows in ``_blockwise_gram``.
_GRAM_BLOCK = 64


def _blockwise_gram(left: np.ndarray, right: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """
    ``left' right`` with the sums over rows in blocks of 64, then added in pairs.

    Each entry is within ``gamma_d`` of the sum of the magnitudes of its terms of exact,
    where ``d``, the second returned value, is 64 plus the number of rounds of pairs: a
    sum of 64 products rounds each term at most 64 times in any order, and each round of
    pairs once more (Higham, Accuracy and Stability of Numerical Algorithms, 2002,
    section 3.1). The pairs keep ``d`` near ``64 + log2(n / 64)`` where a sum over all
    ``n`` rows at once would have ``n``.

    Examples
    --------
    >>> import numpy as np
    >>> sums, depth = _blockwise_gram(np.arange(200.0).reshape(100, 2))
    >>> sums.tolist(), depth
    ([[1313400.0, 1323300.0], [1323300.0, 1333300.0]], 65)
    """
    other = left if right is None else right
    n = left.shape[0]
    blocks = -(-n // _GRAM_BLOCK)
    padding = blocks * _GRAM_BLOCK - n
    if padding:
        left = np.vstack([left, np.zeros((padding, left.shape[1]))])
        other = np.vstack([other, np.zeros((padding, other.shape[1]))])
    sums = np.matmul(
        left.reshape(blocks, _GRAM_BLOCK, -1).transpose(0, 2, 1),
        other.reshape(blocks, _GRAM_BLOCK, -1),
    )
    depth = _GRAM_BLOCK
    while sums.shape[0] > 1:
        if sums.shape[0] % 2:
            sums = np.concatenate([sums, np.zeros((1, *sums.shape[1:]))])
        sums = sums[0::2] + sums[1::2]
        depth += 1
    return np.asarray(sums[0]), depth


def _window_sums(rows: np.ndarray, length: int) -> np.ndarray:
    """
    The sums of ``length`` consecutive rows, the rows before the first and after the last
    taken as zero: row ``t``, from 0 to ``n + length - 2``, sums rows ``t - length + 1`` to
    ``t``.

    Sums of two, four, eight rows are formed by doubling and the needed ones added, so that
    each term is rounded at most ``2 * length.bit_length()`` times: each sum is within
    ``gamma`` of that number times the sum of the magnitudes of its terms of exact.

    Examples
    --------
    >>> import numpy as np
    >>> _window_sums(np.arange(1.0, 5.0)[:, None], 3).ravel().tolist()
    [1.0, 3.0, 6.0, 9.0, 7.0, 4.0]
    """
    n, width = rows.shape
    size = n + length - 1
    doubled = np.zeros((size, width))
    doubled[:n] = rows
    total = np.zeros((size, width))
    span, offset, remaining = 1, 0, length
    while remaining:
        if remaining & 1:
            total[offset:] += doubled[: size - offset]
            offset += span
        remaining >>= 1
        if remaining:
            wider = doubled.copy()
            wider[span:] += doubled[: size - span]
            doubled, span = wider, 2 * span
    return total


def _certified_form(
    matrix: np.ndarray, bound: np.ndarray, vector: np.ndarray, deviation: np.ndarray
) -> float | None:
    """
    ``vector' matrix^-1 vector``, where it is shown within ``2**-30`` of its own size of the
    form of every symmetric matrix within ``bound`` of ``matrix`` and every vector within
    ``deviation`` of ``vector``, entry by entry; ``None`` where it is not.

    The exact matrix differs from ``matrix`` by at most ``beta``, the largest row sum of
    ``bound``, in norm. If the Cholesky factorization of ``matrix - c I`` succeeds in
    floating point, ``matrix`` exceeds ``c`` less ``gamma_{k+1} / (1 - gamma_{k+1})`` of its
    trace and the rounding of the shift (Higham 2002, Theorem 10.3; Rump 2006), so that the
    smallest eigenvalue of the exact matrix is shown to be at least ``mu``. ``mu`` is first
    chosen so that ``beta`` and the error of the solution are below ``2**-32`` of it, and
    where that factorization fails, three quarters of an estimate of the smallest
    eigenvalue, if that still leaves room for the bound below. The factorization and the
    triangular solve are exact for a matrix within ``gamma_{3k+1} / (1 - gamma_{k+1})`` of
    the trace of ``matrix`` (Theorems 8.5 and 10.3). A change ``phi`` of the matrix in norm
    changes the form by at most ``phi / sqrt(mu (mu - phi))`` times the geometric mean of
    the two forms; a change of the vector by ``delta`` changes the root of the form by at
    most ``|delta| / sqrt(mu)``. Underflow in the solve and in the sum of squares is allowed
    for by ``_underflow_allowances``. The errors compound: the root of the exact form is
    within ``(1 + a)(1 + b)... - 1`` of the root computed, for the errors ``a, b, ...`` of
    each step. A form or a ``mu`` below ``2**-500`` is not shown, nor a bound that is not
    a number.

    Examples
    --------
    >>> import numpy as np
    >>> form = _certified_form(np.diag([2.0, 4.0]), np.zeros((2, 2)), np.ones(2), np.zeros(2))
    >>> round(form, 12)
    0.75
    >>> _certified_form(np.diag([1.0, -1.0]), np.zeros((2, 2)), np.ones(2), np.zeros(2))
    """
    k = vector.size
    unit = float(np.finfo(float).eps) / 2

    def gamma(count: int) -> float:
        return count * unit / (1 - count * unit)

    diagonal = np.diag(matrix)
    if not np.all(diagonal > 0.0):
        return None
    grow = 1 / (1 - gamma(4 * k + 16))  # the rounding of the bounds that follow
    largest = float(np.max(diagonal))
    trace = float(np.sum(diagonal)) * grow
    norm = float(np.max(np.sum(bound, axis=1))) * grow
    tiny = 8 * (k + 2) ** 2 * 2.0**-1074  # what an underflow in the factorization can lose
    solving = (gamma(3 * k + 1) * trace / (1 - gamma(k + 1)) + tiny) * grow
    phi = norm + solving
    factoring = (gamma(k + 1) * trace / (1 - gamma(k + 1)) + tiny) * grow
    lowest = phi / _GW_ACCURACY  # with mu below this no form is shown close enough

    def shown_above(mu: float) -> bool:
        """Whether a factorization shows every eigenvalue of the exact matrix above mu."""
        shift = (mu + norm + factoring + unit * largest) * grow / (1 - unit)
        try:
            np.linalg.cholesky(matrix - shift * np.eye(k))
        except np.linalg.LinAlgError:
            return False
        return True

    mu = 4 * lowest
    if not mu >= _GW_SMALLEST:
        return None
    if not shown_above(mu):
        # The estimate only chooses the shift; the factorization shows the bound.
        try:
            estimate = float(np.linalg.eigvalsh(matrix)[0])
        except np.linalg.LinAlgError:
            return None
        mu = 0.75 * (estimate - norm - factoring - unit * largest)
        if not mu >= _GW_SMALLEST or not mu > 1.0625 * lowest or not shown_above(mu):
            return None  # not positive definite, or not shown far enough from singular
    try:
        lower = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return None
    solved = solve_triangular(lower, vector, lower=True)
    form = float(solved @ solved)
    if not _GW_SMALLEST <= form < math.inf:
        return None  # near the smallest floats an underflow could exceed the bound
    gamma_k = gamma(k)
    ratio = phi / mu  # below 2**-30: mu is at least 2**30 phi
    rho = ratio / math.sqrt(1 - ratio)  # phi / sqrt(mu (mu - phi)), which can overflow
    above = (rho + rho * rho / (math.sqrt(rho * rho + 4) + 2)) / 2  # t - 1, t t' = 1
    lost, squares = _underflow_allowances(k, largest, form)
    low = math.sqrt(form * (1 - squares) / (1 + gamma_k))  # at most the root of the form solved
    # The length of the deviation, in a unit in which its squares neither overflow nor vanish
    length = math.hypot(*(float(x) for x in deviation)) * (1 + 4 * unit)
    eta = (length + lost) * (1 + above) / (math.sqrt(mu) * low)
    if not eta < 0.5:
        return None
    error = above
    for step in (eta / (1 - eta), (gamma_k + squares) / (1 - gamma_k - squares), unit):
        error = error + step + error * step  # (1 + error)(1 + step) - 1, without cancellation
    shortfall = error / (1 - gamma(4 * k + 64))  # the rounding of the steps of the bound
    if not (2 + shortfall) * shortfall <= _GW_ACCURACY:
        return None
    return form


def _underflow_allowances(k: int, largest: float, form: float) -> tuple[float, float]:
    """
    What underflow can cost the form of ``_certified_form``: the vector it solves for, and
    the sum of the squares of its ``k`` entries, relative to ``form``.

    A product or a sum that underflows is rounded by at most ``2**-1075``. The forward and
    back substitution of a solve then moves each entry of the solution by at most
    ``(k + 2 sqrt(d)) 2**-1075``, ``d`` the largest diagonal entry of the matrix, which is
    ``sqrt(k) (k + 2 sqrt(d)) 2**-1075`` in length; each square and each addition of the
    sum of squares moves it by at most ``2**-1075``, ``2 k 2**-1075`` in all. Both are
    returned twice as large, as multiples of ``2**-1074`` (the smallest float, which is
    ``2**-1075`` doubled), so that rounding cannot take one of at least that float below
    its bound. One that is smaller is far below the rounding of the other steps of the
    bound, which ``_certified_form`` allows for in its last step.

    Examples
    --------
    For ``k = 4``, ``d = 1`` and a form of ``2**-500``: ``2 (4 + 2)`` and ``2 * 4 / 2**-500``
    smallest floats.

    >>> lost, squares = _underflow_allowances(4, 1.0, 2.0**-500)
    >>> lost == 12 * 2.0**-1074, squares == 8 * 2.0**-574
    (True, True)
    """
    lost = math.ldexp(math.sqrt(k) * (k + 2 * math.sqrt(largest)), -1074)
    squares = math.ldexp(2 * k / form, -1074)
    return lost, squares


def _not_positive_definite(matrix: np.ndarray, bound: np.ndarray) -> bool:
    """
    Whether no symmetric matrix within ``bound`` of ``matrix``, entry by entry, is positive
    definite: ``x' M x`` is shown to be at most zero for the eigenvector ``x`` of its
    smallest eigenvalue, allowing ``gamma_{2k+2}`` of ``|x|' |M| |x|`` for the rounding of
    the form, ``|x|' bound |x|`` for the error of the matrix, and ``(k + 1)**2 2**-1073``
    for the underflow of products in the form and in the allowance itself.

    Examples
    --------
    >>> import numpy as np
    >>> _not_positive_definite(np.diag([1.0, -1.0]), np.full((2, 2), 0.5))
    True
    >>> _not_positive_definite(np.diag([1.0, -1.0]), np.full((2, 2), 1.0))
    False
    """
    k = matrix.shape[0]
    unit = float(np.finfo(float).eps) / 2
    count = 2 * k + 2
    _, vectors = np.linalg.eigh(matrix)
    x = vectors[:, 0]
    size = np.abs(x)
    value = float(x @ (matrix @ x))
    allowance = (
        count * unit / (1 - count * unit) * float(size @ (np.abs(matrix) @ size))
        + float(size @ (bound @ size))
        + (k + 1) ** 2 * 2.0**-1073
    ) / (1 - (count + 8) * unit)
    return bool(math.isfinite(allowance) and value <= -allowance)


def _gw_exact_wald(
    products: np.ndarray, basis: np.ndarray | None, horizon: int
) -> tuple[float, bool, float]:
    """
    The statistic, the choice of weights and the R-squared of ``_gw_wald``, exactly.

    ``products`` and ``basis``, where given, are Python integers: a positive factor for each
    column of ``products`` or of ``basis`` changes neither the statistic nor the decision.
    With ``W`` the products along ``basis``, ``b`` the sum of their rows, and
    ``P`` and ``S`` as in ``_gw_weighed`` (from cumulative sums, exact here), the matrix with
    unit weights is ``M = W'W + W'P + P'W``. Where it is positive definite, which
    elimination decides from the signs of its pivots, the statistic is ``b' M^-1 b``; where
    not, ``horizon * b' (S'S)^-1 b``. ``S'S`` is positive definite whenever ``W`` has
    independent columns: ``x' S'S x`` is the sum of the squares of the window sums of
    ``W x``, of which the first is ``(W x)_0``, the second ``(W x)_0 + (W x)_1`` and so on.
    Each result is rounded once.

    Raises
    ------
    TypeError
        If ``products`` or ``basis`` is not an array of Python integers (dtype object).
    numpy.linalg.LinAlgError
        If the columns of ``W`` are dependent in exact arithmetic, so that ``S'S`` is
        singular: ``_gw_wald`` keeps no direction whose singular value is near zero.

    Examples
    --------
    The rows of ``_gw_wald``'s example: at horizon 2 the unit weights give
    ``M = diag(10, -2)``, and ``S'S = diag(14, 2)`` gives ``2 * 16 / 14``.

    >>> import numpy as np
    >>> rows = np.array([[1, 1], [1, -1], [1, 1], [1, -1]], dtype=object)
    >>> statistic, used_bartlett, r_squared = _gw_exact_wald(rows, None, 2)
    >>> statistic == 32 / 14, used_bartlett, r_squared
    (True, True, 1.0)
    """
    if products.dtype != object or (basis is not None and basis.dtype != object):
        raise TypeError("_gw_exact_wald takes Python integers, in arrays of dtype object")
    n, q = products.shape

    def along(matrix: np.ndarray) -> np.ndarray:
        """``B' X B``: a matrix of the columns of ``products`` along ``basis``."""
        return matrix if basis is None else np.asarray(basis.T @ matrix @ basis)

    # The sums are formed on the columns of products, and only the q x q matrices taken
    # along the basis, whose integers are long: W'W = B' (Z'Z) B, and so on.
    total = products.sum(axis=0)
    if basis is not None:
        total = basis.T @ total
    # cumulative[t] is the sum of the rows before row t, and the sum of all rows after n.
    cumulative = np.zeros((n + horizon, q), dtype=object)
    cumulative[1 : n + 1] = np.cumsum(products, axis=0)
    cumulative[n + 1 :] = cumulative[n]
    rows = np.arange(n)
    before = cumulative[rows] - cumulative[np.maximum(rows - horizon + 1, 0)]
    gram = products.T @ products
    flow = products.T @ before
    unit_form = _exact_form(along(gram + flow + flow.T), total)
    if unit_form is not None:
        statistic, used_bartlett = unit_form, False
    else:
        ends = np.arange(1, n + horizon)
        windows = cumulative[ends] - cumulative[np.maximum(ends - horizon, 0)]
        bartlett_form = _exact_form(along(windows.T @ windows), total)
        if bartlett_form is None:
            raise np.linalg.LinAlgError(
                "the products of instruments and loss differential along the directions "
                "kept are dependent in exact arithmetic"
            )
        statistic, used_bartlett = horizon * bartlett_form, True
    explained = _exact_form(along(gram), total)
    if explained is None:
        raise np.linalg.LinAlgError(
            "the products of instruments and loss differential along the directions kept "
            "are dependent in exact arithmetic"
        )
    return _rounded(statistic), used_bartlett, _rounded(explained / n)


def _as_integers(values: np.ndarray) -> np.ndarray:
    """
    ``values`` as Python integers times one power of two, the same for all, exactly.

    Each nonzero value keeps its 53 bits; the power is that of the last bit of the
    smallest.

    Examples
    --------
    >>> import numpy as np
    >>> integers = _as_integers(np.array([0.75, -2.0, 0.0])).tolist()
    >>> integers[0] == 3 * 2**51, [value / 2**53 for value in integers]
    (True, [0.75, -2.0, 0.0])
    """
    fractions, exponents = np.frexp(values)
    mantissas = np.ldexp(fractions, 53).astype(np.int64)
    exponents = exponents.astype(np.int64) - 53
    nonzero = mantissas != 0
    lowest = int(np.min(exponents[nonzero])) if np.any(nonzero) else 0
    shifts = np.where(nonzero, exponents - lowest, 0)
    return np.asarray(mantissas.astype(object) << shifts.astype(object))


def _exact_form(matrix: np.ndarray, vector: np.ndarray) -> Fraction | None:
    """
    ``vector' matrix^-1 vector`` in exact arithmetic, or ``None`` where ``matrix``, symmetric,
    is not positive definite.

    Elimination without exchanges: a symmetric matrix is positive definite exactly where
    every pivot is positive (Sylvester's criterion), and the form is then the sum of the
    squares of the eliminated vector over the pivots.

    Examples
    --------
    >>> import numpy as np
    >>> _exact_form(np.array([[2, 1], [1, 2]], dtype=object), np.array([1, 1], dtype=object))
    Fraction(2, 3)
    >>> _exact_form(np.array([[1, 2], [2, 1]], dtype=object), np.array([1, 0], dtype=object))
    """
    k = len(vector)
    rows = [[Fraction(int(entry)) for entry in row] for row in matrix]
    right = [Fraction(int(entry)) for entry in vector]
    form = Fraction(0)
    for i in range(k):
        pivot = rows[i][i]
        if pivot <= 0:
            return None
        for r in range(i + 1, k):
            factor = rows[r][i] / pivot
            if factor:
                for c in range(i + 1, k):
                    rows[r][c] -= factor * rows[i][c]
                right[r] -= factor * right[i]
        form += right[i] * right[i] / pivot
    return form


def _rounded(value: Fraction) -> float:
    """
    ``value``, at least zero, rounded once to the nearest float; infinity above the largest
    float, including within half a unit of its last place above it, which would round to it.

    Examples
    --------
    >>> import sys
    >>> from fractions import Fraction
    >>> _rounded(Fraction(1, 3)) == 1 / 3, _rounded(Fraction(2**1100))
    (True, inf)
    >>> _rounded(Fraction(sys.float_info.max) + 1)
    inf
    """
    if value > _LARGEST_FLOAT:
        return math.inf
    return float(value)


_LARGEST_FLOAT = Fraction(sys.float_info.max)


@keyword_only_after(0)
def gw_test(
    errors_1: ArrayLike,
    errors_2: ArrayLike,
    n_lags: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    *,
    horizon: int = 1,
) -> GWTestResult:
    """
    Giacomini-White test for conditional predictive ability.

    Tests H0: E[d_t | F_{t-h}] = 0, where d_t = L(e1_t) - L(e2_t) is the loss
    differential of the forecasts for period t, made h = ``horizon`` periods
    earlier with the information F_{t-h}. The test checks that the instruments
    X = [1, d_{t-h}, ..., d_{t-h-n_lags+1}], which were known when the forecasts
    were made, do not predict d_t.

    Unlike the Diebold-Mariano test which tests *unconditional* equal predictive
    accuracy (average performance), the GW test examines whether past loss
    differentials can predict future forecast superiority. Rejection indicates
    that forecasters could improve by switching between models based on recent
    relative performance.

    Knowledge Tier: [T1] - Established methodology (Giacomini & White 2006).

    Parameters
    ----------
    errors_1 : array-like
        Forecast errors from model 1 (actual - prediction), one for each period
        forecast, in order
    errors_2 : array-like
        Forecast errors from model 2 (baseline)
    n_lags : int, default=1
        Number of lagged loss differentials among the instruments
        (1 <= n_lags <= 10). The paper's applications use one.
    loss : {"squared", "absolute"}, default="squared"
        Loss function for comparing forecasts
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis:

        - "two-sided": Conditional predictive ability differs
        - "less": Model 1 conditionally better (lower loss given past)
        - "greater": Model 2 conditionally better
    horizon : int, default=1
        Forecast horizon ``h`` of the errors: a whole number, at least 1. For
        errors of forecasts made ``h`` periods ahead, pass ``horizon=h``. The
        default treats them as one-step errors; on ``h``-step errors that
        rejects a true hypothesis in most samples (see Notes). Keyword-only.

        .. versionadded:: 2.6.0

    Returns
    -------
    GWTestResult
        Test results including statistic, p-value, R², and diagnostics.

        .. versionchanged:: 2.6.0
           ``q`` counts the products that vary in the sample, and
           ``mean_loss_diff`` and the direction of the one-sided alternatives
           are those of the periods tested. Through 2.5.0 ``q`` was always
           ``1 + n_lags``, and the mean included the first ``n_lags`` periods.

    Raises
    ------
    ValueError
        If inputs are invalid (not one-dimensional, different lengths, NaN,
        a loss that is not finite, invalid ``n_lags`` or ``horizon``), if
        fewer than 50 observations have all their instruments, if
        ``n - (horizon - 1)`` is below ``10 * (n_lags + 1)``, or if ``horizon``
        is not below the number of observations that have all their instruments
    TypeError
        If ``n_lags`` or ``horizon`` is not a number
    numpy.linalg.LinAlgError
        If a decomposition of the products fails, which singular or collinear
        products do not cause (through 2.5.0, a warning and a p-value of 1.0)

    Warns
    -----
    UserWarning
        At ``horizon > 1``, if the covariance with unit weights is not positive
        definite and Bartlett weights are used instead. If some products of
        instruments and loss differential are combinations of the others in the
        sample, and the statistic has fewer degrees of freedom than ``1 + n_lags``.
        If the losses differ only in their last digits in every period tested.

    Notes
    -----
    **Algorithm** (Giacomini & White, working paper of April 2003; section and
    equation numbers are the working paper's):

    1. Compute loss differential: d_t = L(e1_t) - L(e2_t)
    2. Instruments known at the forecast origin: X_t = [1, d_{t-h}, ..., d_{t-h-τ+1}]
    3. Form Z_t = X_t × d_t (the loss differential is not demeaned)
    4. h = 1 (Theorem 1, Corollary 2): GW = n × R², with the uncentered R² of
       the regression of 1 on Z
    5. h > 1 (section 3.3, equation (8), Theorem 5): GW = n × Z̄' Ω⁻¹ Z̄ with
       Ω = Γ_0 + Σ_{j=1}^{h-1} (Γ_j + Γ_j'), Γ_j = (1/n) Σ_t Z_t Z_{t-j}'.
       Under H0 the products Z_t are correlated up to lag h - 1 and no further.
       Every lag has weight one: the paper asks for weights that tend to one.
    6. P-value from χ²(q) where q = 1 + τ, less the products that are
       combinations of the others in the sample

    At h = 1 the two forms are the same number.

    Products that are combinations of the others in the sample (instruments
    that are collinear, or a lagged differential that is zero in every period
    where the differential is not) are left out: the directions of a singular
    value of the products not above max(n, q) × machine epsilon times the
    largest, the rank that the least-squares routine finds at h = 1. The
    statistic has one degree of freedom for each direction kept, and the
    function warns when that is fewer than q = 1 + τ. On the directions kept,
    Ω with unit weights need not be positive definite. The function then warns
    and uses the Bartlett weights 1 - j/h for that call, which give a positive
    definite matrix there. That choice, and the statistic to within 2**-30 of
    its size, are those of exact arithmetic on the loss differentials as
    formed, along the directions kept, which floating point chooses. Where
    a singular value is near the cutoff, it chooses them in coordinates that
    every exact change of the unit of the errors shares (each column of exact
    products divided by its largest, then by its root mean square), so that
    such a change moves neither the directions nor the statistic. A
    statistic below the smallest normal float, 2**-1022, is the float nearest
    to it; one beyond the largest float is infinity, with a warning, and a
    two-sided p-value of 0 (a one-sided one is 0 or 1, with the sign of the
    mean). Both are first computed in floating point, in coordinates of the
    directions kept scaled so that Γ_0 is near the identity, with a bound on
    every rounding: of the products, of the change of coordinates and of the
    sums, entry by entry, so that two rows of which one is zero add nothing.
    No eigenvalue moves by more than the norm of the errors (Weyl's
    inequality), at most the largest row sum of their bounds. A Cholesky
    factorization of the matrix less a multiple of the identity, with the
    error bounds of Higham (2002, Theorems 8.5 and 10.3), shows the matrix
    positive definite and the statistic that close to exact; a vector x with
    x'Ωx below zero by more than its rounding shows it not positive definite.
    Where neither is shown, both are computed in exact arithmetic, on
    integers formed from the significands and powers of two of the loss
    differentials, and the statistic is rounded once. On ordinary errors that
    is rare. It takes from under a millisecond to a few hundred, the most with
    many observations, steps and lags.

    Each error is taken as known to one unit in its last place, as in
    ``dm_test``. A period whose loss differential is within that precision of
    zero counts as zero, as a response, as an instrument and in the mean. Where
    every period tested is such a period, the result is that of identical
    errors: a statistic of 0 and a p-value of 1.0, with a warning.

    **Measured rejection rates** at the 5% level when the hypothesis holds, with
    ``n_lags=1`` and squared loss. The errors are moving averages of order
    h - 1; 10,000 samples per cell, standard error 0.002
    (``docs/audits/evidence_2.6.0/gw_multistep``):

    | h  | n = 100 | n = 250 | n = 500 | n = 2,000 |
    |----|---------|---------|---------|-----------|
    | 1  | 0.040   | 0.045   | 0.051   | not run   |
    | 2  | 0.033   | 0.039   | 0.044   | 0.047     |
    | 4  | 0.020   | 0.032   | 0.043   | 0.049     |
    | 8  | 0.012   | 0.026   | 0.035   | 0.042     |
    | 12 | 0.015   | 0.015   | 0.025   | 0.042     |

    The same errors passed without ``horizon`` are rejected in 30 to 100% of
    the samples at h = 2 and in 88 to 100% at h = 4. With few observations for
    each step of the horizon the test rejects less often than its level, and it
    has less power than at h = 1: in one design in which the loss differential
    is predictable it rejected in 23% of samples of 500 observations at h = 4,
    and in 55% at h = 1.

    The statistic is a Wald test, so it has no direction. The ``"less"`` and
    ``"greater"`` alternatives are a heuristic: they halve the p-value when the
    mean loss differential of the periods tested has the stated sign and return
    1.0 otherwise. A mean within its precision of zero (the mean of the
    uncertainties of the differentials, and the rounding of the mean) has no
    sign that the data decide, and both return 1.0.

    The test needs ten periods for each of the ``1 + n_lags`` coefficients
    among the ``n - (horizon - 1)`` periods that the horizon leaves, and a
    horizon below the number of periods tested.

    **Interpretation**:

    - R² measures predictability of the loss differential
    - High R² means forecasters can anticipate which model will perform better
    - Rejection of H0 implies conditional predictive ability differs

    **Relationship to DM Test**:

    The DM test is a special case testing unconditional mean: E[d_t] = 0.
    GW extends this to test: E[d_t | F_{t-h}] = 0. The constant is one of the
    instruments, so a difference in average loss alone also rejects.

    | DM Result | GW Result | Interpretation |
    |-----------|-----------|----------------|
    | Not sig   | Not sig   | No difference in predictive ability |
    | Sig       | Sig       | The models differ on average, and possibly conditionally |
    | Sig       | Not sig   | Weak evidence: GW spends power on the lag instruments |
    | Not sig   | **Sig**   | **Equal average, but performance is predictable!** |

    **Minimum Sample Size**:

    Requires 50 observations that have all their instruments: the first
    ``horizon + n_lags - 1`` periods have none.

    The statistic does not depend on the unit of the errors.

    References
    ----------
    [T1] Giacomini, R. & White, H. (2003). Tests of Conditional Predictive
         Ability. Working paper, University of California, San Diego, April 2003.
         Sections 3.2 to 3.4 and Table 1 were read for this implementation.
    [T1] Giacomini, R. & White, H. (2006). Tests of Conditional Predictive
         Ability. Econometrica, 74(6), 1545-1578.
         DOI: 10.1111/j.1468-0262.2006.00718.x. The published version.
    [T1] Higham, N.J. (2002). Accuracy and Stability of Numerical Algorithms,
         2nd ed. SIAM. Theorems 8.5 and 10.3 bound the rounding of a triangular
         solve and of a Cholesky factorization.
    [T1] Rump, S.M. (2006). Verification of positive definiteness. BIT
         Numerical Mathematics, 46(2), 433-452. A matrix is positive definite
         where the factorization of it less a multiple of the identity succeeds.

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> model_errors = rng.normal(0.0, 1.0, n)
    >>> baseline_errors = rng.normal(0.0, 1.5, n)
    >>> # Test if past performance predicts future superiority
    >>> result = gw_test(errors_1=model_errors, errors_2=baseline_errors, n_lags=1)
    >>> isinstance(result.conditional_predictability, bool)
    True
    >>> 0.0 <= result.r_squared <= 1.0
    True

    >>> # Errors of four-step forecasts: name the horizon
    >>> result = gw_test(errors_1=model_errors, errors_2=baseline_errors, horizon=4)
    >>> result.horizon, result.n
    (4, 96)

    >>> # Compare DM (unconditional) vs GW (conditional)
    >>> dm_result = dm_test(errors_1=model_errors, errors_2=baseline_errors)
    >>> gw_result = gw_test(errors_1=model_errors, errors_2=baseline_errors)
    >>> isinstance(dm_result.significant_at_05, bool)
    True
    >>> isinstance(gw_result.significant_at_05, bool)
    True

    See Also
    --------
    dm_test : Unconditional predictive ability test.
    """
    _check_option("alternative", alternative, _ALTERNATIVES)
    _check_option("loss", loss, _LOSSES)

    # Convert to numpy arrays. A wider type whose values fall below 2**-1022 underflows.
    with np.errstate(under="ignore"):
        errors_1 = as_vector(errors_1, "errors_1", allow_empty=True, allow_nan=True)
        errors_2 = as_vector(errors_2, "errors_2", allow_empty=True, allow_nan=True)

    # Validate no NaN values
    if np.any(np.isnan(errors_1)):
        raise ValueError(
            "errors_1 contains NaN values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )
    if np.any(np.isnan(errors_2)):
        raise ValueError(
            "errors_2 contains NaN values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )

    # Validate lengths match
    if len(errors_1) != len(errors_2):
        raise ValueError(
            f"Error arrays must have same length. Got {len(errors_1)} and {len(errors_2)}"
        )

    n_original = len(errors_1)

    horizon = _whole_number(horizon, "horizon")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    # Validate n_lags
    n_lags = _whole_number(n_lags, "n_lags")
    if n_lags < 1:
        raise ValueError(f"n_lags must be >= 1, got {n_lags}")
    if n_lags > 10:
        raise ValueError(
            f"n_lags must be <= 10 to avoid overfitting, got {n_lags}. "
            "For more lags, use custom regression."
        )
    # The first horizon + n_lags - 1 periods have no full set of instruments.
    first = horizon + n_lags - 1
    n_effective = n_original - first

    # Minimum sample size requirement
    if n_effective < 50:
        raise ValueError(
            f"Insufficient samples for reliable GW test after lag adjustment. "
            f"Need >= 50 effective observations, got {n_effective}. "
            f"Original n={n_original}, n_lags={n_lags}, horizon={horizon}. "
            f"Consider: (1) increasing sample size, (2) reducing n_lags."
        )
    # Ten periods for each coefficient of the regression, among the periods that the
    # horizon leaves: the first horizon - 1 have no instrument at any lag.
    if n_original - (horizon - 1) < 10 * (n_lags + 1):
        raise ValueError(
            f"n_lags={n_lags} too large for n={n_original} at horizon={horizon}. "
            f"Need n - (horizon - 1) >= 10 * (n_lags + 1) = {10 * (n_lags + 1)} "
            "to avoid overfitting."
        )
    if horizon >= n_effective:
        raise ValueError(
            f"horizon={horizon} must be below the number of periods that have all their "
            f"instruments, {n_effective}: the covariance sums the products of periods up "
            "to horizon - 1 apart."
        )

    # The loss differential of each period, positive where model 1 has the higher loss
    # (is worse), as values * 2**powers: each period's errors are first divided by the
    # power of two above the larger of them, which is exact, so that no differential
    # overflows or vanishes beside the others. The statistic does not depend on the unit.
    # Losses equal up to their precision are equal losses: a period whose differential
    # is not above its uncertainty is zero, as a response, as an instrument and in the
    # mean. Computed, it would be rounding.
    values, powers, uncertainty, rounded = _gw_differential(errors_1, errors_2, loss)
    # The mean over the periods tested, the moment of the constant instrument, as a float
    # and a power of two: its sign is the direction of the one-sided alternatives even
    # where the mean is below the smallest float, unless the mean is within its precision
    # of zero, where the data do not decide it.
    mean, mean_power, precision = _mean_over_largest_power(
        values[first:], powers[first:], uncertainty[first:]
    )
    direction = 0 if abs(mean) <= precision else (1 if mean > 0 else -1)
    with np.errstate(under="ignore"):
        d_bar = float(np.ldexp(mean, mean_power))
    # The exact mean is at least |mean| - precision in its unit. Where that does not keep it
    # above 2**-1021, it may be below the normal floats, where its last digit is 2**-1074
    # itself, which the two passes need not fix: the exact mean, rounded once.
    least = abs(mean) - precision
    if not least > 0.0 or math.frexp(least)[1] - 1 + mean_power < -1021:
        d_bar = _exact_mean_as_float(values[first:], powers[first:])

    q = 1 + n_lags
    if not np.any(values[first:]):
        # Every response is zero: the statistic is that of identical errors, 0.
        if np.any(rounded[first:]):
            warnings.warn(
                "GW test: the losses differ only in their last digits, within the precision "
                "of the losses, in every period tested, so the loss differential is taken as "
                "zero. Returning statistic=0.0 and pvalue=1.0, as for identical errors.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
        return GWTestResult(
            statistic=0.0,
            pvalue=1.0,
            r_squared=0.0,
            n=n_effective,
            n_lags=n_lags,
            q=0,  # no product varies
            loss=loss,
            alternative=alternative,
            mean_loss_diff=d_bar,
            horizon=horizon,
        )

    # Z_t = h_t * d_t. The loss differential is not demeaned (Giacomini and White,
    # Corollary 2): the constant in h_t carries the unconditional moment E[d_t] = 0, and
    # demeaning would set that column's sum to zero.
    products = _gw_products(values, powers, n_lags, horizon)

    try:
        if horizon == 1:
            # Corollary 2: n times the uncentered R-squared, on the directions the
            # least-squares routine resolved
            r_squared, rank = _uncentred_r_squared(products)
            gw_stat, used_bartlett_weights = n_effective * r_squared, False
        else:
            gw_stat, used_bartlett_weights, rank, r_squared = _gw_wald(
                products, horizon, lambda: _gw_exact_products(values, powers, n_lags, horizon)
            )
    except np.linalg.LinAlgError as error:
        # The decompositions do not fail on singular or collinear products, which are left
        # out above, and the matrix solved for the R-squared is near the identity: a
        # failure is one of the arithmetic, and no p-value would be true.
        raise np.linalg.LinAlgError(
            "GW test: a decomposition of the products of instruments and loss differential "
            f"failed ({error}). Through 2.5.0 this returned pvalue=1.0 with a warning of a "
            "singular instrument matrix."
        ) from error

    if used_bartlett_weights:
        warnings.warn(
            f"GW test: with unit weights to lag {horizon - 1} the covariance of the "
            "products of instruments and loss differential is not positive definite. "
            "Bartlett weights are used instead; with them the test tends to reject more "
            "often than its nominal level.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
    if math.isinf(gw_stat):
        warnings.warn(
            "GW test: the statistic is beyond the largest float, and is returned as "
            "infinity: the mean of the products of instruments and loss differential is "
            "that far from zero for their long-run covariance.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
    if rank < q:
        freedom = "1 degree" if rank == 1 else f"{rank} degrees"
        warnings.warn(
            f"GW test: {q - rank} of the {q} products of instruments and loss differential "
            "add nothing to the statistic in this sample: they are combinations of the others "
            "(instruments that are collinear, or zero in every period where the loss "
            "differential is not), or have no variance in the covariance used. The statistic "
            f"has {freedom} of freedom, not {q}.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    # Compute p-value from chi-squared distribution
    base_pvalue = float(stats.chi2.sf(gw_stat, df=rank)) if rank else 1.0
    if alternative == "two-sided":
        pvalue = base_pvalue
    elif alternative == "less":
        # H1: Model 1 conditionally better (lower loss given past): a heuristic that
        # needs a mean loss differential over the periods tested below zero by more than
        # its precision
        pvalue = base_pvalue / 2 if direction < 0 else 1.0
    else:  # greater
        # H1: Model 2 conditionally better: needs a mean above zero by its precision
        pvalue = base_pvalue / 2 if direction > 0 else 1.0

    pvalue = float(np.clip(pvalue, 0.0, 1.0))

    return GWTestResult(
        statistic=float(gw_stat),
        pvalue=pvalue,
        r_squared=r_squared,
        n=n_effective,
        n_lags=n_lags,
        q=rank,
        loss=loss,
        alternative=alternative,
        mean_loss_diff=d_bar,
        horizon=horizon,
    )


# =============================================================================
# Clark-West Test
# =============================================================================


_CW_VARIANCE_METHODS = (*_VARIANCE_METHODS, "clark_west")
# Clark and West (2007), section 5: for multistep forecasts, Newey and West (1987) with a
# bandwidth of 1.5 times the horizon.
_CLARK_WEST_BANDWIDTH_PER_STEP = 1.5


def _cw_adjusted_differential(
    errors_unrestricted: np.ndarray,
    errors_restricted: np.ndarray,
    predictions_unrestricted: np.ndarray,
    predictions_restricted: np.ndarray,
    error_steps: _InputSteps = (None, None),
    forecast_steps: _InputSteps = (None, None),
) -> tuple[_Differential, float, float]:
    """
    The adjusted loss differential of Clark and West, divided by a power of two.

    The value of period ``t`` is ``e_u**2 - e_r**2 - g**2``, where ``g = yhat_r - yhat_u`` is
    the gap between the two forecasts. Where ``|e_u| = |e_r|`` the first part is exactly
    zero, and where the forecasts are equal so is the second: such parts are set to zero
    and do not choose the scale. Errors of the same actual values satisfy
    ``e_u - e_r = g``, and the two equalities are taken as exact only where they agree
    with it. Two equal errors of the same sign with unequal forecasts were rounded to one
    float, and two equal forecasts with unequal errors were too (from values finer than a
    double, such as integers beyond ``2**53``): those keep the uncertainty of their last
    place, and their errors choose the scale. Two errors of the same size and opposite
    signs are exact either way: their gap is then twice their size, and what rounding can
    leave in their first part, at most ``2 eps e**2``, lies within the uncertainty that the
    second part, ``g**2``, carries. The other errors and gaps are divided by one power of two
    near the largest of them before any square, so that no square overflows. A square
    loses digits to underflow only for a value more than about ``2**510`` times smaller
    than that largest one, and vanishes beyond ``2**537``. ``e_u**2 - e_r**2`` is formed as
    ``(e_u - e_r) * (e_u + e_r)``, as ``dm_test`` forms it. The result is divided by the
    power of two that brings its largest value to between 1/2 and 1.

    The uncertainty of a value bounds how far it moves when each error and each forecast
    moves by one unit in its last place, together with the rounding of the arithmetic:
    ``_each_uncertainty`` for ``e_u**2 - e_r**2``; ``(2 |g| + delta) * delta`` and the
    rounding of the square for ``g**2``, where ``delta`` bounds the error of ``g`` (the
    precision of both forecasts and the rounding of their difference); the rounding of the
    subtraction; and ``2**-1070`` in the unit of the squares, for products that fall below
    the normal floats, except in a period with exactly equal forecasts. As in
    ``dm_test``, a part that is zero by construction has no uncertainty: a change of units
    moves two errors of the same size, or two equal forecasts, alike, and the part stays
    zero. An uncertainty beyond the floats is infinite, and the differential then cannot be
    told from zero.

    Parameters
    ----------
    errors_unrestricted, errors_restricted : np.ndarray
        Forecast errors, one-dimensional, of the same length.
    predictions_unrestricted, predictions_restricted : np.ndarray
        The forecasts, of the same length.
    error_steps, forecast_steps : tuple
        Last-place widths of inputs less precise than double, ``None`` for the others.

    Returns
    -------
    differential : _Differential
        The values of the adjusted differential, their exponent and their precision.
    mean_unadjusted : float
        The mean of ``e_u**2 - e_r**2`` in the unit of the losses (``_cw_part_means``);
        infinite beyond the floats.
    mean_adjustment : float
        The mean of ``g**2`` in the unit of the losses, as ``mean_unadjusted``.

    Raises
    ------
    ValueError
        If a value is NaN or infinite, or if a gap between the forecasts exceeds the largest
        float.

    Examples
    --------
    >>> import numpy as np
    >>> e_u, e_r = np.array([0.0, 2.0]), np.array([1.0, 1.0])
    >>> differential, mean_unadjusted, mean_adjustment = _cw_adjusted_differential(
    ...     e_u, e_r, -e_u, -e_r
    ... )
    >>> differential.values.tolist(), differential.exponent  # -2 and 2 are -0.5 and 0.5 * 2**2
    ([-0.5, 0.5], 2)
    >>> mean_unadjusted, mean_adjustment  # the means of -1, 3 and of 1, 1
    (1.0, 1.0)

    A large error that both models share, with equal forecasts, does not choose the scale:

    >>> big = np.array([2.0**500, 0.0])
    >>> differential, _, _ = _cw_adjusted_differential(big, big + [0.0, 2.0**-50], -big, -big)
    >>> differential.values.tolist(), differential.exponent  # -2**-100: -0.5 * 2**-99
    ([0.0, -0.5], -99)
    """
    size_u = np.abs(errors_unrestricted)
    size_r = np.abs(errors_restricted)
    _largest_magnitude(size_u, "errors_unrestricted")
    _largest_magnitude(size_r, "errors_restricted")
    _largest_magnitude(predictions_unrestricted, "predictions_unrestricted")
    _largest_magnitude(predictions_restricted, "predictions_restricted")
    with np.errstate(over="ignore"):
        gap = predictions_restricted - predictions_unrestricted
    if not np.all(np.isfinite(gap)):
        raise ValueError(
            "predictions_restricted - predictions_unrestricted exceeds the largest float. "
            "Divide the errors and the forecasts by the same factor."
        )
    n = gap.size
    equal_forecasts = gap == 0.0  # a difference of two floats is zero only when they are equal
    same_errors = errors_unrestricted == errors_restricted
    # Exact where they agree with e_u - e_r = g (see above)
    equal_errors = (size_u == size_r) & (equal_forecasts | ~same_errors)
    any_equal_errors = bool(equal_errors.any())
    exact_forecasts = equal_forecasts & same_errors
    any_exact_forecasts = bool(exact_forecasts.any())
    largest = np.maximum(size_u, size_r)
    if any_equal_errors:
        np.copyto(largest, 0.0, where=equal_errors)
    size_g = np.abs(gap)
    top = max(float(largest.max(initial=0.0)), float(size_g.max(initial=0.0)))
    if top == 0.0:  # every value is zero by construction
        zeros = np.zeros(n)
        return _Differential(zeros, 0, 0.0, 0.0, lambda: zeros), 0.0, 0.0
    unit = math.frexp(top)[1]  # 2**(unit - 1) <= top < 2**unit
    mean_unadjusted, mean_adjustment = _cw_part_means(
        errors_unrestricted, errors_restricted, gap, largest, equal_errors
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        e_u, e_r, g = errors_unrestricted.copy(), errors_restricted.copy(), gap
        for x in (e_u, e_r, g):
            _times_power_of_two(x, -unit)
        unadjusted = (e_u - e_r) * (e_u + e_r)  # below 4 in size where |e_u| != |e_r|
        if any_equal_errors:
            np.copyto(unadjusted, 0.0, where=equal_errors)  # also where the scaling overflowed
        adjustment = g * g  # below 1
        adjusted = unadjusted - adjustment
    top_adjusted = float(np.max(np.abs(adjusted)))
    if top_adjusted == 0.0:
        zeros = np.zeros(n)
        return _Differential(zeros, 0, 0.0, 0.0, lambda: zeros), mean_unadjusted, mean_adjustment
    scale = math.frexp(top_adjusted)[1]
    exponent = 2 * unit + scale  # the values are the adjusted differential over 2**exponent
    eps = float(np.finfo(float).eps)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # The error of g, in the unit 2**unit: each forecast known to one unit in its last
        # place (more than eps times its size below 2**-1022), and the rounding of the gap
        forecast_u = np.abs(predictions_unrestricted)
        forecast_r = np.abs(predictions_restricted)
        delta = _subnormal_excess(forecast_u, unit) + _subnormal_excess(forecast_r, unit)
        _times_power_of_two(forecast_u, -unit)
        _times_power_of_two(forecast_r, -unit)
        delta += eps * (forecast_u + forecast_r)
        for step in forecast_steps:
            if step is not None:
                delta += np.ldexp(step, -unit)
        size_g = np.abs(g)
        delta += (0.5 * eps) * size_g
        # In the unit of the squares: (|g| + delta)**2 - g**2 and the rounding of the square;
        # the rounding of the subtraction, where neither part is zero; and products that fall
        # below 2**-1022. None where the forecasts are exactly equal: their errors are then
        # equal and exact too, and the period is zero by construction
        extra = (2.0 * size_g + delta) * delta + (0.5 * eps) * size_g * size_g
        inexact = (unadjusted != 0.0) & (adjustment != 0.0)
        extra += (0.5 * eps) * np.abs(adjusted) * inexact + 2.0**-1070
        if any_exact_forecasts:
            np.copyto(extra, 0.0, where=exact_forecasts)  # also where delta overflowed
        _times_power_of_two(extra, -scale)
        each = _each_uncertainty(
            errors_unrestricted,
            errors_restricted,
            "squared",
            exponent,
            exact=equal_errors,
            steps=error_steps,
        )
        each += extra
        each_sum, each_max = float(each.sum()), float(each.max())
        values = adjusted
        _times_power_of_two(values, -scale)
    return (
        _Differential(values, exponent, each_sum, each_max, lambda: each),
        mean_unadjusted,
        mean_adjustment,
    )


def _cw_part_means(
    errors_unrestricted: np.ndarray,
    errors_restricted: np.ndarray,
    gap: np.ndarray,
    largest: np.ndarray,
    exact: np.ndarray,
) -> tuple[float, float]:
    """
    The means of ``e_u**2 - e_r**2`` and of ``g**2``, each formed in a unit of its own.

    Formed in the unit of the adjusted differential, one part can fall below the floats
    where the other sets that unit. In a unit of its own what falls below is less than
    ``2**-1022`` of the largest value of the part; for the first part it is also below the
    uncertainty of the largest errors whose part is not exact. ``largest`` is
    ``max(|e_u|, |e_r|)``, set to zero where ``exact``: there the first part is zero by
    construction.

    Examples
    --------
    Errors of ``2**400`` and ``-2**400`` beside errors of ``2**-300`` and 0. In the unit of
    the gap ``2**401``, the second ``e_u**2`` would be ``2**-1404``, below the floats:

    >>> import numpy as np
    >>> e_u, e_r = np.tile([2.0**400, 2.0**-300], 20), np.tile([-(2.0**400), 0.0], 20)
    >>> exact = np.tile([True, False], 20)
    >>> largest = np.where(exact, 0.0, np.maximum(np.abs(e_u), np.abs(e_r)))
    >>> _cw_part_means(e_u, e_r, e_u - e_r, largest, exact) == (2.0**-601, 2.0**801)
    True
    """
    mean_unadjusted = mean_adjustment = 0.0
    top_error = float(largest.max(initial=0.0))
    if top_error > 0.0:
        unit = math.frexp(top_error)[1]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            e_u, e_r = errors_unrestricted.copy(), errors_restricted.copy()
            _times_power_of_two(e_u, -unit)
            _times_power_of_two(e_r, -unit)
            unadjusted = (e_u - e_r) * (e_u + e_r)
            np.copyto(unadjusted, 0.0, where=exact)  # also where the scaling overflowed
        mean_unadjusted = _mean_times_power_of_two(unadjusted, 2 * unit)
    top_gap = float(np.abs(gap).max(initial=0.0))
    if top_gap > 0.0:
        unit = math.frexp(top_gap)[1]
        g = gap.copy()
        with np.errstate(under="ignore"):
            _times_power_of_two(g, -unit)
            mean_adjustment = _mean_times_power_of_two(g * g, 2 * unit)
    return mean_unadjusted, mean_adjustment


def _mean_times_power_of_two(values: np.ndarray, k: int) -> float:
    """
    The mean of ``values``, times ``2**k``, rounded once more by the change of unit.

    The values are first divided by the power of two that brings the largest to between
    1/2 and 1, so that the mean is found in normal floats whatever their scale. It is
    found as ``_centred`` finds it: within about ``n * eps`` of the spread of the values,
    and exactly rounded, in any order, where they cancel. Beyond the floats the result is
    0 or infinite.

    Examples
    --------
    >>> import numpy as np
    >>> values = np.tile([-(2.0**-604), 0.0], 20)
    >>> _mean_times_power_of_two(values, 604), _mean_times_power_of_two(values[::-1], 604)
    (-0.5, -0.5)
    """
    largest = float(np.abs(values).max(initial=0.0))
    if largest == 0.0:
        return 0.0
    power = math.frexp(largest)[1]
    scaled = values.copy()
    with np.errstate(over="ignore", under="ignore"):
        _times_power_of_two(scaled, -power)
    return _ldexp_rounded(_centred(scaled).mean, power + k)


def _ldexp_rounded(value: float, k: int) -> float:
    """
    ``value * 2**k``, rounded once: to 0 or to infinity beyond the floats.

    Examples
    --------
    >>> _ldexp_rounded(0.75, 2), _ldexp_rounded(1.0, 2000), _ldexp_rounded(1.0, -2000)
    (3.0, inf, 0.0)
    """
    with np.errstate(over="ignore", under="ignore"):
        return float(np.ldexp(value, k))


def _clark_west_lags(h: int, n: int) -> int:
    """
    The number of lags of the variance of Clark and West (2007) at ``h > 1``.

    They used Newey and West (1987) "with a bandwidth of 1.5τ". Newey and West's estimator
    takes a whole number of lags ``L`` and weights lag ``j`` by ``1 - j / (L + 1)``, which
    cannot give a negative estimate. At an odd horizon ``1.5 h`` is not a whole number,
    and ``L`` is its integer part: weights ``1 - j / (1.5 h + 1)`` cut off below the lag
    where they reach zero can give a negative estimate. ``L`` is at most ``n - 1``, the
    largest lag the data have.

    Examples
    --------
    >>> _clark_west_lags(4, 100), _clark_west_lags(3, 100), _clark_west_lags(30, 40)
    (6, 4, 39)
    """
    return min(math.floor(_CLARK_WEST_BANDWIDTH_PER_STEP * h), n - 1)


@renamed_keywords(h="horizon")
@keyword_only_after(0)
def cw_test(
    errors_unrestricted: ArrayLike,
    errors_restricted: ArrayLike,
    predictions_unrestricted: ArrayLike,
    predictions_restricted: ArrayLike,
    horizon: int = 1,
    loss: Literal["squared"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    harvey_correction: bool = True,
    variance_method: Literal["hac", "self_normalized", "clark_west"] = "hac",
) -> CWTestResult:
    """
    Clark-West test for nested model comparison.

    Tests H0: E[d*] = 0 where d* = d_t - (ŷ_r - ŷ_u)² is the adjusted
    loss differential, removing the bias from estimating parameters
    with true value zero in the unrestricted model.

    The standard DM test is biased when comparing nested models because
    estimating extra parameters (that have true value zero) adds noise
    to the forecasts, making the unrestricted model appear worse. The
    CW adjustment corrects for this bias.

    Parameters
    ----------
    errors_unrestricted : array-like
        Forecast errors from unrestricted model (more parameters).
        Convention: error = actual - prediction.
    errors_restricted : array-like
        Forecast errors from restricted model (nested, fewer parameters).
    predictions_unrestricted : array-like
        Point forecasts from unrestricted model.
    predictions_restricted : array-like
        Point forecasts from restricted model.
    horizon : int, default=1
        Forecast horizon h, a whole number below the number of observations, checked under
        every variance method. It sets the lags of the "hac" and "clark_west" variances
        and, under "hac", the small-sample factor; "self_normalized" does not use it.
    loss : {"squared"}, default="squared"
        Loss function for computing the loss differential d_t. Only squared
        error is supported: the Clark-West adjustment is derived for it.
        ``"absolute"`` raises ``ValueError``.
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis:
        - "two-sided": Models have different accuracy
        - "less": Unrestricted model is more accurate (lower loss)
        - "greater": Restricted model is more accurate
    harvey_correction : bool, default=True
        Multiply the statistic by the small-sample factor of Harvey, Leybourne and
        Newbold (1997) at ``h > 1``. Only applies when ``variance_method="hac"``.
    variance_method : {"hac", "self_normalized", "clark_west"}, default="hac"
        The variance of the mean adjusted differential, from the centred values ``c``:

        - "hac": that of :func:`dm_test`. The long-run variance is the sum of the
          autocovariances up to lag ``h - 1``, each with weight one and divisor ``n``,
          and the variance of the mean is that over ``n``: at ``h = 1``,
          ``sum(c**2) / n**2``. At ``h > 1`` the estimate can be non-positive; Bartlett
          weights ``1 - k/h`` are then used, with a warning. Normal critical values,
          after the factor of Harvey et al. at ``h > 1``.
        - "self_normalized": bandwidth-free and always positive [T1], with the critical values of the self-normalized statistic: two-sided from Lobato
          (2001), one-sided and in the far tail from recorded simulations, the p-value
          interpolated between them, as in :func:`dm_test`. It
          ignores ``horizon``.
        - "clark_west": the estimator of Clark and West (2007), for replicating their
          results, with normal critical values. At ``horizon > 1``, Newey and West (1987)
          with ``L = floor(1.5 * horizon)`` lags (at most ``n - 1``), lag ``j`` weighted
          ``1 - j/(L + 1)``, which cannot give a negative estimate; the variance of the
          mean is ``long_run_covariance(d, bandwidth=L)[0, 0] / n``. At ``horizon = 1``,
          ``sum(c**2) / (n (n - 1))``: the statistic is then the t-statistic of a
          regression of the adjusted differential on a constant (their section 2).
          It rejects more often than its level where there are few forecasts (see
          Notes).

    Returns
    -------
    CWTestResult
        Test results including adjusted loss differential.

    Raises
    ------
    ValueError
        If an array is not one-dimensional or holds NaN or an infinity, if the array
        lengths don't match, if n < 30, if ``horizon`` is not a whole number from 1 to
        ``n - 1``, or if a gap between the two forecasts exceeds the largest float.
    TypeError
        If ``horizon`` is not a real number, or is a boolean.

    Warns
    -----
    UserWarning
        If the variance needs more autocovariances than a quarter of the observations;
        if the "hac" variance with unit weights is not positive and Bartlett weights are
        used instead; if the variance is zero or cannot be told from zero at the
        precision of the inputs, in which case the statistic is ``nan`` and the p-value
        1.0.

    Notes
    -----
    **When to use CW vs DM**:

    - Use DM test for non-nested models (e.g., ARIMA vs Random Forest)
    - Use CW test for nested models (e.g., AR(2) vs AR(1), Full vs Reduced)

    **The adjustment formula** [T1]:

        d*_t = d_t - (ŷ_r,t - ŷ_u,t)²

    where:
    - d_t = e_u,t² - e_r,t² is the unadjusted loss differential
    - (ŷ_r - ŷ_u)² is the noise cost of estimating extra parameters

    As in :func:`dm_test`, the arithmetic uses double precision. Each error and
    forecast series is known to the precision of its own dtype, at most double.

    **Interpretation**:

    - If CW statistic > 0: Unrestricted model has higher adjusted loss
    - If CW statistic < 0: Unrestricted model has lower adjusted loss
    - The adjustment_magnitude shows how much noise was removed

    **The variance at h > 1.** The errors of ``h``-step forecasts are correlated up to
    lag ``h - 1``. By default the variance is that of :func:`dm_test`, and the statistic
    is multiplied by the factor of Harvey, Leybourne and Newbold (1997), with normal
    critical values.
    Through 2.5.0 the autocovariances had Bartlett's weights ``1 - k/h`` and divisors
    ``n - k``. On the design of issue #175 (the larger model's extra predictor is
    irrelevant; 2,000 samples), the one-sided test at 5% then rejected in 0.080 and
    0.073 of samples at h = 4 (100 and 400 forecasts) and in 0.068 and 0.065 at h = 8;
    with the default it rejects in 0.049, 0.042, 0.049 and 0.036.

    Those rates are for the design of #175. With few forecasts the default also
    rejects too often: on DGP 2 of Clark and West (below) with P = 40 (37 forecasts),
    in 0.072 of samples at 5% and 0.123 at 10%.

    Clark and West (2007) "test for equal MSPE by regressing f̂ on a constant and
    using the resulting t-statistic" (section 2): at h = 1 the sum of squares over
    ``n - 1``. "For multistep predictions of horizon τ, we used Newey and West (1987)
    with a bandwidth of 1.5τ" (section 5), with normal critical values.
    ``variance_method="clark_west"`` computes both, reading the bandwidth as Newey and
    West's number of lags, ``L = floor(1.5 h)``, lag ``j`` weighted ``1 - j/(L + 1)``.
    At the even horizons of their Table 6, ``L = 1.5 h``; at an odd horizon the integer
    part keeps the estimate from going negative. The weights ``1 - j/(1.5 h)`` give
    the same sizes within 0.006 on both designs below. On their DGP 2 (80 observations
    in each regression, h = 4, 10,000 samples) it rejects at nominal 0.10 in 0.150,
    0.110, 0.103 and 0.096 of samples for P = 40, 80, 120 and 160 (37, 77, 117 and 157
    forecasts), where their Table 6 reports 0.156, 0.118, 0.106 and 0.105. On #175's
    design it rejects at 5% in 0.075, 0.059, 0.078 and 0.059 of samples. The script is
    ``docs/audits/evidence_2.6.0/cw_test/cw_size.py``.

    Multiplying every error and forecast by a power of two changes no bit of the
    statistic: they are divided by a power of two before any square. The exceptions
    are values below ``2**-1022`` (subnormal floats) before or after the
    multiplication, which are known only to ``2**-1074``, and values or gaps between
    the forecasts that the multiplication carries beyond the largest float, which
    raise ``ValueError``.

    References
    ----------
    [T1] Clark, T.E. & West, K.D. (2007). Approximately normal tests for
         equal predictive accuracy in nested models. Journal of Econometrics,
         138(1), 291-311.

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> actual = rng.normal(0.0, 1.0, n)
    >>> # Unrestricted (AR(2)) forecasts are slightly better than restricted (AR(1))
    >>> ar2_preds = actual + rng.normal(0.0, 1.0, n)
    >>> ar1_preds = actual + rng.normal(0.0, 1.2, n)
    >>> ar2_errors = actual - ar2_preds
    >>> ar1_errors = actual - ar1_preds
    >>> # Compare AR(2) vs AR(1) - nested models
    >>> result = cw_test(
    ...     errors_unrestricted=ar2_errors,
    ...     errors_restricted=ar1_errors,
    ...     predictions_unrestricted=ar2_preds,
    ...     predictions_restricted=ar1_preds,
    ...     alternative="less",  # Test if AR(2) is better
    ... )
    >>> isinstance(result.statistic, float) and 0.0 <= result.pvalue <= 1.0
    True

    >>> # Compare with DM test to see the bias
    >>> dm_result = dm_test(errors_1=ar2_errors, errors_2=ar1_errors, alternative="less")
    >>> isinstance(dm_result.pvalue, float)  # DM may be biased for nested models
    True

    See Also
    --------
    dm_test : Unconditional predictive ability test (for non-nested models).
    gw_test : Conditional predictive ability test.
    """
    _check_option("alternative", alternative, _ALTERNATIVES)
    _check_option("variance_method", variance_method, _CW_VARIANCE_METHODS)
    requested_loss: str = loss  # typed Literal["squared"]; callers may still pass another string
    if isinstance(requested_loss, str) and requested_loss == "absolute":
        raise ValueError(
            "cw_test supports loss='squared' only. The Clark-West adjustment, the squared "
            "difference of the two forecasts, is derived for squared-error loss. Subtracting "
            "it from a difference of absolute errors mixes units, so the statistic changed, "
            "and could change sign, when y was rescaled."
        )
    _check_option("loss", loss, ("squared",))

    # A float of more precision than double can fall below 2**-1022, or beyond the largest
    # double, when converted: that rounding is part of the arithmetic, under any error
    # setting of the caller, and an infinity is refused below.
    with np.errstate(over="ignore", under="ignore"):
        errors_unrestricted, error_u = _loss_input(errors_unrestricted, "errors_unrestricted")
        errors_restricted, error_r = _loss_input(errors_restricted, "errors_restricted")
        predictions_unrestricted, forecast_u = _loss_input(
            predictions_unrestricted, "predictions_unrestricted"
        )
        predictions_restricted, forecast_r = _loss_input(
            predictions_restricted, "predictions_restricted"
        )

    # Validate no NaN values
    if np.any(np.isnan(errors_unrestricted)):
        raise ValueError("errors_unrestricted contains NaN values. Clean data before processing.")
    if np.any(np.isnan(errors_restricted)):
        raise ValueError("errors_restricted contains NaN values. Clean data before processing.")
    if np.any(np.isnan(predictions_unrestricted)):
        raise ValueError(
            "predictions_unrestricted contains NaN values. Clean data before processing."
        )
    if np.any(np.isnan(predictions_restricted)):
        raise ValueError(
            "predictions_restricted contains NaN values. Clean data before processing."
        )

    # Validate lengths match
    n = len(errors_unrestricted)
    if len(errors_restricted) != n:
        raise ValueError(
            f"Error arrays must have same length. Got {n} and {len(errors_restricted)}"
        )
    if len(predictions_unrestricted) != n:
        raise ValueError(
            f"predictions_unrestricted length ({len(predictions_unrestricted)}) "
            f"must match errors length ({n})"
        )
    if len(predictions_restricted) != n:
        raise ValueError(
            f"predictions_restricted length ({len(predictions_restricted)}) "
            f"must match errors length ({n})"
        )

    horizon = _whole_number(horizon, "horizon")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    # Minimum sample size [T2]
    if n < 30:
        raise ValueError(
            f"Insufficient sample size for CW test. "
            f"Need n >= 30, got {n}. "
            f"Small samples may not satisfy asymptotic normality assumption."
        )
    if horizon >= n:
        raise ValueError(
            f"horizon must be below the number of observations. Got horizon={horizon} with n={n}."
        )

    # The adjusted differential e_u**2 - e_r**2 - (yhat_r - yhat_u)**2, divided by a power
    # of two; the statistic is a ratio and does not depend on the unit. Positive = the
    # unrestricted model has the higher adjusted loss.
    differential, mean_d_unadjusted, mean_adjustment = _cw_adjusted_differential(
        errors_unrestricted,
        errors_restricted,
        predictions_unrestricted,
        predictions_restricted,
        error_steps=(error_u, error_r),
        forecast_steps=(forecast_u, forecast_r),
    )
    d = differential.values
    # The mean in two passes (_centred), accurate where the values cancel.
    centring = _centred(d)
    scaled_mean = centring.mean
    mean_d_adjusted = differential.in_loss_units(scaled_mean)

    # The factor of Harvey et al. (1997) multiplies the "hac" statistic at h > 1.
    harvey_applied = harvey_correction and horizon > 1 and variance_method == "hac"
    multistep_clark_west = variance_method == "clark_west" and horizon > 1

    if variance_method == "self_normalized":
        # A differential that varies by no more than its precision has no variance.
        varies = _dm_variance_of_mean(d, 1, differential, centring)[0] > 0.0
        variance = _self_normalizer(centring.values) if varies else 0.0
    else:
        if multistep_clark_west:
            wanted = math.floor(_CLARK_WEST_BANDWIDTH_PER_STEP * horizon)
            lags = _clark_west_lags(horizon, n)
        else:
            wanted = lags = horizon - 1
        if lags > n / 4:
            available = "" if lags == wanted else f" (the data have {lags})"
            warnings.warn(
                f"CW test: the variance needs {wanted} autocovariances{available}, more than "
                f"n/4 ({n / 4:g}) for n={n}. Each of them then rests on few observations, and "
                "the test can reject a true hypothesis far more often than its level. "
                "Consider a larger sample or a shorter horizon.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
        if multistep_clark_west:
            # Newey and West with L lags: Bartlett weights 1 - j / (L + 1), with the
            # precision verdict of dm_test's variance
            variance = _dm_variance_of_mean(
                d, lags + 1, differential, centring, bartlett_only=True
            )[0]
        elif variance_method == "clark_west":
            # h = 1: the t-statistic of a regression on a constant (Clark and West, section
            # 2), whose variance of the mean divides the sum of squares by n (n - 1)
            variance = _dm_variance_of_mean(d, 1, differential, centring)[0] * n / (n - 1)
        else:
            variance, used_bartlett_weights = _dm_variance_of_mean(
                d, horizon, differential, centring
            )
            if used_bartlett_weights:
                warnings.warn(
                    f"CW test: the long-run variance with unit weights to lag {horizon - 1} is not "
                    "positive, or is too close to zero to be told from it at the precision of "
                    "the inputs. Bartlett weights are used instead; with them the test tends "
                    "to reject more often than its nominal level.",
                    UserWarning,
                    stacklevel=find_stack_level(),
                )

    if not variance > 0.0:  # also NaN
        warnings.warn(
            "CW test variance is zero, or too small to be told from zero at the precision of "
            "the errors and forecasts. This occurs when the adjusted loss differential is "
            "constant, or differs only in its last digits. Returning pvalue=1.0.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        statistic, pvalue = float("nan"), 1.0
    elif variance_method == "self_normalized":
        # sqrt(n) * mean / sqrt(V): the self-normalizer is not divided by n.
        statistic = math.sqrt(n) * scaled_mean / math.sqrt(variance)
        pvalue = _sn_pvalue(statistic, alternative)
    else:
        statistic = scaled_mean / math.sqrt(variance)
        if harvey_applied:
            statistic *= _harvey_factor(n, horizon)
        # Under H0 the statistic is asymptotically N(0, 1). "less": the unrestricted model
        # is better (mean_d_adjusted < 0); "greater": the restricted model is better.
        pvalue = _tail_pvalue(statistic, alternative, stats.norm)

    return CWTestResult(
        statistic=float(statistic),
        pvalue=float(np.clip(pvalue, 0.0, 1.0)),
        horizon=horizon,
        n=n,
        loss=loss,
        alternative=alternative,
        harvey_adjusted=harvey_applied,
        mean_loss_diff=mean_d_unadjusted,
        mean_loss_diff_adjusted=mean_d_adjusted,
        adjustment_magnitude=mean_adjustment,
        variance_method=variance_method,
    )


# =============================================================================
# Pesaran-Timmermann Test
# =============================================================================


_PT_VARIANCE_METHODS = ("independence", "observed")


def _count_table(counts: np.ndarray) -> list[list[int]]:
    """
    ``counts`` as rows of Python integers, after checking that it is a table of counts.

    Python integers keep the arithmetic on the table exact: a NumPy sum of large counts
    wraps around.

    Parameters
    ----------
    counts : np.ndarray
        A square table of counts.

    Returns
    -------
    list of list of int
        The rows of the table.

    Raises
    ------
    ValueError
        If ``counts`` is a masked array, is not a square table of whole numbers (booleans and
        ``timedelta64`` are not), holds a negative number, or sums to zero.

    Examples
    --------
    >>> import numpy as np
    >>> _count_table(np.array([[3, 1], [0, 2]], dtype=np.uint8))
    [[3, 1], [0, 2]]
    """
    if np.ma.isMaskedArray(counts):
        raise ValueError("counts must not be a masked array: a masked cell is not a count.")
    array = np.asarray(counts)
    if (
        array.ndim != 2
        or array.shape[0] != array.shape[1]
        or array.dtype.kind not in "iu"  # not timedelta64, which NumPy counts as an integer
        or bool((array < 0).any())
        or not bool((array > 0).any())  # a positive sum, without a fixed-width sum that wraps
    ):
        raise ValueError(
            "counts must be a square table of non-negative whole numbers with a positive sum, "
            f"got shape {array.shape} and dtype {array.dtype}."
        )
    return [[int(x) for x in row] for row in array]


def _pt_general_statistic(
    counts: np.ndarray, variance_method: str = "independence"
) -> tuple[float, float, float]:
    """
    The statistic of Pesaran and Timmermann (1992, section 2) for an m-by-m table of counts.

    Rows are the actual classes and columns the predicted ones, in the same order. With
    ``N`` the number of observations, ``D`` the count on the diagonal, ``r`` and ``c`` the
    row and column totals, ``R = sum_i r_i c_i`` and ``G_ij = N [i = j] - c_i - r_j`` (``N``
    times the derivative of ``S_n`` with respect to ``P_ij``), the statistic is
    ``s_n = sqrt(n) S_n / sqrt(V)``, where ``S_n = (N D - R) / N**2`` and ``V`` is the
    delta-method variance of ``S_n``:

    - ``"independence"``: ``V`` at the shares that independence implies,
      ``P_ij = r_i c_j / N**2``, as section 1 takes its variances. With
      ``Q_0 = sum r_i c_j G_ij**2``, ``s_n = (N D - R) * sqrt(N / (Q_0 - R**2))``. On a
      2-by-2 table ``N`` times section 1's variance is ``(N - 1)/N`` times ``V``, so this is
      section 1's statistic times ``sqrt((N - 1) / N)``.
    - ``"observed"``: ``V`` at the observed shares, the estimate behind the paper's
      Table 2. With ``Q = sum n_ij G_ij**2`` and ``L = N D - 2 R``,
      ``s_n = (N D - R) * sqrt(N / (N Q - L**2))``.

    The arithmetic is in integers, so whether the variance is zero is decided exactly. It is
    zero where ``G_ij`` is the same in every cell the shares occupy (Cauchy-Schwarz), and the
    statistic is then undefined: NaN. Under ``"independence"`` that needs one of the series
    to take a single class, or the two to take disjoint sets of classes, which with three
    classes or fewer cannot both have two (``docs/knowledge/mathematical_foundations.md``
    §3.5). Under ``"observed"`` it happens also on tables that hold evidence, such as every
    forecast right with the classes equally frequent. The statistic does not change when the
    table is transposed, or when its classes are relabelled in the rows and the columns
    together.

    Parameters
    ----------
    counts : np.ndarray
        A square table of non-negative whole numbers (a signed or unsigned integer dtype,
        not masked) with a positive sum.
    variance_method : {"independence", "observed"}, default="independence"
        Where the variance is taken.

    Returns
    -------
    accuracy : float
        ``D / N``, the proportion of correct forecasts.
    expected : float
        ``R / N**2``, the proportion expected under independence.
    statistic : float
        ``s_n``; ``nan`` where the variance is zero.

    Raises
    ------
    ValueError
        If ``counts`` is not a square table of non-negative whole numbers with a positive
        sum, or ``variance_method`` is not one of the two.

    Examples
    --------
    Table 1 of Pesaran and Timmermann (1992), the INSEE survey of January 1985 (rows: the
    change in production, columns: the change expected, both in the order up, same, down):

    >>> import math
    >>> import numpy as np
    >>> table = np.array([[122, 149, 39], [87, 503, 153], [37, 203, 335]])
    >>> accuracy, expected, statistic = _pt_general_statistic(table, "observed")
    >>> round(accuracy, 4), round(expected, 4), round(statistic**2, 2)  # Table 2: 285.6
    (0.5897, 0.3828, 284.68)
    >>> round(_pt_general_statistic(table)[2] ** 2, 2)  # the variance under independence
    336.9

    Every forecast right, with the classes equally frequent:

    >>> perfect = np.diag([10, 10, 10])
    >>> round(_pt_general_statistic(perfect)[2], 4)  # sqrt(60)
    7.746
    >>> math.isnan(_pt_general_statistic(perfect, "observed")[2])  # zero at the observed shares
    True
    >>> math.isnan(_pt_general_statistic(np.array([[10, 5], [0, 0]]))[2])  # one actual class
    True
    """
    _check_option("variance_method", variance_method, _PT_VARIANCE_METHODS)
    table = _count_table(counts)
    m = len(table)
    n = sum(map(sum, table))
    rows = [sum(row) for row in table]
    columns = [sum(table[i][j] for i in range(m)) for j in range(m)]
    diagonal = sum(table[i][i] for i in range(m))
    products = sum(rows[i] * columns[i] for i in range(m))
    gradients = [[n * (i == j) - columns[i] - rows[j] for j in range(m)] for i in range(m)]
    if variance_method == "independence":
        weighted = sum(
            rows[i] * columns[j] * gradients[i][j] ** 2 for i in range(m) for j in range(m)
        )
        variance = weighted - products * products  # N**4 times V; never negative
    else:
        squares = sum(table[i][j] * gradients[i][j] ** 2 for i in range(m) for j in range(m))
        linear = n * diagonal - 2 * products
        variance = n * squares - linear * linear  # N**4 times V; never negative
    numerator = n * diagonal - products  # N**2 times S_n
    statistic = math.nan if variance == 0 else numerator * math.sqrt(n / variance)
    return diagonal / n, products / n**2, statistic


@renamed_keywords(actual="actuals", predicted="predictions")
@keyword_only_after(0)
def pt_test(
    actuals: ArrayLike,
    predictions: ArrayLike,
    move_threshold: float | None = None,
    variance_method: Literal["independence", "observed"] = "independence",
) -> PTTestResult:
    """
    Pesaran-Timmermann test for directional accuracy.

    Tests whether the model's ability to predict direction (sign)
    is significantly better than random guessing.

    Parameters
    ----------
    actuals : array-like
        Actual values (typically changes/returns)
    predictions : array-like
        Predicted values (typically changes/returns)
    move_threshold : float, optional
        If provided, three classes: up (value > threshold), down
        (value < -threshold) and flat (the rest, the endpoints included), and
        the statistic of Pesaran and Timmermann (1992, section 2) for the
        3-by-3 table of actual against predicted classes. Every observation
        counts. It must be a real number, finite and at least 0.

        If None, two classes (the sign), and the statistic of their section 1,
        which assumes that neither series is zero. A period whose actual or
        predicted value is zero has no direction and is left out, with a
        warning. A value near zero only through rounding counts by its sign;
        a threshold makes small moves a class of their own.

        A forecast that never changes class gives the test no evidence. A
        persistence forecast of no change predicts zero throughout: with two
        classes its zeros leave no periods, and the test raises; with three
        it is flat throughout, and the test warns and returns nan with a
        p-value of 1. A forecast that never changes sign, without zeros, does
        the same with two classes. To compare such a forecast with a model,
        compare their losses (:func:`dm_test`).
    variance_method : {"independence", "observed"}, default="independence"
        The variance of the three-class statistic. "independence": the
        delta-method variance at the shares that independence implies, as
        section 1 takes its variances. "observed": at the observed shares, the
        estimate behind the paper's Table 2, for replicating it. With two
        classes only "independence" applies.

    Returns
    -------
    PTTestResult
        Test results including accuracy, expected, and significance. With
        two classes ``n`` counts the periods kept; ``variance_method``
        records the variance used.

    Raises
    ------
    TypeError
        If move_threshold is not a real number (a boolean or a
        ``numpy.timedelta64`` included)
    ValueError
        If inputs are invalid (not one-dimensional, different lengths, NaN),
        if there are fewer than 30 observations, or, without move_threshold,
        fewer than 30 periods whose actual and predicted values are both
        non-zero; if move_threshold is negative, NaN, infinite or beyond the
        largest float; if variance_method is not one of the two, or is
        "observed" without move_threshold

    Warns
    -----
    UserWarning
        Where the variance is zero; where the number of correct forecasts
        varies by less than one of its steps over the permutations of the
        predicted classes (a coarse table); with two classes, where periods
        with a zero value are left out and at least 30 remain (see Notes).

    Notes
    -----
    H0: the predicted class is independent of the actual one.
    H1: the predictions have directional skill (one-sided test).
    The normal approximation assumes serially independent periods (see the
    Warning below for multi-step forecasts).

    **Two classes** (section 1). With ``P_hat`` the share of correct signs and
    ``P*`` the share expected under independence from the two marginals,
    ``S_n = (P_hat - P*) / sqrt(V(P_hat) - V(P*))``, both variances taken under
    independence, in the periods where both values are non-zero. It
    reproduces the paper's CBI example, 5.44. Until 2.6.0 a zero prediction
    was kept, and counted as wrong in ``P_hat`` but as "not up" in ``P*``.
    Where a direction never changes the variance is zero: the test warns and
    returns ``nan`` with a p-value of 1. The signs are those of the values
    after their conversion to float64: a nonzero value of a wider type that
    underflows to zero there is a zero.

    **Three classes** (section 2). With ``P_ij`` the share of periods whose
    actual class is ``i`` and predicted class ``j``,
    ``S_n = sum_i (P_ii - P_i. P_.i)`` and ``s_n = sqrt(n) S_n / sqrt(V)``,
    with ``V`` the delta-method variance of ``S_n``. By default ``V`` is taken
    at the shares independence implies, ``P_i. P_.j``. ``V/(n - 1)`` is then
    exactly the variance of ``S_n`` over the permutations of the predicted
    classes with the counts of each class held fixed, so with ``D`` the
    number of correct forecasts ``s_n = sqrt(n/(n - 1)) (D - E D) / sd(D)``:
    a normal approximation to the exact conditional test (Fisher's, with
    two classes), larger than the standardized ``D`` by the factor
    ``sqrt(n/(n - 1))``. That test is exact where, given the counts, every
    order of the predicted classes is equally likely, as under independence
    with class probabilities that do not change over time; where both series
    trend, neither its p-value nor the normal one holds. On a 2-by-2 table section 1's variance of
    ``P_hat - P*`` is ``V (n - 1)/n**2``, against ``V/n`` here, so on a table
    without flat values the three-class statistic is the two-class one times
    ``sqrt((n - 1)/n)`` (5.41 against 5.44 on the CBI table). With
    ``variance_method="observed"`` ``V`` is taken at the observed shares, as
    the paper did: on its Table 1 (the INSEE survey, n = 1628) that gives
    ``s_n**2 = 284.68`` against 285.6 printed in Table 2, and the default
    gives 336.90. Pearson's chi-square of the same printed table is 409.5
    against the 410.7 printed beside it, so the printed table is not
    exactly the one the figures came from.

    **Zero variance.** ``V`` is computed from the counts in integers, so
    whether it is zero is decided exactly. With ``g_ij = [i = j] - P_.i - P_j.``
    the derivative of ``S_n`` with respect to ``P_ij``, ``V`` is zero where
    ``g_ij`` takes one value on every cell whose share (``P_i. P_.j`` by
    default, ``P_ij`` at the observed shares) is positive. The statistic is
    then undefined, and the test warns. By default that happens only where a
    class never changes, and the p-value is 1. At the observed shares it
    happens also on tables where both series change class, which can hold
    strong evidence either way; the p-value is then ``nan`` too, and the
    warning gives the default's statistic and p-value. With rows the actual
    classes (up, flat, down) and columns the predicted ones:
    ``[[10, 0, 0], [0, 10, 0], [0, 0, 10]]`` (exact conditional p-value
    ``(10!)**3 / 30! = 1.8e-13``; default s_n = 7.75) and
    ``[[20, 0, 0], [0, 0, 5], [0, 5, 0]]`` (exact p = 0.020; default
    s_n = 2.45, p = 0.0072). Near such tables that variance is small, the
    statistic large, and nothing warns: ``[[19, 1, 0], [0, 0, 5], [0, 5, 0]]``
    gives 9.10 (p = 4.4e-20) at the observed shares, against 2.15
    (p = 0.016) by default and an exact p-value of 0.036. Use the default on
    or near such tables.

    **Coarse tables.** Where one class dominates either series, ``D`` takes
    few values over the permutations, and the normal p-value can be far from
    the exact one in either direction: ``[[24, 3, 1], [1, 0, 0], [0, 0, 1]]``
    gives 0.033 by default and 0.187 at the observed shares against an exact
    0.167. Where the two series use two classes between them, as with two
    classes always, ``D`` moves in steps of 2, otherwise in steps of 1.
    Where the standard deviation of ``D`` over the permutations is above 0
    and below one step, the test warns, with two classes or three and with
    either variance, and names an exact conditional test of ``D``. The
    threshold is a heuristic: ``[[1, 0, 0], [0, 1, 0], [9, 9, 10]]`` has a
    standard deviation of 1.14 and no warning, yet gives 0.038 by default
    against an exact 0.115 (#200). In the simulations below the default
    rejected in 0 to 0.098 of the draws so warned (where they were at least
    1% of a cell) and in 0 to 0.072 of the others; ``"observed"`` in up to
    0.288 of the draws so warned.

    **Size** (``docs/audits/evidence_2.6.0/pt_three_class/``; independent
    draws, 20,000 a cell, one-sided 5%, n = 30 to 1000). With the same
    moderate class shares in both series (1/3 each; 20/60/20; 60/30/10 of
    up, flat and down) the default rejects in 0.048 to 0.057 of samples and
    ``"observed"`` in 0.041 to 0.049. With very skewed shares in both
    (85/10/5) the default rejects in 0.076 at n = 30, falling to 0.056 at
    1000, and ``"observed"`` in 0.008 to 0.036. With opposed shares and no
    flat values (80/0/20 against 20/0/80) ``"observed"`` rejects in 0.205 at
    n = 30, 0.145 at 50 and 0.081 at 100, and the default in 0.020 to 0.049.
    With 90/0/10 in both, the default rejects in 0.055 to 0.088, the
    two-class test in 0.055 to 0.089, and ``"observed"`` in 0.002 to 0.029.
    The two-class statistic is larger by ``sqrt(n/(n - 1))``, so near the
    level the two can decide differently: ``[[11, 31], [0, 8]]`` gives
    p = 0.0489 with two classes and 0.0506 with three. With balanced signs,
    n = 200 and zero predictions drawn independently in up to 30% of periods,
    the two-class test rejects in 0.047 to 0.053.

    Warning
    -------
    For h > 1 step forecasts, forecast errors are autocorrelated (MA(h-1)).
    The current variance formula does NOT apply HAC correction, so p-values
    for h > 1 may be overly optimistic. For rigorous multi-step testing,
    consider the DM test which includes proper HAC adjustment.

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> actual_changes = rng.normal(0.0, 1.0, n)
    >>> # Predictions agree with actual direction most of the time
    >>> pred_changes = actual_changes + rng.normal(0.0, 0.3, n)
    >>> # Test with 3-class (UP/DOWN/FLAT)
    >>> result = pt_test(actuals=actual_changes, predictions=pred_changes, move_threshold=0.01)
    >>> 0.0 <= result.accuracy <= 1.0 and isinstance(result.skill, float)
    True

    See Also
    --------
    dm_test : Complementary test for predictive accuracy (magnitude).
    compute_direction_accuracy : Simpler direction accuracy metric.
    """
    threshold = (
        None if move_threshold is None else checked_threshold(move_threshold, "move_threshold")
    )
    _check_option("variance_method", variance_method, _PT_VARIANCE_METHODS)
    if variance_method == "observed" and threshold is None:
        raise ValueError(
            'variance_method="observed" applies to three classes: give move_threshold. With two '
            "classes the variance is taken under independence (Pesaran and Timmermann 1992, "
            "section 1)."
        )
    actuals = as_vector(actuals, "actuals", allow_empty=True, allow_nan=True)
    predictions = as_vector(predictions, "predictions", allow_empty=True, allow_nan=True)

    # Validate no NaN values
    if np.any(np.isnan(actuals)):
        raise ValueError(
            "actuals contains NaN values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )
    if np.any(np.isnan(predictions)):
        raise ValueError(
            "predictions contains NaN values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )

    if len(actuals) != len(predictions):
        raise ValueError(
            "Arrays must have same length. "
            f"Got actuals={len(actuals)}, predictions={len(predictions)}"
        )

    n = len(actuals)

    if n < 30:
        raise ValueError(f"Insufficient samples for PT test. Need >= 30, got {n}")

    if threshold is not None:
        return _pt_three_classes(actuals, predictions, threshold, variance_method)

    # 2-class: the signs, in the periods where both values have one. Section 1 assumes that
    # neither series is zero; a zero left in would count as wrong in P_hat but as "not up"
    # in P* (#196).
    directed = (actuals != 0.0) & (predictions != 0.0)
    n_effective = int(np.count_nonzero(directed))
    if n_effective < 30:
        raise ValueError(
            "Insufficient samples for PT test. Need >= 30 periods whose actual and predicted "
            f"values are both non-zero, got {n_effective} of {n}. A value of zero has no "
            "direction; with move_threshold, values within it form a class of their own."
        )
    if n_effective < n:
        warnings.warn(
            f"PT test left out {n - n_effective} of {n} periods whose actual or predicted value "
            "is zero: a value of zero has no direction. The result's n counts the "
            f"{n_effective} periods kept; with move_threshold, values within it form a class of "
            "their own.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
    actual_up = actuals[directed] > 0.0
    predicted_up = predictions[directed] > 0.0
    p_hat = float(np.mean(actual_up == predicted_up))

    # Marginal probabilities
    p_y_pos = float(np.mean(actual_up))
    p_x_pos = float(np.mean(predicted_up))

    # Expected accuracy under independence
    p_star = p_y_pos * p_x_pos + (1 - p_y_pos) * (1 - p_x_pos)

    # Variance estimates, Pesaran and Timmermann (1992) [T1]:
    #   V(P_hat)  = P*(1 - P*) / n
    #   V(P*_hat) = (2 p_y - 1)^2 p_x (1 - p_x) / n + (2 p_x - 1)^2 p_y (1 - p_y) / n
    #               + 4 p_y p_x (1 - p_y)(1 - p_x) / n^2
    #   S_n = (P_hat - P*_hat) / sqrt(V(P_hat) - V(P*_hat))
    # P*_hat is estimated from the same sample, so its variance is subtracted.
    var_p_hat = p_star * (1 - p_star) / n_effective
    term1 = (2 * p_y_pos - 1) ** 2 * p_x_pos * (1 - p_x_pos) / n_effective
    term2 = (2 * p_x_pos - 1) ** 2 * p_y_pos * (1 - p_y_pos) / n_effective
    term3 = 4 * p_y_pos * p_x_pos * (1 - p_y_pos) * (1 - p_x_pos) / n_effective**2
    var_p_star = term1 + term2 + term3
    if p_y_pos in (0.0, 1.0) or p_x_pos in (0.0, 1.0):
        # A direction that never changes: the two variances are equal, so their
        # difference is exactly zero. Computed in floating point it can come out
        # as a small positive number, so it is set here.
        var_total = 0.0
    else:
        var_total = var_p_hat - var_p_star

    if var_total <= 0:
        warnings.warn(
            f"PT test variance is non-positive (var_total={var_total:.2e}). "
            "This occurs when the predicted or the actual direction never changes, "
            "so the sample holds no evidence about directional skill. "
            "Returning pvalue=1.0 (cannot reject null).",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        return PTTestResult(
            statistic=float("nan"),
            pvalue=1.0,
            accuracy=p_hat,
            expected=p_star,
            n=n_effective,
            n_classes=2,
        )

    _warn_if_coarse(
        np.array(
            [
                [
                    np.count_nonzero(actual_up & predicted_up),
                    np.count_nonzero(actual_up & ~predicted_up),
                ],
                [
                    np.count_nonzero(~actual_up & predicted_up),
                    np.count_nonzero(~actual_up & ~predicted_up),
                ],
            ]
        ),
    )

    # PT statistic (z-score)
    pt_stat = (p_hat - p_star) / np.sqrt(var_total)

    # One-sided p-value (testing if better than random). The survival function
    # keeps small p-values that 1 - cdf rounds to zero.
    pvalue = stats.norm.sf(pt_stat)

    return PTTestResult(
        statistic=float(pt_stat),
        pvalue=float(pvalue),
        accuracy=float(p_hat),
        expected=float(p_star),
        n=n_effective,
        n_classes=2,
    )


# Below this standard deviation, in its own steps, the number of correct forecasts takes few
# values over the permutations of the predicted classes, and pt_test warns that its p-value is
# coarse. A heuristic: a table above it can still be far from normal (#200).
_PT_COARSE_SD = 1.0


def _correct_forecast_sd(counts: np.ndarray) -> float:
    """
    The standard deviation of the number of correct forecasts over permutations of the predictions.

    The predicted classes are permuted with the counts of each class in both series held
    fixed, as an exact conditional test does (Fisher's, with two classes). With ``r`` and
    ``c`` the row and column totals of the table, ``N`` its sum and ``R = sum_i r_i c_i``,
    ``N**2 (N - 1)`` times the variance is
    ``sum_i r_i c_i (N - r_i) (N - c_i) + R**2 - sum_i (r_i c_i)**2``. That is
    ``Q_0 - R**2`` of ``_pt_general_statistic``, so the statistic under independence is
    ``sqrt(N / (N - 1))`` times the number of correct forecasts less its permutation mean
    ``R / N``, over this standard deviation.

    Parameters
    ----------
    counts : np.ndarray
        A square table of counts, rows actual and columns predicted, summing to 2 or more.

    Returns
    -------
    float
        The standard deviation, in periods.

    Raises
    ------
    ValueError
        If ``counts`` is not a table of counts (``_count_table``), or sums to less than 2.

    Examples
    --------
    >>> import numpy as np
    >>> round(_correct_forecast_sd(np.array([[24, 3, 1], [1, 0, 0], [0, 0, 1]])), 4)
    0.8301
    """
    table = _count_table(counts)
    rows = [sum(row) for row in table]
    columns = [sum(column) for column in zip(*table)]
    n = sum(rows)
    if n < 2:
        raise ValueError(f"counts must sum to 2 or more, got {n}")
    products = [r * c for r, c in zip(rows, columns)]
    total = sum(products)
    numerator = (
        sum(p * (n - r) * (n - c) for p, r, c in zip(products, rows, columns))
        + total**2
        - sum(p * p for p in products)
    )
    return math.sqrt(numerator / (n * n * (n - 1)))


def _correct_forecast_step(counts: np.ndarray) -> int:
    """
    The step of the number of correct forecasts over the permutations of the predictions.

    Where the two series use two classes between them, moving a prediction from one period
    to another changes two cells of the diagonal together, and the number moves by 2: with
    ``r_0`` and ``c_0`` periods of the first class it is ``2 T_00 + N - r_0 - c_0``. With three
    classes it can move by 1. A table of one class, or of constant margins, does not move.

    Parameters
    ----------
    counts : np.ndarray
        A square table of counts, rows actual and columns predicted.

    Returns
    -------
    int
        2 or 1.

    Raises
    ------
    ValueError
        If ``counts`` is not a table of counts (``_count_table``).

    Examples
    --------
    >>> import numpy as np
    >>> _correct_forecast_step(np.array([[2, 0], [11, 17]]))
    2
    >>> _correct_forecast_step(np.array([[24, 3, 1], [1, 0, 0], [0, 0, 1]]))
    1
    """
    table = _count_table(counts)
    rows = [sum(row) for row in table]
    columns = [sum(column) for column in zip(*table)]
    used = sum(1 for r, c in zip(rows, columns) if r > 0 or c > 0)
    return 2 if used <= 2 else 1


def _warn_if_coarse(counts: np.ndarray) -> None:
    """
    Warn where the number of correct forecasts varies by less than one of its steps.

    Over the permutations of the predicted classes the number then takes few values, and the
    normal p-value can be far from an exact one in either direction. The threshold,
    ``_PT_COARSE_SD`` steps (``_correct_forecast_step``), is a heuristic: a table with sparse
    margins can be far from normal above it. A table whose margins do not vary has no
    permutation distribution, and the zero-variance warning covers it.

    Parameters
    ----------
    counts : np.ndarray
        A square table of counts summing to 2 or more, rows actual and columns predicted.

    Warns
    -----
    UserWarning
        With the counts of each class, the standard deviation and the step, and an exact
        conditional test of the number of correct forecasts.

    Examples
    --------
    >>> import numpy as np
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     _warn_if_coarse(np.array([[1, 0], [13, 16]]))
    >>> "standard deviation, 0.99 periods, is below one step of 2" in str(caught[0].message)
    True
    """
    sd = _correct_forecast_sd(counts)
    step = _correct_forecast_step(counts)
    if sd == 0.0 or sd >= _PT_COARSE_SD * step:
        return
    if counts.shape == (2, 2):
        exact = (
            f"scipy.stats.fisher_exact({counts.tolist()}, alternative='greater'), whose table has "
            "rows actual (up, down) and columns predicted (up, down), gives an exact conditional "
            "p-value of the number of correct forecasts"
        )
    else:
        exact = (
            "the share of the permutations of the predicted classes that give at least "
            f"{int(np.trace(counts))} correct forecasts is an exact conditional p-value of that "
            "number"
        )
    shown = math.floor(sd * 100) / 100  # so that a value below the threshold never shows it
    warnings.warn(
        f"PT test p-value is coarse: with the counts of each class held fixed (actual "
        f"{counts.sum(axis=1).tolist()}, predicted {counts.sum(axis=0).tolist()}), the number of "
        f"correct forecasts moves in steps of {step} over the permutations of the predicted "
        f"classes, and its standard deviation, {shown:.2f} periods, is below one step of {step}, "
        "so the normal p-value can be far from an exact one in either direction; "
        f"{exact}.",
        UserWarning,
        stacklevel=find_stack_level(),
    )


def _three_class_codes(values: np.ndarray, threshold: float) -> np.ndarray:
    """
    0 for up (above ``threshold``), 1 for flat (within it, the endpoints included), 2 for down.

    Parameters
    ----------
    values : np.ndarray
        Without NaN, which would count as flat; ``pt_test`` refuses NaN first.
    threshold : float
        Finite and at least 0.

    Returns
    -------
    np.ndarray
        The codes, ``int8``, of the shape of ``values``.

    Examples
    --------
    >>> import numpy as np
    >>> _three_class_codes(np.array([0.7, 0.5, 0.2, -0.5, -0.6]), 0.5).tolist()
    [0, 1, 1, 1, 2]
    """
    codes = np.ones(values.shape, dtype=np.int8)
    codes[values > threshold] = 0
    codes[values < -threshold] = 2
    return codes


def _pt_three_classes(
    actual: np.ndarray, predicted: np.ndarray, threshold: float, variance_method: str
) -> PTTestResult:
    """
    ``pt_test`` with the classes up (above ``threshold``), flat and down (below its negative).

    The statistic is that of Pesaran and Timmermann (1992, section 2) for the 3-by-3 table
    of actual against predicted classes (``_pt_general_statistic``), with the one-sided
    normal p-value. Where its variance is zero the statistic is undefined, and the test warns.
    Where a series never changes class it returns ``nan`` with a p-value of 1: the sample holds
    no evidence. Where both change class, which only ``variance_method="observed"`` allows,
    the p-value is ``nan`` too: such a table can hold strong evidence either way (every
    forecast right, or every one wrong in a cycle), which a p-value of 1 would deny.
    Where the number of correct forecasts varies by less than one of its steps over the
    permutations of the predicted classes, it warns that the p-value is coarse
    (``_warn_if_coarse``).

    Parameters
    ----------
    actual, predicted : np.ndarray
        The values, one-dimensional, of the same length, without NaN.
    threshold : float
        Finite and at least 0 (``checked_threshold``).
    variance_method : {"independence", "observed"}
        Where the variance is taken (``_pt_general_statistic``).

    Returns
    -------
    PTTestResult
        With ``n`` the number of periods and ``n_classes = 3``.

    Examples
    --------
    >>> import numpy as np
    >>> actual = np.tile([1.0, 0.0, -1.0, 1.0, 0.0], 8)
    >>> predicted = np.tile([1.0, 0.0, -1.0, 0.0, 0.0], 8)  # wrong in every fifth period
    >>> result = _pt_three_classes(actual, predicted, 0.5, "independence")
    >>> result.accuracy, result.expected, round(result.statistic, 3), result.n_classes
    (0.8, 0.36, 6.459, 3)
    """
    codes = 3 * _three_class_codes(actual, threshold) + _three_class_codes(predicted, threshold)
    counts = np.bincount(codes, minlength=9).reshape(3, 3)
    p_hat, p_star, statistic = _pt_general_statistic(counts, variance_method)
    if math.isfinite(statistic):
        pvalue = float(stats.norm.sf(statistic))
        _warn_if_coarse(counts)
    else:
        constant = (
            np.count_nonzero(counts.sum(axis=1)) == 1 or np.count_nonzero(counts.sum(axis=0)) == 1
        )
        if constant:
            pvalue = 1.0
            reason = (
                "the actual or the predicted class never changes, so the sample holds no "
                "evidence about directional skill"
            )
        else:
            pvalue = math.nan
            default = _pt_general_statistic(counts, "independence")[2]
            reason = (
                "the delta-method variance at the observed shares is zero at this table of "
                "classes, though both series change class: the derivative of the statistic "
                "with respect to each cell's share is the same in every occupied cell, as when "
                "the classes are equally frequent and every forecast is right, or every one "
                "wrong in a cycle. Such a table can hold strong evidence either way, which a "
                "p-value of 1 would deny, so the p-value is nan too. The default variance_method="
                f'"independence" gives statistic={default:.4f} and '
                f"pvalue={float(stats.norm.sf(default)):.4g}"
            )
        warnings.warn(
            f"PT test variance is zero: {reason}. The statistic is undefined: returning "
            f"statistic=nan and pvalue={pvalue}.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        if not constant:
            _warn_if_coarse(counts)  # of the default's p-value, quoted above
    return PTTestResult(
        statistic=float(statistic),
        pvalue=pvalue,
        accuracy=p_hat,
        expected=p_star,
        n=actual.size,
        n_classes=3,
        variance_method=variance_method,
    )


# =============================================================================
# Multi-Model Comparison
# =============================================================================


@dataclass(frozen=True, slots=True, eq=False)
class MultiModelComparisonResult:
    """
    Result from multi-model comparison using pairwise DM tests.

    Attributes
    ----------
    pairwise_results : Dict[Tuple[str, str], DMTestResult]
        Mapping from (model_a, model_b) to the two-sided DM test result.
        In each key model_a is the model with the lower mean loss, so the
        statistic is negative.
    best_model : str
        Model with lowest mean loss.
    bonferroni_alpha : float
        ``alpha / n_comparisons``: the level Holm's procedure applies to the
        smallest p-value. Larger p-values meet larger thresholds.
    original_alpha : float
        The family-wise significance level requested.
    model_rankings : List[Tuple[str, float]]
        Models sorted by mean loss (ascending), with (name, mean_loss) pairs.
    significant_pairs : List[Tuple[str, str]]
        Pairs whose difference Holm's step-down procedure finds significant at
        ``original_alpha``; model_a is the one with the lower mean loss.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> errors_a = rng.normal(0.0, 1.0, n)  # smallest loss -> best
    >>> errors_b = rng.normal(0.0, 1.5, n)
    >>> errors_c = rng.normal(0.0, 2.0, n)
    >>> result = compare_multiple_models({"A": errors_a, "B": errors_b, "C": errors_c})
    >>> result.best_model
    'A'
    >>> all(isinstance(p, tuple) and len(p) == 2 for p in result.significant_pairs)
    True
    """

    SCHEMA_VERSION: ClassVar[int] = 2

    pairwise_results: dict[tuple[str, str], DMTestResult]
    best_model: str
    bonferroni_alpha: float
    original_alpha: float
    model_rankings: list[tuple[str, float]]
    significant_pairs: list[tuple[str, str]]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result.

        Hand-written (the ``result_to_dict`` escape hatch): the tuple-keyed
        ``pairwise_results`` is emitted as a list of records
        ``{"models": [model_a, model_b], "result": {...}}`` rather than a
        comma-joined-key object — model names legitimately contain commas
        (``ARIMA(1,1,0)``), which made the old flat keys collide (silently
        dropping comparisons) and unrecoverable (#21). ``SCHEMA_VERSION`` 2
        marks the shape change. ``model_rankings`` and ``significant_pairs``
        serialize as lists of two-element lists (tuples are never joined).
        """
        return {
            "schema_version": self.SCHEMA_VERSION,
            "pairwise_results": [
                {"models": list(pair), "result": dm.to_dict()}
                for pair, dm in self.pairwise_results.items()
            ],
            "best_model": self.best_model,
            "bonferroni_alpha": _jsonify(self.bonferroni_alpha),
            "original_alpha": _jsonify(self.original_alpha),
            "model_rankings": _jsonify(self.model_rankings),
            "significant_pairs": _jsonify(self.significant_pairs),
        }

    @property
    def n_comparisons(self) -> int:
        """Number of pairwise comparisons performed."""
        return len(self.pairwise_results)

    @property
    def n_significant(self) -> int:
        """Number of differences that Holm's procedure finds significant."""
        return len(self.significant_pairs)

    def summary(self) -> str:
        """Generate human-readable summary of comparison results."""
        lines = [
            f"Multi-Model Comparison ({len(self.model_rankings)} models, {self.n_comparisons} pairs)",
            f"Two-sided tests, Holm step-down at α = {self.original_alpha:.2f} "
            f"(smallest p-value compared with {self.bonferroni_alpha:.4f})",
            "",
            "Model Rankings (by mean loss):",
        ]

        for rank, (name, loss) in enumerate(self.model_rankings, 1):
            marker = " ← best" if name == self.best_model else ""
            lines.append(f"  {rank}. {name}: {loss:.6f}{marker}")

        lines.append("")

        if self.significant_pairs:
            lines.append(f"Significant differences ({self.n_significant}):")
            for model_a, model_b in self.significant_pairs:
                result = self.pairwise_results[(model_a, model_b)]
                lines.append(f"  {model_a} > {model_b}: p={result.pvalue:.4f}")
        else:
            lines.append("No significant differences after the Holm correction.")

        return "\n".join(lines)

    @keyword_only_after(0)
    def get_pairwise(self, model_a: str, model_b: str) -> DMTestResult | None:
        """Get DM test result for specific pair (order-independent lookup)."""
        if (model_a, model_b) in self.pairwise_results:
            return self.pairwise_results[(model_a, model_b)]
        elif (model_b, model_a) in self.pairwise_results:
            return self.pairwise_results[(model_b, model_a)]
        return None


@renamed_keywords(h="horizon")
@keyword_only_after(1)
def compare_multiple_models(
    errors_dict: dict[str, np.ndarray],
    horizon: int = 1,
    alpha: float = 0.05,
    loss: Literal["squared", "absolute"] = "squared",
    harvey_correction: bool = True,
) -> MultiModelComparisonResult:
    """
    Compare multiple models using pairwise two-sided DM tests with Holm's correction.

    Performs all pairwise comparisons and applies Holm's step-down procedure,
    which controls the family-wise error rate at ``alpha``.

    Parameters
    ----------
    errors_dict : Dict[str, np.ndarray]
        Mapping from model name to error array.
        All arrays must have the same length.
    horizon : int, default=1
        Forecast horizon for DM test HAC bandwidth.
    alpha : float, default=0.05
        Family-wise significance level.
    loss : {"squared", "absolute"}, default="squared"
        Loss function for DM test.
    harvey_correction : bool, default=True
        Apply Harvey et al. (1997) small-sample adjustment.

    Returns
    -------
    MultiModelComparisonResult
        Comprehensive comparison results including rankings and significant pairs.

    Raises
    ------
    ValueError
        If fewer than 2 models provided or arrays have mismatched lengths.

    Notes
    -----
    Every pair is tested two-sided. Which model of a pair has the lower loss is
    read from the same data, so a one-sided test in that direction would reject
    twice as often as its level.

    Holm's step-down procedure (Holm 1979): sort the m = k(k-1)/2 p-values in
    ascending order and compare the i-th smallest with α / (m - i + 1). Stop at
    the first that exceeds its threshold; the pairs before it are significant.
    The smallest p-value meets α / m, the Bonferroni level, reported as
    ``bonferroni_alpha``. Holm's procedure rejects every pair that Bonferroni's
    rejects, and sometimes more.

    For k models, there are k(k-1)/2 pairwise comparisons:
    - 2 models: 1 comparison
    - 3 models: 3 comparisons
    - 5 models: 10 comparisons
    - 10 models: 45 comparisons

    References
    ----------
    Holm, S. (1979). A simple sequentially rejective multiple test procedure.
    Scandinavian Journal of Statistics, 6(2), 65-70.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> errors = {
    ...     "Ridge": rng.normal(0.0, 1.0, n),       # smallest loss -> best
    ...     "Lasso": rng.normal(0.0, 1.1, n),
    ...     "Persistence": rng.normal(0.0, 2.0, n),
    ... }
    >>> result = compare_multiple_models(errors, horizon=2)
    >>> result.best_model
    'Ridge'
    >>> [name for name, _ in result.model_rankings]
    ['Ridge', 'Lasso', 'Persistence']
    >>> abs(result.bonferroni_alpha - 0.05 / 3) < 1e-12  # 3 pairwise comparisons
    True

    See Also
    --------
    dm_test : Pairwise comparison between two models.
    """
    _check_option("loss", loss, _LOSSES)

    model_names = list(errors_dict.keys())
    n_models = len(model_names)

    if n_models < 2:
        raise ValueError(
            f"Need at least 2 models to compare. Got {n_models}. "
            "Use dm_test() for single pairwise comparison."
        )

    # Validate all arrays have same length
    lengths = [len(errors_dict[name]) for name in model_names]
    if len(set(lengths)) > 1:
        length_info = ", ".join(f"{name}={lengths[i]}" for i, name in enumerate(model_names))
        raise ValueError(f"All error arrays must have same length. Got: {length_info}")

    # Compute mean loss for each model
    mean_losses: dict[str, float] = {}
    for name, errors in errors_dict.items():
        if loss == "squared":
            mean_losses[name] = float(np.mean(errors**2))
        else:
            mean_losses[name] = float(np.mean(np.abs(errors)))

    # Rank models by mean loss (lower is better)
    model_rankings = sorted(mean_losses.items(), key=lambda x: x[1])
    best_model = model_rankings[0][0]

    # Compute number of pairwise comparisons
    n_comparisons = n_models * (n_models - 1) // 2
    bonferroni_alpha = alpha / n_comparisons

    # Run all pairwise DM tests, two-sided: the direction of each pair is read
    # from the same data, so a one-sided test would double its error rate.
    pairwise_results: dict[tuple[str, str], DMTestResult] = {}

    for i, name_a in enumerate(model_names):
        for name_b in model_names[i + 1 :]:
            # Order the key so the lower-loss model is first
            if mean_losses[name_a] < mean_losses[name_b]:
                better, worse = name_a, name_b
            else:
                better, worse = name_b, name_a

            pairwise_results[(better, worse)] = dm_test(
                errors_1=errors_dict[better],
                errors_2=errors_dict[worse],
                horizon=horizon,
                loss=loss,
                alternative="two-sided",
                harvey_correction=harvey_correction,
            )

    # Holm's step-down: the i-th smallest p-value (i = 0, 1, ...) is compared
    # with alpha / (m - i); stop at the first that exceeds its threshold.
    rejected: set[tuple[str, str]] = set()
    by_pvalue = sorted(pairwise_results, key=lambda pair: pairwise_results[pair].pvalue)
    for i, pair in enumerate(by_pvalue):
        if not pairwise_results[pair].pvalue <= alpha / (n_comparisons - i):
            break  # also stops at a p-value that is not a number
        rejected.add(pair)
    significant_pairs = [pair for pair in pairwise_results if pair in rejected]

    return MultiModelComparisonResult(
        pairwise_results=pairwise_results,
        best_model=best_model,
        bonferroni_alpha=bonferroni_alpha,
        original_alpha=alpha,
        model_rankings=model_rankings,
        significant_pairs=significant_pairs,
    )


# =============================================================================
# Multi-Horizon Comparison
# =============================================================================


from collections.abc import Sequence


@dataclass(frozen=True, slots=True, eq=False)
class MultiHorizonResult:
    """
    Result from comparing two models across multiple forecast horizons.

    This dataclass aggregates DM test results for each horizon and provides
    analysis of how predictive advantage changes with forecast horizon.

    Knowledge Tier: [T1] - Extends Diebold-Mariano (1995) to horizon analysis.

    Attributes
    ----------
    horizons : Tuple[int, ...]
        Forecast horizons tested (e.g., (1, 2, 4, 8))
    dm_results : Dict[int, DMTestResult]
        Mapping from horizon to DM test result
    model_1_name : str
        Name of model 1 (the candidate model)
    model_2_name : str
        Name of model 2 (the baseline model)
    n_per_horizon : Dict[int, int]
        Sample size per horizon
    loss : str
        Loss function used ("squared" or "absolute")
    alternative : str
        Alternative hypothesis ("two-sided", "less", "greater")
    alpha : float
        Significance level used

    Properties
    ----------
    significant_horizons : List[int]
        Horizons where p < alpha
    first_insignificant_horizon : Optional[int]
        First horizon, in increasing order, where p >= alpha
    best_horizon : int
        Horizon with smallest p-value
    degradation_pattern : str
        "consistent" | "degrading" | "none" | "irregular"

    The tests of the horizons are separate tests, not adjusted for their number. These
    properties describe their p-values: a horizon where the test does not reject is not
    evidence that model 1 has lost its advantage there.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> model_errors = {h: rng.normal(0.0, 1.0, n) for h in (1, 2, 4, 8)}
    >>> baseline_errors = {h: rng.normal(0.0, 1.5, n) for h in (1, 2, 4, 8)}
    >>> result = compare_horizons(errors_1=model_errors, errors_2=baseline_errors)
    >>> set(result.significant_horizons).issubset({1, 2, 4, 8})
    True
    >>> result.degradation_pattern in {"consistent", "degrading", "none", "irregular"}
    True

    See Also
    --------
    compare_horizons : Function that produces this result.
    dm_test : Underlying test for each horizon.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    horizons: tuple[int, ...]
    dm_results: dict[int, DMTestResult]
    model_1_name: str
    model_2_name: str
    n_per_horizon: dict[int, int]
    loss: str
    alternative: str
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)

    @property
    def significant_horizons(self) -> list[int]:
        """List of horizons where p-value < alpha (model 1 significantly better)."""
        return [h for h in self.horizons if self.dm_results[h].pvalue < self.alpha]

    @property
    def first_insignificant_horizon(self) -> int | None:
        """
        First horizon, in increasing order, where the test does not reject at ``alpha``.

        Not a horizon beyond which model 1 has no advantage: a test that does not reject
        shows no difference, which a short series or a small advantage also gives.
        Returns None if the test rejects at every horizon.
        """
        for h in sorted(self.horizons):
            if self.dm_results[h].pvalue >= self.alpha:
                return h
        return None

    @property
    def best_horizon(self) -> int:
        """Horizon with the smallest p-value (strongest evidence of difference)."""
        return min(self.horizons, key=lambda h: self.dm_results[h].pvalue)

    @property
    def degradation_pattern(self) -> str:
        """
        Classify how significance changes with horizon.

        Returns
        -------
        str
            One of:
            - "consistent": All horizons significant
            - "degrading": p-values increase with the horizon
            - "none": No significant horizons
            - "irregular": Non-monotonic pattern

        Notes
        -----
        "degrading" allows one decrease of the p-value from one horizon to the next. It
        describes the p-values, which also grow where a horizon has fewer errors.
        """
        sig_horizons = self.significant_horizons

        if len(sig_horizons) == 0:
            return "none"

        if len(sig_horizons) == len(self.horizons):
            return "consistent"

        # Check if pattern is monotonically degrading
        # All significant horizons should be smaller than all insignificant horizons
        sorted_horizons = sorted(self.horizons)
        pvalues = [self.dm_results[h].pvalue for h in sorted_horizons]

        # Count violations: p-value should increase with horizon
        violations = 0
        for i in range(1, len(pvalues)):
            if pvalues[i] < pvalues[i - 1]:
                violations += 1

        # Allow 1 violation for noise tolerance
        if violations <= 1:
            return "degrading"
        else:
            return "irregular"

    def get_pvalues(self) -> dict[int, float]:
        """Get p-values for each horizon."""
        return {h: self.dm_results[h].pvalue for h in self.horizons}

    def get_statistics(self) -> dict[int, float]:
        """Get DM statistics for each horizon."""
        return {h: self.dm_results[h].statistic for h in self.horizons}

    def summary(self) -> str:
        """Generate human-readable summary of multi-horizon comparison."""
        lines = [
            f"Multi-Horizon Comparison: {self.model_1_name} vs {self.model_2_name}",
            f"Horizons: {self.horizons}",
            f"Loss: {self.loss}, Alternative: {self.alternative}, α: {self.alpha}",
            "",
        ]

        # Results table
        lines.append("Results by Horizon:")
        for h in sorted(self.horizons):
            r = self.dm_results[h]
            sig = (
                "***"
                if r.pvalue < 0.01
                else "**"
                if r.pvalue < 0.05
                else "*"
                if r.pvalue < 0.10
                else ""
            )
            lines.append(f"  h={h}: DM={r.statistic:7.3f}, p={r.pvalue:.4f}{sig:3s} (n={r.n})")

        lines.append("")

        # Summary statistics
        sig_h = self.significant_horizons
        lines.append(f"Significant horizons: {sig_h if sig_h else 'none'}")
        lines.append(f"Best horizon: h={self.best_horizon}")

        first_insig = self.first_insignificant_horizon
        if first_insig is not None:
            lines.append(f"First insignificant: h={first_insig}")
        else:
            lines.append("First insignificant: none (all significant)")

        lines.append(f"Pattern: {self.degradation_pattern}")

        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Generate markdown table of results."""
        lines = [
            f"## Multi-Horizon Comparison: {self.model_1_name} vs {self.model_2_name}",
            "",
            f"**Settings**: loss={self.loss}, alternative={self.alternative}, α={self.alpha}",
            "",
            "| Horizon | DM Statistic | P-value | Significant | N |",
            "|---------|-------------|---------|-------------|---|",
        ]

        for h in sorted(self.horizons):
            r = self.dm_results[h]
            sig = "✓" if r.pvalue < self.alpha else ""
            lines.append(f"| {h} | {r.statistic:.3f} | {r.pvalue:.4f} | {sig} | {r.n} |")

        lines.append("")
        lines.append(f"**Pattern**: {self.degradation_pattern}")

        first_insig = self.first_insignificant_horizon
        if first_insig is not None:
            lines.append(f"**First horizon not significant**: h={first_insig}")

        return "\n".join(lines)


@dataclass(frozen=True, slots=True, eq=False)
class MultiModelHorizonResult:
    """
    Result from comparing multiple models across multiple horizons.

    This dataclass provides a matrix view of multi-model comparison
    at each forecast horizon.

    Attributes
    ----------
    horizons : Tuple[int, ...]
        Forecast horizons tested
    model_names : Tuple[str, ...]
        Names of models compared
    pairwise_by_horizon : Dict[int, MultiModelComparisonResult]
        Mapping from horizon to full multi-model comparison result
    alpha : float
        Significance level used

    Properties
    ----------
    best_model_by_horizon : Dict[int, str]
        Best model at each horizon
    consistent_best : Optional[str]
        Model that wins all horizons, or None if it varies

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> scales = {"ARIMA": 1.0, "RF": 1.2, "Naive": 2.0}
    >>> errors = {
    ...     name: {h: rng.normal(0.0, scale, n) for h in (1, 4, 12)}
    ...     for name, scale in scales.items()
    ... }
    >>> result = compare_models_horizons(errors)
    >>> sorted(result.best_model_by_horizon)
    [1, 4, 12]
    >>> result.consistent_best is None or result.consistent_best in errors
    True

    See Also
    --------
    compare_models_horizons : Function that produces this result.
    compare_multiple_models : Underlying multi-model comparison.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    horizons: tuple[int, ...]
    model_names: tuple[str, ...]
    pairwise_by_horizon: dict[int, MultiModelComparisonResult]
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)

    @property
    def best_model_by_horizon(self) -> dict[int, str]:
        """Best model at each horizon (by lowest mean loss)."""
        return {h: self.pairwise_by_horizon[h].best_model for h in self.horizons}

    @property
    def consistent_best(self) -> str | None:
        """
        Model that is best at all horizons.

        Returns None if the best model varies by horizon.
        """
        best_models = list(self.best_model_by_horizon.values())
        if len(set(best_models)) == 1:
            return best_models[0]
        return None

    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = [
            "Multi-Model × Multi-Horizon Comparison",
            f"Models: {', '.join(self.model_names)}",
            f"Horizons: {self.horizons}",
            f"α: {self.alpha}",
            "",
            "Best Model by Horizon:",
        ]

        for h in sorted(self.horizons):
            lines.append(f"  h={h}: {self.pairwise_by_horizon[h].best_model}")

        if self.consistent_best:
            lines.append(f"\nConsistent winner: {self.consistent_best}")
        else:
            lines.append("\nNo consistent winner (varies by horizon)")

        return "\n".join(lines)


def _horizon(value: object) -> int:
    """
    ``value`` as a forecast horizon: a whole number, at least 1.

    Examples
    --------
    >>> import numpy as np
    >>> _horizon(np.int64(4)), _horizon(2.0)
    (4, 2)
    >>> _horizon(0)
    Traceback (most recent call last):
    ...
    ValueError: All horizons must be >= 1. Got: 0
    """
    h = _whole_number(value, "horizon")
    if h < 1:
        raise ValueError(f"All horizons must be >= 1. Got: {value!r}")
    return h


def _chosen_horizons(horizons: Sequence[int] | None) -> tuple[int, ...] | None:
    """
    The horizons a caller names, checked: none, or distinct horizons, at least one.

    Examples
    --------
    >>> _chosen_horizons([4, 1]), _chosen_horizons(None)
    ((4, 1), None)
    """
    if horizons is None:
        return None
    if isinstance(horizons, (str, bytes, numbers.Number)):
        raise TypeError(f"horizons must be a sequence of horizons, such as (4,); got {horizons!r}.")
    chosen = tuple(_horizon(h) for h in horizons)
    if not chosen:
        raise ValueError("horizons cannot be empty")
    if len(set(chosen)) < len(chosen):
        raise ValueError(f"horizons names a horizon twice: {chosen}")
    return chosen


def _errors_by_horizon(
    errors: Mapping[str, Mapping[Any, ArrayLike] | ArrayLike],
    horizons: Sequence[int] | None,
    what: str,
) -> tuple[tuple[int, ...], dict[int, dict[str, ArrayLike]]]:
    """
    The horizons to test and, at each, the errors of every model.

    ``errors`` maps the name of each model to its errors: a mapping from each horizon to the
    errors of the forecasts made that many periods ahead, or one array, the errors of one
    horizon, which ``horizons`` must then name alone. ``what`` names the errors in messages.

    Raises
    ------
    TypeError
        If the errors of some models are given by horizon and those of others are not, or a
        horizon is not a whole number.
    ValueError
        If one array of errors each is given for several horizons or for none, the mappings
        hold different horizons or none, or ``horizons`` is empty, names a horizon twice,
        names one the mappings do not hold, or one below 1.

    Examples
    --------
    >>> by_h = _errors_by_horizon({"a": {4: [1.0], 1: [2.0]}, "b": {1: [3.0], 4: [4.0]}}, None, "")
    >>> by_h[0], by_h[1][4]
    ((1, 4), {'a': [1.0], 'b': [4.0]})
    """
    chosen = _chosen_horizons(horizons)
    mapped = [name for name, value in errors.items() if isinstance(value, Mapping)]
    if not mapped:
        if chosen is None or len(chosen) > 1:
            named = "none" if chosen is None else f"{len(chosen)}, {chosen}"
            raise ValueError(
                f"{what} are one array each, the errors of one horizon, and horizons names "
                f"{named}. The errors of a forecast differ from one horizon to the next: give "
                "those of each horizon in a mapping, {1: errors_h1, 4: errors_h4}, or name the "
                "one horizon of the arrays, horizons=(h,). Release 2.5.0 tested one pair of "
                "arrays at every horizon (#118)."
            )
        arrays_only = {name: cast("ArrayLike", value) for name, value in errors.items()}
        return chosen, {chosen[0]: arrays_only}
    if len(mapped) < len(errors):
        arrays = [name for name in errors if name not in mapped]
        raise TypeError(
            f"The errors of {mapped} map horizons to errors and those of {arrays} do not: "
            "give every model's errors as a mapping from each horizon to its errors."
        )
    tables: dict[str, dict[int, ArrayLike]] = {}
    for name, value in errors.items():
        table = cast("Mapping[Any, ArrayLike]", value)
        tables[name] = {_horizon(h): e for h, e in table.items()}
    first_name, first = next(iter(tables.items()))
    if not first:
        raise ValueError(f"The errors of {first_name!r} hold no horizon.")
    for name, table in tables.items():
        if set(table) != set(first):
            raise ValueError(
                f"The errors of {first_name!r} hold horizons {sorted(first)} and those of "
                f"{name!r} {sorted(table)}: every model needs errors at the same horizons."
            )
    if chosen is None:
        chosen = tuple(sorted(first))
    missing = [h for h in chosen if h not in first]
    if missing:
        raise ValueError(
            f"horizons {missing} are not among the horizons of the errors, {sorted(first)}."
        )
    return chosen, {h: {name: tables[name][h] for name in tables} for h in chosen}


@keyword_only_after(0)
def compare_horizons(
    errors_1: Mapping[int, ArrayLike] | ArrayLike,
    errors_2: Mapping[int, ArrayLike] | ArrayLike,
    horizons: Sequence[int] | None = None,
    *,
    loss: Literal["squared", "absolute"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float = 0.05,
    harvey_correction: bool = True,
    variance_method: Literal["hac", "self_normalized"] = "hac",
    model_1_name: str = "Model",
    model_2_name: str = "Baseline",
) -> MultiHorizonResult:
    """
    Compare two models at several forecast horizons, with a DM test on the errors of each.

    The errors of forecasts made ``h`` periods ahead differ from those made one period
    ahead: each horizon has its own errors. ``errors_1[h]`` and ``errors_2[h]`` are those of
    the two models at horizon ``h``, and the result at ``h`` is
    ``dm_test(errors_1=errors_1[h], errors_2=errors_2[h], horizon=h)``, whose HAC bandwidth
    ``h - 1`` allows for the
    overlap of ``h``-step forecasts.

    Knowledge Tier: [T1] - Diebold and Mariano (1995) at each horizon.

    Parameters
    ----------
    errors_1 : mapping of int to array-like, or array-like
        The errors of model 1 (the candidate) at each horizon, such as
        ``{1: errors_h1, 4: errors_h4}``. One array is the errors of one horizon, which
        ``horizons`` names.
    errors_2 : mapping of int to array-like, or array-like
        The errors of model 2 (the baseline), at the same horizons.
    horizons : sequence of int, optional
        The horizons to test, in the order of the result. By default every horizon of the
        mappings, in increasing order. With one array each, the one horizon of the arrays.
    loss : {"squared", "absolute"}, default="squared"
        Loss function for DM test
    alternative : {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis:
        - "two-sided": Models have different accuracy
        - "less": Model 1 more accurate (lower loss)
        - "greater": Model 2 more accurate
    alpha : float, default=0.05
        Significance level for determining significant horizons
    harvey_correction : bool, default=True
        Apply Harvey et al. (1997) small-sample adjustment
    variance_method : {"hac", "self_normalized"}, default="hac"
        Variance estimation method for DM test
    model_1_name : str, default="Model"
        Name for model 1 (used in output)
    model_2_name : str, default="Baseline"
        Name for model 2 (used in output)

    Returns
    -------
    MultiHorizonResult
        The DM test at each horizon, and descriptions of their p-values.

    Raises
    ------
    ValueError
        If one array each is given with several horizons or none; if the mappings hold
        different horizons or none; if ``horizons`` is empty, names a horizon twice, or names
        one the mappings do not hold; if a horizon is below 1; or as ``dm_test`` raises for
        the errors of a horizon.
    TypeError
        If one of ``errors_1`` and ``errors_2`` is a mapping and the other is not, or a
        horizon is not a whole number.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> horizons = (1, 4, 12)
    >>> model = {h: rng.normal(0.0, 1.0 + 0.05 * h, 200) for h in horizons}
    >>> baseline = {h: rng.normal(0.0, 1.5, 200) for h in horizons}
    >>> result = compare_horizons(errors_1=model, errors_2=baseline, alternative="less")
    >>> result.horizons
    (1, 4, 12)
    >>> at_4 = dm_test(errors_1=model[4], errors_2=baseline[4], horizon=4, alternative="less")
    >>> result.dm_results[4].pvalue == at_4.pvalue
    True

    One pair of arrays is the errors of one horizon:

    >>> one = compare_horizons(
    ...     errors_1=model[4], errors_2=baseline[4], horizons=(4,), alternative="less"
    ... )
    >>> one.dm_results[4].pvalue == at_4.pvalue
    True
    >>> compare_horizons(
    ...     errors_1=model[1], errors_2=baseline[1], horizons=(1, 4)
    ... )  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: errors_1 and errors_2 are one array each, the errors of one horizon, ...

    Notes
    -----
    The tests at the several horizons are separate tests, on errors that are usually
    dependent, since forecasts from neighbouring origins cover the same periods. Their
    p-values are not adjusted for testing several horizons. A horizon where the test does not
    reject is not evidence that model 1 has lost its advantage there.

    .. versionchanged:: 2.6.0
       ``errors_1`` and ``errors_2`` map each horizon to its errors, and ``horizons``
       defaults to their horizons. Release 2.5.0 took one pair of arrays and tested it at
       every horizon, changing only the bandwidth and the small-sample factor (#118); one
       pair of arrays now raises unless ``horizons`` names one horizon.

    See Also
    --------
    dm_test : Underlying test for each horizon.
    compare_models_horizons : Multi-model version.
    """
    _check_option("alternative", alternative, _ALTERNATIVES)
    _check_option("loss", loss, _LOSSES)
    _check_option("variance_method", variance_method, _VARIANCE_METHODS)

    horizons_tuple, by_horizon = _errors_by_horizon(
        {"errors_1": errors_1, "errors_2": errors_2}, horizons, "errors_1 and errors_2"
    )

    dm_results: dict[int, DMTestResult] = {}
    n_per_horizon: dict[int, int] = {}
    for h in horizons_tuple:
        result = dm_test(
            errors_1=by_horizon[h]["errors_1"],
            errors_2=by_horizon[h]["errors_2"],
            horizon=h,
            loss=loss,
            alternative=alternative,
            harvey_correction=harvey_correction,
            variance_method=variance_method,
        )
        dm_results[h] = result
        n_per_horizon[h] = result.n

    return MultiHorizonResult(
        horizons=horizons_tuple,
        dm_results=dm_results,
        model_1_name=model_1_name,
        model_2_name=model_2_name,
        n_per_horizon=n_per_horizon,
        loss=loss,
        alternative=alternative,
        alpha=alpha,
    )


@keyword_only_after(1)
def compare_models_horizons(
    errors_dict: Mapping[str, Mapping[int, ArrayLike] | ArrayLike],
    horizons: Sequence[int] | None = None,
    *,
    loss: Literal["squared", "absolute"] = "squared",
    alpha: float = 0.05,
    harvey_correction: bool = True,
) -> MultiModelHorizonResult:
    """
    Compare several models at several forecast horizons, on the errors of each horizon.

    ``errors_dict[name][h]`` are the errors of model ``name`` at horizon ``h``. At each
    horizon the result is ``compare_multiple_models`` on the errors of that horizon:
    pairwise DM tests with Holm's correction.

    Knowledge Tier: [T1] - Diebold and Mariano (1995) with Holm's correction at each horizon.

    Parameters
    ----------
    errors_dict : mapping of str to a mapping of int to array-like, or to array-like
        For each model, its errors at each horizon, such as
        ``{"ARIMA": {1: e_h1, 4: e_h4}, "Naive": {1: n_h1, 4: n_h4}}``. Arrays are the errors
        of one horizon, which ``horizons`` names. At a horizon, every model's errors have
        the same length.
    horizons : sequence of int, optional
        The horizons to test, in the order of the result. By default every horizon of the
        mappings, in increasing order. With arrays, the one horizon of the arrays.
    loss : {"squared", "absolute"}, default="squared"
        Loss function for DM test.
    alpha : float, default=0.05
        Family-wise significance level of the comparisons at each horizon.
    harvey_correction : bool, default=True
        Apply Harvey et al. (1997) small-sample adjustment.

    Returns
    -------
    MultiModelHorizonResult
        The multi-model comparison at each horizon.

    Raises
    ------
    ValueError
        If there are fewer than 2 models; as ``compare_horizons`` raises for the horizons and
        the errors; or as ``compare_multiple_models`` raises at a horizon.
    TypeError
        If the errors of some models are mappings and those of others are not, or a horizon
        is not a whole number.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> scales = {"ARIMA": 1.0, "RF": 1.2, "Naive": 2.0}
    >>> errors = {
    ...     name: {h: rng.normal(0.0, scale, n) for h in (1, 4, 12)}
    ...     for name, scale in scales.items()
    ... }
    >>> matrix = compare_models_horizons(errors)
    >>> sorted(matrix.best_model_by_horizon)
    [1, 4, 12]
    >>> matrix.consistent_best is None or matrix.consistent_best in errors
    True

    Notes
    -----
    The comparisons at the several horizons are not adjusted for their number.

    .. versionchanged:: 2.6.0
       The errors of each model map each horizon to its errors, and ``horizons`` defaults to
       their horizons. Release 2.5.0 compared the same errors at every horizon (#118).

    See Also
    --------
    compare_multiple_models : Multi-model comparison at single horizon.
    compare_horizons : Two-model comparison across horizons.
    """
    _check_option("loss", loss, _LOSSES)

    model_names = tuple(errors_dict.keys())
    if len(model_names) < 2:
        raise ValueError(
            f"Need at least 2 models to compare. Got {len(model_names)}. "
            "Use compare_horizons() for two-model comparison."
        )
    horizons_tuple, by_horizon = _errors_by_horizon(
        errors_dict, horizons, "The errors of the models"
    )

    pairwise_by_horizon: dict[int, MultiModelComparisonResult] = {}
    for h in horizons_tuple:
        pairwise_by_horizon[h] = compare_multiple_models(
            {name: np.asarray(e, dtype=np.float64) for name, e in by_horizon[h].items()},
            horizon=h,
            alpha=alpha,
            loss=loss,
            harvey_correction=harvey_correction,
        )

    return MultiModelHorizonResult(
        horizons=horizons_tuple,
        model_names=model_names,
        pairwise_by_horizon=pairwise_by_horizon,
        alpha=alpha,
    )


# =============================================================================
# Forecast Encompassing Test (Harvey, Leybourne, Newbold 1998)
# =============================================================================


@renamed_fields(h="horizon")
@dataclass(frozen=True, slots=True)
class EncompassingTestResult:
    """
    Result from forecast encompassing test.

    Tests whether forecast A encompasses forecast B (i.e., B contains no
    additional information beyond A).

    Attributes
    ----------
    lambda_coef : float
        Coefficient λ of the regression of A's errors on (ŷ_B - ŷ_A), with no
        constant. If λ ≠ 0, B contains information not in A.
    statistic : float
        MHLN statistic for H₀: λ = 0 (Harvey, Leybourne and Newbold 1998)
    pvalue : float
        P-value for the test
    encompasses : bool
        True if A encompasses B (fail to reject H₀ at α=0.05)
    optimal_weight_b : float
        Optimal weight for forecast B in combined forecast (equals λ)
    direction : str
        "a_encompasses_b" or "b_encompasses_a"
    n : int
        Number of observations
    horizon : int
        Forecast horizon used for HAC variance

    Notes
    -----
    [T1] Harvey, D.I., Leybourne, S.J., & Newbold, P. (1998).
    Tests for Forecast Encompassing. JBES, 16(2), 254-259.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    lambda_coef: float
    statistic: float
    pvalue: float
    encompasses: bool
    optimal_weight_b: float
    direction: str
    n: int
    horizon: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)


@dataclass(frozen=True, slots=True)
class BidirectionalEncompassingResult:
    """
    Result from bidirectional forecast encompassing test.

    Tests both directions: does A encompass B AND does B encompass A?

    Attributes
    ----------
    a_encompasses_b : EncompassingTestResult
        Result of testing if A encompasses B
    b_encompasses_a : EncompassingTestResult
        Result of testing if B encompasses A
    recommendation : str
        One of: "use_a", "use_b", "combine", "equivalent"
    combined_weight_b : float or None
        Optimal weight for B if recommendation is "combine"
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    a_encompasses_b: EncompassingTestResult
    b_encompasses_a: EncompassingTestResult
    recommendation: str
    combined_weight_b: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)


def _mhln_statistic(error_a: np.ndarray, error_b: np.ndarray, h: int) -> float:
    """
    Modified encompassing statistic of Harvey, Leybourne and Newbold (1998).

    A Diebold-Mariano-type statistic on ``d_t = e_A,t * (e_A,t - e_B,t)``, whose
    mean is zero when forecast A encompasses forecast B. The long-run variance
    of ``d`` uses the autocovariances up to lag ``h - 1`` with unit weights, and
    the statistic carries the small-sample factor of Harvey, Leybourne and
    Newbold (1997). Compare it with Student's t on ``n - 1`` degrees of freedom.

    When ``d`` does not vary the statistic has no denominator. It is then ``nan``
    if ``d`` is zero throughout, which is what identical forecasts give, and
    infinite with the sign of ``d`` otherwise, because a constant non-zero ``d``
    contradicts the null without sampling error.
    """
    d = error_a * (error_a - error_b)
    n = d.size
    if np.ptp(d) == 0.0:
        return float("nan") if d[0] == 0.0 else float(np.copysign(np.inf, d[0]))
    centred = d - d.mean()
    gamma = np.array([np.dot(centred[k:], centred[: n - k]) / n for k in range(h)])

    variance = float(gamma[0] + 2.0 * gamma[1:].sum())
    if variance <= 0 and gamma[0] > 0:
        # Unit weights do not guarantee a positive estimate. Bartlett weights do.
        warnings.warn(
            f"Encompassing test: the long-run variance with unit weights to lag {h - 1} "
            f"is non-positive ({variance:.2e}). Using Bartlett weights instead, which "
            "makes the test reject more often than its nominal level.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        weights = 1.0 - np.arange(1, h) / h
        variance = float(gamma[0] + 2.0 * np.dot(weights, gamma[1:]))
    if variance <= 0:
        return float("nan")

    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(d.mean() / np.sqrt(variance / n) * correction)


@renamed_keywords(actual="actuals", h="horizon")
@keyword_only_after(0)
def forecast_encompassing_test(
    actuals: ArrayLike,
    forecast_a: ArrayLike,
    forecast_b: ArrayLike,
    horizon: int = 1,
    alpha: float = 0.05,
    alternative: Literal["two-sided", "a-encompasses-b"] = "two-sided",
) -> EncompassingTestResult:
    """
    Harvey-Leybourne-Newbold forecast encompassing test.

    Tests whether forecast A encompasses forecast B. The combination weight λ
    is the coefficient of A's errors on the forecast differential, with no
    constant:

        e_A,t = λ(ŷ_B,t - ŷ_A,t) + ε_t

    If λ = 0, forecast A encompasses B (B adds no information).
    If λ ≠ 0, B contains information not in A → consider combining.

    The statistic is the modified statistic MHLN of Harvey, Leybourne and
    Newbold (1998) at every horizon.

    Parameters
    ----------
    actuals : np.ndarray
        Actual values y_t
    forecast_a : np.ndarray
        Forecasts from model A
    forecast_b : np.ndarray
        Forecasts from model B
    horizon : int, default=1
        Forecast horizon h. The errors of an optimal h-step forecast are
        autocorrelated to lag ``h - 1``, and the variance in the statistic
        uses the autocovariances to that lag.
    alpha : float, default=0.05
        Significance level for encompassing decision
    alternative : str, default="two-sided"
        The null is λ = 0 (A encompasses B) in both cases.

        - "two-sided": the alternative is λ ≠ 0
        - "a-encompasses-b": the alternative is λ > 0 (one-sided)

    Returns
    -------
    EncompassingTestResult
        Test results including λ coefficient and recommendation

    Notes
    -----
    [T1] Under H₀ (A encompasses B), λ = 0: the forecast differential explains
    none of A's error, and the best combination (1-λ)ŷ_A + λŷ_B is ŷ_A itself.

    With ``d_t = e_A,t (e_A,t - e_B,t) = e_A,t (ŷ_B,t - ŷ_A,t)``, the null is
    E[d] = 0, and the statistic is

        MHLN = sqrt((n + 1 - 2h + h(h-1)/n) / n) * mean(d) / sqrt(V / n),
        V = γ_0 + 2 (γ_1 + ... + γ_{h-1}),

    where γ_k are the autocovariances of ``d``. It is compared with t(n-1), and
    it does not depend on the units of the data. At ``h = 1`` it is the
    one-sample t-statistic of ``d``. If ``V`` is not positive, Bartlett weights
    are used with a warning.

    ``lambda_coef`` is Σ e_A (ŷ_B - ŷ_A) / Σ (ŷ_B - ŷ_A)², so that
    mean(d) = λ̂ · mean((ŷ_B - ŷ_A)²): the estimate and the statistic have the
    same sign and the same zero.

    The regression has no constant, because the combination has none. If A is
    biased and B differs from A on average, B corrects part of the bias, λ is
    not zero, and the test rejects. Remove a known bias from both forecasts
    first if the question is whether B adds information beyond a level shift.

    Until 2.4.1 the ``h = 1`` statistic was the t-statistic of an OLS regression
    with a constant. Its standard error assumed errors of constant conditional
    variance: with a volatility common to both forecasts' errors it rejected a
    true null in 32% to 40% of samples at the 5% level.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> y_test = rng.normal(0.0, 1.0, n)
    >>> y_pred_arima = y_test + rng.normal(0.0, 1.0, n)
    >>> y_pred_rf = y_test + rng.normal(0.0, 1.0, n)
    >>> result = forecast_encompassing_test(
    ...     actuals=y_test, forecast_a=y_pred_arima, forecast_b=y_pred_rf
    ... )
    >>> bool(result.encompasses) in (True, False)
    True
    >>> isinstance(result.optimal_weight_b, float)
    True

    References
    ----------
    [T1] Harvey, D.I., Leybourne, S.J., & Newbold, P. (1998).
         Tests for Forecast Encompassing. Journal of Business &
         Economic Statistics, 16(2), 254-259.
    """
    _check_option("alternative", alternative, ("two-sided", "a-encompasses-b"))

    # float64 before any arithmetic: integer inputs overflow in the products below
    actuals = as_vector(actuals, "actuals", allow_empty=True, allow_nan=True)
    forecast_a = as_vector(forecast_a, "forecast_a", allow_empty=True, allow_nan=True)
    forecast_b = as_vector(forecast_b, "forecast_b", allow_empty=True, allow_nan=True)

    n = len(actuals)
    if n < 20:
        raise ValueError(f"Need at least 20 observations, got {n}")
    if len(forecast_a) != n or len(forecast_b) != n:
        raise ValueError("All arrays must have same length")
    for name, values in (
        ("actuals", actuals),
        ("forecast_a", forecast_a),
        ("forecast_b", forecast_b),
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{name} contains NaN or infinite values. Clean data before processing."
            )
    horizon = _whole_number(horizon, "horizon")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if horizon >= n:
        raise ValueError(
            f"horizon must be less than the number of observations ({n}), got {horizon}"
        )

    # Compute errors and forecast differential
    error_a = actuals - forecast_a
    diff = forecast_b - forecast_a  # ŷ_B - ŷ_A

    # λ of e_A = λ (ŷ_B - ŷ_A) + ε, the regression without a constant. It is the
    # coefficient MHLN tests: mean(d) = lambda * mean(diff**2).
    sum_sq_diff = float(np.dot(diff, diff))
    lambda_coef = float(np.dot(error_a, diff)) / sum_sq_diff if sum_sq_diff > 0 else 0.0

    # MHLN (Harvey, Leybourne and Newbold 1998): a DM-type statistic on
    # d_t = e_A,t (e_A,t - e_B,t), with t(n-1). It has no units.
    t_stat = _mhln_statistic(error_a, actuals - forecast_b, horizon)
    df = n - 1
    if np.isinf(t_stat):
        warnings.warn(
            "Encompassing test: e_A * (e_A - e_B) is constant and not zero, so the "
            "statistic is infinite and the p-value is 0 or 1. Check the inputs: "
            "real forecast errors do not give a constant product.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
    if np.isnan(t_stat):
        warnings.warn(
            "Encompassing test: e_A * (e_A - e_B) is zero throughout or has no usable "
            "variance, so the statistic is undefined. The two forecasts may be "
            "identical. Returning pvalue=1.0.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
        return EncompassingTestResult(
            lambda_coef=lambda_coef,
            statistic=float("nan"),
            pvalue=1.0,
            encompasses=True,
            optimal_weight_b=lambda_coef,
            direction="a_encompasses_b",
            n=n,
            horizon=horizon,
        )

    # P-value
    if alternative == "two-sided":
        pvalue = 2 * stats.t.sf(abs(t_stat), df=df)
    else:  # a-encompasses-b (one-sided)
        pvalue = stats.t.sf(t_stat, df=df)

    encompasses = pvalue >= alpha

    return EncompassingTestResult(
        lambda_coef=float(lambda_coef),
        statistic=float(t_stat),
        pvalue=float(pvalue),
        encompasses=encompasses,
        optimal_weight_b=float(lambda_coef),
        direction="a_encompasses_b",
        n=n,
        horizon=horizon,
    )


@renamed_keywords(actual="actuals", h="horizon")
@keyword_only_after(0)
def forecast_encompassing_bidirectional(
    actuals: ArrayLike,
    forecast_a: ArrayLike,
    forecast_b: ArrayLike,
    horizon: int = 1,
    alpha: float = 0.05,
) -> BidirectionalEncompassingResult:
    """
    Bidirectional forecast encompassing test.

    Tests both directions to determine relationship between two forecasts:
    1. Does A encompass B? (B is redundant given A)
    2. Does B encompass A? (A is redundant given B)

    Parameters
    ----------
    actuals : np.ndarray
        Actual values y_t
    forecast_a : np.ndarray
        Forecasts from model A
    forecast_b : np.ndarray
        Forecasts from model B
    horizon : int, default=1
        Forecast horizon
    alpha : float, default=0.05
        Significance level

    Returns
    -------
    BidirectionalEncompassingResult
        Results for both directions with recommendation

    Notes
    -----
    Recommendation logic:
    - "use_a": A encompasses B but B doesn't encompass A
    - "use_b": B encompasses A but A doesn't encompass B
    - "combine": Neither encompasses the other → combine forecasts
    - "equivalent": Both encompass each other → nearly identical forecasts

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> y = rng.normal(0.0, 1.0, n)
    >>> y_arima = y + rng.normal(0.0, 1.0, n)
    >>> y_rf = y + rng.normal(0.0, 1.0, n)
    >>> result = forecast_encompassing_bidirectional(actuals=y, forecast_a=y_arima, forecast_b=y_rf)
    >>> result.recommendation in {"use_a", "use_b", "combine", "equivalent"}
    True
    >>> result.combined_weight_b is None or isinstance(result.combined_weight_b, float)
    True
    """
    # Test A encompasses B
    a_enc_b = forecast_encompassing_test(
        actuals=actuals, forecast_a=forecast_a, forecast_b=forecast_b, horizon=horizon, alpha=alpha
    )

    # Test B encompasses A (swap forecasts)
    b_enc_a_raw = forecast_encompassing_test(
        actuals=actuals, forecast_a=forecast_b, forecast_b=forecast_a, horizon=horizon, alpha=alpha
    )
    # Adjust direction label
    b_enc_a = EncompassingTestResult(
        lambda_coef=b_enc_a_raw.lambda_coef,
        statistic=b_enc_a_raw.statistic,
        pvalue=b_enc_a_raw.pvalue,
        encompasses=b_enc_a_raw.encompasses,
        optimal_weight_b=b_enc_a_raw.optimal_weight_b,
        direction="b_encompasses_a",
        n=b_enc_a_raw.n,
        horizon=b_enc_a_raw.horizon,
    )

    # Determine recommendation
    if a_enc_b.encompasses and not b_enc_a.encompasses:
        recommendation = "use_a"
        combined_weight = None
    elif b_enc_a.encompasses and not a_enc_b.encompasses:
        recommendation = "use_b"
        combined_weight = None
    elif a_enc_b.encompasses and b_enc_a.encompasses:
        recommendation = "equivalent"
        combined_weight = None
    else:  # Neither encompasses
        recommendation = "combine"
        # Optimal weight from A→B regression
        combined_weight = float(a_enc_b.optimal_weight_b)

    return BidirectionalEncompassingResult(
        a_encompasses_b=a_enc_b,
        b_encompasses_a=b_enc_a,
        recommendation=recommendation,
        combined_weight_b=combined_weight,
    )


# =============================================================================
# Reality Check and SPA Tests (White 2000, Hansen 2005), delegated to arch
# =============================================================================


@renamed_fields(block_size="block_length")
@dataclass(frozen=True, slots=True, eq=False)
class RealityCheckResult:
    """
    Result from White's Reality Check test for data snooping.

    Tests whether ANY model has superior predictive ability over benchmark,
    properly accounting for multiple testing.

    Attributes
    ----------
    statistic : float
        V_RC = max over the models of sqrt(n) times the mean loss differential
        (benchmark loss minus model loss). It is not studentized, so it is in the
        units of the loss.
    pvalue : float
        Bootstrap p-value
    best_model : str
        Name of model with lowest mean loss
    individual_statistics : dict
        Per-model sqrt(n) times the mean loss differential
    mean_losses : dict
        Mean loss for each model, and for the benchmark under the key "benchmark"
    n_bootstrap : int
        Number of bootstrap replications
    block_length : int
        Mean block length used for the stationary bootstrap
    n : int
        Number of observations

    Notes
    -----
    [T1] White, H. (2000). A Reality Check for Data Snooping.
    Econometrica, 68(5), 1097-1126.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    statistic: float
    pvalue: float
    best_model: str
    individual_statistics: dict[str, float]
    mean_losses: dict[str, float]
    n_bootstrap: int
    block_length: int
    n: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)

    @property
    def significant_models(self) -> list[str]:
        """
        Return the models whose mean loss is below the benchmark's.

        Despite its name this is no statement of significance: a model is listed
        when its mean loss differential is positive, however small. Whether any
        model beats the benchmark is what ``pvalue`` answers.
        """
        return [model for model, stat in self.individual_statistics.items() if stat > 0]


@renamed_fields(block_size="block_length")
@dataclass(frozen=True, slots=True, eq=False)
class SPATestResult:
    """
    Result from Hansen's Superior Predictive Ability test.

    The three p-values differ in which models are recentred at zero in the
    bootstrap, and they are ordered:
    ``pvalue_lower <= pvalue_consistent <= pvalue_upper``. No model is removed: a
    model that is not recentred keeps its negative mean loss differential, so it
    seldom sets the maximum, but it can.

    Attributes
    ----------
    statistic : float
        T_SPA = max over the models of the studentized mean loss differential,
        sqrt(n) * mean(d_k) / omega_k. It is not floored at zero.
    pvalue : float
        The consistent p-value, the one Hansen (2005) recommends. Equal to
        ``pvalue_consistent``.
    pvalue_consistent : float
        Consistent p-value: a model keeps its negative mean when its mean loss
        differential is below -sqrt((omega_k^2 / n) * 2 log log n); every other
        model is recentred at zero.
    pvalue_lower : float
        Lower p-value: every model that is worse than the benchmark in sample
        keeps its negative mean. Liberal.
    best_model : str
        Name of model with lowest mean loss
    individual_statistics : dict
        Per-model studentized mean loss differentials
    mean_losses : dict
        Mean loss for each model, and for the benchmark under the key "benchmark"
    n_bootstrap : int
        Number of bootstrap replications
    block_length : int
        Mean block length used for the stationary bootstrap
    n : int
        Number of observations
    pvalue_upper : float
        Upper p-value: every model is recentred at zero, as in the Reality Check,
        but with a studentized statistic. Conservative.

    Notes
    -----
    [T1] Hansen, P.R. (2005). A Test for Superior Predictive Ability.
    Journal of Business & Economic Statistics, 23(4), 365-380.

    ``SCHEMA_VERSION`` 2 adds ``pvalue_upper``. It is the last field, so that the
    ten fields of version 1 keep their positions.
    """

    SCHEMA_VERSION: ClassVar[int] = 2

    statistic: float
    pvalue: float
    pvalue_consistent: float
    pvalue_lower: float
    best_model: str
    individual_statistics: dict[str, float]
    mean_losses: dict[str, float]
    n_bootstrap: int
    block_length: int
    n: int
    pvalue_upper: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this result."""
        return result_to_dict(self)


@dataclass(frozen=True, slots=True)
class _SnoopingInputs:
    """
    The checked inputs of the two data-snooping tests: losses, names and resampling.

    The losses are those of the errors after division by a power of two near the
    largest absolute error, so the largest loss is between 1 and 4 whatever the units
    of the errors. ``loss_unit`` is the power of two that restores the units.

    Examples
    --------
    >>> import numpy as np
    >>> benchmark = np.array([4.0, 1.0, 4.0, 1.0])
    >>> inputs = _SnoopingInputs.from_losses(
    ...     ("a", "b"), benchmark, np.array([[1.0, 4.0], [1.0, 4.0], [1.0, 9.0], [1.0, 1.0]])
    ... )
    >>> inputs.best_model, inputs.mean_losses
    ('a', {'benchmark': 2.5, 'a': 1.0, 'b': 4.5})
    """

    names: tuple[str, ...]
    benchmark_loss: np.ndarray
    model_losses: np.ndarray  # shape (n, k), one column for each name
    # Benchmark minus model, shape (n, k): positive when the model is better
    loss_differentials: np.ndarray
    loss: str
    loss_unit: float
    block_length: int
    n_bootstrap: int
    mean_losses: dict[str, float]  # in the units of the errors; the benchmark under "benchmark"
    best_model: str

    @classmethod
    def from_losses(
        cls,
        names: tuple[str, ...],
        benchmark_loss: np.ndarray,
        model_losses: np.ndarray,
        *,
        loss: str = "squared",
        loss_unit: float = 1.0,
        block_length: int = 1,
        n_bootstrap: int = 1,
        mean_losses: dict[str, float] | None = None,
        best_model: str | None = None,
    ) -> _SnoopingInputs:
        """
        Build the inputs from losses, computing the loss differentials once.

        ``mean_losses`` and ``best_model`` are taken from the same losses unless given.
        ``_snooping_inputs`` gives them, computed from the errors themselves.
        """
        if mean_losses is None:
            mean_losses = {"benchmark": loss_unit * float(np.mean(benchmark_loss))}
            means = loss_unit * model_losses.mean(axis=0)
            mean_losses.update({name: float(m) for name, m in zip(names, means)})
        return cls(
            names=names,
            benchmark_loss=benchmark_loss,
            model_losses=model_losses,
            loss_differentials=benchmark_loss[:, None] - model_losses,
            loss=loss,
            loss_unit=loss_unit,
            block_length=block_length,
            n_bootstrap=n_bootstrap,
            mean_losses=mean_losses,
            best_model=_best_model(names, model_losses) if best_model is None else best_model,
        )

    @property
    def n(self) -> int:
        """Number of observations."""
        return int(self.benchmark_loss.shape[0])

    @property
    def spreads(self) -> np.ndarray:
        """Mean absolute deviation of each model's loss differential."""
        d = self.loss_differentials
        return cast(np.ndarray, np.abs(d - d.mean(axis=0)).mean(axis=0))

    @property
    def scale(self) -> float:
        """
        A power of two near the smallest spread of the loss differentials.

        arch bounds every standard error from below by machine epsilon, an absolute
        number. For losses of the order of 1e-16 that bound replaces the standard
        error, and the p-values are wrong. Dividing every loss differential by this
        scale puts the smallest mean absolute deviation between 1 and 2, where the
        bound cannot act. A division by a power of two is exact, so the p-values of
        losses on an ordinary scale are the same with and without it.
        """
        return arch_scale(float(self.spreads.min()))


def _best_model(names: tuple[str, ...], model_losses: np.ndarray) -> str:
    """
    Return the name of the model with the lowest total loss; the first one on a tie.

    Two models are compared by the sum of their loss differences period by period,
    and ``math.fsum`` rounds that sum once. A loss that both models share in one
    period cancels there, however large it is; the two totals themselves can round
    to one number in that case. No third model and no benchmark enters a comparison.

    Examples
    --------
    >>> import numpy as np
    >>> shared = 2.0**62
    >>> losses = np.array([[shared, shared], [4.0, 1.0], [4.0, 1.0]])
    >>> bool(losses[:, 0].sum() == losses[:, 1].sum()), _best_model(("a", "b"), losses)
    (True, 'b')
    """
    best = 0
    for k in range(1, model_losses.shape[1]):
        if math.fsum(model_losses[:, k] - model_losses[:, best]) < 0.0:
            best = k
    return names[best]


def _is_integer(value: object) -> bool:
    """Whether ``value`` is an integer and not a bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _snooping_block_length(block_length: int | None, horizon: int, n: int) -> int:
    """
    Return the mean block length of the stationary bootstrap, after checking it.

    The default is ``max(floor(sqrt(n)), horizon)``. The loss differential of a
    forecast ``horizon`` steps ahead is autocorrelated up to lag ``horizon - 1`` even
    when the forecasts are optimal, so a mean block shorter than ``horizon`` is refused.
    """
    if not _is_integer(horizon) or not 1 <= horizon <= n:
        raise ValueError(
            f"horizon must be an integer from 1 to the number of observations ({n}), "
            f"got {horizon!r}"
        )
    if block_length is None:
        return max(math.isqrt(n), int(horizon))
    if not _is_integer(block_length) or not horizon <= block_length <= n:
        raise ValueError(
            f"block_length must be an integer from horizon = {horizon} to the number of "
            f"observations ({n}), got {block_length!r}. The loss differential of a forecast "
            f"{horizon} steps ahead is autocorrelated up to lag {horizon - 1}, and the mean "
            "block has to cover it."
        )
    return int(block_length)


def _snooping_inputs(
    benchmark_errors: ArrayLike,
    model_errors_dict: dict[str, np.ndarray],
    horizon: int,
    loss: str,
    n_bootstrap: int,
    block_length: int | None,
    test: str,
) -> _SnoopingInputs:
    """
    Check the inputs of ``reality_check_test`` and ``spa_test``, and compute the losses.

    Raises ``ValueError`` for fewer than 30 observations, no model, a model named
    "benchmark", errors that are not finite, differ in length or are too large or small
    to report, a model whose loss differential is constant or is dwarfed by the largest
    loss, or a ``block_length``, ``horizon`` or ``n_bootstrap`` out of range; ``TypeError`` if
    ``model_errors_dict`` is not a mapping. Warns when bootstrap draws can tie with the
    statistic.
    """
    _check_option("loss", loss, _LOSSES)
    benchmark = as_vector(benchmark_errors, "benchmark_errors", allow_empty=True)
    n = len(benchmark)
    if n < 30:
        raise ValueError(f"Need at least 30 observations for {test} test, got {n}")
    if not isinstance(model_errors_dict, Mapping):
        raise TypeError(
            "model_errors_dict must map each model's name to its errors, "
            f"got {type(model_errors_dict).__name__}"
        )
    if not model_errors_dict:
        raise ValueError("Need at least one model in model_errors_dict")
    if "benchmark" in model_errors_dict:
        raise ValueError(
            'model_errors_dict has a model named "benchmark". That key of mean_losses is '
            "taken by the benchmark; rename the model."
        )
    if not _is_integer(n_bootstrap) or n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be a positive integer, got {n_bootstrap!r}")

    # Names and columns from one pass: a mapping may iterate in another order than items().
    names, columns = [], []
    for name, errors in model_errors_dict.items():
        column = as_vector(errors, f"model_errors_dict[{name!r}]", allow_empty=True)
        if len(column) != n:
            raise ValueError(f"Model {name} has {len(column)} errors, expected {n}")
        names.append(name)
        columns.append(column)
    model_errors = np.column_stack(columns)
    _require_usable_errors(benchmark, model_errors, loss)

    transform = np.square if loss == "squared" else np.abs
    # What is reported is plain arithmetic on the errors as given: within the bounds
    # checked above no square overflows.
    mean_losses = {"benchmark": float(np.mean(transform(benchmark)))}
    raw_means = transform(model_errors).mean(axis=0)
    mean_losses.update({name: float(m) for name, m in zip(names, raw_means)})
    # The models are ranked on their own scale, which the benchmark's size cannot hide.
    own_unit = arch_scale(float(np.abs(model_errors).max()))
    best_model = _best_model(tuple(names), transform(model_errors / own_unit))

    # For the tests, the errors are divided by a power of two near the largest of them
    # before the loss is taken, so that no square overflows and none loses its digits to
    # underflow.
    unit = arch_scale(max(float(np.abs(benchmark).max()), float(np.abs(model_errors).max())))
    inputs = _SnoopingInputs.from_losses(
        tuple(names),
        transform(benchmark / unit),
        transform(model_errors / unit),
        loss=loss,
        loss_unit=unit * unit if loss == "squared" else unit,
        block_length=_snooping_block_length(block_length, horizon, n),
        n_bootstrap=int(n_bootstrap),
        mean_losses=mean_losses,
        best_model=best_model,
    )
    _require_varying_differentials(inputs)
    _require_resolvable_spreads(inputs)
    _warn_about_ties(inputs)
    return inputs


# The largest absolute error the two tests accept, and for each loss the smallest one
# (when it is not zero). Outside these bounds a mean loss cannot be returned with all
# its digits. The computation itself does not depend on the size of the errors.
_LARGEST_ERROR = 1e150
_SMALLEST_ERROR = {"squared": 1e-140, "absolute": 1e-280}


def _require_usable_errors(benchmark: np.ndarray, model_errors: np.ndarray, loss: str) -> None:
    """
    Raise ``ValueError`` for errors that are infinite, or too large or small to report.

    The tests do not depend on a common scale of the errors, so the message says to
    divide or multiply all of them by one constant.

    Examples
    --------
    >>> import numpy as np
    >>> _require_usable_errors(np.array([1.0, -2.0]), np.array([[0.5], [1.5]]), "squared")
    >>> _require_usable_errors(np.array([1e200, 1.0]), np.array([[0.5], [1.5]]), "squared")
    Traceback (most recent call last):
        ...
    ValueError: The largest absolute error is 1e+200, above 1e+150. Divide all errors by one constant.
    """
    if not (np.isfinite(benchmark).all() and np.isfinite(model_errors).all()):
        raise ValueError(
            "benchmark_errors and model_errors_dict must hold finite values; found an infinity."
        )
    largest = max(float(np.abs(benchmark).max()), float(np.abs(model_errors).max()))
    if largest > _LARGEST_ERROR:
        raise ValueError(
            f"The largest absolute error is {largest!r}, above {_LARGEST_ERROR:g}. "
            "Divide all errors by one constant."
        )
    if 0.0 < largest < _SMALLEST_ERROR[loss]:
        raise ValueError(
            f"The largest absolute error is {largest!r}, below {_SMALLEST_ERROR[loss]:g}: "
            "the mean losses would have too few digits left. Multiply all errors by one "
            "constant."
        )


def _require_varying_differentials(inputs: _SnoopingInputs) -> None:
    """
    Raise ``ValueError`` naming each model whose loss differential does not vary.

    A model identical to the benchmark has a differential of zero in every period.
    Its variance is zero, a studentized statistic does not exist, and the p-values
    of the other models are not reliable while it is included.

    "Does not vary" means one of two things.

    - Within the rounding error of the losses. A squared loss is known to half a
      unit in its last place, so a differential is known to
      ``eps / 2 * (benchmark loss + model loss)`` in each period. Four times that is
      allowed. If one number lies within that distance of the differential in every
      period, the differential is that number plus rounding. An absolute loss is
      exact, so for it this means: equal in every period.
    - Too little for the variance to be computed: a range below 64 units in the
      last place of the largest differential.

    Examples
    --------
    >>> import numpy as np
    >>> loss = np.arange(1.0, 41.0)
    >>> _require_varying_differentials(_SnoopingInputs.from_losses(("m",), loss, loss[:, None]))
    Traceback (most recent call last):
        ...
    ValueError: The loss differential of ['m'] is constant up to the rounding error of the \
losses, for example because the model is identical to the benchmark. Its variance is 0 and \
its test statistic does not exist. Remove these models before testing.
    """
    d = inputs.loss_differentials
    eps = np.finfo(float).eps
    slack = np.zeros_like(d)
    if inputs.loss == "squared":
        slack = 2 * eps * (inputs.benchmark_loss[:, None] + inputs.model_losses)
    within_rounding = (d - slack).max(axis=0) <= (d + slack).min(axis=0)
    unresolved = np.ptp(d, axis=0) <= 64 * eps * np.abs(d).max(axis=0)
    constant = within_rounding | unresolved
    if constant.any():
        names = [name for name, flag in zip(inputs.names, constant) if flag]
        raise ValueError(
            f"The loss differential of {names} is constant up to the rounding error of the "
            "losses, for example because the model is identical to the benchmark. Its "
            "variance is 0 and its test statistic does not exist. Remove these models "
            "before testing."
        )


# A loss differential has to vary by at least this share of the largest loss.
_SMALLEST_RELATIVE_SPREAD = 1e-100


def _require_resolvable_spreads(inputs: _SnoopingInputs) -> None:
    """
    Raise ``ValueError`` when a loss differential is dwarfed by the largest loss.

    Each loss differential is divided by the smallest spread among the models before
    its variance is taken, and the variance needs squares. A model whose spread (the
    mean absolute deviation of its loss differential) is below 1e-100 of the largest
    loss in the data leaves no room for both: either another model's losses are that
    many times larger, or one observation is. The limit is far inside the range of
    the arithmetic, so that long series and sums of squares stay finite.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> benchmark, model = rng.standard_normal(40) ** 2, rng.standard_normal(40) ** 2
    >>> _require_resolvable_spreads(_SnoopingInputs.from_losses(("m",), benchmark, model[:, None]))
    >>> both = np.column_stack([model, 1e120 * model])
    >>> _require_resolvable_spreads(_SnoopingInputs.from_losses(("m", "huge"), benchmark, both))
    Traceback (most recent call last):
        ...
    ValueError: The loss differentials of ['m'] vary by less than 1e-100 of the largest loss \
in the data, which is a loss of 'huge'. The arithmetic cannot hold both. Test the models with \
the small and with the large losses apart, or remove the observation that dwarfs the others.
    """
    largest_by_column = np.r_[inputs.benchmark_loss.max(), inputs.model_losses.max(axis=0)]
    largest = float(largest_by_column.max())
    too_small = ~(inputs.spreads >= _SMALLEST_RELATIVE_SPREAD * largest)
    if too_small.any():
        names = [name for name, flag in zip(inputs.names, too_small) if flag]
        holder = ("the benchmark", *(repr(name) for name in inputs.names))[
            int(np.argmax(largest_by_column))
        ]
        raise ValueError(
            f"The loss differentials of {names} vary by less than "
            f"{_SMALLEST_RELATIVE_SPREAD:g} of the largest loss in the data, which is a loss "
            f"of {holder}. The arithmetic cannot hold both. Test the models with the small "
            "and with the large losses apart, or remove the observation that dwarfs the "
            "others."
        )


# A loss differential with fewer distinct values than this, or with one value in at least
# this share of the periods, can produce bootstrap draws that tie with the statistic.
_MIN_DISTINCT_DIFFERENTIALS = 20
_LARGEST_SHARE_OF_ONE_VALUE = 0.9


def _warn_about_ties(inputs: _SnoopingInputs) -> None:
    """
    Warn when bootstrap draws can equal the observed statistic exactly.

    That happens when a loss differential takes few distinct values, as with 0/1
    losses, or is one value (usually 0) in most periods: the bootstrap means then
    lie on a grid. arch counts a tie as "not larger", so the p-value leaves the ties
    out, and rounding in the data (other units, say) can move draws across the tie.
    With a differential of -1, 0 or 1 whose mean is 0, multiplying the errors by 0.1
    moved the p-value by 0.14 when 10 of 500 observations were not zero, and by 0.03
    when 250 were (``docs/audits/evidence_2.6.0/arch_delegation/units_and_ties.py``).

    The two conditions are a heuristic. They do not find every data set with ties.

    Examples
    --------
    >>> import numpy as np
    >>> import warnings
    >>> hits = (np.arange(40) % 2).astype(float)
    >>> inputs = _SnoopingInputs.from_losses(("m",), hits, hits[::-1].copy()[:, None])
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     _warn_about_ties(inputs)
    >>> str(caught[0].message)[:74]
    "Bootstrap draws can equal the observed statistic exactly for 'm' (2 distin"
    """
    found = []
    for k, name in enumerate(inputs.names):
        counts = np.unique(inputs.loss_differentials[:, k], return_counts=True)[1]
        share = float(counts.max()) / inputs.n
        if counts.size < _MIN_DISTINCT_DIFFERENTIALS or share >= _LARGEST_SHARE_OF_ONE_VALUE:
            found.append(
                f"{name!r} ({counts.size} distinct values of the loss differential, the most "
                f"frequent in {share:.0%} of the periods)"
            )
    if found:
        warnings.warn(
            f"Bootstrap draws can equal the observed statistic exactly for {', '.join(found)}. "
            "Such ties are counted as not exceeding it, so the p-value leaves them out and "
            "can change with the rounding of the data.",
            UserWarning,
            stacklevel=find_stack_level(),
        )


def _stationary_bootstrap_variance(x: np.ndarray, block_size: int) -> np.ndarray:
    """
    Long-run variance of each column of ``x`` that the stationary bootstrap implies.

    The variance of sqrt(n) times the sample mean under the stationary bootstrap
    with mean block length ``block_size`` is R(0) + 2 * sum_i w(i) R(i), where R is
    the sample autocovariance and
    w(i) = (1 - i/n) (1 - p)^i + (i/n) (1 - p)^(n - i), with p = 1 / block_size
    (Politis & Romano 1994; Hansen 2005, p. 372). This is the estimate arch uses to
    studentize the SPA statistic.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([[1.0], [3.0], [2.0], [5.0], [4.0]])
    >>> # With blocks of one row the bootstrap is i.i.d., and the variance is R(0).
    >>> bool(np.isclose(_stationary_bootstrap_variance(x, 1)[0], x.var()))
    True
    """
    n = x.shape[0]
    # Centred twice, as arch does: the second pass removes the rounding error of the
    # first, which matters when the spread is small next to the level.
    centred = x - x.mean(axis=0)
    centred = centred - centred.mean(axis=0)
    # Autocovariances R(0..n-1) of every column from one padded FFT (no wrap-around).
    spectrum = np.fft.rfft(centred, n=2 * n, axis=0)
    autocov = np.fft.irfft(spectrum.real**2 + spectrum.imag**2, n=2 * n, axis=0)[:n] / n
    lags = np.arange(n, dtype=float)
    keep = 1.0 - 1.0 / block_size
    weights = (1.0 - lags / n) * keep**lags + (lags / n) * keep ** (n - lags)
    variance = autocov[0] + 2.0 * (weights[1:] @ autocov[1:])
    return cast(np.ndarray, np.maximum(variance, 0.0))


def _arch_spa_pvalues(
    inputs: _SnoopingInputs,
    *,
    studentize: bool,
    rng: np.random.Generator | int | None,
    needed_by: str,
) -> dict[str, float]:
    """
    Run ``arch.bootstrap.SPA`` on the loss differentials and return its three p-values.

    arch uses the benchmark's and the models' losses only through their difference.
    It is given a benchmark of zeros and the negated loss differentials, divided by
    ``inputs.scale`` (see there). A loss that the benchmark and a model share in one
    period has then cancelled before the division, which could overflow on it.
    """
    bootstrap = import_arch("bootstrap", needed_by=needed_by)
    # arch seeds an int with numpy.random.default_rng and draws from a RandomState itself, so
    # the seed is handed on as it is, once checked
    check_seed(rng)
    test = bootstrap.SPA(
        np.zeros(inputs.n),
        -(inputs.loss_differentials / inputs.scale),
        block_size=inputs.block_length,
        reps=inputs.n_bootstrap,
        bootstrap="stationary",
        studentize=studentize,
        seed=rng,
    )
    test.compute()
    return {kind: float(value) for kind, value in test.pvalues.items()}


@renamed_keywords(h="horizon", block_size="block_length", random_state="rng")
@keyword_only_after(0)
def reality_check_test(
    benchmark_errors: ArrayLike,
    model_errors_dict: dict[str, np.ndarray],
    horizon: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
    n_bootstrap: int = 1000,
    block_length: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> RealityCheckResult:
    """
    White's Reality Check for data snooping.

    Tests H₀: No model has superior predictive ability over benchmark.

    When comparing k models against a benchmark, conducting k pairwise tests
    inflates Type I error. The Reality Check controls the family-wise error rate
    by bootstrapping the maximum over the models, which accounts for their
    correlation.

    The bootstrap is that of ``arch.bootstrap.SPA(studentize=False)``, whose upper
    p-value is White's. The function needs the ``arch`` extra
    (``pip install 'temporalcv[arch]'``).

    Parameters
    ----------
    benchmark_errors : np.ndarray
        Forecast errors from benchmark model (y - ŷ_benchmark)
    model_errors_dict : dict
        Dictionary mapping model names to error arrays. No model may be named
        "benchmark".
    horizon : int, default=1
        Forecast horizon h. It sets the smallest block length: the loss differential
        of an h-step forecast is autocorrelated up to lag h - 1.
    loss : str, default="squared"
        Loss function: "squared" or "absolute"
    n_bootstrap : int, default=1000
        Number of bootstrap replications
    block_length : int, optional
        Mean block length of the stationary bootstrap, from ``horizon`` to the number
        of observations. Default: ``max(floor(sqrt(n)), horizon)``.
    rng : numpy.random.Generator, int or None, optional
        Seed of the bootstrap: an int gives the same p-values at every call, a Generator is
        drawn from and advances, and None draws new ones.

    Returns
    -------
    RealityCheckResult
        Test statistic, p-value, and best model

    Raises
    ------
    ImportError
        If arch is not installed, or is older than 9.0.
    ValueError
        For fewer than 30 observations, no model, a model named "benchmark",
        errors that are missing, infinite or of another length, a model whose
        loss differential is constant, or an option out of range. Also for
        sizes the arithmetic cannot hold: a largest absolute error above 1e150,
        or below 1e-140 with squared loss (1e-280 with absolute loss), and a
        model whose loss differential varies by less than 1e-100 of the
        largest loss in the data.
    TypeError
        If ``model_errors_dict`` is not a mapping.

    Warns
    -----
    UserWarning
        If a loss differential takes fewer than 20 distinct values, or is one
        value in at least 90% of the periods: bootstrap draws can then tie with
        the statistic, and the p-value can change with the rounding of the data.

    Notes
    -----
    [T1] The test statistic is:
        V_RC = max_{k=1,...,m} √n × (L̄_benchmark - L̄_k)

    It is not studentized (White 2000). The p-value is the share of stationary
    bootstrap draws (Politis & Romano 1994) in which the maximum of the recentred
    mean loss differentials exceeds the observed maximum.

    A significant result (p < α) means at least one model beats the benchmark
    after accounting for data snooping bias. One model with a large variance can
    hide a better one, because the statistic is not studentized; ``spa_test``
    does not have that weakness.

    The default block length is arch's, floor(sqrt(n)); through 2.5.0 it was
    floor(n^(1/3)). See the notes of ``spa_test`` for the rejection rates
    that decided between the two.

    Until 2.5.0 the statistic was studentized and re-studentized in each draw,
    so the p-value was not White's: 0.2324 where White's is 0.544 on one data
    set of 500 observations with 41 models (audit of 2026-12-08, 16 E5).

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> persistence_errors = rng.normal(0.0, 1.5, n)  # benchmark
    >>> models = {
    ...     "ARIMA": rng.normal(0.0, 1.0, n),
    ...     "RF": rng.normal(0.0, 1.1, n),
    ...     "LSTM": rng.normal(0.0, 1.2, n),
    ... }
    >>> result = reality_check_test(
    ...     benchmark_errors=persistence_errors,
    ...     model_errors_dict=models,
    ...     n_bootstrap=200,
    ...     rng=0,
    ... )
    >>> 0.0 <= result.pvalue <= 1.0
    True
    >>> result.best_model in models
    True

    References
    ----------
    [T1] White, H. (2000). A Reality Check for Data Snooping.
         Econometrica, 68(5), 1097-1126.
    [T1] Politis, D.N. & Romano, J.P. (1994). The Stationary Bootstrap.
         JASA, 89(428), 1303-1313.
    """
    inputs = _snooping_inputs(
        benchmark_errors, model_errors_dict, horizon, loss, n_bootstrap, block_length, "RC"
    )
    pvalues = _arch_spa_pvalues(inputs, studentize=False, rng=rng, needed_by="reality_check_test")
    # In the units of the loss: the differentials were computed on rescaled errors. The
    # unit is restored last, so that a statistic at the edge of the range does not
    # underflow on the way.
    scaled_means = inputs.loss_unit * (np.sqrt(inputs.n) * inputs.loss_differentials.mean(axis=0))
    individual_stats = {name: float(v) for name, v in zip(inputs.names, scaled_means)}

    return RealityCheckResult(
        statistic=float(scaled_means.max()),
        pvalue=pvalues["upper"],
        best_model=inputs.best_model,
        individual_statistics=individual_stats,
        mean_losses=inputs.mean_losses,
        n_bootstrap=inputs.n_bootstrap,
        block_length=inputs.block_length,
        n=inputs.n,
    )


@renamed_keywords(h="horizon", block_size="block_length", random_state="rng")
@keyword_only_after(0)
def spa_test(
    benchmark_errors: ArrayLike,
    model_errors_dict: dict[str, np.ndarray],
    horizon: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
    n_bootstrap: int = 1000,
    block_length: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> SPATestResult:
    """
    Hansen's Superior Predictive Ability (SPA) test.

    An improved version of White's Reality Check that:
    1. Uses studentization (divides by model-specific standard errors)
    2. Recenters null distribution to remove influence of poor models

    The bootstrap is that of ``arch.bootstrap.SPA``, so the function needs the
    ``arch`` extra (``pip install 'temporalcv[arch]'``).

    Parameters
    ----------
    benchmark_errors : np.ndarray
        Forecast errors from benchmark model
    model_errors_dict : dict
        Dictionary mapping model names to error arrays. No model may be named
        "benchmark".
    horizon : int, default=1
        Forecast horizon h. It sets the smallest block length: the loss differential
        of an h-step forecast is autocorrelated up to lag h - 1.
    loss : str, default="squared"
        Loss function: "squared" or "absolute"
    n_bootstrap : int, default=1000
        Number of bootstrap replications
    block_length : int, optional
        Mean block length of the stationary bootstrap, from ``horizon`` to the number
        of observations. Default: ``max(floor(sqrt(n)), horizon)``. The same length sets
        the kernel of the variance that studentizes the statistic.
    rng : numpy.random.Generator, int or None, optional
        Seed of the bootstrap: an int gives the same p-values at every call, a Generator is
        drawn from and advances, and None draws new ones.

    Returns
    -------
    SPATestResult
        Test statistic and three p-values (consistent, lower, upper)

    Raises
    ------
    ImportError
        If arch is not installed, or is older than 9.0.
    ValueError
        For fewer than 30 observations, no model, a model named "benchmark",
        errors that are missing, infinite or of another length, a model whose
        loss differential is constant, or an option out of range. Also for
        sizes the arithmetic cannot hold: a largest absolute error above 1e150,
        or below 1e-140 with squared loss (1e-280 with absolute loss), and a
        model whose loss differential varies by less than 1e-100 of the
        largest loss in the data.
    TypeError
        If ``model_errors_dict`` is not a mapping.

    Warns
    -----
    UserWarning
        If a loss differential takes fewer than 20 distinct values, or is one
        value in at least 90% of the periods: bootstrap draws can then tie with
        the statistic, and the p-value can change with the rounding of the data.

    Notes
    -----
    [T1] The statistic is T_SPA = max_k √n d̄_k / ω̂_k, where d̄_k is the mean loss
    differential of model k and ω̂_k² is the long-run variance that the stationary
    bootstrap implies (Hansen 2005, p. 372).

    Three p-values allow sensitivity analysis, and
    ``pvalue_lower <= pvalue_consistent <= pvalue_upper``:
    - pvalue (= pvalue_consistent): the one Hansen recommends
    - pvalue_lower: liberal; a model that is worse in sample keeps its negative
      mean in the bootstrap, so it seldom sets the maximum
    - pvalue_upper: conservative; every model is recentred at zero, like the
      Reality Check

    Two conventions are arch's and differ from the 2005 paper. arch estimates the
    standard error again in each bootstrap draw (Hansen uses the one of the
    sample), and it does not floor the statistic at zero. In the audit of
    2026-12-08 (16 E5) the first convention moved the consistent p-value by less
    than 0.01 on three data sets, and under a null with 20 models it rejected at
    5.4% where the fixed standard error rejected at 8.8% (500 data sets).

    The default block length is arch's, floor(sqrt(n)); through 2.5.0 it was
    floor(n^(1/3)). With 5 models on the null and AR(1) errors of coefficient 0,
    0.5, 0.8 and 0.9, at 100 and at 500 observations, the consistent p-value
    rejected at a nominal 5% in 6.0% to 7.0% of 2,000 data sets with
    floor(sqrt(n)), and in 5.6% to 13.3% with floor(n^(1/3)); the 13.3% is at
    coefficient 0.9 with 100 observations
    (``docs/audits/evidence_2.6.0/arch_delegation/block_length_rule.py``).

    Until 2.5.0 the main p-value added the observed statistic to the bootstrap
    draws: it stayed near 0.5 for a model that was clearly better, and rejected
    in none of 500 simulated data sets. The statistic was also sqrt(n) too large.

    The result does not depend on the units of the errors: multiplying every
    error by a power of two changes nothing, and by another constant only what
    its rounding changes. arch alone does depend on the units for losses of the
    order of 1e-16 or less, where its lower bound on the standard error (machine
    epsilon) acts, so the errors and the loss differentials are divided by powers
    of two before they reach arch. One exception is warned about: a loss
    differential with few distinct values, as with 0/1 losses, or with one value
    in most periods, for which bootstrap draws can tie with the observed statistic.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> n = 100
    >>> persistence_errors = rng.normal(0.0, 1.5, n)  # benchmark
    >>> models = {
    ...     "ARIMA": rng.normal(0.0, 1.0, n),
    ...     "RF": rng.normal(0.0, 1.1, n),
    ... }
    >>> result = spa_test(
    ...     benchmark_errors=persistence_errors,
    ...     model_errors_dict=models,
    ...     n_bootstrap=200,
    ...     rng=0,
    ... )
    >>> result.pvalue_lower <= result.pvalue <= result.pvalue_upper
    True
    >>> result.best_model
    'ARIMA'

    References
    ----------
    [T1] Hansen, P.R. (2005). A Test for Superior Predictive Ability.
         Journal of Business & Economic Statistics, 23(4), 365-380.
    [T1] Politis, D.N. & Romano, J.P. (1994). The Stationary Bootstrap.
         JASA, 89(428), 1303-1313.
    """
    inputs = _snooping_inputs(
        benchmark_errors, model_errors_dict, horizon, loss, n_bootstrap, block_length, "SPA"
    )
    # On the scale that arch computes with: the statistic does not depend on it. Checked
    # before the bootstrap, which would draw from a Generator that is passed as rng.
    d = inputs.loss_differentials / inputs.scale
    std_err = np.sqrt(_stationary_bootstrap_variance(d, inputs.block_length) / inputs.n)
    if not (std_err > 0.0).all():
        names = [name for name, se in zip(inputs.names, std_err) if not se > 0.0]
        raise ValueError(
            f"The long-run variance of the loss differential of {names} is 0 at block length "
            f"{inputs.block_length}, so its studentized statistic does not exist."
        )
    pvalues = _arch_spa_pvalues(inputs, studentize=True, rng=rng, needed_by="spa_test")
    studentized = d.mean(axis=0) / std_err
    individual_stats = {name: float(v) for name, v in zip(inputs.names, studentized)}

    return SPATestResult(
        statistic=float(studentized.max()),
        pvalue=pvalues["consistent"],
        pvalue_consistent=pvalues["consistent"],
        pvalue_lower=pvalues["lower"],
        pvalue_upper=pvalues["upper"],
        best_model=inputs.best_model,
        individual_statistics=individual_stats,
        mean_losses=inputs.mean_losses,
        n_bootstrap=inputs.n_bootstrap,
        block_length=inputs.block_length,
        n=inputs.n,
    )


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Result classes
    "DMTestResult",
    "PTTestResult",
    "GWTestResult",
    "CWTestResult",
    "MultiModelComparisonResult",
    "MultiHorizonResult",
    "MultiModelHorizonResult",
    "EncompassingTestResult",
    "BidirectionalEncompassingResult",
    "RealityCheckResult",
    "SPATestResult",
    # Tests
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
    # Utilities
    "compute_hac_variance",
    "compute_self_normalized_variance",
]
