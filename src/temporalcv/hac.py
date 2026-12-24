"""
HAC (Heteroskedasticity and Autocorrelation Consistent) Covariance Estimation.

Newey-West and related HAC estimators for valid inference with serially
correlated residuals or scores: kernel weights (Bartlett/Parzen/Quadratic
Spectral), automatic bandwidth selection, a **matrix-accepting** long-run
covariance core (panel-ready), and mean / regression-sandwich standard
errors with optional AR(1) prewhitening.

Ported and modernized from ``dml_ts/dml/hac.py`` (v2.0, issue #9): functions
plus a frozen ``HACResult`` — no stateful estimator class. Value-parity with
the dml_ts implementation is pinned by golden tests for every path that was
correct upstream; deliberate deviations (each found during the port review,
all fail-loud where dml_ts was silent or broken) are listed below.

Deviations from dml_ts (deliberate, documented)
-----------------------------------------------
1. ``HACResult`` carries BOTH ``long_run_variance`` (the long-run variance
   Omega of the series) and ``variance`` (Omega/n — the variance of the MEAN).
   dml_ts's ``get_variance()`` was ambiguous about Omega vs Omega/n, which
   led its own consumer to divide by n twice (dml_ts issue #7:
   TemporalPLRDML standard errors understated by sqrt(n)). **``se`` here is
   the standard error of the mean — never divide it (or ``variance``) by n
   again.**
2. Prewhitening WORKS here. In dml_ts, ``prewhiten=True`` with a design
   matrix always raised (whitened residuals length n-1 vs n rows of X) and
   mean-mode prewhitening never recolored (wrong scale). Here: DEMEAN, fit
   ``e_t -> u_t = e_t - phi*e_{t-1}``, select the (auto) bandwidth on the
   WHITENED series (Andrews & Monahan 1992), estimate, then recolor by
   ``1/(1-phi)^2`` in both modes; X is row-aligned (first row dropped).
   This is *scalar* AR(1) prewhitening of the residuals with a scalar
   recoloring factor — a simplification of full Andrews-Monahan VAR(1)
   prewhitening of the score series. (Demeaning before the phi fit is
   essential: on a nonzero-mean series an un-demeaned fit drives
   phi -> 1 and inflates the recolored SE ~50x — found by review.)
   The whitened sample has n-1 observations while ``variance`` divides by
   the original n, an O(1/n) effect that is asymptotically negligible.
3. A singular ``X'X`` raises ``ValueError`` (dml_ts silently produced
   garbage: ``np.linalg.inv`` does not reliably raise on float-singular
   input, and dml_ts's pseudo-inverse fallback fired only for exact
   singularity).
4. A NEGATIVE long-run variance estimate raises in BOTH modes, as does any
   negative sandwich diagonal — instead of dml_ts's silent
   ``max(0, .)`` clamp (mean-mode, yielding a lying ``se = 0``) or silent
   ``sqrt(negative) = NaN`` (sandwich mode). Every kernel here gives a
   positive semi-definite estimate in exact arithmetic (deviation 8), so a
   negative one comes from rounding, where the estimate is zero within it.
   A non-finite estimate (float64 overflow from huge inputs) also raises in
   all paths.
5. A matrix passed where a single series is required raises (dml_ts
   ``ravel()``-ed, silently concatenating columns into one series).
6. ``optimal_bandwidth(method="andrews", kernel="bartlett")`` uses the
   literature-correct Andrews (1991) constant ``alpha(1) =
   4*rho^2/(1-rho^2)^2`` for the Bartlett (order-1) kernel; dml_ts applied
   the order-2 constant ``alpha(2) = 4*rho^2/(1-rho)^4`` to ALL kernels,
   overestimating Bartlett bandwidths (e.g. 11 vs 6 on the reference
   series). Andrews+Bartlett bandwidths therefore deliberately DIFFER from
   dml_ts. ``rho`` is estimated by the lag-1 sample autocorrelation.
7. ``bandwidth=None`` is not accepted (dml_ts silently mapped it to
   "andrews"); pass an int or an explicit method string.
8. At a bandwidth above 0, the quadratic-spectral kernel weighs every lag of
   the sample with ``QS(j / (bandwidth + 1))``, as Andrews (1991) does, and
   R's ``sandwich`` (``kernHAC`` with ``bw = bandwidth + 1``) up to its last
   weight above ``1e-7``, after which R leaves the weights out. dml_ts, and temporalcv
   through 2.5.0, stopped the sum at the bandwidth: such weights are not of
   positive semi-definite type, and the estimate was negative in 11% of
   samples of an AR(1) with phi = -0.7, n = 40 and bandwidth 3 (#89).

Knowledge Tiers
---------------
[T1] Newey-West long-run variance / sandwich covariance and the Bartlett
     kernel's PSD guarantee (exact arithmetic; floating point can leave
     eigenvalues negative at round-off scale): Newey & West (1987). The
     Parzen and full-sum QS kernels are PSD for the same reason: their
     spectral windows are nonnegative (Andrews 1991).
[T1] Kernel choice and asymptotic optimality of QS: Andrews (1991).
[T2] Automatic bandwidth m = floor(T^(1/3)): a common heuristic at the
     Bartlett-optimal T^(1/3) growth rate (ported from dml_ts). Newey &
     West (1994) use 4*(T/100)^(2/9) as the pilot lag of their data-driven
     bandwidth; ``compute_hac_variance`` in statistical_tests uses it directly
     as the lag count, not here.
[T1] Andrews (1991) AR(1) plug-in (kernel-specific alpha constants) for
     the data-driven bandwidth option.
[T1] AR(1) prewhitening and recoloring: Andrews & Monahan (1992).

References
----------
[T1] Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite,
     heteroskedasticity and autocorrelation consistent covariance matrix.
     Econometrica, 55(3), 703-708.
[T1] Andrews, D. W. K. (1991). Heteroskedasticity and autocorrelation
     consistent covariance matrix estimation. Econometrica, 59(3), 817-858.
[T1] Andrews, D. W. K., & Monahan, J. C. (1992). An improved
     heteroskedasticity and autocorrelation consistent covariance matrix
     estimator. Econometrica, 60(4), 953-966.
[T1] Newey, W. K., & West, K. D. (1994). Automatic lag selection in
     covariance matrix estimation. Review of Economic Studies, 61(4), 631-653.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol

import numpy as np
from scipy import stats
from scipy.fft import dct
from scipy.linalg import solve_triangular

from temporalcv._integer import floor_cuberoot
from temporalcv._keyword_only import keyword_only_after
from temporalcv._serialization import result_to_dict
from temporalcv._typing import ArrayLike
from temporalcv._validation import check_option, check_option_or

__all__ = [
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
]

KernelName = Literal["bartlett", "parzen", "quadratic_spectral"]
BandwidthMethod = Literal["auto", "newey_west", "andrews", "llsw"]
Alternative = Literal["two-sided", "less", "greater"]


# ---------------------------------------------------------------------------
# Result object
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class HACResult:
    """
    Result of a HAC standard-error / covariance estimation.

    Attributes
    ----------
    se : float
        HAC standard error **of the mean / coefficient** — the final,
        directly usable standard error. Do NOT divide by n again.
    variance : float
        ``se**2``: the variance of the mean (mean-mode) or the leading
        diagonal element of the sandwich covariance (regression mode).
    long_run_variance : float | None
        The long-run variance Omega of the (possibly prewhitened-then-
        recolored) series — ``variance * n_samples`` in mean-mode; ``None``
        in regression mode (where the "meat" is a matrix, not a scalar).
    covariance : np.ndarray | None
        Full sandwich covariance matrix ``(k, k)`` in regression mode;
        ``None`` in mean-mode.
    bandwidth : int
        Bandwidth actually used (after auto-selection and clamping to one
        less than the working sample length — the whitened length ``n - 1``
        when ``prewhiten=True``). Lag j has weight ``w(j / (bandwidth + 1))``;
        Bartlett and Parzen weigh no lag beyond the bandwidth, and the
        quadratic-spectral kernel weighs every lag.
    kernel : str
        Kernel name used.
    n_samples : int
        Number of observations in the original (pre-whitening) series.
    effective_dof : float
        ``n_samples - bandwidth`` (heuristic effective degrees of freedom,
        kept for dml_ts parity).
    prewhitened : bool
        Whether AR(1) prewhitening/recoloring was applied.
    ar_coef : float | None
        The fitted AR(1) prewhitening coefficient (``None`` iff
        ``prewhitened`` is False).
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    se: float
    variance: float
    long_run_variance: float | None
    covariance: np.ndarray | None
    bandwidth: int
    kernel: str
    n_samples: int
    effective_dof: float
    prewhitened: bool
    ar_coef: float | None

    def __post_init__(self) -> None:
        if not np.isfinite(self.se) or self.se < 0:
            raise ValueError(f"se must be finite and >= 0, got {self.se}")
        if not np.isfinite(self.variance) or self.variance < 0:
            raise ValueError(f"variance must be finite and >= 0, got {self.variance}")
        if self.bandwidth < 0:
            raise ValueError(f"bandwidth must be >= 0, got {self.bandwidth}")
        if self.n_samples < 2:
            raise ValueError(f"n_samples must be >= 2, got {self.n_samples}")
        if self.covariance is not None:
            cov = self.covariance
            if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
                raise ValueError(f"covariance must be square 2-D, got shape {cov.shape}")
            if not np.all(np.isfinite(cov)):
                raise ValueError("covariance contains non-finite entries")
        if self.prewhitened != (self.ar_coef is not None):
            raise ValueError(
                f"ar_coef must be set iff prewhitened "
                f"(prewhitened={self.prewhitened}, ar_coef={self.ar_coef})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this HAC result."""
        return result_to_dict(self)

    @keyword_only_after(0)
    def fixed_b_critical_value(
        self, alpha: float = 0.05, alternative: Alternative = "two-sided"
    ) -> float:
        """
        Fixed-b critical value of a t-statistic built on this standard error.

        Kiefer and Vogelsang (2005) treat the bandwidth as the fixed fraction
        ``b = (bandwidth + 1) / n_samples`` of the sample, the weight of lag j
        being ``1 - j / (bandwidth + 1)``; see :func:`fixed_b_critical_value`.

        Parameters
        ----------
        alpha : float, default 0.05
            Level of the test: 0.20, 0.10, 0.05 or 0.02 for a two-sided test,
            0.10, 0.05, 0.025 or 0.01 for a one-sided one.
        alternative : {"two-sided", "less", "greater"}, default "two-sided"
            The alternative of the test.

        Returns
        -------
        float
            The critical value c > 0: reject where ``|t| > c``, ``t > c`` or
            ``t < -c``, by the alternative.

        Raises
        ------
        TypeError
            If ``alpha`` is not a real number, or is a boolean or a duration.
        ValueError
            If the kernel is not ``"bartlett"``, if the series was prewhitened
            (the table is for the Bartlett kernel on the series itself), if
            ``bandwidth + 1`` exceeds ``n_samples``, for an ``alpha`` the table
            has no column for, or for an unknown ``alternative``.

        Notes
        -----
        The critical value holds for the bandwidth as a fixed fraction of the
        sample. Kiefer and Vogelsang (2005, section 4.1) also use it at the
        realized fraction of Andrews' data-dependent bandwidth (``"andrews"``
        here). With positive serial correlation they find rejection rates closer
        to the nominal level than with normal critical values; with negative
        serial correlation the test tends to under-reject.

        Examples
        --------
        >>> rng = np.random.default_rng(0)
        >>> result = newey_west_se(residuals=rng.standard_normal(200), bandwidth="llsw")
        >>> result.bandwidth, round(result.fixed_b_critical_value(), 4)
        (18, 2.221)
        """
        if self.kernel != "bartlett":
            raise ValueError(
                "fixed-b critical values are tabulated for the Bartlett kernel; this "
                f"result used kernel={self.kernel!r}"
            )
        if self.prewhitened:
            raise ValueError(
                "fixed-b critical values are for the Bartlett kernel on the series itself; "
                "this result was prewhitened"
            )
        if self.bandwidth + 1 > self.n_samples:
            raise ValueError(
                f"bandwidth + 1 = {self.bandwidth + 1} exceeds n_samples = {self.n_samples}: "
                "the bandwidth is no fraction of the sample"
            )
        return fixed_b_critical_value(
            (self.bandwidth + 1) / self.n_samples, alpha=alpha, alternative=alternative
        )


# ---------------------------------------------------------------------------
# Fixed-b critical values (Kiefer & Vogelsang 2005)
# ---------------------------------------------------------------------------

# Table I of Kiefer and Vogelsang (2005), "A New Asymptotic Theory for Heteroskedasticity-
# Autocorrelation Robust Tests", Cornell CAE working paper 05-08 (January 2005), p. 24: right-tail
# critical values of the t-statistic with the Bartlett kernel and bandwidth M = bT, for
# b = 0.02, 0.04, ..., 1.0, at the 90%, 95%, 97.5% and 99% points. The value at b = 1 is
# analytical; the others come from 50,000 replications with Brownian motions approximated by
# partial sums of 1,000 normal draws. Copied from the paper's text, not retyped.
_FIXED_B_GRID: tuple[float, ...] = tuple(round(0.02 * k, 2) for k in range(1, 51))
_KIEFER_VOGELSANG_BARTLETT: dict[float, tuple[float, ...]] = {
    0.90: (
        1.323,
        1.343,
        1.368,
        1.390,
        1.414,
        1.442,
        1.469,
        1.498,
        1.529,
        1.563,
        1.587,
        1.615,
        1.644,
        1.674,
        1.709,
        1.737,
        1.767,
        1.796,
        1.830,
        1.865,
        1.901,
        1.931,
        1.963,
        1.994,
        2.022,
        2.053,
        2.086,
        2.117,
        2.149,
        2.183,
        2.211,
        2.242,
        2.272,
        2.297,
        2.325,
        2.359,
        2.389,
        2.418,
        2.450,
        2.477,
        2.506,
        2.533,
        2.560,
        2.591,
        2.618,
        2.649,
        2.678,
        2.706,
        2.733,
        2.740,
    ),
    0.95: (
        1.690,
        1.731,
        1.772,
        1.813,
        1.861,
        1.902,
        1.944,
        1.988,
        2.030,
        2.081,
        2.124,
        2.179,
        2.222,
        2.274,
        2.324,
        2.367,
        2.412,
        2.459,
        2.505,
        2.556,
        2.601,
        2.651,
        2.696,
        2.739,
        2.781,
        2.828,
        2.872,
        2.913,
        2.956,
        3.007,
        3.048,
        3.082,
        3.124,
        3.162,
        3.198,
        3.245,
        3.291,
        3.330,
        3.367,
        3.408,
        3.444,
        3.494,
        3.537,
        3.579,
        3.616,
        3.654,
        3.692,
        3.727,
        3.764,
        3.764,
    ),
    0.975: (
        2.018,
        2.072,
        2.125,
        2.179,
        2.235,
        2.296,
        2.355,
        2.417,
        2.481,
        2.553,
        2.617,
        2.678,
        2.736,
        2.805,
        2.878,
        2.930,
        2.999,
        3.067,
        3.129,
        3.192,
        3.253,
        3.318,
        3.382,
        3.447,
        3.514,
        3.567,
        3.636,
        3.684,
        3.740,
        3.783,
        3.834,
        3.880,
        3.934,
        3.995,
        4.054,
        4.101,
        4.153,
        4.208,
        4.260,
        4.312,
        4.367,
        4.417,
        4.470,
        4.524,
        4.568,
        4.617,
        4.664,
        4.713,
        4.764,
        4.771,
    ),
    0.99: (
        2.377,
        2.459,
        2.537,
        2.627,
        2.709,
        2.792,
        2.882,
        2.961,
        3.051,
        3.140,
        3.229,
        3.315,
        3.385,
        3.476,
        3.580,
        3.707,
        3.791,
        3.858,
        3.942,
        4.038,
        4.111,
        4.212,
        4.306,
        4.399,
        4.480,
        4.567,
        4.645,
        4.711,
        4.762,
        4.831,
        4.912,
        4.981,
        5.041,
        5.124,
        5.190,
        5.279,
        5.333,
        5.376,
        5.445,
        5.493,
        5.554,
        5.609,
        5.672,
        5.724,
        5.782,
        5.868,
        5.933,
        5.998,
        6.058,
        6.090,
    ),
}


def _read_only(values: tuple[float, ...]) -> np.ndarray:
    """
    Return ``values`` as a float64 array that cannot be written.

    Parameters
    ----------
    values : tuple of float
        The values.

    Returns
    -------
    np.ndarray
        A read-only array.

    Examples
    --------
    >>> _read_only((0.0, 1.0)).flags.writeable
    False
    """
    array = np.array(values, dtype=np.float64)
    array.flags.writeable = False
    return array


# The interpolation's abscissae and ordinates, built once: b = 0, where the limit is the
# standard normal, then the table's grid. Read-only, as the table is.
_FIXED_B_ABSCISSAE = _read_only((0.0, *_FIXED_B_GRID))
_FIXED_B_CURVES: dict[float, np.ndarray] = {
    point: _read_only((float(stats.norm.ppf(point)), *row))
    for point, row in _KIEFER_VOGELSANG_BARTLETT.items()
}


def _shown(value: object) -> str:
    """
    Return ``repr(value)``, or the name of its type where Python will not print it.

    An integer of more than 4,300 digits has no ``repr``.

    Parameters
    ----------
    value : object
        The value to show in a message.

    Returns
    -------
    str
        Its ``repr``, at most 60 characters, or ``"a value of type <name>"``.

    Examples
    --------
    >>> _shown(0.5), _shown(10**5000)
    ('0.5', 'a value of type int')
    """
    try:
        text = repr(value)
    except ValueError:
        return f"a value of type {type(value).__name__}"
    return text if len(text) <= 60 else f"a value of type {type(value).__name__}"


def _exact_real(value: object, name: str) -> Any:
    """
    Return a real number to compare exactly, after checking its type and that it is a number.

    A NumPy float of 64 bits or fewer is returned as the Python float that holds it exactly;
    any other real number is returned as itself, so that a bound is compared before the
    number is rounded to a float, as in :func:`temporalcv._validation.checked_threshold`.

    Parameters
    ----------
    value : object
        The value given: ``int``, ``float``, ``fractions.Fraction`` or a NumPy number, but
        not a boolean or a ``numpy.timedelta64``.
    name : str
        Its name, for the messages.

    Returns
    -------
    Any
        The number, ready for exact comparisons.

    Raises
    ------
    TypeError
        If ``value`` is not a real number, or is a boolean or a duration.
    ValueError
        If ``value`` is NaN.

    Examples
    --------
    >>> _exact_real(np.float32(0.5), "b")
    0.5
    """
    # numpy.timedelta64 is a numpy.signedinteger, and so a numbers.Real, but a duration.
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if isinstance(value, np.floating) and np.finfo(value.dtype).bits <= 64:
        value = float(value)
    if value != value:
        raise ValueError(f"{name} must be a number, got nan")
    return value


def _real_in_unit_interval(value: object, name: str) -> float:
    """
    Return a real number in (0, 1] as a float, or raise.

    The bounds are compared on the number itself, before it is rounded to a float.

    Parameters
    ----------
    value : object
        The number to check.
    name : str
        Its name, for the error messages.

    Returns
    -------
    float
        ``value`` as a float.

    Raises
    ------
    TypeError
        If ``value`` is not a real number, or is a boolean or a duration.
    ValueError
        If it is NaN, not in (0, 1], or a positive number that rounds to 0.0.

    Examples
    --------
    >>> _real_in_unit_interval(0.5, "b")
    0.5
    """
    exact = _exact_real(value, name)
    if not 0 < exact <= 1:
        raise ValueError(f"{name} must be in (0, 1], got {_shown(value)}")
    number = float(exact)
    if number == 0.0:
        raise ValueError(f"{name} must be in (0, 1], got a positive value that rounds to 0.0")
    return number


def _table_point(alpha: object, alternative: str) -> float:
    """
    Return the point of Kiefer and Vogelsang's table a test of this level uses.

    Parameters
    ----------
    alpha : object
        Level of the test.
    alternative : str
        ``"two-sided"``, ``"less"`` or ``"greater"``, already checked.

    Returns
    -------
    float
        0.90, 0.95, 0.975 or 0.99.

    Raises
    ------
    TypeError
        If ``alpha`` is not a real number, or is a boolean or a duration.
    ValueError
        If the table has no column for ``alpha``.

    Notes
    -----
    A level matches a column to within 1e-12, or to within four rounding units of the
    caller's float where that float is narrower: ``np.float32(0.05)`` is 0.05. The
    columns are 0.015 or more apart, so no tolerance here confuses two of them.

    Examples
    --------
    >>> _table_point(0.05, "two-sided"), _table_point(np.float32(0.05), "greater")
    (0.975, 0.95)
    """
    tolerance = 1e-12
    if isinstance(alpha, np.floating):
        tolerance = max(tolerance, 4.0 * float(np.finfo(alpha.dtype).eps))
    exact = _exact_real(alpha, "alpha")
    levels = "0.20, 0.10, 0.05, 0.02" if alternative == "two-sided" else "0.10, 0.05, 0.025, 0.01"
    message = (
        f"alpha={_shown(alpha)} has no column in Kiefer and Vogelsang's table: for a "
        f"{alternative} test it must be one of {levels}"
    )
    if not 0 < exact < 1:
        raise ValueError(message)
    tail = float(exact) / 2 if alternative == "two-sided" else float(exact)
    for point in _KIEFER_VOGELSANG_BARTLETT:
        if abs((1 - point) - tail) <= tolerance:
            return point
    raise ValueError(message)


def fixed_b_critical_value(
    b: float,
    *,
    alpha: float = 0.05,
    alternative: Alternative = "two-sided",
) -> float:
    """
    Fixed-b critical value of a t-statistic with a Bartlett-kernel (Newey-West) variance.

    Kiefer and Vogelsang (2005) keep the bandwidth a fixed fraction ``b`` of the sample.
    The t-statistic then has a nonstandard limit that depends on ``b`` and the kernel, and
    whose critical values grow with ``b``; with them a test holds its level better than with
    normal critical values. This function reads their Table I (Bartlett kernel, b = 0.02,
    0.04, ..., 1.0) and interpolates linearly between its points, as the paper recommends,
    and between b = 0, where the limit is the standard normal, and b = 0.02.

    Lazarus, Lewis, Stock and Watson (2018) recommend these critical values with the
    bandwidth ``bandwidth="llsw"`` (their truncation ``S = ceil(1.3 * sqrt(n))``).

    Parameters
    ----------
    b : float
        The bandwidth as a fraction of the sample, in (0, 1]: ``(bandwidth + 1) / n`` in
        this library's convention, where lag j has weight ``1 - j / (bandwidth + 1)``.
        :meth:`HACResult.fixed_b_critical_value` computes it.
    alpha : float, default 0.05
        Level of the test: 0.20, 0.10, 0.05 or 0.02 for a two-sided test, 0.10, 0.05,
        0.025 or 0.01 for a one-sided one (the table's 90, 95, 97.5 and 99% points).
    alternative : {"two-sided", "less", "greater"}, default "two-sided"
        The alternative of the test.

    Returns
    -------
    float
        The critical value c > 0: reject where ``|t| > c`` ("two-sided"), ``t > c``
        ("greater") or ``t < -c`` ("less").

    Raises
    ------
    TypeError
        If ``b`` or ``alpha`` is not a real number, or is a boolean or a duration.
    ValueError
        If ``b`` is not in (0, 1], if the table has no column for ``alpha``, or if
        ``alternative`` is unknown.

    Notes
    -----
    The values for ``b < 1`` carry the error of Kiefer and Vogelsang's 50,000 replications:
    a standard error of about 0.013 at the 97.5% point for the smallest ``b``, rising to
    0.04 near ``b = 1`` (0.018 and 0.07 at the 99% point). The values at ``b = 1`` are
    analytical. A reproduction with this library's estimator and 100,000 draws
    (``docs/audits/evidence_2.6.0/har/fixed_b_table.py``) agrees with every entry within
    2.02 standard errors, and with the analytical column within 0.01.

    The limit assumes stationary scores and, in a regression, regressors whose sample second
    moments settle, as in the model of Lazarus et al. (2018, equation (1)). A deterministic
    trend among the regressors changes the limit, and these critical values do not apply
    to it.

    References
    ----------
    Kiefer, N. M. and Vogelsang, T. J. (2005). A new asymptotic theory for
    heteroskedasticity-autocorrelation robust tests. Econometric Theory 21(6), 1130-1164.

    Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018). HAR inference:
    recommendations for practice. Journal of Business & Economic Statistics 36(4), 541-559.

    Examples
    --------
    >>> fixed_b_critical_value(0.1)
    2.235
    >>> round(fixed_b_critical_value(0.11), 4)
    2.2655
    >>> fixed_b_critical_value(0.5, alpha=0.05, alternative="greater")
    2.781
    """
    check_option("alternative", alternative, ("two-sided", "less", "greater"))
    fraction = _real_in_unit_interval(b, "b")
    point = _table_point(alpha, alternative)
    return float(np.interp(fraction, _FIXED_B_ABSCISSAE, _FIXED_B_CURVES[point]))


def _llsw_truncation(n: int) -> int:
    """
    Lazarus, Lewis, Stock and Watson's truncation ``S = ceil(1.3 * sqrt(n))``, exactly.

    ``S`` is the least integer with ``100 * S**2 >= 169 * n``, computed in integers.

    Parameters
    ----------
    n : int
        Number of observations, at least 1.

    Returns
    -------
    int
        ``S``: lags ``1, ..., S - 1`` get weight ``1 - j / S``.

    Examples
    --------
    >>> _llsw_truncation(200), _llsw_truncation(100), _llsw_truncation(500)
    (19, 13, 30)
    """
    least_square = (169 * n + 99) // 100
    return math.isqrt(least_square - 1) + 1


def _llsw_cosines(n: int) -> int:
    """
    Lazarus, Lewis, Stock and Watson's number of cosines ``floor(0.4 * n**(2/3))``, exactly.

    It is the greatest integer ``nu`` with ``125 * nu**3 <= 8 * n**2``.

    Parameters
    ----------
    n : int
        Number of observations, at least 1.

    Returns
    -------
    int
        ``nu``; 0 for ``n < 4``.

    Examples
    --------
    >>> _llsw_cosines(200), _llsw_cosines(500), _llsw_cosines(3), _llsw_cosines(4)
    (13, 25, 0, 1)
    """
    return floor_cuberoot(8 * n * n // 125)


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@keyword_only_after(0)
def bartlett_kernel(lag: int, bandwidth: int) -> float:
    """
    Bartlett (triangular) kernel weight: ``1 - |lag|/(bandwidth+1)``.

    The default HAC kernel — simple and guarantees a positive semi-definite
    estimate (Newey & West 1987).

    Returns 1.0 at lag 0 when ``bandwidth <= 0`` (only the variance term
    survives), and 0.0 beyond the bandwidth.
    """
    if bandwidth <= 0:
        return 1.0 if lag == 0 else 0.0
    if abs(lag) <= bandwidth:
        return 1.0 - abs(lag) / (bandwidth + 1)
    return 0.0


@keyword_only_after(0)
def parzen_kernel(lag: int, bandwidth: int) -> float:
    """
    Parzen kernel weight (flatter top than Bartlett; also PSD-guaranteeing).
    """
    if bandwidth <= 0:
        return 1.0 if lag == 0 else 0.0
    x = abs(lag) / (bandwidth + 1)
    if x <= 0.5:
        return 1.0 - 6 * x**2 + 6 * x**3
    elif x <= 1.0:
        return 2.0 * (1 - x) ** 3
    return 0.0


@keyword_only_after(0)
def quadratic_spectral_kernel(lag: int, bandwidth: int) -> float:
    """
    Quadratic spectral (QS) kernel weight, ``QS(lag / (bandwidth + 1))``.

    Asymptotically MSE-optimal (Andrews 1991). Its support is unbounded: the
    estimators here weigh every lag of the sample with it, as R's ``sandwich``
    does (``kernHAC`` with ``bw = bandwidth + 1``) up to its last weight above
    ``1e-7``, after which R leaves the weights out, and the estimate is then
    positive semi-definite, since the kernel's spectral window is nonnegative.
    Through 2.5.0 the sum stopped at the bandwidth, which is not of positive
    semi-definite type. Where ``lag / (bandwidth + 1)`` is above about 1.19
    some weights are negative; there every weight is at most about
    ``0.21 * ((bandwidth + 1) / lag)**2`` in size. ``bandwidth <= 0`` gives
    weight 0 to every nonzero lag, as for the other kernels (R's QS at
    ``bw = 1`` does not).
    """
    if lag == 0:
        return 1.0
    if bandwidth <= 0:
        return 0.0
    x = 6 * np.pi * lag / (5 * (bandwidth + 1))
    return float(_quadratic_spectral_weights(np.array([x]))[0])


# 3 (-1)**k (2k + 2) / (2k + 3)!, k = 8 down to 0: the series of 3 (sin x / x - cos x) / x**2
# in powers of x**2.
_QS_SERIES = (
    1 / 2252687044608000,
    -1 / 7410154752000,
    1 / 31135104000,
    -1 / 172972800,
    1 / 1330560,
    -1 / 15120,
    1 / 280,
    -1 / 10,
    1.0,
)


def _quadratic_spectral_weights(x: np.ndarray) -> np.ndarray:
    """
    ``3 (sin x / x - cos x) / x**2`` for each ``x > 0``, with an error below ``1e-15``.

    Below ``x = 1`` the two terms agree in their leading digits and their difference
    loses about ``2 log2(1 / x)`` bits (at bandwidth 100,000 the weight of lag 1 came out
    above 1). There the weight is the series ``sum_k 3 (-1)**k (2k + 2) x**(2k) / (2k + 3)!``
    to ``x**16``: the first term left out is below ``2**-59``, and the weight is within a
    unit in its last place.

    Examples
    --------
    >>> import numpy as np
    >>> weights = _quadratic_spectral_weights(np.array([1e-5, 0.5, 2.0]))
    >>> bool(weights[0] < 1.0), bool(np.isclose(weights[1], 3 * (np.sin(0.5) / 0.5 - np.cos(0.5)) / 0.25))
    (True, True)
    """
    small = x < 1.0
    weights = np.empty_like(x)
    square = x[small] ** 2
    series = np.zeros_like(square)
    for coefficient in _QS_SERIES:
        series = series * square + coefficient
    weights[small] = series
    large = x[~small]
    weights[~small] = 3 * (np.sin(large) / large - np.cos(large)) / large**2
    return weights


def _quadratic_spectral_sum(u: np.ndarray, bandwidth: int) -> np.ndarray:
    """
    ``sum_{s,t} QS(|s - t| / (bandwidth + 1)) * u_s u_t'`` over every pair of rows.

    That is ``n * (Gamma_0 + sum_{j=1}^{n-1} w_j (Gamma_j + Gamma_j'))``, with the
    biased (``1/n``) autocovariances of the rows of ``u``: ``U' T U``, with ``T`` the
    symmetric Toeplitz matrix of the weights. ``T U`` is formed by the fast Fourier
    transform of a circulant of size ``2n`` that contains ``T``, in
    ``O(k n log n)`` operations, and ``U' (T U)`` in ``O(k**2 n)``: not the
    ``O(k**2 n**2)`` of a sum over lags. Its rounding error is bounded in norm, by
    about ``eps log2(n)`` times the norms of ``u`` and of the weights, not term by term.

    Examples
    --------
    Three values, bandwidth 1: the weights of lags 1 and 2 are ``QS(1/2)`` and ``QS(1)``.

    >>> import numpy as np
    >>> u = np.array([[1.0], [-2.0], [0.5]])
    >>> w1, w2 = (
    ...     quadratic_spectral_kernel(lag=1, bandwidth=1),
    ...     quadratic_spectral_kernel(lag=2, bandwidth=1),
    ... )
    >>> direct = 5.25 + 2 * w1 * (-2.0 - 1.0) + 2 * w2 * 0.5
    >>> bool(np.isclose(_quadratic_spectral_sum(u, 1)[0, 0], direct, rtol=1e-14, atol=0))
    True
    """
    n = u.shape[0]
    lags = np.arange(1, n)
    x = 6 * np.pi * lags / (5 * (bandwidth + 1))
    weights = np.concatenate([[1.0], _quadratic_spectral_weights(x)])
    circulant = np.concatenate([weights, [0.0], weights[:0:-1]])
    spectrum = np.fft.rfft(circulant)
    weighted = np.fft.irfft(spectrum[:, None] * np.fft.rfft(u, n=2 * n, axis=0), n=2 * n, axis=0)
    total = u.T @ weighted[:n]
    return np.asarray(0.5 * total + 0.5 * total.T)  # halves first: no overflow near the largest


class _Kernel(Protocol):
    """A kernel of the package, called by keyword as its signature becomes in 3.0.0."""

    def __call__(self, *, lag: int, bandwidth: int) -> float: ...


_KERNELS: dict[str, _Kernel] = {
    "bartlett": bartlett_kernel,
    "parzen": parzen_kernel,
    "quadratic_spectral": quadratic_spectral_kernel,
}


_BANDWIDTH_METHODS = ("auto", "newey_west", "andrews", "llsw")


def _get_kernel(kernel: str) -> _Kernel:
    check_option("kernel", kernel, tuple(_KERNELS))
    return _KERNELS[kernel]


# ---------------------------------------------------------------------------
# Input hygiene
# ---------------------------------------------------------------------------


def _real_array(values: object, name: str) -> np.ndarray:
    """
    Return ``values`` as a float64 array, after checking that it holds real numbers.

    ``np.asarray(values, dtype=float)`` alone would take the value under a mask, turn a
    missing date (NaT) into a finite number, parse strings, and drop the imaginary part of
    a NumPy complex number held in an object array. Each of those is refused here.

    Parameters
    ----------
    values : object
        Array-like of booleans, integers or floats; an object array of real numbers.
    name : str
        Its name, for the messages.

    Returns
    -------
    np.ndarray
        ``values`` as float64, of the same shape.

    Raises
    ------
    ValueError
        If ``values`` is None or a masked array, holds a complex number, or holds anything
        but real numbers: a date, a duration, a string or another object.

    Examples
    --------
    >>> _real_array([1, 2.5, True], "x")
    array([1. , 2.5, 1. ])
    >>> _real_array(np.array(["2001-01-01"], dtype="datetime64[D]"), "X")
    Traceback (most recent call last):
        ...
    ValueError: X has dtype datetime64[D]; expected real numbers (a date, a duration or a string is not one)
    """
    if values is None:
        raise ValueError(f"{name} is None — expected numbers")
    if np.ma.isMaskedArray(values):
        raise ValueError(
            f"{name} is a masked array: a masked entry is not an observation, and converting it "
            "would use the value under the mask. Pass the observations, aligned and complete"
        )
    raw = np.asarray(values)
    complex_message = (
        f"{name} has complex values (dtype {raw.dtype}) — refusing to silently discard "
        "imaginary parts"
    )
    if raw.dtype.kind == "c":
        raise ValueError(complex_message)
    if raw.dtype.kind == "O":
        for item in raw.flat:
            if isinstance(item, numbers.Real) and not isinstance(item, np.timedelta64):
                continue
            if isinstance(item, numbers.Complex):
                raise ValueError(complex_message)
            raise ValueError(f"{name} holds a {type(item).__name__}; expected real numbers")
    elif raw.dtype.kind not in "biuf":
        raise ValueError(
            f"{name} has dtype {raw.dtype}; expected real numbers (a date, a duration or a "
            "string is not one)"
        )
    return np.asarray(raw, dtype=float)


def _as_series(x: ArrayLike, name: str) -> np.ndarray:
    """Normalize to a finite 1-D float series; refuse None/complex/matrix and non-numbers."""
    arr = _real_array(x, name)
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be a 1-D series, got shape {arr.shape} "
            f"(a matrix would be silently concatenated by ravel — pass one series)"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _refuse_llsw_with_prewhitening(bandwidth: object, prewhiten: bool) -> None:
    """
    Raise if ``bandwidth="llsw"`` comes with prewhitening.

    The rule and its fixed-b critical values are for the Bartlett kernel on the series
    itself; on a whitened series the rule would count one row fewer, and no critical
    value of the library applies to the recolored estimate.

    Parameters
    ----------
    bandwidth : object
        The bandwidth argument.
    prewhiten : bool
        The prewhitening argument.

    Raises
    ------
    ValueError
        If ``bandwidth == "llsw"`` and ``prewhiten`` is true.

    Examples
    --------
    >>> _refuse_llsw_with_prewhitening("llsw", False)
    """
    if prewhiten and isinstance(bandwidth, str) and bandwidth == "llsw":
        raise ValueError(
            "bandwidth='llsw' is for the Bartlett kernel on the series itself, with fixed-b "
            "critical values; it does not apply with prewhiten=True"
        )


def _resolve_bandwidth(bandwidth: int | str, series: np.ndarray, kernel: KernelName, n: int) -> int:
    """Resolve an int-or-method bandwidth and clamp to [0, n-1]."""
    if isinstance(bandwidth, str):
        if bandwidth not in _BANDWIDTH_METHODS:
            raise ValueError(
                "bandwidth must be an int >= 0 or one of 'auto', 'newey_west', 'andrews', 'llsw'; "
                f"got {bandwidth!r}."
            )
        bw = optimal_bandwidth(series, method=bandwidth, kernel=kernel)  # type: ignore[arg-type]
    elif isinstance(bandwidth, bool) or not isinstance(bandwidth, (int, np.integer)):
        raise TypeError(
            f"bandwidth must be an int or one of 'auto'/'newey_west'/'andrews'/'llsw', "
            f"got {type(bandwidth).__name__} ({bandwidth!r})"
        )
    else:
        bw = int(bandwidth)
        if bw < 0:
            raise ValueError(f"bandwidth must be >= 0, got {bw}")
    return max(0, min(bw, n - 1))


# ---------------------------------------------------------------------------
# Bandwidth selection
# ---------------------------------------------------------------------------


def optimal_bandwidth(
    residuals: ArrayLike,
    *,
    method: BandwidthMethod = "newey_west",
    kernel: KernelName = "bartlett",
) -> int:
    """
    Automatic lag-truncation bandwidth for HAC estimation.

    Parameters
    ----------
    residuals : ArrayLike
        1-D series (a matrix raises — pass one series).
    method : {"newey_west", "auto", "andrews", "llsw"}, default "newey_west"
        - ``"newey_west"`` / ``"auto"``: ``floor(T**(1/3))`` — a common
          heuristic at the Bartlett-optimal growth rate, ported from
          dml_ts (Newey & West 1994 use ``4*(T/100)**(2/9)`` as the
          pilot lag of their data-driven bandwidth, not as a bandwidth).
        - ``"andrews"``: AR(1) plug-in (Andrews 1991) with kernel-specific
          constants — ``alpha(1)`` for Bartlett, ``alpha(2)`` for
          Parzen/QS (dml_ts used ``alpha(2)`` everywhere; deviation #6).
          ``rho`` is the lag-1 sample autocorrelation; a (near-)constant
          series raises.
        - ``"llsw"``: ``ceil(1.3 * sqrt(T)) - 1``, the truncation
          ``S = ceil(1.3 * T**(1/2))`` of Lazarus, Lewis, Stock and Watson
          (2018, rule (3), rounded up as their footnote 3 says) in this
          library's convention, where lag j has weight
          ``1 - j / (bandwidth + 1)``. It is for the Bartlett kernel (another
          kernel raises), with fixed-b critical values
          (:meth:`HACResult.fixed_b_critical_value`): with normal critical
          values a large bandwidth over-rejects.
    kernel : {"bartlett", "parzen", "quadratic_spectral"}
        Kernel (affects the Andrews constants only).

    Returns
    -------
    int
        Bandwidth >= 0 (0 when fewer than 2 observations).

    Raises
    ------
    ValueError
        On unknown method/kernel, ``"llsw"`` with a kernel other than
        ``"bartlett"``, or non-1-D input. Both names are checked for every
        input, a series of fewer than 2 observations included.
    """
    # Both names are checked for EVERY call: before the short-series return below,
    # and for the methods that do not use the kernel.
    _get_kernel(kernel)
    check_option("method", method, _BANDWIDTH_METHODS)
    if method == "llsw" and kernel != "bartlett":
        raise ValueError(
            "method='llsw' is the rule of Lazarus, Lewis, Stock and Watson (2018) for the "
            f"Bartlett kernel, to be used with fixed-b critical values; got kernel={kernel!r}. "
            "For another kernel, pass an integer bandwidth"
        )
    arr = _as_series(residuals, "residuals")
    n = arr.size
    if n < 2:
        return 0

    if method in ("newey_west", "auto"):
        return floor_cuberoot(n)
    if method == "llsw":
        return min(_llsw_truncation(n) - 1, n - 1)

    # method == "andrews"
    if n < 3:
        return 0
    raw_rho = np.corrcoef(arr[:-1], arr[1:])[0, 1]
    if not np.isfinite(raw_rho):
        raise ValueError(
            "andrews bandwidth is undefined for a (near-)constant series (zero variance)"
        )
    rho = float(np.clip(raw_rho, -0.99, 0.99))
    if kernel == "bartlett":
        # Andrews (1991): order-1 kernel uses alpha(1) = 4 rho^2 / (1 - rho^2)^2.
        # dml_ts applied alpha(2) here too — deliberate deviation #6.
        alpha_den = (1 - rho**2) ** 2
        alpha = 0.0 if alpha_den < 1e-10 else 4 * rho**2 / alpha_den
        bw = int(1.1447 * (alpha * n) ** (1 / 3))
    else:
        # Order-2 kernels (Parzen, QS): alpha(2) = 4 rho^2 / (1 - rho)^4.
        alpha_den = (1 - rho) ** 4
        alpha = 0.0 if alpha_den < 1e-10 else 4 * rho**2 / alpha_den
        if kernel == "parzen":
            bw = int(2.6614 * (alpha * n) ** (1 / 5))
        else:  # quadratic_spectral
            bw = int(1.3221 * (alpha * n) ** (1 / 5))
    return max(0, min(bw, n - 1))


# ---------------------------------------------------------------------------
# Long-run (co)variance — the matrix-accepting core
# ---------------------------------------------------------------------------


def long_run_covariance(
    scores: ArrayLike,
    *,
    bandwidth: int | str = "newey_west",
    kernel: KernelName = "bartlett",
) -> np.ndarray:
    """
    Kernel-weighted long-run covariance of a score series — panel-ready.

    Computes ``Omega = Gamma_0 + sum_j w(j) * (Gamma_j + Gamma_j')`` over
    ``j = 1, ..., n - 1``, where ``Gamma_j = U[j:]' U[:-j] / n`` are the
    (biased, 1/n) autocovariance matrices of the column-demeaned scores.

    Parameters
    ----------
    scores : ArrayLike
        Score series, shape ``(n,)`` or ``(n, k)``. A 1-D series is treated
        as ``(n, 1)``.
    bandwidth : int | {"auto", "newey_west", "andrews", "llsw"}, default "newey_west"
        The kernel's scale: lag j has weight ``w(j / (bandwidth + 1))``.
        Bartlett and Parzen weigh no lag beyond it; the quadratic-spectral
        kernel weighs every lag. A bandwidth of n or more is taken as
        ``n - 1``. ``"andrews"`` requires ``k == 1`` (its AR(1) plug-in
        is defined for a single series); for matrices, compute a bandwidth
        explicitly on a chosen series and pass the int.
    kernel : {"bartlett", "parzen", "quadratic_spectral"}
        Kernel weights. Each gives a positive semi-definite estimate in exact
        arithmetic; rounding can leave an eigenvalue of a singular estimate
        slightly below zero (nothing is clamped here — validate with
        :func:`temporalcv.validators.psd` if that matters).

    Returns
    -------
    np.ndarray
        ``(k, k)`` long-run covariance — always 2-D, including ``(1, 1)``
        for a single series. NOT divided by n: this is Omega, the long-run
        covariance of the score process; the covariance of the score MEAN
        is ``Omega / n``.

    Raises
    ------
    ValueError
        On None/complex/non-finite input, a masked array, dates, durations or
        strings, ndim > 2, fewer than 2 rows, ``bandwidth="andrews"`` with
        ``k > 1``, or ``bandwidth="llsw"`` with a kernel other than
        ``"bartlett"``.
    """
    u = _real_array(scores, "scores")
    if u.ndim == 1:
        u = u.reshape(-1, 1)
    if u.ndim != 2:
        raise ValueError(f"scores must be (n,) or (n, k), got shape {u.shape}")
    if not np.all(np.isfinite(u)):
        raise ValueError("scores contains non-finite values")
    n, k = u.shape
    if n < 2:
        raise ValueError(f"Need at least 2 observations, got {n}")
    if isinstance(bandwidth, str) and bandwidth == "andrews" and k > 1:
        raise ValueError(
            "bandwidth='andrews' is defined for a single series (k=1); "
            "compute a bandwidth on a chosen series and pass the int"
        )

    bw_series = u[:, 0]
    bw = _resolve_bandwidth(bandwidth, bw_series, kernel, n)
    kernel_func = _get_kernel(kernel)

    u = u - u.mean(axis=0)
    if kernel == "quadratic_spectral" and bw > 0:
        omega = _quadratic_spectral_sum(u, bw) / n
    else:
        omega = (u.T @ u) / n
        for j in range(1, bw + 1):
            if j >= n:
                break
            gamma_j = (u[j:].T @ u[:-j]) / n
            weight = kernel_func(lag=j, bandwidth=bw)
            omega = omega + weight * (gamma_j + gamma_j.T)
    out = np.asarray((omega + omega.T) / 2.0, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(
            "long-run covariance is non-finite — score magnitudes likely overflowed float64"
        )
    return out


def _scalar_long_run_variance(residuals: np.ndarray, bandwidth: int, kernel: str) -> float:
    """Scalar long-run variance — identical math to the (1, 1) core.

    Fail-loud deviation #4 from dml_ts: a non-finite estimate (float64
    overflow) or a negative estimate (only through rounding, since every
    kernel's estimate is nonnegative in exact arithmetic) RAISES.
    dml_ts clamped with ``max(0, .)``, which silently turned both cases
    into a lying ``se = 0`` (infinite t-statistics downstream) — and
    ``max(0.0, nan)`` is nan-poisoned to 0.0 by Python comparison
    semantics, so the clamp even laundered overflow into zero.
    """
    n = residuals.size
    e = residuals - residuals.mean()
    if kernel == "quadratic_spectral" and bandwidth > 0:
        omega = float(_quadratic_spectral_sum(e.reshape(-1, 1), bandwidth)[0, 0] / n)
    else:
        kernel_func = _get_kernel(kernel)
        omega = float(np.sum(e**2) / n)
        for j in range(1, bandwidth + 1):
            if j >= n:
                break
            gamma_j = float(np.sum(e[j:] * e[:-j]) / n)
            omega += 2 * kernel_func(lag=j, bandwidth=bandwidth) * gamma_j
    if not np.isfinite(omega):
        raise ValueError(
            "long-run variance is non-finite — residual magnitudes likely overflowed float64"
        )
    if omega < 0:
        raise ValueError(
            f"long-run variance estimate is negative ({omega:.3e}). Every kernel "
            f"here gives a nonnegative estimate in exact arithmetic, so this one is "
            f"zero within the rounding of its sum, and its square root is no "
            f"standard error"
        )
    return omega


# ---------------------------------------------------------------------------
# AR(1) prewhitening (Andrews & Monahan 1992, scalar simplification)
# ---------------------------------------------------------------------------


def _prewhiten(residuals: np.ndarray) -> tuple[np.ndarray, float]:
    """Demean, fit ``e_t = phi*e_{t-1} + u_t`` by OLS; return (u, clipped phi).

    Demeaning BEFORE the phi fit is essential: on a nonzero-mean series an
    un-demeaned fit gives phi ~= mu^2/(mu^2 + sigma^2) -> 1 regardless of
    the true autocorrelation, and the 1/(1-phi)^2 recoloring then inflates
    the SE ~50x silently (review finding). Andrews-Monahan prewhitening is
    defined for mean-zero score series.
    """
    if residuals.size < 3:
        raise ValueError(f"prewhitening requires at least 3 observations, got {residuals.size}")
    e = residuals - residuals.mean()
    e_lag, e_curr = e[:-1], e[1:]
    denom = float(np.sum(e_lag**2))
    if denom == 0.0:
        raise ValueError("prewhitening is undefined for a constant series (zero variance)")
    phi = float(np.clip(np.sum(e_lag * e_curr) / denom, -0.99, 0.99))
    return e_curr - phi * e_lag, phi


# ---------------------------------------------------------------------------
# Newey-West standard errors / sandwich covariance
# ---------------------------------------------------------------------------


@keyword_only_after(0)
def newey_west_se(
    residuals: ArrayLike,
    X: ArrayLike | None = None,
    *,
    bandwidth: int | str = "auto",
    kernel: KernelName = "bartlett",
    prewhiten: bool = False,
) -> HACResult:
    """
    Newey-West HAC standard error of a mean (or regression coefficient).

    With ``X=None`` (mean-mode): the HAC standard error of the sample mean
    of ``residuals`` — e.g. the SE of an estimator with influence
    representation ``theta_hat - theta ~= mean(psi_i)`` when ``residuals``
    are the influence scores. With ``X``: the leading-coefficient SE from
    the sandwich covariance (see :func:`newey_west_covariance`).

    **The returned ``se`` is final — do not divide by n again** (dml_ts
    issue #7 was exactly that mistake against an ambiguous variance
    accessor).

    Parameters
    ----------
    residuals : ArrayLike
        1-D series (residuals or influence scores), n >= 2.
    X : ArrayLike, optional
        Design matrix ``(n, k)``; switches to the sandwich estimator.
    bandwidth : int | {"auto", "newey_west", "andrews", "llsw"}, default "auto"
        The kernel's scale (see :func:`long_run_covariance`); strings
        auto-select (``"auto"`` == ``"newey_west"``,
        the ``floor(T**(1/3))`` rule; see :func:`optimal_bandwidth`). With
        ``prewhiten=True``, auto selection runs on the WHITENED series
        (Andrews & Monahan 1992). ``"llsw"`` is the larger bandwidth of
        Lazarus, Lewis, Stock and Watson (2018), to be used with the fixed-b
        critical values of :meth:`HACResult.fixed_b_critical_value`.
    kernel : {"bartlett", "parzen", "quadratic_spectral"}
        Kernel weights.
    prewhiten : bool, default False
        Apply AR(1) prewhitening and ``1/(1-phi)^2`` recoloring (requires
        n >= 3).

    Returns
    -------
    HACResult
        With ``se``, ``variance`` (= se**2), ``long_run_variance`` (Omega;
        mean-mode only), ``covariance`` (sandwich mode only), and the
        bandwidth/kernel/prewhitening metadata.

    Raises
    ------
    ValueError
        On invalid inputs (masked arrays, dates, durations, strings and complex
        numbers included), n < 2, prewhitening with n < 3, or
        ``bandwidth="llsw"`` with a kernel other than ``"bartlett"`` or with
        prewhitening.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> e = rng.standard_normal(200)
    >>> result = newey_west_se(residuals=e, bandwidth=4)
    >>> bool(result.se > 0)
    True
    >>> round(result.variance * result.n_samples, 12) == round(
    ...     result.long_run_variance, 12
    ... )
    True
    """
    e = _as_series(residuals, "residuals")
    n = e.size
    if n < 2:
        raise ValueError(f"Need at least 2 observations, got {n}")

    if X is not None:
        return newey_west_covariance(
            residuals=e, X=X, bandwidth=bandwidth, kernel=kernel, prewhiten=prewhiten
        )

    _get_kernel(kernel)  # an unknown kernel raises before any work
    _refuse_llsw_with_prewhitening(bandwidth, prewhiten)
    ar_coef: float | None = None
    if prewhiten:
        work, ar_coef = _prewhiten(e)
    else:
        work = e
    bw = _resolve_bandwidth(bandwidth, work, kernel, work.size)

    omega = _scalar_long_run_variance(work, bw, kernel)
    if ar_coef is not None:
        omega = omega / (1.0 - ar_coef) ** 2

    variance = omega / n
    return HACResult(
        se=float(np.sqrt(variance)),
        variance=float(variance),
        long_run_variance=float(omega),
        covariance=None,
        bandwidth=bw,
        kernel=kernel,
        n_samples=n,
        effective_dof=float(n - bw),
        prewhitened=prewhiten,
        ar_coef=ar_coef,
    )


@keyword_only_after(0)
def newey_west_covariance(
    residuals: ArrayLike,
    X: ArrayLike,
    *,
    bandwidth: int | str = "auto",
    kernel: KernelName = "bartlett",
    prewhiten: bool = False,
) -> HACResult:
    """
    Newey-West sandwich covariance for regression coefficients.

    ``V = (X'X)^-1 * Omega * (X'X)^-1`` with the HAC "meat"
    ``Omega = sum_j w(j) sum_i (e_i x_i)(e_{i+j} x_{i+j})'`` built from the
    score series ``u_i = e_i * x_i``.

    Parameters
    ----------
    residuals : ArrayLike
        Regression residuals, 1-D, length n. These must be residuals FROM
        a regression on this ``X`` (scores ``e_i * x_i`` then have mean
        ~zero by orthogonality, and per standard practice they are NOT
        demeaned here). Feeding raw uncentered data instead of residuals
        gives a silently wrong covariance — for the HAC SE of a raw
        series' mean, use :func:`newey_west_se` (which demeans).
    X : ArrayLike
        Design matrix ``(n, k)`` (a 1-D X is treated as one column).
    bandwidth, kernel, prewhiten
        As in :func:`newey_west_se`, ``"llsw"`` included: it is for the
        Bartlett kernel without prewhitening. Prewhitening whitens the
        RESIDUALS (scalar AR(1)), drops the first row of X to stay aligned,
        and recolors the covariance by ``1/(1-phi)^2`` — a scalar
        simplification of Andrews-Monahan VAR(1) score prewhitening.

    Returns
    -------
    HACResult
        ``covariance`` holds the ``(k, k)`` sandwich; ``se``/``variance``
        are the leading coefficient's (index 0). ``long_run_variance`` is
        None in this mode.

    Raises
    ------
    ValueError
        On invalid inputs (masked arrays, dates, durations, strings and
        complex numbers included), length mismatch, n < max(2, k), singular
        ``X'X`` (rank-deficient design — dml_ts silently used a pseudo-inverse
        here), ``bandwidth="llsw"`` with another kernel or with prewhitening,
        or a negative diagonal element (only through rounding, since every
        kernel's estimate is positive semi-definite in exact arithmetic —
        dml_ts silently returned NaN).
    """
    e = _as_series(residuals, "residuals")
    if X is None:
        raise ValueError("X is None — use newey_west_se(residuals) for the mean-mode SE")
    x = _real_array(X, "X")
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2:
        raise ValueError(f"X must be (n, k), got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("X contains non-finite values")

    _refuse_llsw_with_prewhitening(bandwidth, prewhiten)
    n_original = e.size
    if e.size != x.shape[0]:
        raise ValueError(f"residuals length ({e.size}) != X rows ({x.shape[0]})")

    ar_coef: float | None = None
    if prewhiten:
        e, ar_coef = _prewhiten(e)
        x = x[1:]  # row-align with the whitened residuals (dml_ts crashed here)

    n, k = x.shape
    if n < k:
        raise ValueError(f"Need n >= k, got n={n}, k={k}")
    if n < 2:
        raise ValueError(f"Need at least 2 observations, got {n}")

    bw = _resolve_bandwidth(bandwidth, e, kernel, n)
    kernel_func = _get_kernel(kernel)

    xtx = x.T @ x
    # np.linalg.inv does not reliably raise on float-singular matrices
    # (duplicate columns can "invert" into huge garbage values), so check
    # rank explicitly. dml_ts silently used a pseudo-inverse here.
    if np.linalg.matrix_rank(xtx) < k:
        raise ValueError(
            "X'X is rank-deficient by numpy's default (relative) tolerance — "
            "drop collinear columns, or rescale wildly-scaled columns "
            "(extreme column-scale differences can also trip this check)"
        )
    xtx_inv = np.linalg.inv(xtx)

    u = e.reshape(-1, 1) * x
    if kernel == "quadratic_spectral" and bw > 0:
        omega = _quadratic_spectral_sum(u, bw)
    else:
        omega = u.T @ u
        for j in range(1, bw + 1):
            if j >= n:
                break
            weight = kernel_func(lag=j, bandwidth=bw)
            gamma_j = u[j:].T @ u[:-j]
            omega += weight * (gamma_j + gamma_j.T)

    if not np.all(np.isfinite(omega)):
        raise ValueError(
            "HAC sandwich meat is non-finite — residual/X magnitudes likely overflowed float64"
        )
    cov = xtx_inv @ omega @ xtx_inv
    cov = np.asarray((cov + cov.T) / 2.0, dtype=np.float64)
    if ar_coef is not None:
        cov = cov / (1.0 - ar_coef) ** 2

    diag = np.diag(cov)
    if np.any(diag < 0):
        worst = int(np.argmin(diag))
        raise ValueError(
            f"sandwich covariance has a negative diagonal (index {worst}: "
            f"{diag[worst]:.3e}). Every kernel here gives a positive semi-definite "
            f"estimate in exact arithmetic, so this variance is zero within the "
            f"rounding of its sum, and its square root is no standard error"
        )
    leading = float(cov[0, 0])

    return HACResult(
        se=float(np.sqrt(leading)),
        variance=leading,
        long_run_variance=None,
        covariance=cov,
        bandwidth=bw,
        kernel=kernel,
        n_samples=n_original,
        effective_dof=float(n_original - bw),
        prewhitened=prewhiten,
        ar_coef=ar_coef,
    )


# ---------------------------------------------------------------------------
# Equal-weighted cosine (EWC) long-run variance (Muller 2004; Lazarus et al. 2018)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class EWCResult:
    """
    Result of an equal-weighted cosine (EWC) standard error.

    Attributes
    ----------
    se : float
        Standard error of the mean (mean mode) or of the leading coefficient
        (regression mode). Final: do not divide by n again.
    variance : float
        ``se**2``.
    long_run_variance : float | None
        The EWC long-run variance (mean mode); ``variance * n_samples``.
        ``None`` in regression mode.
    covariance : np.ndarray | None
        The ``(k, k)`` sandwich covariance (regression mode), a read-only copy;
        ``None`` in mean mode. Its rank is at most ``nu``.
    nu : int
        The number of cosines, which is the degrees of freedom of the t-statistic's
        fixed-b distribution.
    n_samples : int
        Number of observations.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    se: float
    variance: float
    long_run_variance: float | None
    covariance: np.ndarray | None
    nu: int
    n_samples: int

    def __post_init__(self) -> None:
        for name in ("nu", "n_samples"):
            count = getattr(self, name)
            if isinstance(count, (bool, np.bool_, np.timedelta64)) or not isinstance(
                count, (int, np.integer)
            ):
                raise TypeError(f"{name} must be an integer, got {type(count).__name__}")
            object.__setattr__(self, name, int(count))
        if not math.isfinite(self.se) or self.se < 0:
            raise ValueError(f"se must be finite and >= 0, got {self.se}")
        if not math.isfinite(self.variance) or self.variance < 0:
            raise ValueError(f"variance must be finite and >= 0, got {self.variance}")
        if self.n_samples < 2:
            raise ValueError(f"n_samples must be >= 2, got {self.n_samples}")
        if not 1 <= self.nu <= self.n_samples - 1:
            raise ValueError(f"nu must be between 1 and n_samples - 1, got {self.nu}")
        if (self.long_run_variance is None) == (self.covariance is None):
            raise ValueError("exactly one of long_run_variance and covariance must be set")
        if self.long_run_variance is not None and not (
            math.isfinite(self.long_run_variance) and self.long_run_variance >= 0
        ):
            raise ValueError(
                f"long_run_variance must be finite and >= 0, got {self.long_run_variance}"
            )
        if self.covariance is not None:
            object.__setattr__(self, "covariance", self._checked_covariance(self.covariance))

    def _checked_covariance(self, covariance: object) -> np.ndarray:
        """
        Return a read-only float64 copy of a valid covariance, or raise.

        Parameters
        ----------
        covariance : object
            The covariance given.

        Returns
        -------
        np.ndarray
            A read-only copy, so that no one changes it behind ``se`` and ``variance``.

        Raises
        ------
        ValueError
            If it is not a nonempty square matrix of real, finite numbers with a
            nonnegative diagonal whose first entry is ``variance``.
        """
        cov = np.asarray(covariance)
        if cov.dtype.kind not in "biuf":
            raise ValueError(f"covariance must hold real numbers, got dtype {cov.dtype}")
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
            raise ValueError(f"covariance must be square 2-D and nonempty, got shape {cov.shape}")
        frozen = np.array(cov, dtype=np.float64)
        if not np.all(np.isfinite(frozen)):
            raise ValueError("covariance contains non-finite entries")
        if np.any(np.diag(frozen) < 0):
            raise ValueError("covariance has a negative diagonal entry")
        if not math.isclose(float(frozen[0, 0]), self.variance, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                f"variance ({self.variance}) must be covariance[0, 0] ({frozen[0, 0]})"
            )
        frozen.flags.writeable = False
        return frozen

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this EWC result."""
        return result_to_dict(self)

    @keyword_only_after(0)
    def critical_value(self, alpha: float = 0.05, alternative: Alternative = "two-sided") -> float:
        """
        Critical value of the t-statistic: a quantile of Student's t with ``nu`` degrees of freedom.

        Parameters
        ----------
        alpha : float, default 0.05
            Level of the test: in (0, 1) for a two-sided test, in (0, 0.5) for a
            one-sided one.
        alternative : {"two-sided", "less", "greater"}, default "two-sided"
            The alternative of the test.

        Returns
        -------
        float
            The critical value c > 0: reject where ``|t| > c``, ``t > c`` or
            ``t < -c``, by the alternative.

        Raises
        ------
        TypeError
            If ``alpha`` is not a real number, or is a boolean or a duration.
        ValueError
            If ``alpha`` is outside its range, so small that the quantile is not a
            finite positive float, or ``alternative`` is unknown.

        Examples
        --------
        >>> rng = np.random.default_rng(0)
        >>> result = ewc_se(rng.standard_normal(200))
        >>> result.nu, round(result.critical_value(), 4)
        (13, 2.1604)
        """
        check_option("alternative", alternative, ("two-sided", "less", "greater"))
        exact = _exact_real(alpha, "alpha")
        upper = 1 if alternative == "two-sided" else 0.5
        if not 0 < exact < upper:
            raise ValueError(
                f"alpha must be in (0, {upper}) for a {alternative} test, got {_shown(alpha)}"
            )
        level = float(exact)
        tail = level / 2 if alternative == "two-sided" else level
        critical = float(stats.t.isf(tail, self.nu)) if tail > 0 else math.inf
        if not (math.isfinite(critical) and critical > 0):
            raise ValueError(
                f"alpha={_shown(alpha)} is too small: the quantile of t({self.nu}) at "
                f"{tail!r} is not a finite positive float (got {critical})"
            )
        return critical

    @keyword_only_after(1)
    def p_value(self, statistic: float, alternative: Alternative = "two-sided") -> float:
        """
        P-value of a t-statistic built on this standard error, from Student's t with ``nu`` degrees of freedom.

        Parameters
        ----------
        statistic : float
            The t-statistic, such as ``(mean - mu0) / se``.
        alternative : {"two-sided", "less", "greater"}, default "two-sided"
            The alternative of the test.

        Returns
        -------
        float
            The p-value.

        Raises
        ------
        TypeError
            If ``statistic`` is not a real number, or is a boolean or a duration.
        ValueError
            If ``statistic`` is NaN or ``alternative`` is unknown.

        Examples
        --------
        >>> rng = np.random.default_rng(0)
        >>> result = ewc_se(rng.standard_normal(200))
        >>> round(result.p_value(result.critical_value()), 12)
        0.05
        """
        check_option("alternative", alternative, ("two-sided", "less", "greater"))
        exact = _exact_real(statistic, "statistic")
        try:
            value = float(exact)
        except OverflowError:  # an integer beyond the largest float
            value = math.inf if exact > 0 else -math.inf
        if alternative == "two-sided":
            return float(min(1.0, 2 * stats.t.sf(abs(value), self.nu)))
        if alternative == "greater":
            return float(stats.t.sf(value, self.nu))
        return float(stats.t.cdf(value, self.nu))


def _cosine_count(nu: int | str, n: int) -> int:
    """
    Return the number of cosines of an EWC estimate, or raise.

    Parameters
    ----------
    nu : int or str
        ``"llsw"`` for ``floor(0.4 * n**(2/3))``, or an integer from 1 to ``n - 1``.
    n : int
        Number of observations.

    Returns
    -------
    int
        The number of cosines.

    Raises
    ------
    ValueError
        If ``nu`` is neither ``"llsw"`` nor an integer (a boolean is not one), if
        it is out of range, or if ``"llsw"`` gives no cosine.

    Examples
    --------
    >>> _cosine_count("llsw", 500), _cosine_count(7, 500)
    (25, 7)
    """
    check_option_or("nu", nu, ("llsw",), "an integer", (int, np.integer))
    if isinstance(nu, str):
        count = _llsw_cosines(n)
        if count < 1:
            raise ValueError(
                f"nu='llsw' gives floor(0.4 * n**(2/3)) = 0 cosines for n={n}; "
                "it needs n >= 4, or pass nu as an integer"
            )
        return count
    count = int(nu)
    if not 1 <= count <= n - 1:
        raise ValueError(f"nu must be between 1 and n - 1 = {n - 1}, got {count}")
    return count


def _ewc_design(X: ArrayLike, n: int) -> np.ndarray:
    """
    Return a regression design as a finite float matrix of n rows, or raise.

    Parameters
    ----------
    X : ArrayLike
        The design, ``(n, k)`` with ``k >= 1``; a 1-D X is one column.
    n : int
        The number of residuals.

    Returns
    -------
    np.ndarray
        The design, ``(n, k)``, float64.

    Raises
    ------
    ValueError
        If X is not an array of real numbers (see :func:`_real_array`), not 1-D or
        2-D, has no column, is not finite, or its rows are not n.

    Examples
    --------
    >>> _ewc_design([1.0, 2.0, 3.0], 3).shape
    (3, 1)
    """
    x = _real_array(X, "X")
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2:
        raise ValueError(f"X must be (n, k), got shape {x.shape}")
    if x.shape[1] == 0:
        raise ValueError(f"X must have at least one column, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("X contains non-finite values")
    if x.shape[0] != n:
        raise ValueError(f"residuals length ({n}) != X rows ({x.shape[0]})")
    return x


def _cosine_projections(scores: np.ndarray, count: int) -> np.ndarray:
    """
    Return the projections of the scores on the first ``count`` type-II cosines.

    ``Lambda_j = sqrt(2 / n) * sum_t scores_t * cos(pi * j * (t - 1/2) / n)`` for
    ``j = 1, ..., count``, along axis 0, by the type-II discrete cosine transform.

    Parameters
    ----------
    scores : np.ndarray
        ``(n,)`` or ``(n, k)``.
    count : int
        Number of cosines, from 1 to ``n - 1``.

    Returns
    -------
    np.ndarray
        ``(count,)`` or ``(count, k)``.

    Examples
    --------
    >>> n = 8
    >>> t = np.arange(1, n + 1)
    >>> projection = _cosine_projections(np.cos(np.pi * 2 * (t - 0.5) / n), 3)
    >>> bool(np.allclose(projection, [0.0, 2.0, 0.0]))  # all of it on the second cosine
    True
    """
    n = scores.shape[0]
    return np.asarray(dct(scores, type=2, axis=0)[1 : count + 1] / math.sqrt(2 * n))


@keyword_only_after(1)
def ewc_se(
    residuals: ArrayLike,
    X: ArrayLike | None = None,
    *,
    nu: int | Literal["llsw"] = "llsw",
) -> EWCResult:
    """
    Equal-weighted cosine (EWC) standard error of a mean or regression coefficient.

    The EWC long-run variance (Muller 2004) averages the squared projections of the
    scores on the first ``nu`` type-II cosines, equation (10) of Lazarus, Lewis, Stock
    and Watson (2018)::

        Lambda_j = sqrt(2 / n) * sum_t z_t * cos(pi * j * (t - 1/2) / n),  j = 1, ..., nu
        Omega    = (1 / nu) * sum_j Lambda_j Lambda_j'

    With a fixed ``nu`` the t-statistic has Student's t distribution with ``nu`` degrees
    of freedom in large samples (fixed-b asymptotics), so its critical values and
    p-values are standard: :meth:`EWCResult.critical_value` and
    :meth:`EWCResult.p_value`. The estimate is positive semi-definite.

    Parameters
    ----------
    residuals : ArrayLike
        1-D series, n >= 2. In mean mode (``X=None``) the standard error is that of
        its mean, and the series is demeaned first; the cosines are orthogonal to a
        constant, so a shift changes nothing but rounding. A constant series has
        standard error 0, on which no t-statistic can be built.
    X : ArrayLike, optional
        Design matrix ``(n, k)``. The scores are then ``residuals * X``, as in
        :func:`newey_west_covariance`, and ``residuals`` must be the residuals of a
        regression on ``X``. ``se`` is the leading coefficient's.
    nu : int or "llsw", default "llsw"
        Number of cosines, an integer from 1 to ``n - 1``. ``"llsw"`` is the rule of Lazarus,
        Lewis, Stock and Watson (2018, rule (4)), ``floor(0.4 * n**(2/3))``,
        rounded down as their footnote 3 says: 13 at n = 200, 25 at n = 500.

    Returns
    -------
    EWCResult
        With ``se``, ``variance``, ``long_run_variance`` (mean mode) or
        ``covariance`` (regression mode), and ``nu``.

    Raises
    ------
    ValueError
        On invalid inputs (masked arrays, dates, durations, strings and complex numbers
        included), n < 2, ``nu`` neither ``"llsw"`` nor an integer (a boolean is not one)
        or out of range, ``"llsw"`` with n < 4, a design without columns, with fewer rows
        than columns or of lower rank, or a variance that overflows float64.

    Notes
    -----
    The t distribution with ``nu`` degrees of freedom is the limit for stationary scores
    and, in a regression, regressors whose sample second moments settle, as in the model
    of Lazarus et al. (2018, equation (1)). A deterministic trend among the regressors
    changes the limit, and these critical values do not apply to it.

    In regression mode the covariance has rank at most ``nu``. A joint Wald test of ``q``
    restrictions has Hotelling's T-squared distribution with ``nu`` degrees of freedom in
    the limit (Muller 2004; Lazarus et al. 2018): ``W * (nu - q + 1) / (nu * q)`` is
    F(q, nu - q + 1), which needs ``nu >= q``.

    Lazarus et al. designed the rule for persistence up to that of an AR(1) with
    coefficient 0.7. With more persistence the estimate is biased down, and the test
    over-rejects even with its t critical values. A test at a nominal 5% of the mean of an
    AR(1) series rejects in 5.5% of samples with coefficient 0.6 and 500 rows, and in 11.3%
    with coefficient 0.9; Newey-West with the default bandwidth and normal critical values
    rejects in 9.5% and 27.1% (``docs/audits/evidence_2.6.0/har/har_size.py``).

    References
    ----------
    Muller, U. K. (2004). A theory of robust long-run variance estimation. Working
    paper, Princeton University.

    Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018). HAR inference:
    recommendations for practice. Journal of Business & Economic Statistics 36(4),
    541-559.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> e = rng.standard_normal(200)
    >>> result = ewc_se(e)
    >>> result.nu
    13
    >>> statistic = float(e.mean() / result.se)
    >>> bool(abs(statistic) < result.critical_value())
    True
    """
    e = _as_series(residuals, "residuals")
    n = e.size
    if n < 2:
        raise ValueError(f"Need at least 2 observations, got {n}")
    count = _cosine_count(nu, n)
    if X is None:
        return _ewc_of_mean(e, count)
    return _ewc_of_regression(e, _ewc_design(X, n), count)


_OVERFLOW = (
    "the EWC variance overflows float64: the residuals or the design are too large in "
    "magnitude; rescale them"
)


def _ewc_of_mean(e: np.ndarray, count: int) -> EWCResult:
    """
    The EWC standard error of the mean of ``e``, with ``count`` cosines.

    The projections are divided by the largest of them before they are squared, so that
    ``se`` does not underflow where the variance would. A constant series has standard
    error 0: its projections are zero in exact arithmetic, and the rounding of its mean
    would otherwise leave a variance of the order of its last digit.

    Parameters
    ----------
    e : np.ndarray
        The series, 1-D, finite, at least 2 values.
    count : int
        Number of cosines, from 1 to ``e.size - 1``.

    Returns
    -------
    EWCResult
        Mean mode.

    Raises
    ------
    ValueError
        If the variance overflows float64.

    Examples
    --------
    >>> _ewc_of_mean(np.full(13, 0.1), 3).se
    0.0
    """
    n = e.size
    omega = se = 0.0
    if not np.all(e == e[0]):
        projections = _cosine_projections(e - e.mean(), count)
        scale = float(np.max(np.abs(projections)))
        if not math.isfinite(scale):
            raise ValueError(_OVERFLOW)
        if scale > 0:
            share = float(np.mean((projections / scale) ** 2))
            omega = scale * (scale * share)
            se = scale * math.sqrt(share / n)
            if not math.isfinite(omega):
                raise ValueError(_OVERFLOW)
    return EWCResult(
        se=se,
        variance=omega / n,
        long_run_variance=omega,
        covariance=None,
        nu=count,
        n_samples=n,
    )


def _ewc_of_regression(e: np.ndarray, x: np.ndarray, count: int) -> EWCResult:
    """
    The EWC sandwich covariance of the coefficients of a regression on ``x``.

    With ``x = QR`` (reduced QR), the scores ``e_t x_t`` project on the cosines as
    ``P_Q R``, where ``P_Q`` are the projections of ``e_t q_t``. The sandwich
    ``(X'X)^-1 (n / nu) P'P (X'X)^-1`` is then ``(n / nu) B'B`` with ``B' = R^-1 P_Q'``:
    a Gram matrix, positive semi-definite in floating point, computed without forming
    ``X'X``, whose condition number is that of X squared. ``B`` is divided by its largest
    entry before the product, so that ``se`` does not underflow where the variance would,
    and a joint rescaling of ``e`` and ``x`` changes nothing.

    Parameters
    ----------
    e : np.ndarray
        Residuals, 1-D, finite.
    x : np.ndarray
        Design, ``(n, k)``, finite, ``k >= 1``.
    count : int
        Number of cosines.

    Returns
    -------
    EWCResult
        Regression mode; ``se`` is the leading coefficient's.

    Raises
    ------
    ValueError
        If ``n < k``, X has rank below k, or the covariance overflows float64.

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> x = np.column_stack([rng.standard_normal(40), np.ones(40)])
    >>> result = _ewc_of_regression(rng.standard_normal(40), x, 5)
    >>> result.covariance.shape, result.nu
    ((2, 2), 5)
    """
    n, k = x.shape
    if n < k:
        raise ValueError(f"Need n >= k, got n={n}, k={k}")
    if np.linalg.matrix_rank(x) < k:
        raise ValueError(
            "X is rank-deficient by numpy's default (relative) tolerance — "
            "drop collinear columns, or rescale wildly-scaled columns"
        )
    q, r = np.linalg.qr(x)
    scores = e.reshape(-1, 1) * q
    scores = scores - scores.mean(axis=0)  # the cosines ignore a constant; rounding does not
    projections = _cosine_projections(scores, count)
    if not np.all(np.isfinite(projections)):
        raise ValueError(_OVERFLOW)
    b_t = solve_triangular(r, projections.T, lower=False)
    scale = float(np.max(np.abs(b_t)))
    if not math.isfinite(scale):
        raise ValueError(_OVERFLOW)
    cov = np.zeros((k, k))
    se = 0.0
    if scale > 0:
        scaled = b_t / scale
        gram = (n / count) * (scaled @ scaled.T)
        gram = (gram + gram.T) / 2.0
        with np.errstate(over="ignore"):  # an overflow raises below, with its cause
            cov = scale * (scale * gram)
        if not np.all(np.isfinite(cov)):
            raise ValueError(_OVERFLOW)
        se = scale * math.sqrt(float(gram[0, 0]))
    return EWCResult(
        se=se,
        variance=float(cov[0, 0]),
        long_run_variance=None,
        covariance=cov,
        nu=count,
        n_samples=n,
    )
