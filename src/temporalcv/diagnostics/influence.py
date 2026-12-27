"""
Influence diagnostics for statistical tests.

Identifies which observations disproportionately affect test statistics,
helping diagnose whether results are driven by a few influential points.

Knowledge Tier: [T2] - Influence functions are well-established in statistics,
but HAC-adjusted variants for time series are empirical best practice.

References
----------
[T1] Cook, R.D. (1977). Detection of Influential Observation in Linear Regression.
     Technometrics, 19(1), 15-18.
[T2] Künsch, H.R. (1989). The Jackknife and the Bootstrap for General Stationary
     Observations. Annals of Statistics, 17(3), 1217-1241.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, ClassVar, Literal

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import renamed_keywords
from temporalcv._serialization import result_to_dict
from temporalcv._typing import ArrayLike
from temporalcv._validation import check_option
from temporalcv.statistical_tests import (
    _centred,
    _dm_variance_of_mean,
    _loss_input,
    _scaled_loss_differential,
    _underflow_ignored,
    _whole_number,
)


@dataclass(frozen=True, slots=True, eq=False)
class InfluenceDiagnostic:
    """
    Result of influence analysis on DM test statistic.

    Provides two views of influence:
    1. observation_influence: Per-observation scores (granular, for exploration)
    2. block_influence: Per-block scores (robust, for decisions)

    Attributes
    ----------
    observation_influence : np.ndarray
        Per-observation influence scores using HAC-adjusted formula.
        ψ_i = (d_i - d̄) / √(HAC_var * n)
    observation_high_mask : np.ndarray
        Boolean mask: True where |observation_influence| > threshold * std
    block_influence : np.ndarray
        Per-block influence scores using block jackknife.
        More robust for autocorrelated data.
    block_high_mask : np.ndarray
        Boolean mask: True where |block_influence| > threshold * std
    block_indices : List[Tuple[int, int]]
        (start, end) indices for each block (end is exclusive)
    n_high_influence_obs : int
        Count of high-influence observations
    n_high_influence_blocks : int
        Count of high-influence blocks
    influence_threshold : float
        Threshold multiplier used (e.g., 2.0 means 2σ)

    Notes
    -----
    **Recommendation**: Use block_influence for decisions as it properly
    accounts for serial correlation in time series. Use observation_influence
    for exploratory analysis to identify specific problematic points.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    observation_influence: np.ndarray
    observation_high_mask: np.ndarray
    block_influence: np.ndarray
    block_high_mask: np.ndarray
    block_indices: list[tuple[int, int]]
    n_high_influence_obs: int
    n_high_influence_blocks: int
    influence_threshold: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this diagnostic."""
        return result_to_dict(self)


def _block_sums(values: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    The sum of each block of ``block_size`` consecutive values, and a bound on its error.

    The last block holds the values that remain. A block of one value is its own sum,
    exact, the last block included. Where the blocks are at least as many as their size,
    each sum is compensated:
    the rounding of every addition is recovered exactly and added back, so that a sum is
    within ``eps * |sum|``, plus ``(block_size * eps)**2`` times the sum of the block's
    magnitudes, of the exact sum. Otherwise each block is summed exactly rounded
    (``math.fsum``). Either way a sum does not depend on how far the values cancel.

    Examples
    --------
    >>> import numpy as np
    >>> big = 2.0**53
    >>> values = np.array([big, 1.0, -big, big, -big, 0.5, 0.25, 0.0, 0.0])
    >>> _block_sums(values, 3)[0].tolist()  # from left to right: 0.0, 0.5 and 0.25
    [1.0, 0.5, 0.25]
    >>> _block_sums(values[:6], 3)[0].tolist()  # two blocks of three, each with math.fsum
    [1.0, 0.5]
    >>> _block_sums(values[:2], 1)[1].tolist()  # blocks of one value: no rounding
    [0.0, 0.0]
    >>> float(_block_sums(values[:7], 3)[1][-1])  # nor a last block of one value
    0.0
    """
    n = values.size
    if block_size == 1:
        return values.astype(float, copy=True), np.zeros(n)
    eps = float(np.finfo(float).eps)
    starts = range(0, n, block_size)
    if block_size > len(starts):  # few long blocks
        sums = np.array([math.fsum(values[s : s + block_size].tolist()) for s in starts])
        return sums, _exact_last_single(eps * np.abs(sums), n, block_size)
    padded = np.zeros(len(starts) * block_size)
    padded[:n] = values
    rows = padded.reshape(len(starts), block_size)
    total: np.ndarray = np.zeros(len(starts))
    error = np.zeros(len(starts))
    for column in rows.T:
        new = total + column
        back = new - total
        error += (total - (new - back)) + (column - back)  # the rounding of total + column
        total = new
    sums = total + error
    sizes = np.sum(np.abs(rows), axis=1)
    bound = eps * np.abs(sums) + (block_size * eps) ** 2 * sizes
    return sums, _exact_last_single(bound, n, block_size)


def _exact_last_single(bound: np.ndarray, n: int, block_size: int) -> np.ndarray:
    """
    ``bound`` with no rounding for a last block of one value, whose sum is that value.

    Examples
    --------
    >>> import numpy as np
    >>> _exact_last_single(np.array([0.5, 0.25]), 4, 3).tolist()  # rows 0-2, then row 3
    [0.5, 0.0]
    >>> _exact_last_single(np.array([0.5, 0.25]), 5, 3).tolist()  # a last block of two
    [0.5, 0.25]
    """
    if n % block_size == 1:
        bound[-1] = 0.0
    return bound


def _blocks_equal_within_precision(
    sums: np.ndarray, widths: np.ndarray, lengths: np.ndarray
) -> bool:
    """
    Whether one mean lies within the precision of every block's sum.

    The exact sum of a block's losses can be any value within ``widths`` of ``sums``,
    each block's apart from the others'. The blocks can have one mean, and their losses
    are equal up to their precision, where the intervals ``(sums ± widths) / lengths``
    have a point in common. The mean is free: its uncertainty is the same for every
    block, and cannot make blocks whose means differ equal.

    Examples
    --------
    >>> import numpy as np
    >>> lengths, widths = np.array([1.0, 2.0]), np.array([0.25, 0.25])
    >>> _blocks_equal_within_precision(np.array([1.0, 2.5]), widths, lengths)
    True
    >>> _blocks_equal_within_precision(np.array([1.0, 3.0]), widths, lengths)
    False
    """
    lower = np.max((sums - widths) / lengths)
    upper = np.min((sums + widths) / lengths)
    return bool(lower <= upper)


def _mean_in_two_parts(values: np.ndarray) -> tuple[float, float]:
    """
    The mean of ``values`` rounded, and a correction for what the summation and that
    rounding left out.

    The values are added in pairs, then the pairs in pairs, and so on; the rounding of
    each addition is recovered exactly (TwoSum) and the roundings are added at the end, so
    that the two parts of the total are within about ``(log2(n) * eps)**2`` times the sum
    of the magnitudes of the exact total. That is far below the precision of losses that
    cancel in the total. The rest of the division is exact arithmetic.

    Examples
    --------
    The mean of nine values of 1 + 9 * eps and 34 of 1 is 1 + 81/43 * eps: the nearest
    float is 1 + 2 * eps, and -5/43 * eps remains.

    >>> import numpy as np
    >>> eps = 2.0**-52
    >>> mean, correction = _mean_in_two_parts(np.array([1 + 9 * eps] * 9 + [1.0] * 34))
    >>> (mean - 1) / eps, round(correction / eps * 43, 12)
    (2.0, -5.0)
    """
    partial = np.array(values, dtype=float)
    roundings = []
    while partial.size > 1:
        if partial.size % 2:
            partial = np.append(partial, 0.0)
        first, second = partial[0::2], partial[1::2]
        added = first + second
        back = added - first
        roundings.append((first - (added - back)) + (second - back))
        partial = added
    rest = math.fsum(float(np.sum(r)) for r in roundings)
    head = float(partial[0])
    total = head + rest
    back = total - head
    rest = (head - (total - back)) + (rest - back)  # TwoSum: either part can be the larger
    mean = total / values.size
    correction = (Fraction(total) - Fraction(mean) * values.size + Fraction(rest)) / values.size
    return mean, float(correction)


@renamed_keywords(errors1="errors_1", errors2="errors_2", h="horizon")
@keyword_only_after(0)
@_underflow_ignored
def compute_dm_influence(
    errors_1: ArrayLike,
    errors_2: ArrayLike,
    horizon: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
    influence_threshold: float = 2.0,
) -> InfluenceDiagnostic:
    """
    Compute influence of each observation on DM test statistic.

    Provides TWO complementary views:

    1. **Observation-level** (HAC-adjusted influence function):
       - Granular per-observation scores
       - Formula: ψ_i = (d_i - d̄) / √(n * V), where V is the variance of the mean
         that ``dm_test`` uses at the same ``horizon``. Without the Harvey adjustment the
         DM statistic is d̄ / √V, so ψ_i = (d_i - d̄) * DM / (d̄ * √n).
       - Best for: Exploratory analysis, identifying specific outliers

    2. **Block-level** (Block jackknife):
       - Leave-block-out influence scores
       - Block size = max(h, 1) to account for forecast horizon; the last
         block holds the remaining ``n mod h`` rows when ``h`` does not
         divide ``n``, so every row is in one block
       - Best for: Decision-making, robust to autocorrelation

    Knowledge Tier: [T2] - Combines standard influence theory with
    HAC variance for time series robustness.

    Parameters
    ----------
    errors_1 : np.ndarray
        Forecast errors from model 1 (actual - prediction)
    errors_2 : np.ndarray
        Forecast errors from model 2 (baseline)
    horizon : int, default=1
        Forecast horizon, a whole number. The autocovariances up to lag
        ``horizon - 1`` enter the variance, as in ``dm_test``, and ``horizon`` is the
        block size. A value below 1 counts as 1.
    loss : {"squared", "absolute"}, default="squared"
        Loss function: "squared" for MSE comparison, "absolute" for MAE.
    influence_threshold : float, default=2.0
        Multiplier for standard deviation to flag high-influence points.
        2.0 means flag if |influence| > 2 * std(influences).

    Returns
    -------
    InfluenceDiagnostic
        Contains both observation-level and block-level influence diagnostics.

    Notes
    -----
    **Caveat**: For time series with autocorrelated errors, observations are
    not independent. The block-level influence accounts for this by using
    non-overlapping blocks of size h. The observation-level influence is
    HAC-adjusted but still treats observations individually.

    As in ``dm_test``, the scores account for each error series' original
    precision, up to double precision.

    .. versionchanged:: 2.5.0
       The rows left over when ``h`` does not divide ``n`` form a last, shorter
       block. Through 2.4.1 they were in no block: with ``n = 50`` and ``h = 4``
       an outlier in row 49 flagged all 12 blocks, none of which contained it.

    .. versionchanged:: 2.6.0
       The observation-level scores are divided by the variance that ``dm_test``
       uses: unit weights up to lag ``h - 1``, with its Bartlett fallback. Through
       2.5.0 the weights were Bartlett's, and at ``h = 1`` the lags went up to
       ``4 * (n / 100) ** (2 / 9)``, which ``dm_test`` never used. Every score of
       one call changes by the same factor. An observation is flagged when its
       loss differential is more than ``influence_threshold`` standard deviations
       from the mean, which does not depend on that factor: the flags are those of
       2.5.0, except where its variance was zero and nothing was flagged, and
       except for an observation exactly at the threshold, which rounding can put
       on either side. The mean is removed in two passes, as in ``dm_test``: where
       the loss differences agree in most digits, the rounding of the mean of one
       pass decided the flags of 2.5.0. Errors whose loss is not finite raise
       ``ValueError``.

    Example
    -------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> actuals = rng.standard_normal(40)
    >>> # model 1 is slightly better (smaller errors) than the baseline
    >>> errors_1 = 0.5 * rng.standard_normal(40)
    >>> errors_2 = 1.0 * rng.standard_normal(40)
    >>> diag = compute_dm_influence(errors_1=errors_1, errors_2=errors_2, horizon=4)
    >>> diag.observation_influence.shape
    (40,)
    >>> bool(diag.n_high_influence_blocks >= 0)
    True

    See Also
    --------
    dm_test : The test statistic being analyzed.
    gap_sensitivity_analysis : Complementary sensitivity diagnostic.
    """
    check_option("loss", loss, ("squared", "absolute"))
    errors_1, step_1 = _loss_input(errors_1, "errors_1")
    errors_2, step_2 = _loss_input(errors_2, "errors_2")

    if len(errors_1) != len(errors_2):
        raise ValueError(f"Error arrays must have same length: {len(errors_1)} vs {len(errors_2)}")

    n = len(errors_1)
    if n < 10:
        raise ValueError(f"Need at least 10 observations for influence analysis, got {n}")

    horizon = _whole_number(horizon, "horizon")
    if horizon >= n:
        raise ValueError(
            f"horizon must be below the number of observations. Got horizon={horizon} with n={n}."
        )

    # The loss differential divided by a power of two, which is exact. Every score is
    # computed in that unit; the block scores are returned in the unit of the losses.
    differential = _scaled_loss_differential(errors_1, errors_2, loss, steps=(step_1, step_2))
    scaled = differential.values

    # ==========================================================================
    # Observation-level influence (HAC-adjusted)
    # ==========================================================================
    # The values centred in two passes, as in dm_test: with the mean of one pass the
    # centred values are rounding where the loss differential hardly varies.
    centring = _centred(scaled)
    centred = centring.values
    # The variance of the mean that dm_test uses at this horizon
    var_of_mean, _ = _dm_variance_of_mean(scaled, max(horizon, 1), differential, centring)

    # Influence function: ψ_i = (d_i - d̄) / √(n * V)
    # This measures how much each observation "pulls" the mean
    if var_of_mean > 0:
        obs_influence = centred / np.sqrt(var_of_mean * n)
    else:
        # Degenerate case: all d_i are identical
        obs_influence = np.zeros(n)

    # Flag high-influence observations: more than the threshold in standard deviations
    # from the mean. The scores are the centred values times one positive number, so
    # the comparison is made on the centred values and does not depend on the variance.
    centred_std = np.std(centred)
    if var_of_mean > 0 and centred_std > 0:
        obs_high_mask = np.abs(centred) > influence_threshold * centred_std
    else:
        obs_high_mask = np.zeros(n, dtype=bool)

    # ==========================================================================
    # Block-level influence (block jackknife)
    # ==========================================================================
    block_size = max(horizon, 1)

    if n // block_size < 2:
        # Not enough for block jackknife, use single-observation blocks
        block_size = 1

    # Every row is in one block: where block_size does not divide n, the last
    # block holds the remaining rows. Through 2.4.1 those rows were in no block,
    # and an outlier among them moved every block's influence by the same amount.
    n_blocks = -(-n // block_size)

    starts = np.arange(0, n, block_size)
    block_indices = [(int(start), min(int(start) + block_size, n)) for start in starts]
    lengths = np.array([end - start for start, end in block_indices], dtype=float)

    # Leave-block-out: the mean of all n values less the mean of the others, times sqrt(n).
    # That difference is the block's sum less its share of the total, over the number of
    # the others: computed so, it stays accurate where the two means nearly cancel.
    # Positive influence means removing the block decreases the DM statistic.
    sums, rounding = _block_sums(scaled, block_size)
    # The precision of a block's sum: its rounding, and the uncertainty of its losses, each
    # error taken as known to one unit in its last place, as in dm_test.
    with np.errstate(over="ignore"):  # a block can have an infinite uncertainty
        widths = rounding + np.add.reduceat(differential.uncertainty(), starts)
    if _blocks_equal_within_precision(sums, widths, lengths):
        # Losses equal up to their precision are equal losses: what the sums differ by is
        # the rounding of the losses, which must not pass for influence.
        centred_sums = np.zeros(n_blocks)
    else:
        # A block's centred sum: the sum of its values less their share of the mean. Each
        # value as centred in two passes is off by at most the error of that mean,
        # centring.shift: where a block's sum is within that of zero, the values are
        # centred again on the mean to twice the precision of a float.
        centred_sums, centred_rounding = _block_sums(centred, block_size)
        if np.any(np.abs(centred_sums) <= lengths * centring.shift + centred_rounding):
            mean, correction = _mean_in_two_parts(scaled)
            # value - mean is differences + roundings exactly (TwoSum), so that a value far
            # larger than the mean does not absorb it.
            differences = scaled - mean
            back = differences - scaled
            roundings = (scaled - (differences - back)) + (-mean - back)
            centred_sums = _block_sums(differences, block_size)[0]
            centred_sums += _block_sums(roundings, block_size)[0]
            centred_sums -= lengths * correction

    # The flags compare the scores relative to the largest centred sum: in the unit of the
    # differential the division by n - lengths, or the squares in the standard deviation,
    # can vanish, and in the unit of the losses the standard deviation can overflow.
    power = math.frexp(float(np.max(np.abs(centred_sums))))[1]
    relative = np.ldexp(centred_sums, -power) / (n - lengths) * np.sqrt(n)
    block_std = np.std(relative)
    if block_std > 0:
        block_high_mask = np.abs(relative) > influence_threshold * block_std
    else:
        block_high_mask = np.zeros(n_blocks, dtype=bool)
    # Each returned score is formed from its own centred sum, divided while it is a fraction
    # between one half and one: a score far smaller than the largest does not vanish on the
    # way, and only a score that the unit of the losses cannot hold is lost.
    fractions, exponents = np.frexp(centred_sums)
    with np.errstate(over="ignore", under="ignore"):  # as in_loss_units: to 0 or infinity
        block_influence = np.ldexp(
            fractions / (n - lengths) * np.sqrt(n), exponents + differential.exponent
        )

    return InfluenceDiagnostic(
        observation_influence=obs_influence,
        observation_high_mask=obs_high_mask,
        block_influence=block_influence,
        block_high_mask=block_high_mask,
        block_indices=block_indices,
        n_high_influence_obs=int(np.sum(obs_high_mask)),
        n_high_influence_blocks=int(np.sum(block_high_mask)),
        influence_threshold=influence_threshold,
    )


__all__ = [
    "InfluenceDiagnostic",
    "compute_dm_influence",
]
