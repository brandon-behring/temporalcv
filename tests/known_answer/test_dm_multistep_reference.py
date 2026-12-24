"""
``dm_test`` at a horizon above 1: the variance with unit weights.

The expected values here come from exact rational arithmetic on integer errors, written
out in this file, and not from the code under test. The comparison with R on shared data
is in ``tests/cross_validation/test_dm_vs_r_forecast.py``.

The statistic is ``mean(d) / sqrt(V / n) * k`` with

- ``V = gamma_0 + 2 * (gamma_1 + ... + gamma_{h-1})``, ``gamma_j`` the lag-``j``
  autocovariance of the loss differential ``d`` with divisor ``n``;
- ``k = sqrt((n + 1 - 2h + h(h-1)/n) / n)``, the factor of Harvey, Leybourne and
  Newbold (1997).

Release 2.5.0 weighted ``gamma_j`` by ``1 - j/h`` and divided its sum of products by
``n - j``.
"""

from __future__ import annotations

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from temporalcv import statistical_tests
from temporalcv.statistical_tests import dm_test
from tests._keyword_calls import by_keyword


def exact_long_run(d: list[int] | list[float], h: int, weights: str = "unit") -> Fraction:
    """
    Return the long-run variance of ``d`` as an exact fraction.

    A float is a whole number over a power of two, and ``Fraction(x)`` is that number,
    so the result is exact for floats as well as for integers.
    """
    values = [Fraction(x) for x in d]
    n = len(values)
    mean = sum(values, Fraction(0)) / n
    centred = [x - mean for x in values]
    gamma = [
        sum((centred[t] * centred[t - j] for t in range(j, n)), Fraction(0)) / n for j in range(h)
    ]
    weight = [Fraction(1) if weights == "unit" else 1 - Fraction(j, h) for j in range(h)]
    return gamma[0] + 2 * sum((weight[j] * gamma[j] for j in range(1, h)), Fraction(0))


def exact_statistic(d: list[int] | list[float], h: int, weights: str = "unit") -> float:
    """Return the statistic for the loss differential ``d``, from exact sums."""
    n = len(d)
    factor = (n + 1 - 2 * h + Fraction(h * (h - 1), n)) / n
    mean = sum((Fraction(x) for x in d), Fraction(0)) / n
    return float(mean) / math.sqrt(exact_long_run(d, h, weights) / n) * math.sqrt(factor)


def errors_with_absolute_loss_differential(
    d: list[int] | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return two error series whose absolute losses differ by exactly ``d``."""
    values = np.array(d, dtype=float)
    return np.maximum(values, 0.0), np.maximum(-values, 0.0)


# 36 integers in a cycle of about nine periods, with a mean of 19/18. The sum of the
# autocovariances with unit weights is positive to lag 4 and negative from lag 5 to 8.
PERSISTENT = [3, 4, 2, 1, -1, -2, 0, 2, 5, 4, 3, 1, 0, -2, -3, -1, 1, 2, 4, 3, 1, 0, -1, -2, 0, 1, 3, 5, 4, 2, 0, -1, -2, -1, 1, 2]  # fmt: skip
# 32 integers that change sign every period, with a mean of 1/4
ALTERNATING = [3, -2] * 8 + [2, -2] * 8
# 30 integers with a mean of 1. Centred they are 9, 8, -17 and 27 zeros: the sums of
# products at lags 0, 1 and 2 are 434, -64 and -153, and 434 - 2 * (64 + 153) is zero.
ZERO_AT_THREE_STEPS = [10, 9, -16] + [1] * 27
# 32 integers, two of them near 2**23 with opposite signs. The variance is 4.4e12 and the
# long-run variance at h = 2 is 1/16 (a sum of products of 2): the autocovariances cancel
# to fourteen digits, and what is left is positive.
WIDE_RANGE = [2**23 + 1, 1 - 2**23, 1, 2, 1, 0] + [1] * 26
# 30 floats: 0.1 moved up and down by 2**-11, then 28 times 0.1. Their mean is the float
# 0.1 exactly, and at h = 2 the sum with unit weights is exactly zero.
NEAR_CONSTANT = [0.1 + 2.0**-11, 0.1 - 2.0**-11] + [0.1] * 28


class TestTheStatisticWithUnitWeights:
    @pytest.mark.parametrize("h", [1, 2, 3, 4, 5])
    def test_equals_the_exact_computation(self, h: int) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        result = dm_test(errors_1=e1, errors_2=e2, horizon=h, loss="absolute")

        assert result.statistic == pytest.approx(exact_statistic(PERSISTENT, h), rel=1e-12)

    def test_bartlett_weights_would_give_another_number(self) -> None:
        """
        At h = 3 on this series: 1.662278 with unit weights, 1.917222 with Bartlett's.

        Both numbers were computed once with the exact sums above. Release 2.5.0 used
        Bartlett's weights (and divided each sum of products by n - j).
        """
        unit = exact_statistic(PERSISTENT, 3)
        bartlett = exact_statistic(PERSISTENT, 3, weights="bartlett")
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        result = dm_test(errors_1=e1, errors_2=e2, horizon=3, loss="absolute")

        assert unit == pytest.approx(1.662278, abs=5e-7)
        assert bartlett == pytest.approx(1.917222, abs=5e-7)
        assert result.statistic == pytest.approx(unit, rel=1e-12)

    def test_the_pvalue_is_students_t_on_n_minus_1(self) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        result = dm_test(errors_1=e1, errors_2=e2, horizon=3, loss="absolute")

        expected = 2 * stats.t.sf(abs(exact_statistic(PERSISTENT, 3)), df=len(PERSISTENT) - 1)
        assert result.pvalue == pytest.approx(expected, rel=1e-12)

    def test_without_the_harvey_factor_the_reference_is_normal(self) -> None:
        h, n = 3, len(PERSISTENT)
        factor = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        result = dm_test(
            errors_1=e1, errors_2=e2, horizon=h, loss="absolute", harvey_correction=False
        )

        unadjusted = exact_statistic(PERSISTENT, h) / factor
        assert result.statistic == pytest.approx(unadjusted, rel=1e-12)
        assert result.pvalue == pytest.approx(2 * stats.norm.sf(abs(unadjusted)), rel=1e-12)

    def test_one_step_is_unchanged(self) -> None:
        """At h = 1 there is one autocovariance, and its weight was always 1."""
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)
        n = len(PERSISTENT)
        mean = sum(PERSISTENT) / n
        variance = sum((x - mean) ** 2 for x in PERSISTENT) / n

        result = dm_test(errors_1=e1, errors_2=e2, horizon=1, loss="absolute")

        expected = mean / math.sqrt(variance / n) * math.sqrt((n - 1) / n)
        assert result.statistic == pytest.approx(expected, rel=1e-12)


class TestAVarianceThatIsNotPositive:
    """With unit weights the sum of autocovariances can be negative. Bartlett's cannot."""

    @pytest.mark.parametrize(
        ("series", "h", "statistic"),
        [
            (ALTERNATING, 2, 2.388623),
            (ALTERNATING, 4, 1.866810),
            (ALTERNATING, 6, 1.542615),
            (PERSISTENT, 6, 2.270510),
            (PERSISTENT, 8, 3.401103),
        ],
    )
    def test_warns_and_uses_bartlett_weights(
        self, series: list[int], h: int, statistic: float
    ) -> None:
        """The third value of each case was computed once with the exact sums above."""
        e1, e2 = errors_with_absolute_loss_differential(series)

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = dm_test(errors_1=e1, errors_2=e2, horizon=h, loss="absolute")

        expected = exact_statistic(series, h, weights="bartlett")
        assert expected == pytest.approx(statistic, abs=5e-7)
        assert result.statistic == pytest.approx(expected, rel=1e-10)

    def test_the_warning_names_the_lag_and_the_alternative(self) -> None:
        e1, e2 = errors_with_absolute_loss_differential(ALTERNATING)

        with pytest.warns(UserWarning) as caught:
            dm_test(errors_1=e1, errors_2=e2, horizon=4, loss="absolute")

        message = str(caught[0].message)
        assert "unit weights to lag 3" in message
        assert "reject more often than its nominal level" in message
        assert "variance_method='self_normalized'" in message

    def test_no_warning_where_the_variance_is_positive(self) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dm_test(errors_1=e1, errors_2=e2, horizon=4, loss="absolute")

    def test_one_step_never_falls_back(self) -> None:
        e1, e2 = errors_with_absolute_loss_differential(ALTERNATING)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = dm_test(errors_1=e1, errors_2=e2, horizon=1, loss="absolute")

        assert result.statistic == pytest.approx(exact_statistic(ALTERNATING, 1), rel=1e-12)

    def test_a_constant_differential_is_still_reported_as_such(self) -> None:
        """No variance at all: the warning of 2.5.0, not the one about the weights."""
        errors = np.linspace(-1.0, 1.0, 40)

        with pytest.warns(UserWarning, match="variance is non-positive") as caught:
            result = dm_test(errors_1=errors, errors_2=errors, horizon=3)

        assert len(caught) == 1
        assert math.isnan(result.statistic)


class TestALongRunVarianceThatIsExactlyZero:
    """
    Rounding must not turn a zero into a divisor of the order of 1e-16.

    Before the sums of products were added ahead of the division by n, this series gave
    a statistic of 119,106,418 and a p-value of 1.5e-214 at h = 3.
    """

    def test_the_series_is_what_the_class_says(self) -> None:
        assert exact_long_run(ZERO_AT_THREE_STEPS, 3) == 0
        assert exact_long_run(ZERO_AT_THREE_STEPS, 2) == Fraction(51, 5)
        assert exact_long_run(ZERO_AT_THREE_STEPS, 3, weights="bartlett") == Fraction(74, 9)

    @pytest.mark.parametrize("scale", [1.0, 3.0, 0.1, 1e-9, 7e11, 1 / 3, 1e-300, 1e300])
    def test_zero_counts_as_not_positive_in_any_unit(self, scale: float) -> None:
        """1.750676 was computed once with the exact sums above."""
        e1, e2 = errors_with_absolute_loss_differential(ZERO_AT_THREE_STEPS)

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = dm_test(errors_1=scale * e1, errors_2=scale * e2, horizon=3, loss="absolute")

        expected = exact_statistic(ZERO_AT_THREE_STEPS, 3, weights="bartlett")
        assert expected == pytest.approx(1.750676, abs=5e-7)
        assert result.statistic == pytest.approx(expected, rel=1e-10)

    def test_one_step_less_is_an_ordinary_case(self) -> None:
        """At h = 2 the same series has a long-run variance of 51/5: 1.628986."""
        e1, e2 = errors_with_absolute_loss_differential(ZERO_AT_THREE_STEPS)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        assert exact_statistic(ZERO_AT_THREE_STEPS, 2) == pytest.approx(1.628986, abs=5e-7)
        assert result.statistic == pytest.approx(exact_statistic(ZERO_AT_THREE_STEPS, 2), rel=1e-12)


class TestTheSignOfTheVarianceIsThatOfTheData:
    """
    Where the autocovariances nearly cancel, the arithmetic of the function must not decide.

    The sum counts as positive when it is above what it could move by if every error
    moved by one unit in its last place. Where the float sum is near that threshold it is
    computed again in exact integer arithmetic.
    """

    def test_the_two_series_are_what_the_comments_say(self) -> None:
        assert exact_long_run(WIDE_RANGE, 2) == Fraction(1, 16)
        assert exact_long_run(WIDE_RANGE, 1) > 4 * 10**12
        assert exact_long_run(NEAR_CONSTANT, 2) == 0
        assert exact_long_run(NEAR_CONSTANT, 2, weights="bartlett") == Fraction(1, 125829120)

    def test_a_small_positive_variance_is_used(self) -> None:
        """
        21.563859, computed once with the exact sums above.

        With a tolerance of (2h - 1) * n * eps times the variance, this series fell
        back to Bartlett weights and its p-value went from 3.2e-20 to 0.999997.
        """
        e1, e2 = errors_with_absolute_loss_differential(WIDE_RANGE)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        assert exact_statistic(WIDE_RANGE, 2) == pytest.approx(21.563859, abs=5e-7)
        assert result.statistic == pytest.approx(exact_statistic(WIDE_RANGE, 2), rel=1e-12)
        assert result.pvalue == pytest.approx(3.177158e-20, rel=1e-6, abs=0)

    def test_a_positive_sum_below_the_precision_of_the_data_is_not_used(self) -> None:
        """
        The same series with 2**30 in place of 2**23: the sum is still 2.

        One unit in the last place of the two large values can now move it by more than
        that (the threshold is 7,680, against 0.47 for WIDE_RANGE), so the Bartlett
        weights are used, with the warning.
        """
        wide = [2**30 + 1, 1 - 2**30, 1, 2, 1, 0] + [1] * 26
        e1, e2 = errors_with_absolute_loss_differential(wide)

        with pytest.warns(UserWarning, match="too close to zero to be told from it"):
            result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        assert 32 * exact_long_run(wide, 2) == 2
        expected = exact_statistic(wide, 2, weights="bartlett")
        assert result.statistic == pytest.approx(expected, rel=1e-12, abs=0)

    def test_a_zero_that_the_rounded_mean_made_positive_is_a_zero(self) -> None:
        """
        5835.9017, computed once with the exact sums above (Bartlett weights).

        In floating point the sum came out positive, of the order of 1e-20, and the
        statistic was 17,308,238,609.
        """
        e1, e2 = errors_with_absolute_loss_differential(NEAR_CONSTANT)

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        expected = exact_statistic(NEAR_CONSTANT, 2, weights="bartlett")
        assert expected == pytest.approx(5835.9017, abs=5e-5)
        assert result.statistic == pytest.approx(expected, rel=1e-12)


class TestTheDecisionIsTheDatas:
    """
    Whether the sum counts as positive does not depend on how the errors are written.

    The threshold is what the sum could move by if every error moved by one unit in its
    last place. A change of units moves the errors within that, and the sum is symmetric
    in time, so neither moves the decision.
    """

    def test_a_change_of_units_does_not_move_it(self) -> None:
        """
        Errors of 1000 + d and 1000 - d, whose squared losses differ by exactly 4000 d.

        For ZERO_AT_THREE_STEPS the sum is exactly zero at h = 3, and the Bartlett weights
        are used. Multiplied by 1 + 2**-20 the errors are rounded, and the differential,
        computed as (e1 - e2) * (e1 + e2), stays within its precision of 4000 d.
        """
        d = np.array(ZERO_AT_THREE_STEPS, dtype=float)
        expected = exact_statistic(ZERO_AT_THREE_STEPS, 3, weights="bartlett")

        for factor in (1.0, 1.0 + 2.0**-20):
            with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
                result = dm_test(
                    errors_1=(1000 + d) * factor, errors_2=(1000 - d) * factor, horizon=3
                )
            assert result.statistic == pytest.approx(expected, rel=1e-9)

    def test_nor_does_the_direction_of_time(self) -> None:
        """
        Two values of 1 + 2**52 and 1 - 2**52 side by side, and two others moved by 105/64.

        The exact sum at h = 2 is 5.38330078125, far within what one unit in the last
        place of the two large values could move it by: the Bartlett weights are used,
        forward and backward.
        """
        d = np.ones(32)
        d[[1, 10, 11, 13]] = [1 + 105 / 64, 1 + 2.0**52, 1 - 2.0**52, 1 - 105 / 64]
        e1, e2 = errors_with_absolute_loss_differential(d.tolist())
        expected = exact_statistic(d.tolist(), 2, weights="bartlett")

        for first, second in ((e1, e2), (e1[::-1], e2[::-1])):
            with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
                result = dm_test(errors_1=first, errors_2=second, horizon=2, loss="absolute")
            assert result.statistic == pytest.approx(expected, rel=1e-9, abs=0)
            assert result.mean_loss_diff == 1.0

        assert 32 * exact_long_run(d.tolist(), 2) == Fraction(5.38330078125)

    @pytest.mark.parametrize("h", [1, 3, 8])
    def test_reversed_series_give_the_same_test(self, h: int) -> None:
        rng = np.random.default_rng(20261222)
        e1, e2 = rng.standard_normal(200), 1.1 * rng.standard_normal(200)

        forward = dm_test(errors_1=e1, errors_2=e2, horizon=h)
        backward = dm_test(errors_1=e1[::-1], errors_2=e2[::-1], horizon=h)

        assert backward.statistic == pytest.approx(forward.statistic, rel=1e-12)
        assert backward.pvalue == pytest.approx(forward.pvalue, rel=1e-10)

    @pytest.mark.parametrize("variance_method", ["hac", "self_normalized"])
    def test_equal_losses_are_exactly_equal(self, variance_method: str) -> None:
        """
        Errors of 2**-100 against 0, after a period in which both errors are 2**500.

        The losses of the first period are equal: the differential is 0 there and
        2**-200 in the 31 others. Errors 2**600 times smaller than the largest must not
        vanish from the test, which is that of 0 followed by 31 ones: a statistic of
        exactly 31 at h = 1.
        """
        e1, e2 = np.full(32, 2.0**-100), np.zeros(32)
        e1[0] = e2[0] = 2.0**500
        zero_then_ones = np.r_[0.0, np.ones(31)]

        result = dm_test(errors_1=e1, errors_2=e2, variance_method=variance_method)

        reference = dm_test(
            errors_1=zero_then_ones, errors_2=np.zeros(32), variance_method=variance_method
        )
        assert (result.statistic, result.pvalue) == (reference.statistic, reference.pvalue)
        assert result.mean_loss_diff == 31 / 32 * 2.0**-200
        assert exact_statistic([0] + [1] * 31, 1) == pytest.approx(31.0, rel=1e-12)
        if variance_method == "hac":
            assert result.statistic == pytest.approx(31.0, rel=1e-12)

    def test_a_sum_that_one_unit_in_the_last_place_moves_past_zero(self) -> None:
        """
        Values of 2**58 and -2**58 five periods apart in a series of 10s, at h = 31.

        The exact sum with unit weights is 2. Moving 2**58 by one unit in its last place
        (64) makes it -6: the sum is within the precision of the data, and the Bartlett
        weights are used.
        """
        d = np.full(32, 10.0)
        d[[0, 1, 3, 6, 31]] = [11, 2.0**58, 30, -(2.0**58), 9]
        e1, e2 = errors_with_absolute_loss_differential(d.tolist())
        moved = d.tolist()
        moved[1] += 64

        # One record of every warning: before pytest 8, a pytest.warns inside another kept
        # the warnings it did not match, and the outer one saw none.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = dm_test(errors_1=e1, errors_2=e2, horizon=31, loss="absolute")

        messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert any("needs 30 autocovariances" in m for m in messages), messages
        assert any("too close to zero to be told from it" in m for m in messages), messages
        assert 32 * exact_long_run(d.tolist(), 31) == 2
        assert 32 * exact_long_run(moved, 31) == -6
        expected = exact_statistic(d.tolist(), 31, weights="bartlett")
        assert result.statistic == pytest.approx(expected, rel=1e-9, abs=0)
        assert result.mean_loss_diff == 10.0

    def test_a_mean_loss_among_the_subnormal_floats(self) -> None:
        """
        Squares of 1.75 * 2**-538 against 0: 0.77 times the smallest subnormal float.

        The mean loss differential rounds to that float, 2**-1074. The losses do not
        vary, so there is no statistic.
        """
        with pytest.warns(UserWarning, match="variance is non-positive"):
            result = dm_test(errors_1=np.full(31, 1.75 * 2.0**-538), errors_2=np.zeros(31))

        assert float(Fraction(1.75 * 2.0**-538) ** 2) == 2.0**-1074
        assert result.mean_loss_diff == 2.0**-1074

    def test_a_sum_far_from_the_threshold_needs_no_exact_arithmetic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """1 plus noise of 1e-4, 10,000 values, at h = 365: the float sums decide."""

        def refuse(d: np.ndarray, h: int) -> tuple[Fraction, Fraction]:
            raise AssertionError("the sums were computed in exact arithmetic")

        monkeypatch.setattr(statistical_tests, "_exact_long_run_sums", refuse)
        d = 1 + 1e-4 * np.random.default_rng(123).standard_normal(10_000)

        result = dm_test(errors_1=d, errors_2=np.zeros_like(d), horizon=365, loss="absolute")

        assert math.isfinite(result.statistic)


class TestAVariationTheDataResolveIsUsed:
    """
    A differential far smaller than the errors, whose variation the errors still fix.

    Each error is known to one unit in its last place, so each value of the differential
    to about ``eps`` times the errors. Where those intervals leave no doubt about the
    sign of the sum, the sum is used, as it is for the same differential at errors of 0.
    """

    @pytest.mark.parametrize("size", [2.0**40, 2.0**44])
    def test_an_alternating_differential_far_below_the_errors(self, size: float) -> None:
        """
        Errors of size + 1 and size + 3 in turn against size: a differential of 1, 3, 1, ...

        With unit weights at h = 2 the sum is -98 (100 times the long-run variance), and
        the Bartlett weights give 1. Every value is known to within 2**-10 at 2**40 and
        2**-6 at 2**44, which cannot carry the Bartlett sum to zero: the Bartlett weights
        are used, as for the same differential at errors of 0.
        """
        e1, e2 = np.tile([size + 1, size + 3], 50), np.full(100, size)
        differential = np.tile([1.0, 3.0], 50).tolist()

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        assert 100 * exact_long_run(differential, 2) == -98
        assert 100 * exact_long_run(differential, 2, weights="bartlett") == 1
        expected = exact_statistic(differential, 2, weights="bartlett")
        assert result.statistic == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("n", [4_000, 200_000])
    def test_many_values_that_alternate_far_below_the_errors(self, n: int) -> None:
        """
        Errors of 2**46 + 1 and 2**46 + 3 in turn against 2**46, each value known to 1/16.

        The Bartlett sum is 1 at every n. A bound on how far it can move that counts
        the second-order term, 2 * n / 256, passes 1 at n = 4,000, and a bound on the
        rounding of ``K c`` by cumulative sums, near 16 * n**3 * eps / 16, at n = 200,000.
        Neither can lower the sum: the statistic is that of the same differential at
        errors of 0, 2 * n with the correction of Harvey, Leybourne and Newbold.
        """
        size = 2.0**46
        e1, e2 = np.tile([size + 1, size + 3], n // 2), np.full(n, size)

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        expected = 2 * n * math.sqrt((n - 3 + 2 / n) / n)
        assert result.statistic == pytest.approx(expected, rel=1e-9)

    def test_values_whose_intervals_do_not_touch_vary(self) -> None:
        """
        Errors of 2**50 + 1 and 2**50 + 9 in turn against 2**50: 1, 9, 1, ... each within 1.

        The intervals [0, 2] and [8, 10] do not meet, so the differential varies, and both
        variances are used.
        """
        size = 2.0**50
        e1, e2 = np.tile([size + 1, size + 9], 20), np.full(40, size)
        at_zero = np.tile([1.0, 9.0], 20), np.zeros(40)

        for method in ("hac", "self_normalized"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = dm_test(errors_1=e1, errors_2=e2, loss="absolute", variance_method=method)
            reference = by_keyword(dm_test, *at_zero, loss="absolute", variance_method=method)
            assert result.statistic == pytest.approx(reference.statistic, rel=1e-12)
        assert result.statistic == pytest.approx(70.710678, rel=1e-6)

    def test_a_variance_that_is_used_is_accurate(self) -> None:
        """
        A sum of 2 * a**2 under terms near 2, with a = 2**-21 + 2**-33, at h = 2.

        Rounding the sum of squares near 2 loses about 5e-4 of 2 * a**2. The rounding is
        within the threshold, but more than 2**-20 of the sum: the sum is computed exactly.
        """
        a = 2.0**-21 + 2.0**-33
        d = 2.0**-25 + np.r_[1.0, -1.0, 0.0, a, 0.0, -a, np.zeros(26)]
        e1, e2 = errors_with_absolute_loss_differential(d.tolist())

        result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        assert 32 * exact_long_run(d.tolist(), 2) == 2 * Fraction(a) ** 2
        assert result.statistic == pytest.approx(exact_statistic(d.tolist(), 2), rel=1e-9)

    def test_identical_forecasts_need_no_exact_mean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A differential of zeros is its own mean: no sum of all the values is formed."""

        def refuse(values: object) -> float:
            raise AssertionError("math.fsum was called")

        e = np.random.default_rng(7).standard_normal(1000)
        monkeypatch.setattr(math, "fsum", refuse)

        with pytest.warns(UserWarning, match="variance is non-positive"):
            result = dm_test(errors_1=e, errors_2=e.copy())

        assert math.isnan(result.statistic)
        assert result.mean_loss_diff == 0.0

    def test_at_one_step_a_resolved_variation_is_used(self) -> None:
        """
        Errors of 2**50 + 1 and 2**50 + 5.5 in turn against 2**50, each value known to 1.

        The intervals [0, 2] and [4.5, 6.5] do not meet. At h = 1 the sum is a sum of
        squares, which the second-order part of a change cannot lower, so the variance
        is used, as for the same differential at errors of 0.
        """
        size = 2.0**50
        e1, e2 = np.tile([size + 1, size + 5.5], 20), np.full(40, size)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = dm_test(errors_1=e1, errors_2=e2, loss="absolute")

        reference = dm_test(
            errors_1=np.tile([1.0, 5.5], 20), errors_2=np.zeros(40), loss="absolute"
        )
        assert result.statistic == pytest.approx(reference.statistic, rel=1e-12)

    def test_the_exact_mean_does_not_depend_on_the_order(self) -> None:
        """
        65,537 values: 1 and -1 in the first block of 65,536, and 2**-55 in the second.

        Summed block by block, the reversed series lost 2**-55 when its first block, which
        holds 2**-55 and -1, was rounded to -1. One sum, exactly rounded, keeps it.
        """
        n = 65_537
        d = np.zeros(n)
        d[0], d[1], d[-1] = 1.0, -1.0, 2.0**-55
        e1, e2 = np.maximum(d, 0), np.maximum(-d, 0)

        forward = dm_test(errors_1=e1, errors_2=e2, loss="absolute")
        backward = dm_test(errors_1=e1[::-1], errors_2=e2[::-1], loss="absolute")

        assert forward.mean_loss_diff == backward.mean_loss_diff == math.fsum(d) / n

    def test_a_sum_that_is_clearly_signed_needs_no_gradient(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A negative sum with unit weights, and a clearly positive one with Bartlett's."""

        def refuse(*args: object) -> np.ndarray:
            raise AssertionError("the gradient threshold was computed")

        monkeypatch.setattr(statistical_tests, "_band_sums", refuse)

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = dm_test(
                errors_1=np.tile([1.0, 3.0], 50), errors_2=np.zeros(100), horizon=2, loss="absolute"
            )

        assert result.statistic == pytest.approx(2 * 100 * math.sqrt(97.02 / 100), rel=1e-12)

    def test_a_warning_names_the_line_that_called(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dm_test(errors_1=np.ones(40), errors_2=np.ones(40))

        assert caught
        assert all(w.filename == __file__ for w in caught), [w.filename for w in caught]


class TestLossesThatDifferInTheirLastDigits:
    """
    Two error series that differ by about one unit in their last place.

    The differential is then of the order of the precision of the losses, and the data
    do not determine any variation of it: no statistic, a p-value of 1 and a warning.
    """

    @pytest.mark.parametrize("variance_method", ["hac", "self_normalized"])
    @pytest.mark.parametrize("h", [1, 3])
    def test_no_statistic_and_a_pvalue_of_one(self, h: int, variance_method: str) -> None:
        rng = np.random.default_rng(20261222)
        e2 = rng.standard_normal(60)
        e1 = e2 * (1 + 2.0**-52 * rng.integers(-2, 3, 60))

        with pytest.warns(UserWarning, match="variance is (non-positive|zero)"):
            result = dm_test(errors_1=e1, errors_2=e2, horizon=h, variance_method=variance_method)

        assert np.any(e1 != e2)
        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0


class TestAConstantDifferentialThatIsNotZero:
    """
    One model is worse by the same amount in every period: there is no variance.

    0.1 is not a binary fraction, so the mean of thirty of them is not 0.1 exactly.
    Through 2.5.0 the difference passed for variation: a statistic of 1.9e16 at h = 1.
    """

    @pytest.mark.parametrize("variance_method", ["hac", "self_normalized"])
    @pytest.mark.parametrize("loss", ["absolute", "squared"])
    @pytest.mark.parametrize("h", [1, 3])
    def test_no_statistic_and_a_pvalue_of_one(
        self, h: int, loss: str, variance_method: str
    ) -> None:
        with pytest.warns(UserWarning, match="variance is (non-positive|zero)") as caught:
            result = dm_test(
                errors_1=np.full(30, 0.1),
                errors_2=np.zeros(30),
                horizon=h,
                loss=loss,
                variance_method=variance_method,
            )

        assert len(caught) == 1
        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0
        assert result.mean_loss_diff == pytest.approx(0.1 if loss == "absolute" else 0.01)


class TestTheUnitOfTheErrors:
    """The statistic is a ratio: it cannot depend on the unit the errors are in."""

    @pytest.mark.parametrize("exponent", [-500, -200, 200, 500])
    @pytest.mark.parametrize("h", [1, 3])
    def test_a_power_of_two_changes_no_bit_with_absolute_loss(self, h: int, exponent: int) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)
        scale = 2.0**exponent

        result = dm_test(errors_1=scale * e1, errors_2=scale * e2, horizon=h, loss="absolute")

        reference = dm_test(errors_1=e1, errors_2=e2, horizon=h, loss="absolute")
        assert result.statistic == reference.statistic
        assert result.pvalue == reference.pvalue
        assert result.mean_loss_diff == scale * reference.mean_loss_diff

    @pytest.mark.parametrize("exponent", [-250, -100, 100, 250])
    @pytest.mark.parametrize("variance_method", ["hac", "self_normalized"])
    def test_nor_with_squared_loss(self, variance_method: str, exponent: int) -> None:
        rng = np.random.default_rng(20261222)
        e1, e2 = rng.standard_normal(60), 1.2 * rng.standard_normal(60)
        scale = 2.0**exponent

        result = dm_test(
            errors_1=scale * e1, errors_2=scale * e2, horizon=2, variance_method=variance_method
        )

        reference = dm_test(errors_1=e1, errors_2=e2, horizon=2, variance_method=variance_method)
        assert result.statistic == reference.statistic
        assert result.pvalue == reference.pvalue

    @pytest.mark.parametrize("scale", [1e-81, 1e77])
    def test_units_where_the_products_of_2_5_0_overflowed_or_vanished(self, scale: float) -> None:
        """Release 2.5.0 returned nan for both, with a p-value of nan or of 1.0."""
        e1, e2 = np.tile([1.0, 2.0], 15), np.ones(30)

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = dm_test(errors_1=scale * e1, errors_2=scale * e2, horizon=2)
        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            reference = dm_test(errors_1=e1, errors_2=e2, horizon=2)

        assert result.statistic == pytest.approx(reference.statistic, rel=1e-12)

    def test_errors_whose_squares_overflow_raise(self) -> None:
        rng = np.random.default_rng(20261222)

        with pytest.raises(ValueError, match="loss differential is not finite"):
            dm_test(errors_1=1e200 * rng.standard_normal(40), errors_2=rng.standard_normal(40))

    def test_infinite_errors_raise(self) -> None:
        rng = np.random.default_rng(20261222)
        errors = rng.standard_normal(40)
        errors[5] = np.inf

        with pytest.raises(ValueError, match="errors_1 must be finite"):
            dm_test(errors_1=errors, errors_2=rng.standard_normal(40), loss="absolute")

    def test_squares_that_would_vanish_do_not_change_the_result(self) -> None:
        """
        Squared errors of 1 against 0, 0, 0, 2: the differential 1, 1, 1, -3 has mean 0.

        In the unit 2**-538 the squares of the first series are below the smallest float.
        Taken in that unit they were zero, the mean was not, and the p-value was 0.003.
        """
        e1, e2 = np.ones(32), np.tile([0.0, 0.0, 0.0, 2.0], 8)

        result = dm_test(errors_1=2.0**-538 * e1, errors_2=2.0**-538 * e2)

        assert (result.statistic, result.pvalue) == (0.0, 1.0)
        assert dm_test(errors_1=e1, errors_2=e2).pvalue == 1.0

    def test_a_differential_far_smaller_than_the_errors(self) -> None:
        """
        Errors of 1 in both series at even periods, of whole numbers times 2**-660 at odd ones.

        The differential is 0, or a whole number times 2**-660, and its products with
        itself are below the smallest float. Divided by its own size first, it gives the
        statistic of the whole numbers: 3.955210, computed once with the exact sums above.
        Release 2.5.0 returned a statistic of nan, with a warning that the variance was zero.
        """
        whole_1 = [3, 0, 5, 1, 4, 2, 5, 0, 1, 3, 4, 4, 2, 0, 5, 3, 1, 2, 5, 4]
        whole_2 = [1, 2, 0, 1, 1, 3, 2, 0, 0, 1, 2, 5, 0, 1, 3, 0, 1, 0, 2, 1]
        e1, e2 = np.ones(40), np.ones(40)
        e1[1::2] = np.array(whole_1) * 2.0**-660
        e2[1::2] = np.array(whole_2) * 2.0**-660
        differential = [0] * 40
        differential[1::2] = [a - b for a, b in zip(whole_1, whole_2)]

        result = dm_test(errors_1=e1, errors_2=e2, horizon=2, loss="absolute")

        assert exact_long_run(differential, 2) > 0
        assert exact_statistic(differential, 2) == pytest.approx(3.955210, abs=5e-7)
        assert result.statistic == pytest.approx(exact_statistic(differential, 2), rel=1e-12)
        assert result.mean_loss_diff == sum(differential) / 40 * 2.0**-660

    def test_a_mean_loss_near_the_largest_float_is_returned(self) -> None:
        """Squares of 1e154 and 0 in turn: the mean is 5e307, and their sum is not a float."""
        e1, e2 = np.tile([1e154, 0.0], 15), np.zeros(30)

        with np.errstate(all="raise"):
            result = dm_test(errors_1=e1, errors_2=e2)

        assert result.mean_loss_diff == pytest.approx(5e307, rel=1e-12)
        assert result.statistic == pytest.approx(
            dm_test(errors_1=np.tile([1.0, 0.0], 15), errors_2=e2).statistic
        )

    def test_the_same_errors_with_absolute_loss_do_not(self) -> None:
        rng = np.random.default_rng(20261222)
        e1, e2 = rng.standard_normal(40), rng.standard_normal(40)

        result = dm_test(errors_1=1e200 * e1, errors_2=1e200 * e2, loss="absolute")

        assert result.statistic == pytest.approx(
            dm_test(errors_1=e1, errors_2=e2, loss="absolute").statistic, rel=1e-12
        )

    def test_products_that_vanish_beside_equal_errors(self) -> None:
        """
        Errors of 2**-550 against 0 after one period of equal errors of 2**-100.

        Every product (e1 - e2) * (e1 + e2) of the 29 periods is 2**-1100, below the
        smallest float. The differential is 0 and then 29 values of one size, as at any
        unit: a statistic of 29.
        """
        e1, e2 = np.r_[2.0**-100, np.full(29, 2.0**-550)], np.r_[2.0**-100, np.zeros(29)]

        result = dm_test(errors_1=e1, errors_2=e2)

        scaled = dm_test(errors_1=e1 * 2.0**100, errors_2=e2 * 2.0**100)
        reference = dm_test(errors_1=np.r_[0.0, np.ones(29)], errors_2=np.zeros(30))
        assert (result.statistic, result.pvalue) == (scaled.statistic, scaled.pvalue)
        assert (result.statistic, result.pvalue) == (reference.statistic, reference.pvalue)
        assert result.statistic == pytest.approx(29.0, rel=1e-12)

    @pytest.mark.parametrize(
        ("first", "second", "factor"),
        [
            (np.tile([1.2e308, 1.4e308], 15), np.full(30, 1e308), 2.0**-600),
            (np.tile([3.0, 5.0], 15) * 2.0**-1070, np.full(30, 2.0**-1070), 2.0**1000),
        ],
        ids=["near the largest float", "among the subnormal floats"],
    )
    def test_absolute_losses_at_the_ends_of_the_floats(
        self, first: np.ndarray, second: np.ndarray, factor: float
    ) -> None:
        """The sum |e1| + |e2| of the uncertainty overflowed, and eps times it vanished."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = dm_test(errors_1=first, errors_2=second, loss="absolute")

        moved = dm_test(errors_1=first * factor, errors_2=second * factor, loss="absolute")
        assert result.statistic == pytest.approx(moved.statistic, rel=1e-12)
        assert result.statistic == pytest.approx(16.155494, rel=1e-6)

    @pytest.mark.parametrize("loss", ["absolute", "squared"])
    def test_subnormal_errors_are_known_to_their_last_place(self, loss: str) -> None:
        """
        Errors of b + q and b + 2q in turn against b, with b = 2**-1034 and q = 2**-1074.

        Below 2**-1022 the last place of a float is q whatever its size, so these errors
        differ by one and two units in their last place: the data do not tell the losses
        apart. Multiplied by 2**100 the same numbers are normal floats, whose last place
        is 2**-986, and the differences are resolved.
        """
        q, b = 2.0**-1074, 2.0**-1034
        e1, e2 = np.tile([b + q, b + 2 * q], 20), np.full(40, b)

        with pytest.warns(UserWarning, match="too small to be told from zero"):
            result = dm_test(errors_1=e1, errors_2=e2, loss=loss)

        assert math.isnan(result.statistic) and result.pvalue == 1.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            resolved = dm_test(errors_1=e1 * 2.0**100, errors_2=e2 * 2.0**100, loss=loss)
        assert resolved.pvalue < 1e-10

    @pytest.mark.parametrize(("loss", "k"), [("absolute", 26), ("squared", 32)])
    def test_the_precision_of_the_errors_has_no_jump_at_2_to_the_minus_1022(
        self, loss: str, k: int
    ) -> None:
        """
        Errors of b and b + k*q in turn against b - 100*q, with b = 2**-1022 and q = 2**-1074,
        and the same errors less q and less 2q.

        A float is known to eps * |e| at and above b, and to q below it; at b the two are
        equal. Moving every error down by q changes the precision of the losses by little,
        and the variation of the differential is resolved at all three positions.
        """
        q, b = 2.0**-1074, 2.0**-1022
        results = []
        for shift in (0, 1, 2):
            e1 = np.tile([b, b + k * q], 20) - shift * q
            e2 = np.full(40, b - 100 * q) - shift * q
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                results.append(dm_test(errors_1=e1, errors_2=e2, loss=loss))

        assert all(result.pvalue < 1e-10 for result in results)
        for result in results[1:]:
            assert result.statistic == pytest.approx(results[0].statistic, rel=1e-9)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps,
        reason="long double is double precision here",
    )
    @pytest.mark.parametrize("loss", ["absolute", "squared"])
    def test_long_double_errors_below_the_normal_floats_under_strict_settings(
        self, loss: str
    ) -> None:
        """Errors of 2**-1030 / 3 and twice that round when converted to double."""
        small = np.longdouble(2.0**-1030) / 3
        e1 = np.tile(np.array([small, 2 * small]), 20)
        e2 = np.zeros(40, dtype=np.longdouble)
        with warnings.catch_warnings(record=True) as default:
            warnings.simplefilter("always")
            expected = dm_test(errors_1=e1, errors_2=e2, loss=loss)
        with warnings.catch_warnings(record=True) as strict, np.errstate(under="raise"):
            warnings.simplefilter("always")
            result = dm_test(errors_1=e1, errors_2=e2, loss=loss)

        assert math.isfinite(expected.statistic)
        assert (result.statistic, result.pvalue) == (expected.statistic, expected.pvalue)
        assert [str(w.message) for w in strict] == [str(w.message) for w in default]

    @pytest.mark.parametrize(("h", "weights"), [(1, "unit"), (3, "bartlett")])
    def test_products_below_the_smallest_float_in_one_unit_only(self, h: int, weights: str) -> None:
        """
        Squared errors of a and a / 2, a / 2 and a, and b and b / 2 in turn, with
        a = 2**-449 and b = 2**-540: a differential of 0.75 a**2, -0.75 a**2 and
        0.75 b**2, of mean b**2 / 4.

        The products (e1 - e2) * (e1 + e2) of the third periods are 0.75 * 2**-1080, below
        the smallest float, and normal floats in the unit 2**100. The errors are normal
        floats in every unit tested. Release 2.5.0 returned nan in the first four units.
        At h = 3 the long-run variance with unit weights is negative, and Bartlett weights
        are used.
        """
        a, b = 2.0**-449, 2.0**-540
        e1, e2 = np.array([a, a / 2, b] * 10), np.array([a / 2, a, b / 2] * 10)
        differential = [3 * 2**182, -3 * 2**182, 3] * 10  # in the unit 2**-1082
        results, messages = [], []
        for k in (-400, 0, 3, 100, 600):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                results.append(dm_test(errors_1=e1 * 2.0**k, errors_2=e2 * 2.0**k, horizon=h))
            messages.append([str(w.message) for w in caught])

        assert len({(result.statistic, result.pvalue) for result in results}) == 1
        assert all(message == messages[0] for message in messages)
        expected = exact_statistic(differential, h, weights)
        assert results[0].statistic == pytest.approx(expected, rel=1e-12, abs=0)

    @pytest.mark.parametrize(
        ("first_1", "first_2"), [(2.0**-600, 0.0), (0.0, 0.0)], ids=["2**-600", "tie"]
    )
    def test_the_quick_differential_where_the_largest_loss_differs(
        self, first_1: float, first_2: float
    ) -> None:
        """
        A product that vanishes (2**-1200) or is zero (a tie) beside normal errors whose
        largest loss differs: the rescaled computation divides by the same power of two, so
        the quick one is kept, and the two are the same bit for bit.
        """
        rng = np.random.default_rng(0)
        e1, e2 = rng.standard_normal(1000), rng.standard_normal(1000)
        e1[0], e2[0] = first_1, first_2
        top = float(max(np.max(np.abs(e1)), np.max(np.abs(e2))))

        quick = statistical_tests._quick_squared_differential(e1, e2, top)
        rescaled = statistical_tests._rescaled_squared_differential(e1, e2)

        assert quick is not None
        assert quick.exponent == rescaled.exponent
        assert quick.values.tolist() == rescaled.values.tolist()

    def test_an_equal_loss_far_larger_than_the_others(self) -> None:
        """
        Squared errors of a and a, b and 0, 0 and b, and 0 and 0 in turn, a = 2**480 and
        b = 2**32, the first 0 of model 1 raised to 2**-60: differentials of 0, 2**64,
        -2**64 and 0, and 2**-120 in the fourth period. Divided by the largest error, which
        is in a period of equal losses, the product of the fourth period vanished: the
        statistic was 0 in the units 1 and 1/2, and 9.0e-57 in the units 2 and 8.
        """
        a, b = 2.0**480, 2.0**32
        e1, e2 = np.array([a, b, 0.0, 0.0] * 10), np.array([a, 0.0, b, 0.0] * 10)
        e1[3] = 2.0**-60
        differential = [0, 2**184, -(2**184), 0] * 10  # in the unit 2**-120
        differential[3] = 1
        units = (-900, -1, 0, 1, 3, 479)  # at 2**480, 2**(32 + 480) squared overflows

        results = [dm_test(errors_1=e1 * 2.0**k, errors_2=e2 * 2.0**k) for k in units]

        assert len({(result.statistic, result.pvalue) for result in results}) == 1
        expected = exact_statistic(differential, 1)
        assert results[0].statistic == pytest.approx(expected, rel=1e-12, abs=0)
        assert expected == pytest.approx(9.00467635e-57, rel=1e-8, abs=0)
        assert [result.mean_loss_diff for result in results] == pytest.approx(
            [2.0 ** (2 * k - 120) / 40 for k in units], rel=1e-12, abs=0
        )

    @pytest.mark.parametrize(
        ("e1", "e2"),
        [
            (
                np.r_[2.0**1000, 2.0**-100 * np.tile([1.0, 3.0], 20)],
                np.r_[2.0**1000, np.full(40, 2.0**-100)],
            ),
            (
                np.r_[1.0, 0.0, 0.0, 2.0**-600, 0.0, np.zeros(35)],
                np.r_[0.0, 1.0, 0.0, 0.0, 2.0**-600, np.zeros(35)],
            ),
        ],
        ids=["equal errors of 2**1000 beside 2**-100", "centred values of 2**-600"],
    )
    def test_underflow_is_not_an_error_under_strict_settings(
        self, e1: np.ndarray, e2: np.ndarray
    ) -> None:
        """Values that fall below the smallest float are part of the arithmetic."""
        with warnings.catch_warnings(record=True) as default:
            warnings.simplefilter("always")
            expected = dm_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)
        with warnings.catch_warnings(record=True) as strict, np.errstate(under="raise"):
            warnings.simplefilter("always")
            result = dm_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert (result.statistic, result.pvalue) == (expected.statistic, expected.pvalue)
        assert [str(w.message) for w in strict] == [str(w.message) for w in default]


class TestTheMeanIsRemovedInTwoPasses:
    """
    Values that agree in most digits: a mean computed in one pass is off by rounding of the
    order of their variation. Through release 2.5.0 that rounding decided the
    self-normalizer.
    """

    def test_the_self_normalized_statistic_in_both_orders(self) -> None:
        """
        40 absolute errors of 1 and 1 + 9 * eps in turn against zeros: release 2.5.0 gave
        1.295e16, and 1.771e16 for the same errors in reverse order.
        """
        errors = np.tile([1.0, 1.0 + 9 * 2.0**-52], 20)
        values = [Fraction(x) for x in errors]
        mean = sum(values, Fraction(0)) / 40
        partial, total = Fraction(0), Fraction(0)
        for x in values:  # the squares of the partial sums are the same in reverse order
            partial += x - mean
            total += partial * partial
        expected = math.sqrt(40) * float(mean) / math.sqrt(float(total / 40**2))

        for series in (errors, errors[::-1]):
            result = dm_test(
                errors_1=series,
                errors_2=np.zeros(40),
                loss="absolute",
                variance_method="self_normalized",
            )
            assert result.statistic == pytest.approx(expected, rel=1e-12)
        assert expected == pytest.approx(5.661e16, rel=1e-3)

    def test_a_clark_west_differential_that_does_not_vary(self) -> None:
        """
        Restricted errors of 0.3, unrestricted errors of 0, and each model's predictions the
        negatives of its errors: an adjusted differential of -0.18 in every period. Its mean
        in one pass is off by rounding, and release 2.5.0 gave the self-normalized statistic
        -1.096e16 (p = 0.001). The self-normalizer is 0: the variance is zero.
        """
        restricted = np.full(30, 0.3)

        assert statistical_tests.compute_self_normalized_variance(np.full(30, -0.18)) == 0.0
        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = statistical_tests.cw_test(
                errors_unrestricted=np.zeros(30),
                errors_restricted=restricted,
                predictions_unrestricted=np.zeros(30),
                predictions_restricted=-restricted,
                variance_method="self_normalized",
            )
        assert math.isnan(result.statistic) and result.pvalue == 1.0

    def test_the_clark_west_statistic_in_both_orders(self) -> None:
        """
        Errors of 1 + k * eps against zeros, with equal predictions, have squared losses
        that round to 1 + 2k * eps: release 2.5.0 gave the self-normalized statistic
        1.042e16, and 6.145e15 in reverse order. The losses differ by no more than their
        precision, 6 eps each as ``dm_test`` counts it, so ``dm_test`` takes them as equal.
        Since 2.6.0 ``cw_test`` follows the same convention, in both orders and under both
        variance methods (#179).
        """
        k = [4, 5, 7, 9, 0, 1, 8, 9, 2, 3, 8, 4, 2, 8, 2, 4, 6, 5, 0, 0]
        k += [8, 7, 8, 5, 8, 3, 4, 7, 1, 3, 1, 4, 9, 1, 3, 4, 9, 2, 5, 2]
        errors = 1.0 + np.array(k) * 2.0**-52
        # (1 + k eps)**2 rounds to 1 + 2k eps: k**2 eps**2 is below half its last place
        assert (errors**2).tolist() == [1.0 + 2 * j * 2.0**-52 for j in k]
        zeros = np.zeros(40)

        for series in (errors, errors[::-1]):
            for method in ("hac", "self_normalized"):
                with pytest.warns(UserWarning, match="variance is"):
                    reference = statistical_tests.dm_test(
                        errors_1=series, errors_2=zeros, variance_method=method
                    )
                with pytest.warns(UserWarning, match="CW test variance is zero"):
                    result = statistical_tests.cw_test(
                        errors_unrestricted=series,
                        errors_restricted=zeros,
                        predictions_unrestricted=zeros,
                        predictions_restricted=zeros,
                        variance_method=method,
                    )
                assert math.isnan(reference.statistic)
                assert math.isnan(result.statistic) and result.pvalue == 1.0

    def test_a_clark_west_statistic_beyond_the_precision_in_both_orders(self) -> None:
        """
        Errors of 1 + k * 2**-48 have squared losses of exactly 1 + k * 2**-47, which differ
        by more than their precision. The self-normalized statistic is that of exact
        arithmetic on those losses, in both orders, as ``dm_test``'s is.
        """
        k = [4, 5, 7, 9, 0, 1, 8, 9, 2, 3, 8, 4, 2, 8, 2, 4, 6, 5, 0, 0]
        k += [8, 7, 8, 5, 8, 3, 4, 7, 1, 3, 1, 4, 9, 1, 3, 4, 9, 2, 5, 2]
        errors = 1.0 + np.array(k) * 2.0**-48
        # (1 + k a)**2 rounds to 1 + 2k a for a = 2**-48: k**2 a**2 is below half its last place
        assert (errors**2).tolist() == [1.0 + j * 2.0**-47 for j in k]
        values = [Fraction(x) for x in (errors**2).tolist()]
        mean = sum(values, Fraction(0)) / 40
        partial, total = Fraction(0), Fraction(0)
        for x in values:
            partial += x - mean
            total += partial * partial  # the partial sums of the reversed series are the same
        expected = math.sqrt(40) * float(mean) / math.sqrt(float(total / 40**2))
        zeros = np.zeros(40)

        for series in (errors, errors[::-1]):
            result = statistical_tests.cw_test(
                errors_unrestricted=series,
                errors_restricted=zeros,
                predictions_unrestricted=zeros,
                predictions_restricted=zeros,
                variance_method="self_normalized",
            )
            reference = statistical_tests.dm_test(
                errors_1=series, errors_2=zeros, variance_method="self_normalized"
            )
            assert result.statistic == pytest.approx(expected, rel=1e-12)
            assert reference.statistic == pytest.approx(expected, rel=1e-12)

    def test_the_public_self_normalizer(self) -> None:
        """
        Less its mean, [1, 1 + 9 * eps] * 2 is 4.5 * eps * [-1, 1, -1, 1]: partial sums of
        -4.5 * eps and 0 in turn, and (2 * 4.5**2 / 16) * eps**2. Release 2.5.0 gave 0.74 of it.
        """
        eps = 2.0**-52
        series = np.array([1.0, 1.0 + 9 * eps] * 2)

        result = statistical_tests.compute_self_normalized_variance(series)

        # abs=0: the default absolute tolerance of 1e-12 would accept any such number
        assert result == pytest.approx(2 * 4.5**2 / 16 * eps**2, rel=1e-12, abs=0)

    def test_the_public_self_normalizer_of_single_precision_values(self) -> None:
        """
        In single precision the squares of partial sums of 1e-23 vanish: release 2.5.0
        gave 0. The arithmetic is done in double precision, under any error setting.
        """
        values = np.array([1e-23, -1e-23, 1e-23, -1e-23], dtype=np.float32)
        expected = float(values[0]) ** 2 / 8  # partial sums a, 0, a, 0 over n**2 = 16

        assert statistical_tests.compute_self_normalized_variance(values) == pytest.approx(
            expected, rel=1e-12, abs=0
        )
        with np.errstate(under="raise"):
            assert statistical_tests.compute_self_normalized_variance(values) == pytest.approx(
                expected, rel=1e-12, abs=0
            )


class TestThePublicSelfNormalizer:
    """``compute_self_normalized_variance``, which ``cw_test`` also calls."""

    @pytest.mark.skipif(
        np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps,
        reason="long double is double precision here",
    )
    def test_a_long_double_result_beyond_the_floats(self) -> None:
        """
        [1e200, -1e200] * 2 in long double has a self-normalizer of 1.25e399, beyond the
        floats: it overflows as the same values in double precision do, which NumPy reports
        and np.errstate(over="raise") turns into an error. It was inf, unreported.
        """
        series = np.array([1e200, -1e200] * 2, dtype=np.longdouble)

        with pytest.warns(RuntimeWarning, match="overflow"):
            assert statistical_tests.compute_self_normalized_variance(series) == math.inf
        with np.errstate(over="raise"), pytest.raises(FloatingPointError):
            statistical_tests.compute_self_normalized_variance(series)

    def test_a_result_below_the_floats_follows_the_error_settings(self) -> None:
        """
        [1e-200, -1e-200] * 2 has a self-normalizer of 1.25e-401, below the floats: 0 under
        NumPy's defaults, and an error under np.errstate(under="raise"), as the caller asks.
        Values that vanish on the way to a result that does not are ignored (below).
        """
        series = np.array([1e-200, -1e-200] * 2)

        assert statistical_tests.compute_self_normalized_variance(series) == 0.0
        with np.errstate(under="raise"), pytest.raises(FloatingPointError):
            statistical_tests.compute_self_normalized_variance(series)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps,
        reason="long double is double precision here",
    )
    def test_long_double_values_keep_their_digits(self) -> None:
        """
        [1, 1 + d] * 2 with d = 2**-60, below the precision of a double: the partial sums
        are -d/2 and 0 in turn, and the result is 2 * (d/2)**2 / 16 = 2**-125.
        """
        one = np.longdouble(1)
        series = np.array([one, one + np.longdouble(2.0**-60)] * 2)

        assert statistical_tests.compute_self_normalized_variance(series) == 2.0**-125

    @pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
    def test_values_whose_squares_sum_past_the_largest_float(self, dtype: type) -> None:
        """
        [1e154, -1e154] * 2: partial sums of 1e154 and 0 in turn, whose squares sum to
        2e308, more than the largest float. Release 2.5.0 gave inf for doubles.
        """
        series = np.array([1e154, -1e154] * 2, dtype=dtype)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = statistical_tests.compute_self_normalized_variance(series)

        assert result == pytest.approx(1e154**2 / 8, rel=1e-12)

    def test_squares_that_underflow_under_strict_settings(self) -> None:
        """
        [1e-200, -1e-200, 1, -1]: the square of the partial sum 1e-200 is below the smallest
        float. Release 2.5.0 raised FloatingPointError under np.errstate(under="raise").
        """
        series = np.array([1e-200, -1e-200, 1.0, -1.0])

        with np.errstate(under="raise"):
            result = statistical_tests.compute_self_normalized_variance(series)

        assert result == 1 / 16

    def test_the_clark_west_test_under_strict_settings(self) -> None:
        """
        Equal predictions, and errors whose squared losses differ by 1e-200, -1e-200, 1 and
        -1 in turn: the self-normalizer squares a partial sum of 1e-200.
        """
        unrestricted = np.array([1e-100, 0.0, 1.0, 0.0] * 10)
        restricted = np.array([0.0, 1e-100, 0.0, 1.0] * 10)
        same = np.zeros(40)
        expected = statistical_tests.cw_test(
            errors_unrestricted=unrestricted,
            errors_restricted=restricted,
            predictions_unrestricted=same,
            predictions_restricted=same,
            variance_method="self_normalized",
        )

        with np.errstate(under="raise"):
            result = statistical_tests.cw_test(
                errors_unrestricted=unrestricted,
                errors_restricted=restricted,
                predictions_unrestricted=same,
                predictions_restricted=same,
                variance_method="self_normalized",
            )

        assert (result.statistic, result.pvalue) == (expected.statistic, expected.pvalue)


class TestTheHorizonIsAWholeNumber:
    @pytest.mark.parametrize("variance_method", ["hac", "self_normalized"])
    @pytest.mark.parametrize("h", [float("nan"), 2.5, float("inf")])
    def test_a_fraction_or_a_non_number_raises(self, h: float, variance_method: str) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with pytest.raises(ValueError, match="horizon must be a whole number"):
            dm_test(
                errors_1=e1,
                errors_2=e2,
                horizon=h,
                loss="absolute",
                variance_method=variance_method,
            )

    @pytest.mark.parametrize("h", ["2", None, [2], True, np.bool_(True), np.timedelta64(3)])
    def test_what_is_not_a_number_raises_a_type_error(self, h: object) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with pytest.raises(TypeError, match="horizon must be a whole number"):
            dm_test(errors_1=e1, errors_2=e2, horizon=h, loss="absolute")  # type: ignore[arg-type]

    @pytest.mark.parametrize("h", [Fraction(2**61 + 1, 2**60), np.longdouble("3.5")])
    def test_wholeness_is_decided_in_the_type_of_the_value(self, h: object) -> None:
        """As a float the fraction is 2.0: it must be refused before any conversion."""
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with pytest.raises(ValueError, match="horizon must be a whole number"):
            dm_test(errors_1=e1, errors_2=e2, horizon=h, loss="absolute")  # type: ignore[arg-type]

    def test_an_infinite_horizon_raises_under_strict_floating_point_errors(self) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with np.errstate(invalid="raise"), pytest.raises(ValueError, match="whole number"):
            dm_test(errors_1=e1, errors_2=e2, horizon=np.float64("inf"), loss="absolute")  # type: ignore[arg-type]

    @pytest.mark.parametrize("h", [3.0, np.int8(3), np.float32(3.0), Fraction(6, 2)])
    def test_a_whole_number_of_another_type_is_that_horizon(self, h: object) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        result = dm_test(errors_1=e1, errors_2=e2, horizon=h, loss="absolute")  # type: ignore[arg-type]

        assert (
            result.statistic
            == dm_test(errors_1=e1, errors_2=e2, horizon=3, loss="absolute").statistic
        )
        assert result.horizon == 3
        assert type(result.horizon) is int

    def test_a_narrow_integer_type_does_not_overflow(self) -> None:
        """Through 2.5.0 this raised OverflowError: n + 1 does not fit in an int8."""
        rng = np.random.default_rng(20261222)
        e1, e2 = rng.standard_normal(300), rng.standard_normal(300)

        with pytest.warns(UserWarning) as caught:
            result = dm_test(errors_1=e1, errors_2=e2, horizon=np.int8(100))

        assert any("needs 99 autocovariances" in str(w.message) for w in caught)
        assert math.isfinite(result.statistic)


class TestTheHorizonAgainstTheSampleSize:
    @pytest.mark.parametrize("h", [36, 37, 100])
    def test_a_horizon_of_the_sample_size_or_more_raises(self, h: int) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with pytest.raises(ValueError, match=f"below the number of observations. Got horizon={h}"):
            dm_test(errors_1=e1, errors_2=e2, horizon=h, loss="absolute")

    def test_a_long_horizon_warns_that_the_variance_is_unreliable(self) -> None:
        """h - 1 = 10 autocovariances from 36 observations: more than a quarter."""
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with pytest.warns(UserWarning, match="needs 10 autocovariances, more than n/4"):
            dm_test(errors_1=e1, errors_2=e2, horizon=11, loss="absolute")

    def test_the_warning_prints_a_quarter_of_the_sample_as_it_is(self) -> None:
        """30 / 4 is 7.5. It was printed as 8, next to "8 autocovariances, more than"."""
        rng = np.random.default_rng(20261222)

        with pytest.warns(UserWarning, match=r"needs 8 autocovariances, more than n/4 \(7\.5\)"):
            dm_test(errors_1=rng.standard_normal(30), errors_2=rng.standard_normal(30), horizon=9)

    def test_the_self_normalized_variance_has_no_lags_to_warn_about(self) -> None:
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dm_test(
                errors_1=e1,
                errors_2=e2,
                horizon=11,
                loss="absolute",
                variance_method="self_normalized",
            )

    def test_the_largest_horizon_without_that_warning(self) -> None:
        """h - 1 = 9 = 36 / 4 is not more than a quarter."""
        e1, e2 = errors_with_absolute_loss_differential(PERSISTENT)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = dm_test(errors_1=e1, errors_2=e2, horizon=10, loss="absolute")

        assert result.statistic == pytest.approx(exact_statistic(PERSISTENT, 10), rel=1e-12)
