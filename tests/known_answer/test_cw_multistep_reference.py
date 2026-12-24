"""
Reference values for ``cw_test``: the unit of the adjusted differential (#179) and its
variance at a horizon above 1 (#175).

Each class names the release-2.5.0 value it replaces. The hand computations below follow
the formulas of the docstring, written out again here and not taken from the library.
"""

from __future__ import annotations

import math
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from temporalcv import long_run_covariance
from temporalcv.statistical_tests import (
    _dm_variance_of_mean,
    _exact_long_run_sums,
    _harvey_factor,
    cw_test,
    dm_test,
)
from tests._keyword_calls import by_keyword

METHODS = ("hac", "self_normalized", "clark_west")


def consistent_inputs(n: int, seed: int) -> tuple[np.ndarray, ...]:
    """Errors and forecasts of two models of the same actuals: e = actual - forecast."""
    rng = np.random.default_rng(seed)
    actual = rng.standard_normal(n)
    restricted = 0.3 * rng.standard_normal(n)
    unrestricted = restricted + 0.4 * rng.standard_normal(n)
    return actual - unrestricted, actual - restricted, unrestricted, restricted


def adjusted(e_u: np.ndarray, e_r: np.ndarray, f_u: np.ndarray, f_r: np.ndarray) -> np.ndarray:
    return np.asarray(e_u**2 - e_r**2 - (f_r - f_u) ** 2)


def autocovariances(d: np.ndarray, lags: int) -> np.ndarray:
    """Sums of products of the centred series over n, for lags 0 to ``lags``."""
    c = d - d.mean()
    n = d.size
    return np.array([c[k:] @ c[: n - k] / n for k in range(lags + 1)])


def exact_adjusted(*inputs: np.ndarray) -> list[Fraction]:
    """``e_u**2 - e_r**2 - (f_r - f_u)**2`` of each period, in exact arithmetic."""
    e_u, e_r, f_u, f_r = ([Fraction(v) for v in x.tolist()] for x in inputs)
    return [a * a - b * b - (r - u) ** 2 for a, b, u, r in zip(e_u, e_r, f_u, f_r)]


def exact_statistic(values: list[Fraction], lags: int, *, divisor_n_minus_1: bool = False) -> float:
    """
    ``mean / sqrt(V / n)`` in exact arithmetic, rounded once at the end: ``V`` is Newey and
    West's ``gamma_0 + 2 * sum_j (1 - j / (lags + 1)) gamma_j``, each ``gamma_j`` the sum of
    products of the centred series over ``n``, or over ``n - 1`` when ``divisor_n_minus_1``.
    The square of the statistic is formed first, so that the scale of the values cancels
    before anything is rounded.
    """
    n = len(values)
    mean = sum(values, Fraction(0)) / n
    c = [v - mean for v in values]
    sums = [sum((c[t] * c[t + j] for t in range(n - j)), Fraction(0)) for j in range(lags + 1)]
    weighted = sums[0] + 2 * sum(
        ((1 - Fraction(j, lags + 1)) * sums[j] for j in range(1, lags + 1)), Fraction(0)
    )
    variance_of_mean = weighted / (n * (n - 1) if divisor_n_minus_1 else n * n)
    size = math.sqrt(float(mean * mean / variance_of_mean))
    return -size if mean < 0 else size


class TestTheAdjustedDifferentialIsFormedInAUnitOfItsOwn:
    """#179: the errors and forecasts are divided by a power of two before any square."""

    @pytest.mark.parametrize("restricted", [0.3, 0.7, 1.1])
    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("h", [1, 3])
    def test_a_constant_adjusted_differential_has_no_variance(
        self, restricted: float, method: str, h: int
    ) -> None:
        """
        Unrestricted errors of 0, restricted errors of ``restricted``, and each model's
        forecasts the negatives of its errors: the adjusted differential is the same in
        every period. Release 2.5.0 returned -3.55e16 (HAC, p = 0) at 0.3, from the
        rounding of a mean taken in one pass.
        """
        e_r = np.full(30, restricted)
        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=np.zeros(30),
                errors_restricted=e_r,
                predictions_unrestricted=np.zeros(30),
                predictions_restricted=-e_r,
                horizon=h,
                variance_method=method,
            )

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("h", [1, 3])
    def test_small_errors_give_the_statistic_of_their_rescaled_copy(
        self, method: str, h: int
    ) -> None:
        """
        Restricted errors of 1e-100 and 2e-100 in turn: squares near 1e-200, whose
        variance is below the floats. Release 2.5.0 returned nan with a warning of zero
        variance, and raised ``FloatingPointError`` under ``np.errstate(under="raise")``.
        """
        small = np.tile([1e-100, 2e-100], 20)
        zeros = np.zeros(40)
        reference = cw_test(
            errors_unrestricted=zeros,
            errors_restricted=small * 1e100,
            predictions_unrestricted=zeros,
            predictions_restricted=-small * 1e100,
            horizon=h,
            variance_method=method,
        )

        with np.errstate(under="raise"), warnings.catch_warnings():
            warnings.simplefilter("error")
            result = cw_test(
                errors_unrestricted=zeros,
                errors_restricted=small,
                predictions_unrestricted=zeros,
                predictions_restricted=-small,
                horizon=h,
                variance_method=method,
            )

        assert result.statistic == pytest.approx(reference.statistic, rel=1e-12)
        assert result.mean_loss_diff_adjusted == pytest.approx(-5e-200, rel=1e-12, abs=0.0)
        assert result.mean_loss_diff == pytest.approx(-2.5e-200, rel=1e-12, abs=0.0)
        assert result.adjustment_magnitude == pytest.approx(2.5e-200, rel=1e-12, abs=0.0)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("h", [1, 3])
    def test_errors_whose_squares_are_subnormal(self, method: str, h: int) -> None:
        """
        With ``a = 2**-538``, unrestricted errors ``[0, 2a] * 20`` and restricted errors
        ``a``: the adjusted differential is ``-2a**2`` and ``2a**2`` in turn, of mean zero.
        Its squares are below the floats. Release 2.5.0 lost them and warned of a zero
        variance (statistic nan); the statistic is 0.
        """
        a = 2.0**-538
        e_u, e_r = np.tile([0.0, 2 * a], 20), np.full(40, a)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=-e_u,
                predictions_restricted=-e_r,
                horizon=h,
                variance_method=method,
            )

        assert result.statistic == 0.0
        assert result.pvalue == 1.0

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("h", [1, 3])
    def test_large_errors_keep_their_means(self, method: str, h: int) -> None:
        """
        Restricted errors ``[1, 2] * 20`` times ``2**510``: their squares are floats, their
        sums are not. Release 2.5.0 returned the statistic nan and the means -inf.
        """
        small = np.tile([1.0, 2.0], 20)
        big = small * 2.0**510
        zeros = np.zeros(40)

        result = cw_test(
            errors_unrestricted=zeros,
            errors_restricted=big,
            predictions_unrestricted=zeros,
            predictions_restricted=-big,
            horizon=h,
            variance_method=method,
        )
        reference = cw_test(
            errors_unrestricted=zeros,
            errors_restricted=small,
            predictions_unrestricted=zeros,
            predictions_restricted=-small,
            horizon=h,
            variance_method=method,
        )

        assert result.statistic == reference.statistic
        assert result.mean_loss_diff == -2.5 * 2.0**1020
        assert result.adjustment_magnitude == 2.5 * 2.0**1020
        assert result.mean_loss_diff_adjusted == -5.0 * 2.0**1020

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("h", [1, 3, 4])
    def test_a_power_of_two_changes_no_bit(self, method: str, h: int) -> None:
        """
        Release 2.5.0 lost the squares at ``2**-600`` (nan) and overflowed at ``2**520``.
        """
        inputs = consistent_inputs(60, seed=11)
        base = by_keyword(cw_test, *inputs, horizon=h, variance_method=method)

        for power in (-600, -30, 7, 400, 520):
            scaled = [np.ldexp(x, power) for x in inputs]
            result = by_keyword(cw_test, *scaled, horizon=h, variance_method=method)
            assert result.statistic == base.statistic, power
            assert result.pvalue == base.pvalue, power
            if power in (-30, 7, 400):  # the means are floats in that unit
                assert result.mean_loss_diff == math.ldexp(base.mean_loss_diff, 2 * power)

    @pytest.mark.parametrize("method", METHODS)
    def test_a_large_error_both_models_share_does_not_choose_the_unit(self, method: str) -> None:
        """
        Errors of ``2**500`` in both models, with equal forecasts, in every other period,
        and the restricted model off by ``2**-50`` in the others: the adjusted differential
        is 0 and ``-2**-99`` in turn, whatever the shared error. Its statistic is that of
        ``[0, -1] * 20``, ``-sqrt(40)`` under "hac". A unit chosen from the shared error
        would lose the small values to underflow (statistic ``nan``).
        """
        e_u = np.tile([2.0**500, 0.0], 20)
        e_r = np.tile([2.0**500, 2.0**-50], 20)
        reference = cw_test(
            errors_unrestricted=np.zeros(40),
            errors_restricted=np.tile([0.0, 1.0], 20),
            predictions_unrestricted=np.zeros(40),
            predictions_restricted=np.zeros(40),
            variance_method=method,
        )

        result = cw_test(
            errors_unrestricted=e_u,
            errors_restricted=e_r,
            predictions_unrestricted=-e_u,
            predictions_restricted=-e_r,
            variance_method=method,
        )

        assert result.statistic == pytest.approx(reference.statistic, rel=1e-12)
        if method == "hac":
            assert result.statistic == pytest.approx(-math.sqrt(40), rel=1e-12)
        assert result.mean_loss_diff_adjusted == pytest.approx(-(2.0**-100), rel=1e-12, abs=0.0)

    @pytest.mark.parametrize("size", [2.0**51, 1e170, 2.0**562])
    def test_equal_forecasts_add_no_uncertainty(self, size: float) -> None:
        """
        Forecasts of ``size`` in both models wherever both errors are 0, and a restricted
        error of 1 in the other periods: the adjusted differential is 0 and -2 in turn,
        with statistic ``-sqrt(40)``. The two equal forecasts move alike under a change
        of units, so their gap stays exactly zero, as two equal errors do in ``dm_test``.
        Counting one unit in the last place of each forecast as uncertain would make the
        differential indistinguishable from zero (``nan``) at ``2**51`` and ``1e170``, and
        overflow the sum of the uncertainties at ``2**562``.
        """
        e_r = np.tile([0.0, 1.0], 20)
        f_u = np.tile([size, 0.0], 20)

        with np.errstate(over="raise"), warnings.catch_warnings():
            warnings.simplefilter("error")
            result = cw_test(
                errors_unrestricted=np.zeros(40),
                errors_restricted=e_r,
                predictions_unrestricted=f_u,
                predictions_restricted=f_u - e_r,
            )

        assert result.statistic == pytest.approx(-math.sqrt(40), rel=1e-12)

    def test_forecasts_one_unit_in_the_last_place_apart_give_no_statistic(self) -> None:
        """
        Forecasts of 1e170 in both models, the restricted one a unit in its last place
        higher in every other period, and equal errors: the adjusted differential is
        ``-g**2`` there and 0 elsewhere. Each forecast is known to its last place, so the
        gap could as well be 0 or twice as large: the differential cannot be told from a
        constant. Release 2.5.0 returned ``-sqrt(40)``, p = 2.5e-10.
        """
        f_u = np.full(40, 1e170)
        f_r = np.tile([1e170, np.nextafter(1e170, np.inf)], 20)
        errors = np.ones(40)

        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=errors,
                errors_restricted=errors,
                predictions_unrestricted=f_u,
                predictions_restricted=f_r,
            )

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0

    def test_a_long_double_beyond_the_floats_is_refused_under_any_error_setting(self) -> None:
        if np.finfo(np.longdouble).maxexp < 1330:  # 1e400 is about 2**1329
            pytest.skip("np.longdouble holds no value of 1e400 on this platform")
        huge = np.full(40, np.longdouble(10.0) ** 400)
        inputs = consistent_inputs(40, seed=9)

        with (
            np.errstate(over="raise"),
            pytest.raises(ValueError, match="errors_unrestricted must be finite"),
        ):
            by_keyword(cw_test, huge, *inputs[1:])

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("h", [1, 3])
    def test_the_inputs_are_left_as_they_were(self, method: str, h: int) -> None:
        """The arrays are scaled in place inside the function: copies, never the caller's."""
        inputs = consistent_inputs(40, seed=12)
        inputs = (inputs[0] * 2.0**600, *inputs[1:])  # a unit far from 1
        before = [x.copy() for x in inputs]

        by_keyword(cw_test, *inputs, horizon=h, variance_method=method)

        for x, y in zip(inputs, before):
            np.testing.assert_array_equal(x, y)

    def test_values_that_are_not_finite_are_refused(self) -> None:
        e_u, e_r, f_u, f_r = consistent_inputs(40, seed=2)
        with pytest.raises(ValueError, match="errors_unrestricted must be finite"):
            cw_test(
                errors_unrestricted=np.r_[e_u[:-1], np.inf],
                errors_restricted=e_r,
                predictions_unrestricted=f_u,
                predictions_restricted=f_r,
            )
        with pytest.raises(ValueError, match="predictions_restricted must be finite"):
            cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=f_u,
                predictions_restricted=np.r_[f_r[:-1], -np.inf],
            )
        with pytest.raises(ValueError, match="exceeds the largest float"):
            cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=np.full(40, -1.5e308),
                predictions_restricted=np.full(40, 1.5e308),
            )

    def test_the_horizon_is_a_whole_number_below_n(self) -> None:
        inputs = consistent_inputs(40, seed=3)
        with pytest.raises(ValueError, match="fractional|whole"):
            by_keyword(cw_test, *inputs, horizon=2.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            by_keyword(cw_test, *inputs, horizon=True)
        with pytest.raises(ValueError, match="below the number of observations"):
            by_keyword(cw_test, *inputs, horizon=40)


class TestTheVarianceAtAHorizonAboveOne:
    """#175: ``dm_test``'s variance by default; the paper's as ``"clark_west"``."""

    @pytest.mark.parametrize("h", [2, 4, 8])
    def test_the_default_is_dm_tests_variance(self, h: int) -> None:
        """
        Equal forecasts leave no adjustment: the statistic is then ``dm_test``'s, factor
        included. This holds the two functions together; the computation by hand below
        is the reference against release 2.5.0, whose Bartlett weights both shared.
        """
        rng = np.random.default_rng(4)
        e_1, e_2 = rng.standard_normal(120), 1.2 * rng.standard_normal(120)
        ones = np.ones(120)

        result = cw_test(
            errors_unrestricted=e_1,
            errors_restricted=e_2,
            predictions_unrestricted=ones,
            predictions_restricted=ones,
            horizon=h,
        )

        assert result.statistic == pytest.approx(
            dm_test(errors_1=e_1, errors_2=e_2, horizon=h).statistic, rel=1e-12
        )
        assert result.harvey_adjusted is True

    @pytest.mark.parametrize("h", [3, 4])
    def test_the_default_by_hand(self, h: int) -> None:
        inputs = consistent_inputs(100, seed=5)
        d = adjusted(*inputs)
        n = d.size
        gamma = autocovariances(d, h - 1)
        long_run = gamma[0] + 2 * gamma[1:].sum()
        assert long_run > 0  # no Bartlett fallback for these draws
        factor = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        expected = d.mean() / math.sqrt(long_run / n) * factor

        result = by_keyword(cw_test, *inputs, horizon=h, alternative="less")

        assert result.statistic == pytest.approx(expected, rel=1e-10)
        assert result.pvalue == pytest.approx(stats.norm.cdf(expected), rel=1e-10, abs=0)

    def test_a_long_run_variance_that_is_not_positive_falls_back_on_bartlett(self) -> None:
        """
        ``d = [1, 0] * 20`` at ``h = 2``: ``gamma_0 = 0.25`` and ``gamma_1 = -0.24375``, so
        unit weights give a negative sum and Bartlett's ``1/2`` gives 0.00625.
        """
        e_u, zeros = np.tile([1.0, 0.0], 20), np.zeros(40)
        factor = math.sqrt((40 + 1 - 4 + 2 / 40) / 40)
        expected = 0.5 / math.sqrt(0.00625 / 40) * factor

        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=zeros,
                predictions_unrestricted=zeros,
                predictions_restricted=zeros,
                horizon=2,
            )

        assert result.statistic == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("h", [2, 3, 4, 5])
    def test_clark_west_is_newey_west_with_the_integer_part_of_one_and_a_half_h_lags(
        self, h: int
    ) -> None:
        """
        ``L = floor(1.5 h)`` lags, lag ``j`` weighted ``1 - j/(L + 1)``: at ``h = 3``, four
        lags over 5; at ``h = 4``, six lags over 7. No small-sample factor. The same
        estimate as ``long_run_covariance`` with the Bartlett kernel and bandwidth ``L``.
        """
        inputs = consistent_inputs(100, seed=6)
        lags = math.floor(1.5 * h)
        expected = exact_statistic(exact_adjusted(*inputs), lags)
        d = adjusted(*inputs)
        omega = long_run_covariance(d, bandwidth=lags, kernel="bartlett")[0, 0]

        result = by_keyword(
            cw_test, *inputs, horizon=h, variance_method="clark_west", harvey_correction=True
        )

        assert result.statistic == pytest.approx(expected, rel=1e-12)
        assert result.statistic == pytest.approx(d.mean() / math.sqrt(omega / d.size), rel=1e-10)
        assert result.pvalue == pytest.approx(2 * stats.norm.sf(abs(expected)), rel=1e-10, abs=0)
        assert result.harvey_adjusted is False

    def test_at_one_step_hac_divides_the_sum_of_squares_by_n(self) -> None:
        inputs = consistent_inputs(80, seed=7)
        expected = exact_statistic(exact_adjusted(*inputs), 0)

        result = by_keyword(cw_test, *inputs, variance_method="hac")

        assert result.statistic == pytest.approx(expected, rel=1e-12)

    def test_at_one_step_clark_west_is_the_t_statistic_of_a_regression_on_a_constant(
        self,
    ) -> None:
        """Their section 2: the sum of squares over ``n - 1``, the OLS standard error."""
        inputs = consistent_inputs(80, seed=7)
        d = adjusted(*inputs)
        ols = stats.ttest_1samp(d, 0.0).statistic  # mean / (s / sqrt(n)), s with n - 1
        expected = exact_statistic(exact_adjusted(*inputs), 0, divisor_n_minus_1=True)

        result = by_keyword(cw_test, *inputs, variance_method="clark_west")

        assert result.statistic == pytest.approx(expected, rel=1e-12)
        assert result.statistic == pytest.approx(ols, rel=1e-10)

    def test_the_lag_warning_counts_the_lags_of_each_method(self) -> None:
        """At n = 40, ``h = 8`` needs 7 lags under "hac" and 12 under "clark_west"."""
        inputs = consistent_inputs(40, seed=8)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            by_keyword(cw_test, *inputs, horizon=8)  # 7 <= 40 / 4
        with pytest.warns(UserWarning, match="needs 12 autocovariances, more than"):
            by_keyword(cw_test, *inputs, horizon=8, variance_method="clark_west")

    def test_clark_west_uses_at_most_the_lags_the_data_have(self) -> None:
        """At n = 30, ``h = 25`` asks for 37 lags; the data have 29."""
        inputs = consistent_inputs(30, seed=10)
        expected = exact_statistic(exact_adjusted(*inputs), 29)

        with pytest.warns(UserWarning, match=r"needs 37 autocovariances \(the data have 29\)"):
            result = by_keyword(cw_test, *inputs, horizon=25, variance_method="clark_west")

        assert result.statistic == pytest.approx(expected, rel=1e-12)


class TestTheClarkWestVarianceIsNeverNegative:
    """Newey and West's weights ``1 - j/(L + 1)`` with a whole number of lags ``L``."""

    @pytest.mark.parametrize(
        ("e_u", "e_r", "expected_lags"),
        [
            # d = 2u - 2 = [-2, 0, -1, -1, -1] * 20: sums of products 40, -20, 0, 0, -19
            (np.tile([0.0, 1.0, 0.5, 0.5, 0.5], 20), np.ones(100), 4),
            # d = [1, 1, 0, 0, 0] * 12
            (np.tile([1.0, 1.0, 0.0, 0.0, 0.0], 12), np.zeros(60), 4),
        ],
    )
    def test_periodic_series_at_h_3(
        self, e_u: np.ndarray, e_r: np.ndarray, expected_lags: int
    ) -> None:
        """
        Weights ``1 - j/5.5`` cut off after lag 4 give a negative sum for both series
        (``40 - 2 * (20 * 9/11 + 19 * 3/11) = -34/11`` for the first), and the test then
        reported a zero variance. Newey and West's ``1 - j/5`` give ``0.4`` for the first.
        """
        inputs = (e_u, e_r, -e_u, -e_r) if e_r.any() else (e_u, e_r, e_r, e_r)
        expected = exact_statistic(exact_adjusted(*inputs), expected_lags)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = by_keyword(cw_test, *inputs, horizon=3, variance_method="clark_west")

        assert result.statistic == pytest.approx(expected, rel=1e-12)

    @settings(max_examples=60, deadline=None)
    @given(
        values=st.lists(
            st.tuples(*(st.integers(-6, 6) for _ in range(4))), min_size=30, max_size=48
        ),
        h=st.integers(2, 9),
    )
    def test_any_series_that_varies_has_the_exact_statistic(
        self, values: list[tuple[int, int, int, int]], h: int
    ) -> None:
        e_u, e_r, f_u, f_r = (np.array(column, dtype=float) for column in zip(*values))
        d = exact_adjusted(e_u, e_r, f_u, f_r)
        lags = min(math.floor(1.5 * h), len(d) - 1)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=f_u,
                predictions_restricted=f_r,
                horizon=h,
                variance_method="clark_west",
            )

        zero_variance = [w for w in caught if "variance is zero" in str(w.message)]
        if len(set(d)) == 1:
            assert zero_variance and math.isnan(result.statistic)
        else:
            assert not zero_variance
            assert result.statistic == pytest.approx(exact_statistic(d, lags), rel=1e-9)


class TestEqualValuesAreExactOnlyWhereTheInputsAgree:
    """
    Errors of the same actual values satisfy ``e_u - e_r = yhat_r - yhat_u``. Two equal
    errors, or two equal forecasts, are exact only where that agrees; otherwise rounding
    made them equal. The second review of #194 found a significant statistic in each case
    below, of the wrong sign in the first two.
    """

    @pytest.mark.parametrize("method", METHODS)
    def test_errors_rounded_to_one_float(self, method: str) -> None:
        """
        Actual values of ``2**300`` and forecasts of 0 and of 1 or 2 times ``2**-300``: both
        errors round to ``2**300``. The exact adjusted differential is ``2 e_r g``, about 3
        in mean; taking the equal errors as exact left ``-g**2``, a statistic of -10.5
        (p = 5.6e-26). Release 2.5.0 returned nan, as now.
        """
        actual = np.full(40, 2.0**300)
        f_u = np.zeros(40)
        f_r = np.tile([1.0, 2.0], 20) * 2.0**-300

        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=actual - f_u,
                errors_restricted=actual - f_r,
                predictions_unrestricted=f_u,
                predictions_restricted=f_r,
                variance_method=method,
            )

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0

    def test_python_integers_finer_than_a_double(self) -> None:
        """
        Errors computed exactly from actual values of ``2**600`` round to one float. The
        exact adjusted mean is ``3 * 2**600``; the statistic was -9.13 (p = 3.5e-20).
        """
        big = 2**600
        forecasts = [-1, -2] * 15

        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=[big - f for f in forecasts],
                errors_restricted=[big] * 30,
                predictions_unrestricted=forecasts,
                predictions_restricted=[0] * 30,
            )

        assert math.isnan(result.statistic)

    def test_integer_forecasts_rounded_to_one_float(self) -> None:
        """
        Forecasts of ``2**54 - 1`` and ``2**54 + 1`` round to one double. The exact adjusted
        differential is -4 and 4 in turn; with the forecasts taken as equal it was 0 and 4,
        a statistic of 6.32 (p = 2.5e-10), as in release 2.5.0.
        """
        actual = np.tile(np.array([2**54, 0], dtype=np.int64), 20)
        e_u = np.tile(np.array([1, 3], dtype=np.int64), 20)
        e_r = np.tile(np.array([-1, 1], dtype=np.int64), 20)
        assert exact_adjusted(e_u, e_r, actual - e_u, actual - e_r) == [-4, 4] * 20

        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=actual - e_u,
                predictions_restricted=actual - e_r,
            )

        assert math.isnan(result.statistic)

    def test_integer_forecasts_of_two_to_the_sixty(self) -> None:
        """The exact adjusted differential is 0; release 2.5.0 returned 9.13 (p = 3.5e-20)."""
        actual = np.full(30, 2**60, dtype=np.int64)
        f_u = actual - np.tile(np.array([1, 2], dtype=np.int64), 15)

        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=actual - f_u,
                errors_restricted=actual - actual,
                predictions_unrestricted=f_u,
                predictions_restricted=actual,
                alternative="greater",
            )

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0

    @pytest.mark.parametrize("method", METHODS)
    def test_an_infinite_uncertainty_gives_no_statistic(self, method: str) -> None:
        """
        In the first period ``e_u**2 - e_r**2`` and ``g**2`` are both 1 and cancel; the
        others are ``2**-1040``. The uncertainty of the first, in the unit of the others,
        is beyond the floats: the differential cannot be told from zero.
        """
        e_u = np.zeros(30)
        e_u[0], e_u[1] = 1.0, 2.0**-520
        e_r = np.zeros(30)
        e_r[2] = 2.0**-520
        f_r = np.zeros(30)
        f_r[0] = 1.0

        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=np.zeros(30),
                predictions_restricted=f_r,
                variance_method=method,
            )

        assert math.isnan(result.statistic)


class TestTheMeansOfTheParts:
    """``mean_loss_diff`` and ``adjustment_magnitude`` are summed exactly, in any order."""

    @pytest.mark.parametrize("reverse", [False, True])
    def test_do_not_depend_on_the_order_of_the_periods(self, reverse: bool) -> None:
        """
        Errors of ``2**300`` of the same size in both models, beside errors of 0 and 1: the
        mean of ``e_u**2 - e_r**2`` is -0.5, and of 29/30 in the second case. The first fix
        of #194 found 0 or -1, and 0 or 1, by the order of the periods: the squares of the
        centred values fell below the floats, and the values were taken as constant.
        """
        cases = [
            (np.tile([2.0**300, 0.0], 20), np.tile([-(2.0**300), 1.0], 20), -0.5),
            (np.r_[2.0**300, np.ones(29)], np.r_[-(2.0**300), np.zeros(29)], 29 / 30),
        ]
        for e_u, e_r, expected in cases:
            if reverse:
                e_u, e_r = e_u[::-1].copy(), e_r[::-1].copy()

            result = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=-e_u,
                predictions_restricted=-e_r,
            )

            assert result.mean_loss_diff == pytest.approx(expected, rel=1e-15, abs=0)

    def test_a_tiny_adjustment_under_any_error_setting(self) -> None:
        """
        One gap of ``2**-509`` beside an error of 1: the mean adjustment is ``2**-1018 / 30``,
        a normal float. The first fix of #194 reported 0, and release 2.5.0 raised
        ``FloatingPointError`` under ``np.errstate(under="raise")``.
        """
        e_u = np.zeros(30)
        e_u[0] = 1.0
        f_r = np.zeros(30)
        f_r[-1] = 2.0**-509

        with np.errstate(under="raise"):
            result = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=np.zeros(30),
                predictions_unrestricted=np.zeros(30),
                predictions_restricted=f_r,
            )

        assert result.adjustment_magnitude == pytest.approx(2.0**-1018 / 30, rel=1e-15, abs=0)

    def test_each_part_is_formed_in_a_unit_of_its_own(self) -> None:
        """
        Errors rounded to ``2**300`` set the unit of the differential, and in that unit the
        squares of gaps of ``2**-300`` and ``2**-299`` fall below the floats: their mean,
        ``2.5 * 2**-600``, was reported as 0 while this fix was under review. Exact errors of
        ``2**400`` and ``-2**400``, whose gap sets the unit, beside errors of ``2**-300``: the
        mean of ``e_u**2 - e_r**2`` is ``2**-601``.
        """
        actual = np.full(40, 2.0**300)
        f_r = np.tile([1.0, 2.0], 20) * 2.0**-300
        with pytest.warns(UserWarning, match="CW test variance is zero"):
            rounded = cw_test(
                errors_unrestricted=actual,
                errors_restricted=actual - f_r,
                predictions_unrestricted=np.zeros(40),
                predictions_restricted=f_r,
            )

        e_u = np.tile([2.0**400, 2.0**-300], 20)
        e_r = np.tile([-(2.0**400), 0.0], 20)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exact = cw_test(
                errors_unrestricted=e_u,
                errors_restricted=e_r,
                predictions_unrestricted=-e_u,
                predictions_restricted=-e_r,
            )

        assert rounded.adjustment_magnitude == pytest.approx(2.5 * 2.0**-600, rel=1e-15, abs=0)
        assert exact.mean_loss_diff == 2.0**-601
        assert exact.adjustment_magnitude == 2.0**801
        assert exact.statistic == pytest.approx(-math.sqrt(40), rel=1e-12)

    @pytest.mark.parametrize(("power", "expected"), [(520, math.inf), (-540, 0.0)])
    def test_means_beyond_the_floats_are_infinite_or_zero(
        self, power: int, expected: float
    ) -> None:
        """
        Errors of ``2**power`` and half that in turn: the adjusted differential is 0 and
        ``-2**(2 power - 1)``, whose statistic is that of ``[0, -1] * 20`` under "hac",
        ``-sqrt(40)``, while the means of the two parts lie beyond the floats.
        """
        e_u = np.tile([2.0**power, 0.0], 20)
        e_r = np.tile([0.0, 2.0 ** (power - 1)], 20)

        result = cw_test(
            errors_unrestricted=e_u,
            errors_restricted=e_r,
            predictions_unrestricted=-e_u,
            predictions_restricted=-e_r,
        )

        assert result.statistic == pytest.approx(-math.sqrt(40), rel=1e-12)
        assert result.mean_loss_diff == expected
        assert result.adjustment_magnitude == expected


class TestTheVarianceHelpers:
    """The exact sums, the factor of Harvey, Leybourne and Newbold, and every lag at once."""

    @settings(max_examples=80, deadline=None)
    @given(
        pairs=st.lists(
            st.tuples(st.integers(-(2**20), 2**20), st.integers(-60, 60)),
            min_size=2,
            max_size=40,
        ),
        data=st.data(),
    )
    def test_exact_long_run_sums_equal_the_sums_of_products(
        self, pairs: list[tuple[int, int]], data: st.DataObject
    ) -> None:
        d = np.array([math.ldexp(m, k) for m, k in pairs])
        h = data.draw(st.integers(1, d.size))
        values = [Fraction(v) for v in d.tolist()]
        mean = sum(values, Fraction(0)) / len(values)
        c = [v - mean for v in values]
        sums = [sum((c[t] * c[t + k] for t in range(len(c) - k)), Fraction(0)) for k in range(h)]
        unit = sums[0] + 2 * sum(sums[1:], Fraction(0))
        bartlett = sums[0] + 2 * sum(
            (Fraction(h - k, h) * sums[k] for k in range(1, h)), Fraction(0)
        )

        assert _exact_long_run_sums(d, h) == (unit, bartlett)

    @pytest.mark.parametrize(("n", "h"), [(10**9, 10**9 - 1), (10**9, 2), (100, 4), (2**40, 3)])
    def test_harvey_factor_to_the_last_place(self, n: int, h: int) -> None:
        with localcontext() as context:
            context.prec = 50
            exact = Decimal((n - h) * (n - h + 1)).sqrt() / n

        assert _harvey_factor(n, h) == pytest.approx(float(exact), rel=2.0**-51, abs=0)

    def test_harvey_factor_of_a_numpy_integer_horizon(self) -> None:
        """``(n - h)(n - h + 1)`` in 32-bit integers would wrap around at this ``n``."""
        assert _harvey_factor(100_000, np.int32(4)) == _harvey_factor(100_000, 4)

    @pytest.mark.parametrize("h", [1, 8])
    def test_bartlett_only_at_one_lag_and_at_every_lag(self, h: int) -> None:
        d = np.array([0.5, -0.25, 0.75, 0.125, -1.0, 0.375, 0.25, -0.5])
        n = d.size
        bartlett = _exact_long_run_sums(d, h)[1]

        variance, used_bartlett_weights = _dm_variance_of_mean(d, h, bartlett_only=True)

        assert variance == pytest.approx(float(bartlett / (n * n)), rel=1e-12, abs=0)
        assert used_bartlett_weights is False
