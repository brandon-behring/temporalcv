"""
``gw_test`` at a horizon above 1: instruments known at the forecast origin, and a
covariance that allows for correlation up to lag ``horizon - 1``.

The expected values here come from exact rational arithmetic on whole-number loss
differentials, written out in this file from equation (8) of Giacomini and White's working
paper of April 2003, and not from the code under test:

- ``Z_s = d_s * [1, d_{s-h}, ..., d_{s-h-lags+1}]``, not centred;
- ``Omega = Gamma_0 + sum_{j=1}^{h-1} (Gamma_j + Gamma_j')``,
  ``Gamma_j = (1/n) * sum_s Z_s Z_{s-j}'``: every lag has weight one;
- the statistic is ``n * mean(Z)' Omega^-1 mean(Z)``, chi-squared with ``1 + lags``
  degrees of freedom.

Where that ``Omega`` is not positive definite (decided here by its leading minors, exactly),
the weights are Bartlett's ``1 - j/h``. A column of products that is zero in every period is
left out, as ``gw_test`` leaves it out, with its degree of freedom.

Release 2.5.0 had no ``horizon`` argument: it took every error for a one-step error.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

import numpy as np
import pytest
from scipy import stats

from temporalcv import statistical_tests
from temporalcv.statistical_tests import (
    GWTestResult,
    _certified_form,
    _gw_differential,
    _gw_exact_wald,
    _gw_products,
    _gw_wald,
    gw_test,
)
from tests._keyword_calls import by_keyword

Matrix = list[list[Fraction]]

# Whole numbers from -5 to 7, in cycles of 13, 11 and 6 periods.
CUBIC = [((t**3 + 2 * t) % 13) - 5 for t in range(64)]
QUADRATIC = [((7 * t * t + 3 * t) % 11) - 5 for t in range(60)]
ALTERNATING = [(-1) ** t * (2 + t % 3) + 1 for t in range(60)]
SERIES = {"cubic": CUBIC, "quadratic": QUADRATIC, "alternating": ALTERNATING}


def products_of(d: list[int] | list[Fraction], h: int, lags: int) -> Matrix:
    """Return the rows of products, without the columns that are zero in every row."""
    first = h + lags - 1
    rows = [
        [Fraction(d[s])] + [Fraction(d[s] * d[s - h - k]) for k in range(lags)]
        for s in range(first, len(d))
    ]
    varying = [i for i in range(1 + lags) if any(row[i] for row in rows)]
    return [[row[i] for i in varying] for row in rows]


def exact_mean_and_omega(
    d: list[int] | list[Fraction], h: int, lags: int, weights: str
) -> tuple[int, list[Fraction], Matrix]:
    """Return n, the mean of the products and Omega, as exact fractions."""
    return mean_and_omega(products_of(d, h, lags), h, weights)


def mean_and_omega(rows: Matrix, h: int, weights: str) -> tuple[int, list[Fraction], Matrix]:
    """Return n, the mean of the rows and Omega with the given weights, exactly."""
    n, q = len(rows), len(rows[0])
    mean = [sum(row[i] for row in rows) / n for i in range(q)]

    def gamma(j: int) -> Matrix:
        return [
            [sum(rows[t][a] * rows[t - j][b] for t in range(j, n)) / n for b in range(q)]
            for a in range(q)
        ]

    omega = gamma(0)
    for j in range(1, h):
        weight = Fraction(1) if weights == "unit" else 1 - Fraction(j, h)
        g = gamma(j)
        omega = [[omega[a][b] + weight * (g[a][b] + g[b][a]) for b in range(q)] for a in range(q)]
    return n, mean, omega


def determinant(matrix: Matrix) -> Fraction:
    """Return the determinant by expansion along the first row."""
    if len(matrix) == 1:
        return matrix[0][0]
    return sum(
        (
            (-1) ** c * matrix[0][c] * determinant([row[:c] + row[c + 1 :] for row in matrix[1:]])
            for c in range(len(matrix))
        ),
        Fraction(0),
    )


def is_positive_definite(matrix: Matrix) -> bool:
    """Sylvester's criterion: every leading minor is positive."""
    return all(determinant([row[:k] for row in matrix[:k]]) > 0 for k in range(1, len(matrix) + 1))


def solve(matrix: Matrix, rhs: list[Fraction]) -> list[Fraction]:
    """Solve ``matrix @ x = rhs`` by elimination, exactly."""
    q = len(rhs)
    m = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for c in range(q):
        pivot = next(r for r in range(c, q) if m[r][c] != 0)
        m[c], m[pivot] = m[pivot], m[c]
        m[c] = [x / m[c][c] for x in m[c]]
        for r in range(q):
            if r != c:
                m[r] = [x - m[r][c] * y for x, y in zip(m[r], m[c])]
    return [m[i][q] for i in range(q)]


def exact_statistic(d: list[int] | list[Fraction], h: int, lags: int = 1) -> tuple[float, bool]:
    """Return the statistic and whether the unit weights had to give way to Bartlett's."""
    statistic, fell_back = statistic_of_rows(products_of(d, h, lags), h)
    return float(statistic), fell_back


def statistic_of_rows(rows: Matrix, h: int) -> tuple[Fraction, bool]:
    """Return the statistic of the rows exactly, and whether Bartlett weights were used."""
    n, mean, omega = mean_and_omega(rows, h, "unit")
    fell_back = not is_positive_definite(omega)
    if fell_back:
        n, mean, omega = mean_and_omega(rows, h, "bartlett")
    return n * sum(z * x for z, x in zip(mean, solve(omega, mean))), fell_back


def errors_with_absolute_loss_differential(
    d: Sequence[int] | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return two error series whose absolute losses differ by exactly ``d``."""
    values = np.array(d, dtype=float)
    return np.maximum(values, 0.0), np.maximum(-values, 0.0)


def run(d: list[int], h: int, lags: int = 1) -> tuple[GWTestResult, bool]:
    """Call ``gw_test`` and say whether it warned about the weights."""
    e1, e2 = errors_with_absolute_loss_differential(d)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gw_test(errors_1=e1, errors_2=e2, n_lags=lags, loss="absolute", horizon=h)
    return result, any("Bartlett weights are used instead" in str(w.message) for w in caught)


class TestEqualToTheExactComputation:
    @pytest.mark.parametrize("h", [1, 2, 3, 4, 6])
    @pytest.mark.parametrize("lags", [1, 2, 3])
    @pytest.mark.parametrize("name", sorted(SERIES))
    def test_statistic_pvalue_and_the_choice_of_weights(self, name: str, lags: int, h: int) -> None:
        """45 cases; in 25 of them the matrix with unit weights is not positive definite."""
        expected, fell_back = exact_statistic(SERIES[name], h, lags)

        result, warned = run(SERIES[name], h, lags)

        assert warned == fell_back
        assert result.statistic == pytest.approx(expected, rel=1e-10)
        assert result.pvalue == pytest.approx(stats.chi2.sf(expected, df=1 + lags), rel=1e-9, abs=0)

    def test_how_many_cases_fall_back(self) -> None:
        cases = [
            (d, h, lags) for d in SERIES.values() for lags in (1, 2, 3) for h in (1, 2, 3, 4, 6)
        ]

        assert sum(exact_statistic(*case)[1] for case in cases) == 25
        assert not any(
            exact_statistic(d, 1, lags)[1] for d in SERIES.values() for lags in (1, 2, 3)
        )

    @pytest.mark.parametrize(
        ("name", "lags", "h", "statistic", "fell_back"),
        [
            ("cubic", 1, 1, 7.070998, False),
            ("cubic", 1, 2, 11.780075, False),
            ("cubic", 1, 3, 8.480895, False),
            ("cubic", 1, 4, 5.748368, False),
            ("cubic", 2, 2, 21.723492, False),
            ("cubic", 3, 4, 10.227729, False),
            ("quadratic", 1, 2, 23.085840, True),
            ("quadratic", 1, 3, 7.543306, False),
            ("alternating", 1, 4, 14.201725, True),
            ("alternating", 2, 3, 19.118161, True),
        ],
    )
    def test_the_values_as_first_computed(
        self, name: str, lags: int, h: int, statistic: float, fell_back: bool
    ) -> None:
        """Each number was computed once with the exact sums above, before this test."""
        expected = exact_statistic(SERIES[name], h, lags)

        result, warned = run(SERIES[name], h, lags)

        assert expected == (pytest.approx(statistic, abs=5e-7), fell_back)
        assert result.statistic == pytest.approx(statistic, abs=5e-7)
        assert warned == fell_back

    def test_the_instruments_are_dated_at_the_forecast_origin(self) -> None:
        """
        With the instrument one period back, which is not known four steps ahead,
        the same data give another number: 7.070998 at h = 1 against 5.748368 at h = 4.
        """
        at_one_step, _ = run(CUBIC, 1)
        at_four_steps, _ = run(CUBIC, 4)

        assert at_one_step.statistic == pytest.approx(7.070998, abs=5e-7)
        assert at_four_steps.statistic == pytest.approx(5.748368, abs=5e-7)


class TestOneStepIsUnchanged:
    """At horizon 1 the statistic is n times the uncentered R-squared, as in 2.5.0."""

    # What release 2.5.0 returned for default_rng(7): 200 standard normal errors against
    # 200 scaled by 1.2. Statistic, p-value, R-squared.
    RELEASE_2_5_0 = {
        (): (12.757032889745492, 0.0016976396313281186, 0.06410569291329393),
        (("n_lags", 3),): (13.328613718420035, 0.009776900374408438, 0.06765793765695449),
        (("loss", "absolute"),): (9.003283588703773, 0.011090772814367643, 0.04524263109901394),
        (("alternative", "less"),): (
            12.757032889745492,
            0.0008488198156640593,
            0.06410569291329393,
        ),
    }

    @staticmethod
    def sample() -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(7)
        return rng.standard_normal(200), 1.2 * rng.standard_normal(200)

    @pytest.mark.parametrize("options", list(RELEASE_2_5_0))
    def test_the_numbers_of_release_2_5_0(self, options: tuple[tuple[str, object], ...]) -> None:
        e1, e2 = self.sample()
        statistic, pvalue, r_squared = self.RELEASE_2_5_0[options]

        result = gw_test(errors_1=e1, errors_2=e2, **dict(options))  # type: ignore[arg-type]

        assert result.statistic == pytest.approx(statistic, rel=1e-12)
        assert result.pvalue == pytest.approx(pvalue, rel=1e-11, abs=0)
        assert result.r_squared == pytest.approx(r_squared, rel=1e-12)

    def test_naming_the_horizon_as_one_changes_nothing(self) -> None:
        e1, e2 = self.sample()

        assert gw_test(errors_1=e1, errors_2=e2, horizon=1) == gw_test(errors_1=e1, errors_2=e2)

    def test_the_statistic_is_n_times_r_squared(self) -> None:
        e1, e2 = self.sample()

        result = gw_test(errors_1=e1, errors_2=e2)

        assert result.statistic == result.n * result.r_squared

    @pytest.mark.parametrize("lags", [1, 2, 3])
    def test_the_two_forms_of_the_statistic_agree(self, lags: int) -> None:
        """Corollary 2 (n times R-squared) and the Wald form of equation (4)."""
        e1, e2 = self.sample()
        d = e1**2 - e2**2

        products = _gw_products(d, np.zeros(d.size, dtype=np.int32), lags, 1)
        wald, used_bartlett, rank, r_squared = _gw_wald(products, 1)

        result = gw_test(errors_1=e1, errors_2=e2, n_lags=lags)
        assert (used_bartlett, rank) == (False, 1 + lags)
        assert wald == pytest.approx(result.statistic, rel=1e-11, abs=0)
        assert r_squared == pytest.approx(result.r_squared, rel=1e-11, abs=0)

    def test_r_squared_is_not_the_statistic_over_n_at_a_longer_horizon(self) -> None:
        """It stays the R-squared of the regression of one on the products."""
        result, _ = run(CUBIC, 4)
        powers = np.zeros(len(CUBIC), dtype=np.int32)
        products = _gw_products(np.array(CUBIC, dtype=float), powers, 1, 4)
        beta = np.linalg.lstsq(products, np.ones(60), rcond=None)[0]

        assert result.r_squared == pytest.approx(1 - np.sum((1 - products @ beta) ** 2) / 60)
        assert result.statistic != pytest.approx(60 * result.r_squared, rel=1e-3)


class TestTheUnitOfTheErrors:
    """The statistic is a ratio: it cannot depend on the unit the errors are in."""

    def test_small_units_where_release_2_5_0_dropped_an_instrument(self) -> None:
        """
        Errors multiplied by 1e-8: release 2.5.0 returned 12.121949 instead of 12.757033.

        The products of the second instrument were of the order of 1e-32, which its
        least-squares routine took for zero next to the first column.
        """
        e1, e2 = TestOneStepIsUnchanged.sample()

        result = gw_test(errors_1=1e-8 * e1, errors_2=1e-8 * e2)

        assert result.statistic == pytest.approx(12.757032889745492, rel=1e-10)

    @pytest.mark.parametrize("scale", [1e-150, 1e-8, 1e6, 1e150])
    @pytest.mark.parametrize("h", [1, 3])
    def test_any_unit_with_absolute_loss(self, h: int, scale: float) -> None:
        e1, e2 = errors_with_absolute_loss_differential(CUBIC)

        result = gw_test(errors_1=scale * e1, errors_2=scale * e2, loss="absolute", horizon=h)

        assert result.statistic == pytest.approx(exact_statistic(CUBIC, h)[0], rel=1e-10)

    @pytest.mark.parametrize("exponent", [-200, -30, 30, 200])
    @pytest.mark.parametrize("h", [1, 3])
    def test_a_power_of_two_changes_no_bit(self, h: int, exponent: int) -> None:
        e1, e2 = TestOneStepIsUnchanged.sample()
        scale = 2.0**exponent

        result = gw_test(errors_1=scale * e1, errors_2=scale * e2, horizon=h)

        reference = gw_test(errors_1=e1, errors_2=e2, horizon=h)
        assert result.statistic == reference.statistic
        assert result.pvalue == reference.pvalue
        assert result.mean_loss_diff == scale * scale * reference.mean_loss_diff

    def test_errors_whose_squares_overflow_raise(self) -> None:
        e1, e2 = TestOneStepIsUnchanged.sample()

        with pytest.raises(ValueError, match="loss differential is not finite"):
            gw_test(errors_1=1e200 * e1, errors_2=e2)

    @pytest.mark.parametrize("unit", [1.0, 2.0**600])
    def test_lagged_products_far_smaller_than_the_responses(self, unit: float) -> None:
        """
        The differential ([0, 1, 0, c, c, 0, c, -c] + [0] * 4) * 5 with c = 2**-600: the
        lagged products are c**2 and -c**2, below the smallest float, while the ones fix
        the scale of both factors. Formed from factors divided by their largest, they
        vanished in both units, and the statistic 5 had one degree of freedom (p = 0.0253)
        instead of two (p = 0.0821).
        """
        c = 2.0**-600
        d = ([0.0, 1.0, 0.0, c, c, 0.0, c, -c] + [0.0] * 4) * 5
        expected, _ = exact_statistic([Fraction(x) for x in d], 1)
        e1, e2 = errors_with_absolute_loss_differential((np.array(d) * unit).tolist())

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute")

        assert result.q == 2
        assert result.statistic == pytest.approx(expected, rel=1e-12, abs=0)
        assert result.pvalue == pytest.approx(stats.chi2.sf(expected, df=2), rel=1e-11, abs=0)

    def test_squared_losses_far_below_those_of_one_period(self) -> None:
        """
        Errors of c = 2**-266 and c / 2 against 0 and 2c, beside one error of 2**270: squared
        losses of about 2**-532 beside 2**540. In one unit for every period, c**2 / 4 fell
        below the smallest float and vanished, the lagged products -c**4 with it, and the
        statistic was 11 (p = 0.0041) instead of 1 (p = 0.607).
        """
        c = 2.0**-266
        e1 = np.array([0.0, 2.0**270, 0.0] + [c, c, 0.0, c / 2, 0.0, 0.0] * 10)
        e2 = np.array([0.0] * 3 + [0.0, 0.0, 0.0, 0.0, 2 * c, 0.0] * 10)
        expected, _ = exact_statistic(
            [Fraction(a) ** 2 - Fraction(b) ** 2 for a, b in zip(e1, e2)], 1
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=e2, loss="squared")

        assert result.q == 2
        assert expected == pytest.approx(1.0, rel=1e-12)
        assert result.statistic == pytest.approx(expected, rel=1e-12, abs=0)
        assert result.pvalue == pytest.approx(stats.chi2.sf(expected, df=2), rel=1e-11, abs=0)


class TestDifferentialsThatDoNotVary:
    def test_identical_errors_give_zero_and_no_warning(self) -> None:
        e1, _ = TestOneStepIsUnchanged.sample()

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = [gw_test(errors_1=e1, errors_2=e1, horizon=h) for h in (1, 3)]

        assert [(r.statistic, r.pvalue, r.q) for r in results] == [(0.0, 1.0, 0)] * 2

    def test_a_constant_difference_at_one_step_is_n(self) -> None:
        """
        Squared errors of 4 against 1: one column reproduces the ones exactly, as in 2.5.0.

        The two columns are the same, so the statistic has one degree of freedom: release
        2.5.0 gave a p-value of 7.0e-18, from two.
        """
        with pytest.warns(UserWarning, match="1 of the 2 products"):
            result = gw_test(errors_1=np.full(80, 2.0), errors_2=np.full(80, 1.0))

        assert result.statistic == pytest.approx(79.0, rel=1e-12)
        assert result.q == 1
        assert result.pvalue == pytest.approx(stats.chi2.sf(79.0, df=1), rel=1e-9, abs=0)
        assert result.pvalue == pytest.approx(6.2e-19, rel=0.01, abs=0)

    def test_a_constant_difference_at_three_steps(self) -> None:
        """
        The two columns of products are the same: one direction, one degree of freedom.

        With unit weights its eigenvalue is 2 * k, where k = 1 + 2 * (76/77 + 75/77), and
        the statistic is 77 / k. The matrix of both columns is singular, but it is positive
        on the one direction in which the products vary: no Bartlett weights.
        """
        k = 1 + 2 * (76 / 77 + 75 / 77)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(errors_1=np.full(80, 2.0), errors_2=np.full(80, 1.0), horizon=3)

        assert ["1 of the 2 products" in str(w.message) for w in caught] == [True]
        assert (result.n, result.q) == (77, 1)
        assert result.statistic == pytest.approx(77 / k, rel=1e-10)

    @pytest.mark.parametrize("horizon", [1, 3])
    def test_losses_that_differ_in_their_last_digits_are_equal_losses(self, horizon: int) -> None:
        """
        Errors moved by up to two units in their last place: a differential of rounding.

        Every value is within the precision of the losses of zero, so the result is that
        of identical errors, with a warning that says why.
        """
        rng = np.random.default_rng(20261222)
        e2 = rng.standard_normal(200)
        e1 = e2 * (1 + 2.0**-52 * rng.integers(-2, 3, 200))

        with pytest.warns(UserWarning, match="differ only in their last digits"):
            result = gw_test(errors_1=e1, errors_2=e2, horizon=horizon)

        assert np.any(e1 != e2)
        assert (result.statistic, result.pvalue) == (0.0, 1.0)

    @pytest.mark.parametrize("horizon", [1, 3, 5])
    def test_a_constant_in_its_last_digits_is_that_constant(self, horizon: int) -> None:
        """Errors of 0.1 moved by up to two units in their last place, against 0."""
        rng = np.random.default_rng(20261222)
        moved = np.full(200, 0.1) * (1 + 2.0**-52 * rng.integers(-2, 3, 200))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # at h > 1, the Bartlett weights of a rank one matrix
            result = gw_test(errors_1=moved, errors_2=np.zeros(200), horizon=horizon)
            constant = gw_test(errors_1=np.full(200, 0.1), errors_2=np.zeros(200), horizon=horizon)

        assert np.any(moved != 0.1)
        assert result.statistic == pytest.approx(constant.statistic, rel=1e-9)


class TestAPeriodWithinItsPrecisionIsZero:
    def test_rounding_in_every_response_after_one_resolved_instrument(self) -> None:
        """
        Absolute errors of 2, then of 1 + eps, against 1: the first difference is 1, and the
        others one unit in the last place, within the precision of the losses. At horizon 2
        the first is only an instrument, and every response is rounding. Taken as it was
        computed, the rounding gave a statistic of 33.7.
        """
        base = np.ones(102)
        moved = np.full(102, np.nextafter(1.0, 2.0))
        moved[0] = 2.0

        with pytest.warns(UserWarning, match="differ only in their last digits"):
            result = gw_test(errors_1=moved, errors_2=base, loss="absolute", horizon=2)

        assert (result.statistic, result.pvalue, result.q) == (0.0, 1.0, 0)
        assert result.mean_loss_diff == 0.0

    @pytest.mark.parametrize(
        "last", [np.nextafter(2.0**58, np.inf), 2.0**58], ids=["within its precision", "a tie"]
    )
    def test_a_period_within_its_precision_does_not_count_in_the_mean(self, last: float) -> None:
        """
        Differentials of -1 in 59 periods tested, and in the last the absolute errors
        2**58 + 64 and 2**58: a difference of 64, within the precision of losses of 2**58
        (256), and taken as zero. Counted in the mean as computed, it made the mean 5/60
        and gave "greater" a p-value of 7.7e-14, though every period that the statistic
        counts favours model 1. Errors of 2**58 and 2**58 are an exact tie: their
        uncertainty, counted in the precision of the mean, took the direction away, and
        "less" had a p-value of 1.
        """
        e1 = np.zeros(61)
        e1[-1] = last
        e2 = np.array([0.0] + [1.0] * 59 + [2.0**58])

        results = {
            alternative: gw_test(errors_1=e1, errors_2=e2, loss="absolute", alternative=alternative)
            for alternative in ("less", "greater")
        }

        means = [result.mean_loss_diff for result in results.values()]
        assert means == pytest.approx([-59 / 60] * 2, rel=1e-15, abs=0)
        assert results["greater"].pvalue == 1.0
        assert results["less"].q == 2
        assert results["less"].pvalue == pytest.approx(
            stats.chi2.sf(results["less"].statistic, df=2) / 2, rel=1e-12, abs=0
        )
        assert results["less"].pvalue < 1e-12

    def test_a_period_within_its_precision_far_larger_than_the_others(self) -> None:
        """
        Differentials of -1 and then 58 of 1, and in the last period the absolute errors
        nextafter(2**600) and 2**600, within their precision. In a unit set by that period
        the others were about 2**-601, their centred squares vanished, and the mean was
        taken as the first value, -1: "less" had the small p-value, 3.8e-13, though the mean
        is 57/60.
        """
        big = 2.0**600
        e1 = np.array([0.0, 0.0] + [1.0] * 58 + [np.nextafter(big, np.inf)])
        e2 = np.array([0.0, 1.0] + [0.0] * 58 + [big])
        expected, _ = exact_statistic([0, -1] + [1] * 58 + [0], 1)

        results = {
            alternative: gw_test(errors_1=e1, errors_2=e2, loss="absolute", alternative=alternative)
            for alternative in ("less", "greater")
        }

        means = [result.mean_loss_diff for result in results.values()]
        assert means == pytest.approx([57 / 60] * 2, rel=1e-15, abs=0)
        assert results["greater"].statistic == pytest.approx(expected, rel=1e-12, abs=0)
        assert results["less"].pvalue == 1.0
        assert results["greater"].pvalue == pytest.approx(
            stats.chi2.sf(expected, df=2) / 2, rel=1e-11, abs=0
        )

    def test_differences_within_their_precision_beside_an_error_of_2_to_the_1023(
        self,
    ) -> None:
        """
        Absolute errors of 0.75 + 5 * 2**-53 against 0.75 in 57 periods: a difference
        within the precision of the losses, 6 * 2**-53. Beside an error of 2**1023, in its
        unit, that precision vanished, the differences counted, and the statistic was 57
        (p = 4.2e-13) instead of 1 (p = 0.317), that of the large period alone.
        """
        e1 = np.array([0.0, 2.0**1023, 0.0] + [0.75 + 5 * 2.0**-53] * 57)
        e2 = np.array([0.0] * 3 + [0.75] * 57)

        with pytest.warns(UserWarning, match="1 of the 2 products"):
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute")

        assert result.q == 1
        assert result.statistic == pytest.approx(1.0, rel=1e-12, abs=0)
        assert result.pvalue == pytest.approx(stats.chi2.sf(1.0, df=1), rel=1e-11, abs=0)

    @pytest.mark.parametrize("exponent", [-332, -664])
    def test_responses_far_smaller_than_an_instrument(self, exponent: int) -> None:
        """
        A differential of 1, then 101 values of c = 2**exponent (about 1e-100 and 1e-200),
        at horizon 2: every response is c, and the first instrument is 1. The lagged
        products are c and c**2, whose squares vanish for c = 2**-664: the column was taken
        for zeros, and the statistic was 0.
        """
        c = Fraction(2) ** exponent
        d = [Fraction(1)] + [c] * 101
        expected, fell_back = exact_statistic(d, 2)
        errors = np.array([float(x) for x in d])

        result = gw_test(errors_1=errors, errors_2=np.zeros(102), loss="absolute", horizon=2)
        with np.errstate(under="raise"):
            strict = gw_test(errors_1=errors, errors_2=np.zeros(102), loss="absolute", horizon=2)

        assert not fell_back
        assert expected == pytest.approx(33.6667, rel=1e-4)
        assert result.statistic == pytest.approx(expected, rel=1e-10)
        assert (strict.statistic, strict.pvalue) == (result.statistic, result.pvalue)

    @pytest.mark.parametrize("horizon", [1, 3])
    @pytest.mark.parametrize("loss", ["absolute", "squared"])
    def test_a_strict_underflow_setting_changes_nothing(
        self, loss: Literal["absolute", "squared"], horizon: int
    ) -> None:
        """
        Errors of about 2**-1000 in 77 periods and of about 1 in three: in the unit of the
        largest, the small differentials fall below the floats, which a caller's
        np.errstate(under="raise") turned into a FloatingPointError where the code did not
        set the underflow aside. The result is the same, bit for bit, under either setting.
        """
        rng = np.random.default_rng(124)
        e1, e2 = np.ldexp(rng.standard_normal((2, 80)), -1000)
        e1[[10, 41, 72]] = rng.standard_normal(3)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the products that vary are not the subject
            default = gw_test(errors_1=e1, errors_2=e2, loss=loss, horizon=horizon)
            with np.errstate(under="raise"):
                strict = gw_test(errors_1=e1, errors_2=e2, loss=loss, horizon=horizon)

        assert strict.to_dict() == default.to_dict()

    @pytest.mark.parametrize("loss", ["absolute", "squared"])
    @pytest.mark.parametrize("base", [0, 2**52 - 32], ids=["subnormal", "straddling 2**-1022"])
    def test_subnormal_errors_within_and_beyond_their_precision(self, loss: str, base: int) -> None:
        """
        Errors that are whole multiples k of 2**-1074, deep among the subnormal floats or on
        both sides of 2**-1022, each known to 2**-1074. Pairs one multiple apart are within
        the precision of their losses and count as zero; pairs twenty apart are beyond it.
        The statistic is that of the exact differentials with the first set to zero, and
        swapping the models changes nothing.
        """
        deltas = [20, -1, 20, 1, -20, 20, -20, 1, 20, -1, -20, 20]
        k1 = [base + 30 + t % 5 for t in range(61)]
        k2 = [k - deltas[t % 12] for t, k in enumerate(k1)]
        e1, e2 = np.array(k1) * 2.0**-1074, np.array(k2) * 2.0**-1074
        within = [abs(deltas[t % 12]) == 1 for t in range(61)]
        exact = [
            0 if w else (a - b if loss == "absolute" else a * a - b * b)
            for w, a, b in zip(within, k1, k2)
        ]
        expected, fell_back = exact_statistic(exact, 2)

        rounded = _gw_differential(e1, e2, loss)[-1]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=e2, loss=loss, horizon=2)
            swapped = gw_test(errors_1=e2, errors_2=e1, loss=loss, horizon=2)

        assert rounded.tolist() == within
        assert not fell_back
        assert result.q == swapped.q == 2
        assert result.statistic == pytest.approx(expected, rel=1e-10, abs=0)
        assert swapped.statistic == pytest.approx(result.statistic, rel=1e-12, abs=0)


class TestProductsThatVaryInFewerDirections:
    """A product that is a combination of the others adds no degree of freedom."""

    @pytest.mark.parametrize("horizon", [1, 2])
    def test_a_lagged_product_that_is_zero_in_every_row(self, horizon: int) -> None:
        """
        The differential [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, -1] five times: no two nonzero
        values are one or two periods apart, so the lagged product is zero in every row.
        The statistic, 5, has one degree of freedom: p = 0.0253. Release 2.5.0 compared it
        with two (p = 0.0821).
        """
        d = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, -1] * 5
        e1, e2 = errors_with_absolute_loss_differential(d)

        with pytest.warns(UserWarning, match="1 of the 2 products"):
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=horizon)

        assert result.q == 1
        assert result.statistic == pytest.approx(5.0, rel=1e-12)
        assert result.pvalue == pytest.approx(stats.chi2.sf(5.0, df=1), rel=1e-11, abs=0)

    def test_unit_weights_where_they_are_positive_on_the_directions_that_vary(self) -> None:
        """
        Blocks [v, v, 0, 0] with signs v: at horizon 2 the lagged product is zero in every
        row. On the constant column the sum with unit weights, gamma_0 + 2 * gamma_1, is
        positive. The matrix of both columns is singular; the Bartlett weights that this
        chose halved gamma_1, and gave a statistic too large by a third in large samples.
        """
        v = np.random.default_rng(5).choice([-1.0, 1.0], 100)
        d = np.zeros(400)
        d[0::4], d[1::4] = v, v
        z = [Fraction(x) for x in d[2:]]  # the responses: horizon + n_lags - 1 = 2
        n = len(z)
        gamma_0 = sum((x * x for x in z), Fraction(0)) / n
        gamma_1 = sum((z[t] * z[t - 1] for t in range(1, n)), Fraction(0)) / n
        expected = float(sum(z, Fraction(0)) ** 2 / n / (gamma_0 + 2 * gamma_1))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(
                errors_1=np.maximum(d, 0.0),
                errors_2=np.maximum(-d, 0.0),
                loss="absolute",
                horizon=2,
            )

        assert ["1 of the 2 products" in str(w.message) for w in caught] == [True]
        assert result.q == 1
        assert result.statistic == pytest.approx(expected, rel=1e-10)

    @pytest.mark.parametrize("horizon", [2, 3])
    def test_products_that_differ_in_their_seventh_digit_keep_their_direction(
        self, horizon: int
    ) -> None:
        """
        A differential of 1 + 1e-7 * N(0, 1): the constant and the lagged products differ
        by a relative 1e-7, a direction of variance 1e-14 in Gamma_0, below its rounding
        bound, but well resolved in the products themselves. Taken from Gamma_0, it was
        dropped with a warning of collinearity: 39.5568 against an exact 39.5580 at h = 2.
        """
        d = 1.0 + 1e-7 * np.random.default_rng(1).standard_normal(120)
        expected, fell_back = exact_statistic([Fraction(x) for x in d], horizon)
        e1, e2 = errors_with_absolute_loss_differential(d.tolist())

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=horizon)

        assert not fell_back
        assert result.q == 2
        assert result.statistic == pytest.approx(expected, rel=1e-8)

    def test_nearly_collinear_products_without_covariance_at_lag_one(self) -> None:
        """
        [0, 0, 1 + u, 0, M, 0, 0, 0, 1 - u, 0, -M, 0] ten times, u = 2**-24 and M = 2**40,
        at horizon 2: the two columns of products differ by a relative u, and no two nonzero
        products are adjacent, so that Omega is Gamma_0 and the statistic is n * R**2, 20.0.
        Gamma_0 has an eigenvalue of the order of u**2 there, below its rounding bound:
        taken from Gamma_0, that direction was dropped and the statistic was 1.8e-14.
        """
        u, big = 2.0**-24, 2.0**40
        d = [0.0, 0.0, 1 + u, 0.0, big, 0.0, 0.0, 0.0, 1 - u, 0.0, -big, 0.0] * 10
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert not fell_back
        assert result.q == 2
        assert expected == pytest.approx(19.99938965, rel=1e-9)
        assert result.statistic == pytest.approx(expected, rel=1e-8, abs=0)

    def test_bartlett_weights_keep_a_direction_that_varies(self) -> None:
        """
        102 differentials alternating between 1 + 1e-6 and 1 - 1e-6, at horizon 2: unit
        weights give a matrix that is not positive definite, and Bartlett weights one that
        is, on both directions, as in exact arithmetic. Measured in the unit of the products
        rather than of Gamma_0, the alternating direction fell below the rounding bound and
        was dropped, with a warning of collinear products.
        """
        d = [1 + 1e-6, 1 - 1e-6] * 51
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert fell_back
        assert ["Bartlett" in str(w.message) for w in caught] == [True]
        assert result.q == 2
        assert result.statistic == pytest.approx(expected, rel=1e-8, abs=0)

    def test_lag_covariances_of_zero_at_a_long_horizon(self) -> None:
        """
        71 absolute errors of zero but for 1 in every tenth period, the first raised by
        2**-43, against zeros, at horizon 10: the nonzero products are ten periods apart,
        so every lag covariance is zero and Omega is Gamma_0. The two columns of products
        differ by 2**-43 in one period, a direction of small variance, whose rounding in the
        change of coordinates a first bound put at 1.29 against eigenvalues of 1: both
        directions were dropped, and the statistic was 0 (p = 1) instead of 7 (p = 0.0302).
        """
        e1 = np.zeros(71)
        e1[::10] = 1.0
        e1[0] += 2.0**-43
        expected, fell_back = exact_statistic([Fraction(x) for x in e1], 10)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=np.zeros(71), loss="absolute", horizon=10)

        assert (expected, fell_back) == (7.0, False)
        assert result.q == 2
        assert result.statistic == pytest.approx(expected, rel=1e-10, abs=0)
        assert result.pvalue == pytest.approx(stats.chi2.sf(7.0, df=2), rel=1e-9, abs=0)

    def test_columns_of_zeros_and_products_never_both_nonzero(self) -> None:
        """
        61 absolute errors of zero but for 1 in every eighth period from the fourth, which
        is raised by 5 * 2**-46, against zeros, at horizon 8 with four lags: three of the
        five columns of products are zero, and the two others are nonzero in the same 7 of
        50 rows, eight periods apart, so that every lag covariance is zero. A bound on the
        rounding that took each row for full, and each lag for a sum of such rows, put the
        eigenvalues of 1 within it: no direction was kept, and the statistic was 0 (p = 1)
        instead of 7 (p = 0.0302).
        """
        e1 = np.zeros(61)
        e1[3::8] = 1.0
        e1[3] += 5 * 2.0**-46

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(
                errors_1=e1, errors_2=np.zeros(61), loss="absolute", horizon=8, n_lags=4
            )

        assert [str(w.message)[:27] for w in caught] == ["GW test: 3 of the 5 product"]
        assert result.q == 2
        assert result.statistic == pytest.approx(7.0, rel=1e-10, abs=0)
        assert result.pvalue == pytest.approx(stats.chi2.sf(7.0, df=2), rel=1e-9, abs=0)

    @pytest.mark.parametrize(
        ("u", "factor"),
        [
            (2.0**-44, 1.0),
            (2.0**-45, 1.0),
            (2.0**-45, 5.0),
            (144 * 2.0**-52, 1.0),
            (144 * 2.0**-52, 5.0),
        ],
        ids=["2**-44", "2**-45", "2**-45 times 5", "144 * 2**-52", "144 * 2**-52 times 5"],
    )
    def test_unit_weights_where_a_first_bound_left_their_sign_open(
        self, u: float, factor: float
    ) -> None:
        """
        Absolute errors of 1 + u * s (signs s of [1, 1, -1, -1] twice and [1, -1] four
        times), then 1, 1 and 34 zeros, against zeros, at horizon 2. With unit weights Omega
        is positive definite, its smallest eigenvalue 0.127 in the coordinates used at
        u = 2**-44. A first bound on its rounding, 0.141, left the sign open there, and
        Bartlett weights gave p = 0.0161 instead of 0.0619. A later bound counted the
        rounding of the products, which coordinates computed again from those rounded
        products could not remove: at u = 2**-45, and at 144 * 2**-52 times 5, it left the
        sign open as well, and Bartlett weights gave p = 0.0161 again.
        """
        signs = [1, 1, -1, -1] * 2 + [1, -1] * 4
        d = [factor * (1 + u * x) for x in signs] + [factor, factor] + [0.0] * 34
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(
                errors_1=np.array(d), errors_2=np.zeros(len(d)), loss="absolute", horizon=2
            )

        assert not fell_back
        assert expected == pytest.approx(5.565217391, rel=1e-9)
        assert result.q == 2
        assert result.statistic == pytest.approx(expected, rel=1e-10, abs=0)

    def test_a_direction_of_small_variance_where_every_decision_is_clear(self) -> None:
        """
        Absolute differentials of 1 + u eleven times, then 1 - u 39 times, -4 and -8
        (u = 2**-43), at horizon 2: every eigenvalue is far from zero, but the second
        direction is a combination of products that cancel to about 2**-43. Computed with
        plain dot products, its coordinates gave a statistic of 6.3738 and an R-squared
        of 0.32622, where exact arithmetic gives 6.3827 and 0.32684.
        """
        u = 2.0**-43
        d = [1 + u] * 11 + [1 - u] * 39 + [-4.0, -8.0]
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)
        rows = [[Fraction(d[s]), Fraction(d[s]) * Fraction(d[s - 2])] for s in range(2, len(d))]
        mean = [sum(row[i] for row in rows) / len(rows) for i in range(2)]
        gamma_0 = [
            [sum(row[a] * row[b] for row in rows) / len(rows) for b in range(2)] for a in range(2)
        ]
        r_squared = float(sum(m * x for m, x in zip(mean, solve(gamma_0, mean))))
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert not fell_back
        assert result.statistic == pytest.approx(expected, rel=1e-10, abs=0)
        assert result.r_squared == pytest.approx(r_squared, rel=1e-10, abs=0)

    @pytest.mark.parametrize("factor", [1.0, 3.0])
    def test_products_that_nearly_cancel_in_two_units(self, factor: float) -> None:
        """
        Absolute differentials of 1 + u 17 times, then 1 - u 33 times, -10 and -13
        (u = 2**-44), at horizon 2: every decision is clear, but a direction of small
        variance is a combination of products that cancel to about 2**-44. The products
        were rounded, and divided by their root mean square, before the coordinates were
        computed again: the statistic was 6.00004 (p = 0.04979), and 5.98392 (p = 0.05019)
        with the errors times 3, where exact arithmetic gives 5.99558 (p = 0.04990) in
        both units.
        """
        u = 2.0**-44
        d = [factor * x for x in [1 + u] * 17 + [1 - u] * 33 + [-10.0, -13.0]]
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert not fell_back
        assert expected == pytest.approx(5.99557808, rel=1e-8)
        assert result.statistic == pytest.approx(expected, rel=1e-10, abs=0)

    def test_the_r_squared_of_nearly_collinear_products(self) -> None:
        """
        52 absolute errors of 1, the first raised by 2**-42, against zeros, at horizon 2:
        the constant column reproduces the ones exactly, and the R-squared is 1. Taken as
        the squared length of the mean in coordinates that the rounding had left not quite
        orthonormal, it was 1.00015.
        """
        e1 = np.ones(52)
        e1[0] += 2.0**-42

        result = gw_test(errors_1=e1, errors_2=np.zeros(52), loss="absolute", horizon=2)

        assert result.r_squared == pytest.approx(1.0, rel=0, abs=1e-12)
        assert result.r_squared <= 1.0

    @pytest.mark.parametrize("factor", [1.0, 3.0])
    def test_a_sign_that_the_change_of_coordinates_cannot_resolve(self, factor: float) -> None:
        """
        [1, 1, 1 + u, 1 - u] * 2 + [1] * 6 + [0] * 38 with u = 2**-19, at horizon 2: the
        columns of products differ by u in eight periods, and the exact Omega with unit
        weights is not positive definite, by about 1e-12 of Gamma_0. The change of
        coordinates that makes Gamma_0 the identity rounds that direction by about 1e-11:
        the eigenvalue came out positive, unit weights were kept, and the statistic was
        4.33 (p = 0.115) instead of 6.26 (p = 0.0437). Times 3, the products are rounded
        when divided by their root mean square, which reversed the sign of a determinant:
        compensated coordinates of the rounded products kept unit weights (p = 0.119).
        """
        u = 2.0**-19
        d = [factor * x for x in [1.0, 1.0, 1 + u, 1 - u] * 2 + [1.0] * 6 + [0.0] * 38]
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert fell_back
        assert ["Bartlett" in str(w.message) for w in caught] == [True]
        assert result.q == 2
        assert result.statistic == pytest.approx(expected, rel=1e-8, abs=0)

    @pytest.mark.parametrize("factor", [1.0, 3.0])
    def test_lag_covariances_that_cancel_to_a_small_long_run_variance(self, factor: float) -> None:
        """
        [1, -1 + u, 0, 0] four times between zeros, u = 1375 * 2**-33, at horizon 2: the
        lagged product is zero in every period, and the long-run variance of the other,
        Gamma_0 + 2 Gamma_1, is about 1.3e-14 of Gamma_0. From lag covariances summed in
        floating point the statistic was 3.94511 (p = 0.04701) for the exact 4
        (p = 0.04550); times 3 the variance came out as not above its rounding, and
        Bartlett weights gave a statistic of 0 (p = 1.0). The seventh review of the change
        found it.
        """
        u = 1375 * 2.0**-33
        d = [factor * x for x in [0.0, 0.0] + [1.0, -1.0 + u, 0.0, 0.0] * 4 + [0.0] * 34]
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert not fell_back
        assert expected == pytest.approx(4.0, rel=1e-12, abs=0)
        assert not any("Bartlett" in str(w.message) for w in caught)
        assert result.q == 1
        assert result.statistic == pytest.approx(expected, rel=2.0**-30, abs=0)

    @pytest.mark.parametrize("factor", [1.0, 3.0])
    def test_lag_covariances_that_nearly_cancel_in_two_directions(self, factor: float) -> None:
        """
        As above with u = 2**-22, and a fifth block [1, -1 + 7u / 8, 0, 1]: both products
        vary, and the smallest eigenvalue of Omega is about 7e-14 of the largest. Its sign was
        clear, but from lag covariances summed in floating point the statistic was 6.01257
        (p = 0.04948), and times 3 6.00226, for the exact 5.98689 (p = 0.05011). The seventh
        review of the change found it.
        """
        u = 2.0**-22
        block = [1.0, -1.0 + 7 * u / 8, 0.0, 1.0]
        d = [factor * x for x in [0.0, 0.0] + [1.0, -1.0 + u, 0.0, 0.0] * 4 + block + [0.0] * 30]
        expected, fell_back = exact_statistic([Fraction(x) for x in d], 2)
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=2)

        assert not fell_back
        assert expected == pytest.approx(5.98688525, rel=1e-8, abs=0)
        assert caught == []
        assert result.q == 2
        assert result.statistic == pytest.approx(expected, rel=2.0**-30, abs=0)


class TestFloatingPointAndExactArithmetic:
    @staticmethod
    def cases(rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray, int, int, str]]:
        """Errors of five designs, with a horizon, a number of lags and a loss for each."""
        cases = []
        for trial in range(150):
            n = int(rng.integers(52, 160))
            design = trial % 5
            if design == 0:
                e1, e2 = rng.standard_normal(n), 1.1 * rng.standard_normal(n)
            elif design == 1:  # lag covariances that nearly cancel, as in the tests above
                u = int(rng.integers(1, 2**12)) * 2.0 ** -int(rng.integers(12, 52))
                blocks = [1.0, -1.0 + u, 0.0, 0.0] * int(rng.integers(2, 12))
                d = np.array([0.0, 0.0, *blocks] + [0.0] * int(rng.integers(30, 60)))
                e1, e2 = errors_with_absolute_loss_differential(d * float(rng.choice([1, 3])))
            elif design == 2:  # nearly constant differentials: nearly collinear products
                d = 1.0 + 2.0 ** -int(rng.integers(10, 45)) * rng.standard_normal(n)
                e1, e2 = errors_with_absolute_loss_differential(d)
            elif design == 3:  # alternating signs: lag covariances near minus Gamma_0
                scale = 1 + 2.0 ** -int(rng.integers(8, 40)) * rng.standard_normal(n)
                e1, e2 = errors_with_absolute_loss_differential((-1.0) ** np.arange(n) * scale)
            else:
                e1, e2 = rng.standard_t(1.5, n), rng.standard_t(1.5, n)
            horizon = int(rng.choice([2, 3, 4, 6]))
            lags = int(rng.choice([1, 2, 3]))
            loss = "absolute" if design in (1, 2, 3) else str(rng.choice(["squared", "absolute"]))
            cases.append((e1, e2, horizon, lags, loss))
        return cases

    @staticmethod
    def call(
        e1: np.ndarray, e2: np.ndarray, horizon: int, lags: int, loss: str
    ) -> tuple[GWTestResult, bool]:
        """The result, and whether Bartlett weights were used."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(errors_1=e1, errors_2=e2, n_lags=lags, loss=loss, horizon=horizon)  # type: ignore[arg-type]
        return result, any("Bartlett weights are used" in str(w.message) for w in caught)

    def test_where_floating_point_settles_a_case_it_agrees_with_exact_arithmetic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        150 series of five designs, three of them built to cancel: each is weighed as
        ``gw_test`` weighs it, and again in exact arithmetic alone. The choice of weights and
        the degrees of freedom are the same, and the statistics within 2**-30 of each other.
        Both ways of weighing occur: floating point settles most cases, and exact arithmetic
        the others.
        """
        exact_calls = []
        exact_wald = statistical_tests._gw_exact_wald

        def counted(*args: object, **kwargs: object) -> tuple[float, bool, float]:
            exact_calls.append(1)
            return exact_wald(*args, **kwargs)  # type: ignore[arg-type]

        settled = skipped = 0
        horizons: Counter[int] = Counter()
        for e1, e2, horizon, lags, loss in self.cases(np.random.default_rng(124)):
            if e1.size - horizon - lags + 1 < 50:  # gw_test needs 50 periods with instruments
                skipped += 1
                continue
            with monkeypatch.context() as patched:
                patched.setattr(statistical_tests, "_gw_exact_wald", counted)
                before = len(exact_calls)
                result, bartlett = self.call(e1, e2, horizon, lags, loss)
                settled += len(exact_calls) == before
            horizons[horizon] += 1
            with monkeypatch.context() as patched:
                patched.setattr(statistical_tests, "_gw_weighed", lambda *_: None)
                exact, exact_bartlett = self.call(e1, e2, horizon, lags, loss)

            assert bartlett == exact_bartlett
            assert result.q == exact.q
            assert result.statistic == pytest.approx(exact.statistic, rel=2.0**-30, abs=0)
        assert sorted(horizons) == [2, 3, 4, 6] and min(horizons.values()) >= 20
        assert skipped <= 15
        assert settled >= 60
        assert len(exact_calls) >= 20

    def test_ordinary_errors_stay_in_floating_point(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def failing(*args: object, **kwargs: object) -> None:
            raise AssertionError("exact arithmetic was not needed")

        monkeypatch.setattr(statistical_tests, "_gw_exact_wald", failing)
        e1, e2 = TestOneStepIsUnchanged.sample()

        for horizon in (2, 3, 4, 6):
            assert gw_test(errors_1=e1, errors_2=e2, horizon=horizon).statistic > 0.0

    def test_directions_dependent_in_exact_arithmetic_raise(self) -> None:
        """``_gw_wald`` keeps no such direction; were one kept, no statistic would be true."""
        rows = np.array([[1, 2], [2, 4], [3, 6]], dtype=object)

        with pytest.raises(np.linalg.LinAlgError, match="dependent in exact arithmetic"):
            _gw_exact_wald(rows, None, 2)


class TestTheExactArithmeticIsThatOfTheLossDifferentials:
    """
    Cases of the eighth review, at the edges of the floats, against the exact statistic of
    this file's own arithmetic on the loss differentials.
    """

    @staticmethod
    def call(d: Sequence[float], h: int) -> tuple[GWTestResult, list[str]]:
        """The result of ``gw_test`` with absolute loss, and the messages of its warnings."""
        e1, e2 = errors_with_absolute_loss_differential(d)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=h)
        return result, [str(w.message) for w in caught]

    def test_a_product_that_floating_point_loses(self) -> None:
        """
        ``2**-600`` beside ``2**600`` in a column is lost in floating point, and its product
        with ``-2**600`` in the lag covariance is -1, of the size of the others. Through the
        seventh review the exact arithmetic started from the products in floating point:
        unit weights and a statistic of 10 (p 0.0067), where exact arithmetic gives Bartlett
        weights and 4/3.
        """
        a = 2.0**600
        d = [1.0, 0.0, a, -a, 1 / a, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0] + [0.0] * 41

        expected, fell_back = statistic_of_rows(products_of([Fraction(x) for x in d], 2, 1), 2)
        result, caught = self.call(d, 2)

        assert fell_back and abs(expected - Fraction(4, 3)) < Fraction(1, 10**12)
        assert result.statistic == pytest.approx(float(expected), rel=2.0**-30, abs=0)
        assert any("Bartlett weights are used" in message for message in caught)

    @pytest.mark.parametrize(
        ("power", "expected"), [(-535, 2.0**-1071), (-600, 0.0)], ids=["subnormal", "zero"]
    )
    def test_a_statistic_below_the_normal_floats(self, power: int, expected: float) -> None:
        """
        Differentials of 1, -1 and ``2**power``, apart: the statistic is
        ``4**power / (2 + 4**power)``, below the normal floats, and its nearest float is
        returned. Through the seventh review ``2**-535`` raised a ZeroDivisionError.
        """
        d = [0.0, 0.0, 1.0, 0.0, 0.0, -1.0] + [0.0] * 60 + [2.0**power] + [0.0] * 5

        exact, _ = statistic_of_rows(products_of([Fraction(x) for x in d], 2, 1), 2)
        result, _ = self.call(d, 2)

        assert exact == Fraction(4) ** power / (2 + Fraction(4) ** power)
        assert result.statistic == float(exact) == expected

    U = 2.0**-47
    BEFORE = [1 - 2 * U, 1 + 2 * U, 1 + U, -1 + U, 0.0, 0.0]
    CANCELLING = {
        "eighth review": BEFORE + [2.0**-104, 0.0, 0.0] * 8 + [0.0] * 25,
        "ninth review": BEFORE + [23 * 2.0**-106, -46 * 2.0**-106, 23 * 2.0**-106] + [0.0] * 71,
    }

    @pytest.mark.parametrize("case", sorted(CANCELLING))
    def test_the_directions_are_chosen_in_coordinates_every_unit_shares(self, case: str) -> None:
        """
        Two columns of products that differ by about ``2**-45`` of their size, so that one
        direction is kept, along which the first rows cancel but for about ``2**-101``: the
        statistic rests on the direction chosen. It is chosen in coordinates that the units
        1, 2, 3 and 7 share, into which these differentials convert exactly: each column of
        exact products divided by its largest, rounded once, then by its root mean square.
        Along it the statistic is exact, here from this file's own arithmetic, and the same
        in every unit. Through the eighth review the direction was chosen in each unit's
        products in floating point: in the ninth review's case the unit 7 gave unit weights
        and a statistic of 163 (p 2.1e-37), where the units 1 and 2 gave Bartlett weights and
        1.6e-123 (p 1).
        """
        d = self.CANCELLING[case]
        exact = products_of([Fraction(x) for x in d], 2, 1)
        largest = [max(abs(row[c]) for row in exact) for c in range(2)]
        shared = np.array([[float(row[c] / largest[c]) for c in range(2)] for row in exact])
        scale = np.sqrt(np.mean(shared**2, axis=0))
        n = len(exact)
        _, singular, rows = np.linalg.svd(shared / scale, full_matrices=False)
        kept = singular > n * np.finfo(float).eps * singular[0]
        basis = rows[kept].T * (np.sqrt(n) / singular[kept])
        along = [
            [
                sum(
                    row[c] / largest[c] / Fraction(float(scale[c])) * Fraction(float(basis[c, 0]))
                    for c in range(2)
                )
            ]
            for row in exact
        ]
        expected, fell_back = statistic_of_rows(along, 2)

        results = [self.call([factor * x for x in d], 2) for factor in (1.0, 2.0, 3.0, 7.0)]

        assert kept.tolist() == [True, False]
        for result, caught in results:
            assert result.q == 1
            assert result.statistic == float(expected)
            assert any("Bartlett weights are used" in message for message in caught) == fell_back
        assert len({result.pvalue for result, _ in results}) == 1

    @pytest.mark.parametrize(
        "d",
        [
            [0.0, 0.0, 2.0, -1.0, 1.0, 0.0, 0.0, 2.0**-511] + [0.0] * 44,
            [0.0, 0.0, 2.0, -1.0, 1.0, 0.0, 0.0, 2.0**-511, 0.0, 0.0, 5 * 2.0**-540] + [0.0] * 41,
        ],
        ids=["far beyond", "within half a unit"],
    )
    def test_a_statistic_beyond_the_floats_is_infinite_with_either_p_value(
        self, d: list[float]
    ) -> None:
        """
        A statistic beyond the largest float is infinity, with a warning, also where it is
        within half a unit of the last place of that float, to which it would round: through
        the ninth review that one was returned as the largest float, without a warning. Its
        two-sided p-value is 0 and its one-sided ones 0 and 1, with the sign of the mean; the
        warning gives none.
        """
        exact, _ = statistic_of_rows(products_of([Fraction(x) for x in d], 2, 1), 2)
        e1, e2 = errors_with_absolute_loss_differential(d)
        pvalues, caught = {}, []
        for alternative in ("two-sided", "less", "greater"):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                result = gw_test(
                    errors_1=e1, errors_2=e2, loss="absolute", horizon=2, alternative=alternative
                )
            assert result.statistic == math.inf
            pvalues[alternative] = result.pvalue
            caught += [str(w.message) for w in seen if "beyond the largest float" in str(w.message)]

        assert exact > sys.float_info.max
        assert pvalues == {"two-sided": 0.0, "less": 1.0, "greater": 0.0}
        assert len(caught) == 3 and not any("p-value" in message for message in caught)
        if len(d) > 52:
            assert float(exact) == sys.float_info.max


class TestTheBoundsOfFloatingPoint:
    """The bounds by which ``_gw_weighed`` shows a statistic, from the ninth review."""

    @pytest.mark.parametrize("size", [2.0**-200, 1.0, 2.0**600])
    def test_the_bound_is_the_same_at_every_size(self, size: float) -> None:
        """
        A 1 x 1 matrix known to ``6e-10`` of itself, and a vector to ``3e-10``: the form of
        the exact ones is known to about ``1.2e-9``, more than ``2**-30``, and is not shown.
        Through the ninth review ``mu (mu - phi)`` overflowed above ``2**512``, which dropped
        the error of the matrix from the bound, and at ``2**600`` the form was shown. Known
        to ``1e-12`` and exactly, it is shown at every size.
        """
        root = math.sqrt(size)

        loose = _certified_form(
            np.array([[size]]),
            np.array([[size * 6e-10]]),
            np.array([root]),
            np.array([root * 3e-10]),
        )
        tight = _certified_form(
            np.array([[size]]), np.array([[size * 1e-12]]), np.array([root]), np.zeros(1)
        )

        assert loose is None
        assert tight == 1.0

    def test_a_bound_on_the_eigenvalue_below_the_smallest_shown_is_not_used(self) -> None:
        """
        Where the first shift fails, three quarters of an estimate of the smallest eigenvalue
        replace it. Through the ninth review that replacement was not held to ``2**-500``,
        below which an underflow could exceed the bound: ``2**-501`` known to ``2**-532``
        gave the form 2. Exact arithmetic now weighs it.
        """
        form = _certified_form(
            np.array([[2.0**-501]]), np.array([[2.0**-532]]), np.array([2.0**-250]), np.zeros(1)
        )

        assert form is None

    def test_underflow_is_allowed_for(self) -> None:
        """Through the ninth review the allowances were ``2.0**-1075``, which is zero."""
        lost, squares = statistical_tests._underflow_allowances(1, 0.0, 1.0)

        assert 2.0**-1075 == 0.0
        assert lost == 2.0**-1074 and squares == 2.0**-1073

    def test_an_infinite_allowance_shows_nothing(self) -> None:
        """
        A matrix of ``-1e308`` overflows ``x' M x`` to minus infinity, and the allowance for
        its rounding to infinity: no direction of negative curvature is shown. Through the
        ninth review minus infinity was found below minus infinity, and the matrix not
        positive definite whatever its bound. Below the overflow it is shown.
        """
        with np.errstate(over="ignore"):
            for bound in (np.zeros((2, 2)), np.full((2, 2), np.inf)):
                assert not statistical_tests._not_positive_definite(np.full((2, 2), -1e308), bound)
        assert statistical_tests._not_positive_definite(np.full((2, 2), -1e300), np.zeros((2, 2)))

    def test_exact_arithmetic_takes_only_integers(self) -> None:
        """Floats would be truncated by the exact elimination: they raise instead."""
        with pytest.raises(TypeError, match="Python integers"):
            _gw_exact_wald(np.array([[1.5, 2.0], [2.0, 1.0]]), None, 2)


class TestTheDirectionIsThatOfThePeriodsTested:
    @pytest.mark.parametrize(("horizon", "lags"), [(4, 1), (1, 4)])
    def test_differentials_that_are_only_instruments_do_not_count(
        self, horizon: int, lags: int
    ) -> None:
        """
        Four differentials of 100, then 100 of -1: the four are instruments only, and every
        period tested favours model 1. The mean of all 104 is 2.88: release 2.5.0 (n_lags=4)
        reported it, and gave the small p-value, 2.6e-20, to "greater".
        """
        e1, e2 = errors_with_absolute_loss_differential([100] * 4 + [-1] * 100)
        results = {
            alternative: gw_test(
                errors_1=e1,
                errors_2=e2,
                n_lags=lags,
                loss="absolute",
                alternative=alternative,
                horizon=horizon,
            )
            for alternative in ("less", "greater")
        }

        assert [result.mean_loss_diff for result in results.values()] == [-1.0, -1.0]
        assert results["greater"].pvalue == 1.0
        assert results["less"].pvalue == pytest.approx(
            stats.chi2.sf(results["less"].statistic, df=1 + lags) / 2, rel=1e-12, abs=0
        )
        assert results["less"].pvalue < 1e-3

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ([-0.992, -0.891, -0.455, -0.992], [-0.891, -0.992, -0.891, -0.455]),
            (
                [2.0**-565, 2.0**-538, 2.0**-539, 2.0**-565],
                [2.0**-538, 2.0**-539, 2.0**-565, 2.0**-538],
            ),
        ],
        ids=["ordinary", "below 2**-1022 when squared"],
    )
    def test_a_mean_of_exactly_zero_has_no_direction(
        self, first: list[float], second: list[float]
    ) -> None:
        """
        Squared errors that are the same in both models in the periods tested, three
        repeated twenty times in another order, after one period that is an instrument
        only: the mean loss differential is exactly zero. Computed, it is a rounding,
        -2.8e-17 in the first case, whose sign gave "less" half the p-value of the Wald
        test, 3.4e-13 (1.1e-5 in the second case).
        """
        e1 = np.array(first[:1] + first[1:] * 20)
        e2 = np.array(second[:1] + second[1:] * 20)

        pvalues = [
            gw_test(errors_1=first, errors_2=second, loss="squared", alternative=alternative).pvalue
            for first, second in ((e1, e2), (e2, e1))
            for alternative in ("less", "greater")
        ]

        assert pvalues == [1.0] * 4

    def test_a_mean_far_smaller_than_its_values(self) -> None:
        """
        Absolute errors whose differentials are 1 and -1 + 2**-44 in turn, 240 periods
        tested: the mean is exactly 2**-45, and each differential is known to 4.4e-16.
        The precision of the mean counted the error of a mean of two passes, about 5e-14,
        where the mean is a sum rounded once: "greater" had a p-value of 1.
        """
        d = np.resize([1.0, -1.0 + 2.0**-44], 241)
        e1, e2 = np.maximum(d, 0.0), np.maximum(-d, 0.0)

        results = {
            alternative: gw_test(errors_1=e1, errors_2=e2, loss="absolute", alternative=alternative)
            for alternative in ("less", "greater")
        }

        assert [result.mean_loss_diff for result in results.values()] == [2.0**-45] * 2
        assert results["less"].pvalue == 1.0
        assert results["greater"].pvalue == pytest.approx(
            stats.chi2.sf(results["greater"].statistic, df=results["greater"].q) / 2,
            rel=1e-10,
            abs=0,
        )
        assert results["greater"].pvalue < 1e-50

    def test_a_mean_below_the_smallest_float_keeps_its_direction(self) -> None:
        """
        Squared errors of 2**-538 against 0: each differential is 2**-1076, below the
        smallest float, and so is the mean. Taken in the unit of the losses, the mean was 0,
        and "greater" had a p-value of 1 though model 2 is better in every period.
        """
        e1, e2 = np.full(61, 2.0**-538), np.zeros(61)

        with pytest.warns(UserWarning, match="1 of the 2 products"):
            result = gw_test(errors_1=e1, errors_2=e2, loss="squared", alternative="greater")

        assert result.mean_loss_diff == 0.0  # 2**-1076, rounded to a float
        assert result.statistic == pytest.approx(60.0, rel=1e-12, abs=0)
        assert result.pvalue == pytest.approx(stats.chi2.sf(60.0, df=1) / 2, rel=1e-11, abs=0)

    @pytest.mark.parametrize(
        ("errors", "loss", "expected"),
        [
            (
                errors_with_absolute_loss_differential(
                    [0.0] + [2.0**-1002] * 29 + [-(2.0**-1002)] * 29 + [2.0**-1022] * 2
                ),
                "absolute",
                Fraction(2.0**-1022) / 30,
            ),
            (
                (np.array([0.0] + [2.0**-537] * 30 + [2.0**-565] * 30), np.zeros(61)),
                "squared",
                (Fraction(2.0**-1074) + Fraction(2) ** -1130) / 2,
            ),
        ],
        ids=["cancelling", "just above half the smallest float"],
    )
    def test_a_subnormal_mean_is_the_exact_mean_rounded_once(
        self,
        errors: tuple[np.ndarray, np.ndarray],
        loss: Literal["squared", "absolute"],
        expected: Fraction,
    ) -> None:
        """
        Errors whose mean loss differential over the periods tested is a subnormal float.
        In the first the differentials cancel to 2**-1022 / 30, and the two passes left the
        mean 333,215 units of 2**-1074 away from it. In the second the mean is
        2**-1075 + 2**-1131, and the mean of the two passes, rounded again below the normal
        floats, was 0. Now each is the nearest float.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the products that vary are not the subject
            result = by_keyword(gw_test, *errors, loss=loss)

        assert result.mean_loss_diff == float(expected)
        assert result.mean_loss_diff > 0.0

    @pytest.mark.parametrize("sign", [1, -1], ids=["positive", "negative"])
    def test_a_subnormal_mean_of_values_that_round_one_way_in_the_largest_unit(
        self, sign: int
    ) -> None:
        """
        2**55 and -2**55, then 33 differentials of 8.5 and 29 of -8 times 2**-1022: the exact
        mean is 0.7578125 times 2**-1022. In the unit of the largest, 2**56, the small values
        fall below the normal floats, where each of the first rounds up and each of the second
        to zero: the mean of the two passes was 16 times 2**-1022, too large to be taken for a
        subnormal mean. The seventh review of the change found it.
        """
        m = 2.0**-1022
        d = sign * np.array([0.0, 2.0**55, -(2.0**55)] + [8.5 * m] * 33 + [-8 * m] * 29)
        e1, e2 = errors_with_absolute_loss_differential(d)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the products that vary are not the subject
            result = gw_test(errors_1=e1, errors_2=e2, loss="absolute")

        expected = sign * (Fraction(33 * 17, 2) - 29 * 8) / 64 * Fraction(m)
        assert expected == sign * Fraction(97, 128) * Fraction(m)
        assert result.mean_loss_diff == float(expected)
        assert math.copysign(1.0, result.mean_loss_diff) == sign

    def test_the_mean_is_that_of_the_differentials_as_formed(self) -> None:
        """
        Errors of 1 and 2**-1022, then of 0 and 1, thirty times each, after a period that
        is an instrument only: the losses differ by 1 - 2**-1022 and by -1, whose mean is
        -2**-1023. In the unit of its larger error, 2, the first differential is
        0.5 - 2**-1023, which rounds to 0.5: formed, the differentials are 1 and -1, and their
        mean, the one reported, is 0. The seventh review of the change asked that the
        documentation say so.
        """
        e1 = np.array([0.0] + [1.0, 0.0] * 30)
        e2 = np.array([0.0] + [2.0**-1022, 1.0] * 30)
        values, powers, _, _ = _gw_differential(e1, e2, "absolute")

        result = gw_test(errors_1=e1, errors_2=e2, loss="absolute")

        assert np.ldexp(values[1:3], powers[1:3]).tolist() == [1.0, -1.0]
        assert result.mean_loss_diff == 0.0


class TestTheHorizonArgument:
    def test_it_is_keyword_only(self) -> None:
        e1, e2 = TestOneStepIsUnchanged.sample()

        with pytest.raises(TypeError, match="positional"):
            gw_test(e1, e2, 1, "squared", "two-sided", 4)  # type: ignore[misc]

    @pytest.mark.parametrize("horizon", [0, -1])
    def test_below_one_raises(self, horizon: int) -> None:
        e1, e2 = TestOneStepIsUnchanged.sample()

        with pytest.raises(ValueError, match=f"horizon must be >= 1, got {horizon}"):
            gw_test(errors_1=e1, errors_2=e2, horizon=horizon)

    @pytest.mark.parametrize("horizon", [2.5, float("nan"), float("inf")])
    def test_a_fraction_or_a_non_number_raises(self, horizon: float) -> None:
        e1, e2 = TestOneStepIsUnchanged.sample()

        with pytest.raises(ValueError, match="horizon must be a whole number"):
            gw_test(errors_1=e1, errors_2=e2, horizon=horizon)  # type: ignore[arg-type]

    @pytest.mark.parametrize("horizon", ["2", None])
    def test_what_is_not_a_number_raises_a_type_error(self, horizon: object) -> None:
        e1, e2 = TestOneStepIsUnchanged.sample()

        with pytest.raises(TypeError, match="horizon must be a whole number"):
            gw_test(errors_1=e1, errors_2=e2, horizon=horizon)  # type: ignore[arg-type]

    @pytest.mark.parametrize("horizon", [3.0, np.int8(3)])
    def test_a_whole_number_of_another_type_is_that_horizon(self, horizon: object) -> None:
        e1, e2 = TestOneStepIsUnchanged.sample()

        result = gw_test(errors_1=e1, errors_2=e2, horizon=horizon)  # type: ignore[arg-type]

        assert result == gw_test(errors_1=e1, errors_2=e2, horizon=3)
        assert type(result.horizon) is int

    def test_the_first_periods_have_no_instruments(self) -> None:
        """n is what remains after horizon + n_lags - 1 periods."""
        e1, e2 = TestOneStepIsUnchanged.sample()

        assert gw_test(errors_1=e1, errors_2=e2, n_lags=3, horizon=5).n == 200 - 3 - 4

    def test_a_horizon_that_reaches_the_periods_tested_raises(self) -> None:
        """
        102 periods and one lag: 50 periods tested at horizon 52, and 51 at horizon 51. The
        covariance sums products of periods up to horizon - 1 apart; at horizon 52 it ran
        out of rows and raised a broadcasting error.
        """
        rng = np.random.default_rng(0)
        e1, e2 = rng.standard_normal(102), rng.standard_normal(102)

        for horizon, tested in ((52, 50), (51, 51)):
            with pytest.raises(ValueError, match=f"horizon={horizon} must be below .*, {tested}:"):
                gw_test(errors_1=e1, errors_2=e2, horizon=horizon)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert gw_test(errors_1=e1, errors_2=e2, horizon=50).n == 52

    def test_ten_periods_for_each_coefficient_after_the_horizon(self) -> None:
        """110 periods and ten lags at horizon 41: 60 periods tested for 11 coefficients."""
        rng = np.random.default_rng(0)
        e1, e2 = rng.standard_normal(110), rng.standard_normal(110)

        with pytest.raises(ValueError, match=r"n_lags=10 too large for n=110 at horizon=41"):
            gw_test(errors_1=e1, errors_2=e2, n_lags=10, horizon=41)
        assert gw_test(errors_1=e1, errors_2=e2, n_lags=10).n == 100  # at horizon 1, as in 2.5.0

    def test_fifty_observations_with_instruments_are_needed(self) -> None:
        e1, e2 = errors_with_absolute_loss_differential(QUADRATIC)  # 60 periods

        assert gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=10).n == 50
        with pytest.raises(ValueError, match="got 49. Original n=60, n_lags=1, horizon=11"):
            gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=11)


class TestTheResult:
    @pytest.mark.parametrize(
        ("horizon", "routine", "alternating"),
        [(1, "lstsq", False), (2, "eigh", True), (2, "svd", False)],
    )
    def test_a_decomposition_that_does_not_converge_raises(
        self, monkeypatch: pytest.MonkeyPatch, horizon: int, routine: str, alternating: bool
    ) -> None:
        """
        A decomposition that does not converge is a failure of the arithmetic. Through
        2.5.0 one in the least-squares routine returned a p-value of 1.0, with a warning of
        a singular instrument matrix. The eigendecomposition looks for a direction in which
        the unit weights fail, as they do for the alternating series at horizon 2.
        """

        def failing(*args: object, **kwargs: object) -> None:
            raise np.linalg.LinAlgError(f"{routine} did not converge")

        monkeypatch.setattr(np.linalg, routine, failing)
        if alternating:
            e1, e2 = errors_with_absolute_loss_differential(ALTERNATING)
        else:
            e1, e2 = TestOneStepIsUnchanged.sample()

        with pytest.raises(np.linalg.LinAlgError, match="a decomposition of the products"):
            gw_test(errors_1=e1, errors_2=e2, loss="absolute", horizon=horizon)

    def test_it_names_the_horizon(self) -> None:
        result, _ = run(CUBIC, 4)

        assert result.horizon == 4
        assert result.to_dict()["horizon"] == 4
        assert result.to_dict()["schema_version"] == 2

    def test_its_text_names_a_horizon_above_one(self) -> None:
        at_four, _ = run(CUBIC, 4)
        at_one, _ = run(CUBIC, 1)

        assert str(at_four).startswith("GW(1, h=4): 5.748 (p=0.0565, R²=")
        assert str(at_one).startswith("GW(1): 7.071 (p=0.0291, R²=")

    def test_the_horizon_defaults_to_one_when_built_by_hand(self) -> None:
        result = GWTestResult(
            statistic=1.0,
            pvalue=0.5,
            r_squared=0.1,
            n=100,
            n_lags=1,
            q=2,
            loss="squared",
            alternative="two-sided",
            mean_loss_diff=0.0,
        )

        assert result.horizon == 1
