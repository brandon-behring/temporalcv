"""
Known-answer tests for the three-class Pesaran-Timmermann test (``pt_test`` with
``move_threshold``), and for the sample-size rule of the two-class test.

Reference: Pesaran, M.H. & Timmermann, A. (1992). A simple nonparametric test of
predictive performance. Journal of Business & Economic Statistics, 10(4), 461-465.

With ``P_ij`` the share of periods whose actual class is ``i`` and predicted class ``j``,
and ``P_i.`` and ``P_.j`` the row and column shares, section 2's statistic for an m-by-m
table is

    S_n = sum_i (P_ii - P_i. P_.i),        s_n = sqrt(n) S_n / sqrt(V_n),

where ``V_n = sum_ij P_ij g_ij**2 - (sum_ij P_ij g_ij)**2`` and
``g_ij = [i = j] - P_.i - P_j.`` is the derivative of ``S_n`` with respect to ``P_ij``:
the delta-method variance, taken at the observed shares. The reference values below
come from that formula in exact rational arithmetic, written out independently of the
code, and from the figures printed in the paper.
"""

from __future__ import annotations

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from temporalcv.statistical_tests import pt_test

UP_FLAT_DOWN = (1.0, 0.0, -1.0)  # the classes of a threshold of 0.5, in the paper's order

# Table 1 of the paper: the INSEE survey of January 1985, rows the change in production,
# columns the change expected, both in the order up, same, down.
INSEE = [[122, 149, 39], [87, 503, 153], [37, 203, 335]]

# The CBI example: n = 95, rows the actual change (up, down), columns the forecast. These are
# the only counts that give every proportion and variance the paper prints to its precision.
CBI = [[51, 2], [20, 22]]


def _arrays(table: list[list[int]], classes: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Actual and predicted values with the given table of counts (rows actual)."""
    actual: list[float] = []
    predicted: list[float] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            actual += [classes[i]] * count
            predicted += [classes[j]] * count
    return np.array(actual), np.array(predicted)


def _section_2(table: list[list[int]]) -> tuple[Fraction, Fraction, int]:
    """``(S_n, V_n, n)`` of section 2, in rational arithmetic."""
    m = len(table)
    n = sum(map(sum, table))
    shares = [[Fraction(count, n) for count in row] for row in table]
    zero = Fraction(0)
    rows = [sum(row, zero) for row in shares]
    columns = [sum((shares[i][j] for i in range(m)), zero) for j in range(m)]
    s_n = sum((shares[i][i] - rows[i] * columns[i] for i in range(m)), zero)
    g = [[int(i == j) - columns[i] - rows[j] for j in range(m)] for i in range(m)]
    cells = [(i, j) for i in range(m) for j in range(m)]
    mean = sum((shares[i][j] * g[i][j] for i, j in cells), zero)
    v_n = sum((shares[i][j] * g[i][j] ** 2 for i, j in cells), zero) - mean**2
    return s_n, v_n, n


def _statistic(table: list[list[int]]) -> float:
    s_n, v_n, n = _section_2(table)
    return float(s_n) * math.sqrt(n / v_n)


class TestPublishedValues:
    """The figures printed in Pesaran and Timmermann (1992)."""

    def test_table_1_three_classes(self) -> None:
        """
        Table 2 prints s_n**2 = 285.6 for Table 1; the printed table gives 284.68.

        The 0.3% gap is in the printed table, not in the formula: Pearson's chi-square of the
        same table is 0.3% below the 410.7 printed beside it (the next test).
        """
        result = pt_test(*_arrays(INSEE, UP_FLAT_DOWN), move_threshold=0.5)

        assert result.n == 1628
        assert result.n_classes == 3
        assert result.accuracy == pytest.approx(960 / 1628, rel=1e-15)
        rows = [310, 743, 575]
        columns = [246, 855, 527]
        expected = sum(r * c for r, c in zip(rows, columns)) / 1628**2
        assert result.expected == pytest.approx(expected, rel=1e-15)
        assert result.statistic == pytest.approx(_statistic(INSEE), rel=1e-12)
        assert result.statistic**2 == pytest.approx(284.6834, abs=1e-4)
        assert result.statistic**2 == pytest.approx(285.6, rel=0.005)
        assert result.pvalue == stats.norm.sf(result.statistic)

    def test_the_printed_table_misses_the_printed_chi_square_by_as_much(self) -> None:
        """Pearson's chi-square of Table 1 is 409.5, against 410.7 printed in Table 2."""
        chi_square = stats.chi2_contingency(np.array(INSEE), correction=False)[0]

        assert chi_square == pytest.approx(409.545, abs=1e-3)
        assert chi_square == pytest.approx(410.7, rel=0.005)

    def test_cbi_example_two_classes(self) -> None:
        """Section 1's statistic on the CBI counts is the 5.44 the paper prints."""
        result = pt_test(*_arrays(CBI, (1.0, -1.0)))

        assert result.n == 95
        assert result.n_classes == 2
        assert round(result.accuracy, 4) == 0.7684
        assert round(result.expected, 4) == 0.5286
        assert round(result.statistic, 2) == 5.44

    def test_cbi_counts_in_three_classes_give_section_2s_statistic(self) -> None:
        """
        Without flat values the three-class statistic is section 2's, not section 1's.

        The two variances agree under independence; these forecasts have skill, and section 2
        takes the variance at the observed shares, so the statistic is 5.91, not 5.44.
        """
        result = pt_test(*_arrays(CBI, (1.0, -1.0)), move_threshold=0.5)

        assert result.n_classes == 3
        assert result.statistic == pytest.approx(_statistic(CBI), rel=1e-12)
        assert result.statistic == pytest.approx(5.9123, abs=1e-4)


class TestAgainstTheFormula:
    """Every 3-by-3 table gives section 2's statistic, or a warning where it is undefined."""

    @given(st.lists(st.integers(0, 25), min_size=9, max_size=9).filter(lambda c: sum(c) >= 30))
    @settings(max_examples=150, deadline=None)
    def test_matches_exact_arithmetic(self, counts: list[int]) -> None:
        table = [counts[0:3], counts[3:6], counts[6:9]]
        s_n, v_n, n = _section_2(table)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = pt_test(*_arrays(table, UP_FLAT_DOWN), move_threshold=0.5)

        rows = [sum(row) for row in table]
        columns = [sum(row[j] for row in table) for j in range(3)]
        expected = sum((Fraction(rows[i] * columns[i], n * n) for i in range(3)), Fraction(0))
        assert result.n == n
        assert result.accuracy == pytest.approx(sum(table[i][i] for i in range(3)) / n, rel=1e-15)
        assert result.expected == pytest.approx(float(expected), rel=1e-15)
        if v_n == 0:
            assert math.isnan(result.statistic)
            assert result.pvalue == 1.0
            assert any("variance is zero" in str(w.message) for w in caught)
        else:
            assert not caught
            assert result.statistic == pytest.approx(float(s_n) * math.sqrt(n / v_n), rel=1e-12)
            assert result.pvalue == stats.norm.sf(result.statistic)

    @given(st.lists(st.integers(0, 25), min_size=9, max_size=9).filter(lambda c: sum(c) >= 30))
    @settings(max_examples=60, deadline=None)
    def test_transposed_and_relabelled_tables_give_the_same_statistic(
        self, counts: list[int]
    ) -> None:
        """Swapping actual and predicted, or up and down in both, leaves the statistic as it is."""
        table = [counts[0:3], counts[3:6], counts[6:9]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = [
                pt_test(actual, predicted, move_threshold=0.5),
                pt_test(predicted, actual, move_threshold=0.5),
                pt_test(-actual, -predicted, move_threshold=0.5),
            ]

        statistics = [r.statistic for r in results]
        if math.isnan(statistics[0]):
            assert all(math.isnan(s) for s in statistics)
        else:
            assert statistics[1] == statistics[0]
            assert statistics[2] == statistics[0]


class TestZeroVariance:
    """Where V_n is zero the statistic is undefined: a warning, nan and a p-value of 1."""

    def test_a_class_that_never_changes(self) -> None:
        rng = np.random.default_rng(0)
        actual = np.full(40, 2.0)
        predicted = rng.choice(UP_FLAT_DOWN, 40)

        with pytest.warns(UserWarning, match="never changes"):
            result = pt_test(actual, predicted, move_threshold=0.5)

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0
        assert result.n == 40

    def test_every_forecast_right_with_equal_class_frequencies(self) -> None:
        """g_ii = 1 - 2/3 is the same in every occupied cell, so V_n is exactly zero."""
        actual = np.tile(UP_FLAT_DOWN, 10)

        with pytest.warns(UserWarning, match="delta-method variance"):
            result = pt_test(actual, actual.copy(), move_threshold=0.5)

        assert result.accuracy == 1.0
        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0

    def test_every_forecast_right_with_unequal_class_frequencies(self) -> None:
        table = [[15, 0, 0], [0, 10, 0], [0, 0, 5]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pt_test(actual, predicted, move_threshold=0.5)

        assert result.statistic == pytest.approx(_statistic(table), rel=1e-12)
        assert result.pvalue < 1e-6


class TestThreshold:
    """move_threshold must be a real number, finite and at least 0."""

    @staticmethod
    def _data() -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(1)
        actual = rng.normal(size=60)
        return actual, actual + rng.normal(size=60)

    @pytest.mark.parametrize("threshold", [True, np.bool_(False), "0.5", [0.5], np.array(0.5)])
    def test_not_a_real_number_is_refused(self, threshold: object) -> None:
        with pytest.raises(TypeError, match="move_threshold must be a real number"):
            pt_test(*self._data(), move_threshold=threshold)  # type: ignore[arg-type]

    @pytest.mark.parametrize("threshold", [math.nan, math.inf, -math.inf, 10**400])
    def test_not_finite_is_refused(self, threshold: float) -> None:
        with pytest.raises(ValueError, match="move_threshold must be a finite number"):
            pt_test(*self._data(), move_threshold=threshold)

    def test_negative_is_refused(self) -> None:
        with pytest.raises(ValueError, match="move_threshold must be non-negative"):
            pt_test(*self._data(), move_threshold=-0.1)

    @pytest.mark.parametrize("threshold", [np.float32(0.5), np.float64(0.5), Fraction(1, 2)])
    def test_other_real_numbers_are_accepted(self, threshold: object) -> None:
        reference = pt_test(*self._data(), move_threshold=0.5)

        result = pt_test(*self._data(), move_threshold=threshold)  # type: ignore[arg-type]

        assert result.statistic == reference.statistic

    def test_zero_makes_exact_zeros_the_flat_class(self) -> None:
        table = [[10, 2, 3], [1, 12, 2], [4, 1, 11]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        result = pt_test(actual, predicted, move_threshold=0)

        assert result.statistic == pytest.approx(_statistic(table), rel=1e-12)


class TestSampleSize:
    """At least 30 observations; in the two-class test, 30 actual values that are not zero."""

    def test_two_classes_count_only_the_actual_values_that_are_not_zero(self) -> None:
        """The case of the 2026-12-08 audit (STAT-24): 30 values, 25 of them zero actuals."""
        rng = np.random.default_rng(2)
        actual = np.concatenate([np.zeros(25), rng.normal(size=5)])
        predicted = rng.normal(size=30)

        with pytest.raises(ValueError, match="got 5 of 30"):
            pt_test(actual, predicted)

    def test_all_zero_actuals_are_refused(self) -> None:
        """Until 2.6.0 this warned and returned nan."""
        with pytest.raises(ValueError, match="not zero, got 0 of 40"):
            pt_test(np.zeros(40), np.ones(40))

    def test_twenty_nine_values_that_are_not_zero_are_too_few_and_thirty_enough(self) -> None:
        rng = np.random.default_rng(3)
        nonzero = rng.normal(size=30)
        predicted = rng.normal(size=31)

        with pytest.raises(ValueError, match="got 29 of 31"):
            pt_test(np.concatenate([[0.0, 0.0], nonzero[:29]]), predicted)
        result = pt_test(np.concatenate([[0.0], nonzero]), predicted)

        assert result.n == 30

    def test_three_classes_keep_every_observation(self) -> None:
        rng = np.random.default_rng(4)
        actual = np.concatenate([np.zeros(25), rng.normal(size=5)])
        predicted = rng.normal(size=30)

        result = pt_test(actual, predicted, move_threshold=0.0)

        assert result.n == 30
        assert result.n_classes == 3


class TestSize:
    """Under independence the test rejects at about its nominal level."""

    @pytest.mark.parametrize("shares", [(1 / 3, 1 / 3, 1 / 3), (0.2, 0.6, 0.2)])
    def test_size_at_five_percent(self, shares: tuple[float, float, float]) -> None:
        rng = np.random.default_rng(20261223)
        draws = 4000
        rejected = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a zero variance counts as no rejection
            for _ in range(draws):
                actual = rng.choice(UP_FLAT_DOWN, 100, p=shares)
                predicted = rng.choice(UP_FLAT_DOWN, 100, p=shares)
                rejected += pt_test(actual, predicted, move_threshold=0.5).pvalue < 0.05

        assert 0.035 <= rejected / draws <= 0.065
