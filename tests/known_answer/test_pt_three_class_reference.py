"""
Known-answer tests for the three-class Pesaran-Timmermann test (``pt_test`` with
``move_threshold``), and for the periods the two-class test keeps.

Reference: Pesaran, M.H. & Timmermann, A. (1992). A simple nonparametric test of
predictive performance. Journal of Business & Economic Statistics, 10(4), 461-465.

With ``P_ij`` the share of periods whose actual class is ``i`` and predicted class ``j``,
and ``P_i.`` and ``P_.j`` the row and column shares, section 2's statistic for an m-by-m
table is

    S_n = sum_i (P_ii - P_i. P_.i),        s_n = sqrt(n) S_n / sqrt(V),

where ``V = sum_ij p_ij g_ij**2 - (sum_ij p_ij g_ij)**2`` and
``g_ij = [i = j] - P_.i - P_j.`` is the derivative of ``S_n`` with respect to ``P_ij``:
the delta-method variance. ``variance_method="independence"``, the default, takes it at
the shares independence implies, ``p_ij = P_i. P_.j``; ``"observed"`` at the observed
shares, ``p_ij = P_ij``, as the paper did for its Table 2. The reference values below come
from that formula in exact rational arithmetic, written out independently of the code,
and from the figures printed in the paper.
"""

from __future__ import annotations

import itertools
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy import stats

from temporalcv.statistical_tests import _pt_general_statistic, pt_test

UP_FLAT_DOWN = (1.0, 0.0, -1.0)  # the classes of a threshold of 0.5, in the paper's order
METHODS = ("independence", "observed")

# Table 1 of the paper: the INSEE survey of January 1985, rows the change in production,
# columns the change expected, both in the order up, same, down.
INSEE = [[122, 149, 39], [87, 503, 153], [37, 203, 335]]

# The CBI example: n = 95, rows the actual change (up, down), columns the forecast. These are
# the only counts that give every proportion and variance the paper prints to its precision.
CBI = [[51, 2], [20, 22]]

TABLES = st.lists(st.integers(0, 25), min_size=9, max_size=9).filter(lambda c: sum(c) >= 30)


def _arrays(table: list[list[int]], classes: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Actual and predicted values with the given table of counts (rows actual)."""
    actual: list[float] = []
    predicted: list[float] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            actual += [classes[i]] * count
            predicted += [classes[j]] * count
    return np.array(actual), np.array(predicted)


def _section_2(table: list[list[int]], variance_method: str) -> tuple[Fraction, Fraction, int]:
    """``(S_n, V, n)`` of section 2, in rational arithmetic."""
    m = len(table)
    n = sum(map(sum, table))
    shares = [[Fraction(count, n) for count in row] for row in table]
    zero = Fraction(0)
    rows = [sum(row, zero) for row in shares]
    columns = [sum((shares[i][j] for i in range(m)), zero) for j in range(m)]
    s_n = sum((shares[i][i] - rows[i] * columns[i] for i in range(m)), zero)
    g = [[int(i == j) - columns[i] - rows[j] for j in range(m)] for i in range(m)]
    cells = [(i, j) for i in range(m) for j in range(m)]
    if variance_method == "independence":
        p = {(i, j): rows[i] * columns[j] for i, j in cells}
    else:
        p = {(i, j): shares[i][j] for i, j in cells}
    mean = sum((p[i, j] * g[i][j] for i, j in cells), zero)
    variance = sum((p[i, j] * g[i][j] ** 2 for i, j in cells), zero) - mean**2
    return s_n, variance, n


def _statistic(table: list[list[int]], variance_method: str = "independence") -> float:
    s_n, variance, n = _section_2(table, variance_method)
    return float(s_n) * math.sqrt(n / variance)


def _classes_taken(table: list[list[int]]) -> tuple[int, int]:
    """The number of actual classes and of predicted classes that occur."""
    rows = sum(sum(row) > 0 for row in table)
    columns = sum(sum(row[j] for row in table) > 0 for j in range(len(table)))
    return rows, columns


class TestPublishedValues:
    """The figures printed in Pesaran and Timmermann (1992)."""

    def test_table_1_three_classes_at_the_observed_shares(self) -> None:
        """
        Table 2 prints s_n**2 = 285.6 for Table 1; the printed table gives 284.68.

        The 0.3% gap is in the printed table, not in the formula: Pearson's chi-square of the
        same table is 0.3% below the 410.7 printed beside it (the next test).
        """
        actual, predicted = _arrays(INSEE, UP_FLAT_DOWN)

        result = pt_test(actual, predicted, move_threshold=0.5, variance_method="observed")

        assert result.n == 1628
        assert result.n_classes == 3
        assert result.accuracy == pytest.approx(960 / 1628, rel=1e-15)
        rows = [310, 743, 575]
        columns = [246, 855, 527]
        expected = sum(r * c for r, c in zip(rows, columns)) / 1628**2
        assert result.expected == pytest.approx(expected, rel=1e-15)
        assert result.statistic == pytest.approx(_statistic(INSEE, "observed"), rel=1e-12)
        assert result.statistic**2 == pytest.approx(284.6834, abs=1e-4)
        assert result.statistic**2 == pytest.approx(285.6, rel=0.005)
        assert result.pvalue == stats.norm.sf(result.statistic)

    def test_table_1_three_classes_by_default(self) -> None:
        """The variance under independence, larger on this table: s_n**2 = 336.90."""
        result = pt_test(*_arrays(INSEE, UP_FLAT_DOWN), move_threshold=0.5)

        assert result.statistic == pytest.approx(_statistic(INSEE), rel=1e-12)
        assert result.statistic**2 == pytest.approx(336.8974, abs=1e-4)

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

    def test_cbi_counts_in_three_classes(self) -> None:
        """
        Without flat values the default three-class statistic is section 1's times
        ``sqrt((n - 1)/n)``: both variances are taken under independence, and section 1's
        has a term of order ``1/n**2`` more. At the observed shares it is 5.91.
        """
        actual, predicted = _arrays(CBI, (1.0, -1.0))
        two = pt_test(actual, predicted)

        default = pt_test(actual, predicted, move_threshold=0.5)
        observed = pt_test(actual, predicted, move_threshold=0.5, variance_method="observed")

        assert default.n_classes == 3
        assert default.statistic == pytest.approx(two.statistic * math.sqrt(94 / 95), rel=1e-12)
        assert default.statistic == pytest.approx(5.4149, abs=1e-4)
        assert observed.statistic == pytest.approx(_statistic(CBI, "observed"), rel=1e-12)
        assert observed.statistic == pytest.approx(5.9123, abs=1e-4)


class TestAgainstTheFormula:
    """Every 3-by-3 table gives section 2's statistic, or a warning where it has none."""

    @pytest.mark.parametrize("variance_method", METHODS)
    @given(counts=TABLES)
    @settings(max_examples=150, deadline=None)
    def test_matches_exact_arithmetic(self, variance_method: str, counts: list[int]) -> None:
        table = [counts[0:3], counts[3:6], counts[6:9]]
        s_n, variance, n = _section_2(table, variance_method)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = pt_test(
                *_arrays(table, UP_FLAT_DOWN), move_threshold=0.5, variance_method=variance_method
            )

        rows = [sum(row) for row in table]
        columns = [sum(row[j] for row in table) for j in range(3)]
        expected = sum((Fraction(rows[i] * columns[i], n * n) for i in range(3)), Fraction(0))
        assert result.n == n
        assert result.accuracy == pytest.approx(sum(table[i][i] for i in range(3)) / n, rel=1e-15)
        assert result.expected == pytest.approx(float(expected), rel=1e-15)
        if variance == 0:
            assert any("variance is zero" in str(w.message) for w in caught)
            if s_n == 0:
                assert math.isnan(result.statistic)
                assert result.pvalue == 1.0
            else:
                assert result.statistic == math.copysign(math.inf, s_n)
                assert result.pvalue == (0.0 if s_n > 0 else 1.0)
        else:
            assert not caught
            assert result.statistic == pytest.approx(
                float(s_n) * math.sqrt(n / variance), rel=1e-12
            )
            assert result.pvalue == stats.norm.sf(result.statistic)

    @given(counts=TABLES)
    @settings(max_examples=150, deadline=None)
    def test_under_independence_only_a_constant_series_has_no_variance(
        self, counts: list[int]
    ) -> None:
        """The default variance is zero only where one of the series takes a single class."""
        table = [counts[0:3], counts[3:6], counts[6:9]]
        rows, columns = _classes_taken(table)

        variance = _section_2(table, "independence")[1]

        assert (variance == 0) == (rows == 1 or columns == 1)

    @pytest.mark.parametrize("variance_method", METHODS)
    @given(counts=TABLES)
    @settings(max_examples=40, deadline=None)
    def test_transposed_and_relabelled_tables_give_the_same_statistic(
        self, variance_method: str, counts: list[int]
    ) -> None:
        """Swapping actual and predicted, or relabelling the classes in both, changes nothing."""
        table = [counts[0:3], counts[3:6], counts[6:9]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)
        cases = [(predicted, actual)]
        for order in itertools.permutations(range(3)):
            relabel = {UP_FLAT_DOWN[k]: UP_FLAT_DOWN[order[k]] for k in range(3)}
            cases.append(
                (
                    np.array([relabel[v] for v in actual]),
                    np.array([relabel[v] for v in predicted]),
                )
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = pt_test(
                actual, predicted, move_threshold=0.5, variance_method=variance_method
            )
            statistics = [
                pt_test(a, p, move_threshold=0.5, variance_method=variance_method).statistic
                for a, p in cases
            ]

        if math.isnan(reference.statistic):
            assert all(math.isnan(s) for s in statistics)
        else:
            assert statistics == pytest.approx([reference.statistic] * len(cases), rel=1e-12)

    @given(
        counts=st.lists(st.integers(1, 40), min_size=4, max_size=4).filter(lambda c: sum(c) >= 30)
    )
    @settings(max_examples=100, deadline=None)
    def test_without_flat_values_the_default_is_section_1_times_a_factor(
        self, counts: list[int]
    ) -> None:
        """On any 2-by-2 table: section 1's variance is ``(n - 1)/n`` times section 2's."""
        table = [counts[0:2], counts[2:4]]
        actual, predicted = _arrays(table, (1.0, -1.0))
        n = actual.size

        two = pt_test(actual, predicted)
        three = pt_test(actual, predicted, move_threshold=0.5)

        assert three.statistic == pytest.approx(two.statistic * math.sqrt((n - 1) / n), rel=1e-11)


class TestZeroVariance:
    """
    A variance of zero: a class that never changes gives no statistic (nan, p-value 1).
    At the observed shares the variance is zero on other tables too, and the statistic
    is the limit of nearby tables. Each case warns.
    """

    @pytest.mark.parametrize("variance_method", METHODS)
    def test_a_class_that_never_changes(self, variance_method: str) -> None:
        rng = np.random.default_rng(0)
        actual = np.full(40, 2.0)
        predicted = rng.choice(UP_FLAT_DOWN, 40)

        with pytest.warns(UserWarning, match="never changes"):
            result = pt_test(actual, predicted, move_threshold=0.5, variance_method=variance_method)

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0
        assert result.n == 40

    def test_every_forecast_right_with_equal_class_frequencies(self) -> None:
        """
        At the observed shares ``g_ii = 1 - 2/3`` in every occupied cell, so the variance
        is exactly zero; tables one step away give large statistics (19.8 with one error),
        and the limit is +inf. The exact conditional p-value is ``(10!)**3 / 30!``, 1.8e-13.
        Under independence the variance is positive: 7.746.
        """
        actual = np.tile(UP_FLAT_DOWN, 10)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            default = pt_test(actual, actual.copy(), move_threshold=0.5)
        with pytest.warns(UserWarning, match="limit of nearby tables"):
            observed = pt_test(
                actual, actual.copy(), move_threshold=0.5, variance_method="observed"
            )
        one_error = actual.copy()
        one_error[-1] = 0.0
        near = pt_test(actual, one_error, move_threshold=0.5, variance_method="observed")

        assert default.statistic == pytest.approx(math.sqrt(60), rel=1e-12)
        assert default.pvalue < 1e-14
        assert observed.accuracy == 1.0
        assert observed.statistic == math.inf
        assert observed.pvalue == 0.0
        assert near.statistic == pytest.approx(19.785, abs=1e-3)

    def test_every_forecast_wrong_in_a_cycle(self) -> None:
        """Up forecast flat, flat forecast down, down forecast up: the limit is -inf."""
        actual = np.repeat(UP_FLAT_DOWN, 10)
        predicted = np.repeat((0.0, -1.0, 1.0), 10)

        with pytest.warns(UserWarning, match="right less often than independence"):
            observed = pt_test(actual, predicted, move_threshold=0.5, variance_method="observed")
        default = pt_test(actual, predicted, move_threshold=0.5)

        assert observed.statistic == -math.inf
        assert observed.pvalue == 1.0
        assert default.statistic == pytest.approx(_statistic([[0, 10, 0], [0, 0, 10], [10, 0, 0]]))
        assert default.pvalue > 0.99

    def test_two_balanced_classes_all_forecast_right(self) -> None:
        """Two-class data in three-class mode: the default agrees with the two-class test."""
        actual = np.tile([1.0, -1.0], 15)

        two = pt_test(actual, actual.copy())
        default = pt_test(actual, actual.copy(), move_threshold=0.5)
        with pytest.warns(UserWarning, match="limit of nearby tables"):
            observed = pt_test(
                actual, actual.copy(), move_threshold=0.5, variance_method="observed"
            )

        assert default.statistic == pytest.approx(two.statistic * math.sqrt(29 / 30), rel=1e-12)
        assert two.pvalue < 1e-7
        assert observed.statistic == math.inf

    @pytest.mark.parametrize("variance_method", METHODS)
    def test_every_forecast_right_with_unequal_class_frequencies(
        self, variance_method: str
    ) -> None:
        table = [[15, 0, 0], [0, 10, 0], [0, 0, 5]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pt_test(actual, predicted, move_threshold=0.5, variance_method=variance_method)

        assert result.statistic == pytest.approx(_statistic(table, variance_method), rel=1e-12)
        assert result.pvalue < 1e-6


class TestThreshold:
    """move_threshold must be a real number, finite and at least 0; it bounds the flat class."""

    @staticmethod
    def _data() -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(1)
        actual = rng.normal(size=60)
        return actual, actual + rng.normal(size=60)

    @pytest.mark.parametrize("threshold", [True, np.bool_(False), "0.5", [0.5], np.array(0.5)])
    def test_not_a_real_number_is_refused(self, threshold: object) -> None:
        with pytest.raises(TypeError, match="move_threshold must be a real number"):
            pt_test(*self._data(), move_threshold=threshold)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "threshold",
        [math.nan, math.inf, -math.inf, 10**400, pytest.param(10**5000, id="10**5000")],
    )
    def test_not_finite_is_refused(self, threshold: float) -> None:
        with pytest.raises(ValueError, match="move_threshold must be a finite number"):
            pt_test(*self._data(), move_threshold=threshold)

    @pytest.mark.parametrize("threshold", [-0.1, -(10**400), Fraction(-1, 10**400)])
    def test_negative_is_refused(self, threshold: object) -> None:
        """Also below the floats, and where the value rounds to -0.0."""
        with pytest.raises(ValueError, match="move_threshold must be non-negative"):
            pt_test(*self._data(), move_threshold=threshold)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "threshold", [np.float32(0.5), np.float64(0.5), Fraction(1, 2), np.int64(0)]
    )
    def test_other_real_numbers_are_accepted(self, threshold: object) -> None:
        reference = pt_test(*self._data(), move_threshold=float(threshold))  # type: ignore[arg-type]

        result = pt_test(*self._data(), move_threshold=threshold)  # type: ignore[arg-type]

        assert result.statistic == reference.statistic

    @pytest.mark.parametrize(("threshold", "error"), [(True, TypeError), (math.nan, ValueError)])
    def test_checked_before_the_sample_size(self, threshold: object, error: type) -> None:
        with pytest.raises(error, match="move_threshold"):
            pt_test(np.ones(5), np.ones(5), move_threshold=threshold)  # type: ignore[arg-type]

    def test_zero_makes_exact_zeros_the_flat_class(self) -> None:
        table = [[10, 2, 3], [1, 12, 2], [4, 1, 11]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        result = pt_test(actual, predicted, move_threshold=0)

        assert result.statistic == pytest.approx(_statistic(table), rel=1e-12)

    def test_values_at_the_threshold_are_flat(self) -> None:
        """
        With a threshold of 0.25, the values 0.25 and -0.25 and those between are flat, and
        only values beyond them are up or down. The values are drawn from each class in
        turn, so that the table is known.
        """
        pools = {
            1.0: [0.26, 1.0, 0.25000001],
            0.0: [0.25, -0.25, 0.0, 0.1, -0.2],
            -1.0: [-0.26, -1.0, -0.25000001],
        }
        table = [[9, 2, 1], [3, 8, 2], [1, 3, 7]]
        classes_a, classes_p = _arrays(table, UP_FLAT_DOWN)
        used = {c: itertools.cycle(values) for c, values in pools.items()}
        actual = np.array([next(used[c]) for c in classes_a])
        predicted = np.array([next(used[c]) for c in classes_p])

        result = pt_test(actual, predicted, move_threshold=0.25)

        assert result.accuracy == pytest.approx(24 / 36, rel=1e-15)
        rows, columns = [12, 13, 11], [13, 13, 10]
        expected = sum(r * c for r, c in zip(rows, columns)) / 36**2
        assert result.expected == pytest.approx(expected, rel=1e-15)
        assert result.statistic == pytest.approx(_statistic(table), rel=1e-12)


class TestTheTableStatistic:
    """The statistic of an m-by-m table of counts, behind the three-class test."""

    @pytest.mark.parametrize(
        "counts",
        [
            np.array([1, 2, 3]),
            np.ones((2, 3), dtype=int),
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([[True, False], [False, True]]),
            np.array([[5, -1], [2, 3]]),
            np.zeros((3, 3), dtype=int),
        ],
        ids=["one-dimensional", "not square", "floats", "booleans", "negative", "empty"],
    )
    def test_anything_but_a_table_of_counts_is_refused(self, counts: np.ndarray) -> None:
        with pytest.raises(ValueError, match="counts must be a square table"):
            _pt_general_statistic(counts)

    def test_an_unknown_variance_is_refused(self) -> None:
        with pytest.raises(ValueError, match="variance_method must be one of"):
            _pt_general_statistic(np.eye(3, dtype=int), "hac")  # type: ignore[arg-type]

    def test_with_four_classes_disjoint_series_have_no_variance_under_independence(self) -> None:
        """
        Actual values in classes 0 and 1, predicted ones in 2 and 3: every occupied cell
        has the gradient 0. With three classes this cannot happen while both series vary.
        """
        table = np.array([[0, 0, 5, 5], [0, 0, 5, 5], [0, 0, 0, 0], [0, 0, 0, 0]])

        accuracy, expected, statistic = _pt_general_statistic(table)

        assert (accuracy, expected) == (0.0, 0.0)
        assert math.isnan(statistic)

    @pytest.mark.parametrize("variance_method", METHODS)
    @given(
        m=st.integers(2, 5),
        data=st.data(),
    )
    @settings(max_examples=60, deadline=None)
    def test_any_size_of_table_matches_exact_arithmetic(
        self, variance_method: str, m: int, data: st.DataObject
    ) -> None:
        counts = data.draw(st.lists(st.integers(0, 12), min_size=m * m, max_size=m * m))
        assume(sum(counts) > 0)
        table = [counts[k * m : (k + 1) * m] for k in range(m)]
        s_n, variance, n = _section_2(table, variance_method)

        statistic = _pt_general_statistic(np.array(table), variance_method)[2]  # type: ignore[arg-type]

        if variance == 0:
            if s_n == 0:
                assert math.isnan(statistic)
            else:
                assert statistic == math.copysign(math.inf, s_n)
        else:
            assert statistic == pytest.approx(float(s_n) * math.sqrt(n / variance), rel=1e-12)


class TestVarianceMethod:
    """The option names a variance of the three-class statistic."""

    def test_an_unknown_method_is_refused(self) -> None:
        actual = np.tile(UP_FLAT_DOWN, 10)
        with pytest.raises(ValueError, match="variance_method must be one of"):
            pt_test(actual, actual, move_threshold=0.5, variance_method="hac")  # type: ignore[arg-type]

    def test_observed_needs_three_classes(self) -> None:
        actual = np.tile([1.0, -1.0], 20)
        with pytest.raises(ValueError, match="applies to three classes"):
            pt_test(actual, actual, variance_method="observed")


class TestSampleSize:
    """
    At least 30 observations. The two-class test keeps the periods whose actual and predicted
    values are both not zero (#196), and needs 30 of them.
    """

    def test_two_classes_count_only_the_periods_with_a_direction(self) -> None:
        """The case of the 2026-12-08 audit (STAT-24): 30 values, 25 of them zero actuals."""
        rng = np.random.default_rng(2)
        actual = np.concatenate([np.zeros(25), rng.normal(size=5)])
        predicted = rng.normal(size=30)

        with pytest.raises(ValueError, match="got 5 of 30"):
            pt_test(actual, predicted)

    def test_all_zero_actuals_are_refused(self) -> None:
        """Until 2.6.0 this warned and returned nan."""
        with pytest.raises(ValueError, match="both non-zero, got 0 of 40"):
            pt_test(np.zeros(40), np.ones(40))

    def test_zero_predictions_are_left_out(self) -> None:
        """
        #196: a zero prediction counted as wrong in P_hat but as "not up" in P*. Release
        2.5.0 gave accuracy 0.5 against 0.5 expected here, where independence implies 0.25.
        """
        actual = np.tile([1.0, -1.0], 15)
        predicted = np.tile([1.0, 0.0], 15)

        with pytest.raises(ValueError, match="got 15 of 30"):
            pt_test(actual, predicted)

    def test_the_statistic_is_that_of_the_periods_kept(self) -> None:
        rng = np.random.default_rng(6)
        actual = rng.normal(size=60)
        predicted = actual + rng.normal(size=60)
        predicted[::6] = 0.0
        kept = predicted != 0.0

        result = pt_test(actual, predicted)
        reference = pt_test(actual[kept], predicted[kept])

        assert result.n == 50
        assert result.statistic == reference.statistic
        assert result.accuracy == reference.accuracy
        assert result.expected == reference.expected

    def test_twenty_nine_periods_are_too_few_and_thirty_enough(self) -> None:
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
    """Under independence the test rejects at about its nominal level (4,000 draws)."""

    @staticmethod
    def _rate(draw, test) -> float:  # type: ignore[no-untyped-def]
        rng = np.random.default_rng(20261223)
        draws = 4000
        rejected = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a zero variance counts as no rejection
            for _ in range(draws):
                rejected += test(*draw(rng)).pvalue < 0.05
        return rejected / draws

    @pytest.mark.parametrize("variance_method", METHODS)
    @pytest.mark.parametrize("shares", [(1 / 3, 1 / 3, 1 / 3), (0.2, 0.6, 0.2)])
    def test_three_classes_at_five_percent(
        self, shares: tuple[float, float, float], variance_method: str
    ) -> None:
        def draw(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            return rng.choice(UP_FLAT_DOWN, 100, p=shares), rng.choice(UP_FLAT_DOWN, 100, p=shares)

        def test(actual: np.ndarray, predicted: np.ndarray):  # type: ignore[no-untyped-def]
            return pt_test(actual, predicted, move_threshold=0.5, variance_method=variance_method)

        assert 0.035 <= self._rate(draw, test) <= 0.065

    def test_sparse_opposed_margins(self) -> None:
        """
        Margins 6/94/0 against 94/5/1: the table below is the most likely pairing, with
        probability C(94, 6)/C(100, 6) = 0.683. At the observed shares the test rejects it at
        5% (p = 0.038); under independence it does not (p = 0.277).
        """
        table = [[5, 0, 0], [88, 5, 1], [1, 0, 0]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        default = pt_test(actual, predicted, move_threshold=0.5)
        observed = pt_test(actual, predicted, move_threshold=0.5, variance_method="observed")

        assert math.comb(94, 6) / math.comb(100, 6) == pytest.approx(0.6830, abs=1e-4)
        assert default.pvalue == pytest.approx(0.2766, abs=1e-4)
        assert observed.pvalue == pytest.approx(0.0378, abs=1e-4)

    def test_two_classes_with_zero_predictions_at_five_percent(self) -> None:
        """#196: with 30% zero predictions 2.5.0 rejected in none of 20,000 samples."""

        def draw(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            actual = rng.choice([1.0, -1.0], 200)
            return actual, rng.choice(UP_FLAT_DOWN, 200, p=(0.35, 0.30, 0.35))

        assert 0.035 <= self._rate(draw, pt_test) <= 0.065
