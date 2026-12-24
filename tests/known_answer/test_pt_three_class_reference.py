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
from the figures printed in the paper, and from the exact conditional distribution of the
number of correct forecasts ``D`` over the permutations of the predicted classes, the counts
of each class held fixed (the multivariate hypergeometric distribution).
"""

from __future__ import annotations

import itertools
import math
import sys
import warnings
from collections.abc import Callable
from fractions import Fraction
from typing import Literal

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st
from scipy import stats

from temporalcv._validation import checked_threshold
from temporalcv.statistical_tests import (
    PTTestResult,
    _correct_forecast_sd,
    _correct_forecast_step,
    _pt_general_statistic,
    _pt_three_classes,
    pt_test,
)
from tests._keyword_calls import by_keyword

VarianceMethod = Literal["independence", "observed"]
UP_FLAT_DOWN = (1.0, 0.0, -1.0)  # the classes of a threshold of 0.5, in the paper's order
METHODS: tuple[VarianceMethod, ...] = ("independence", "observed")

# Table 1 of the paper: the INSEE survey of January 1985, rows the change in production,
# columns the change expected, both in the order up, same, down.
INSEE = [[122, 149, 39], [87, 503, 153], [37, 203, 335]]

# The CBI example: n = 95, rows the actual change (up, down), columns the forecast. These are
# the only counts that give every proportion and variance the paper prints to its precision.
CBI = [[51, 2], [20, 22]]

TABLES = st.lists(st.integers(0, 25), min_size=9, max_size=9).filter(lambda c: sum(c) >= 30)

# Flattened 3-by-3 tables whose variance is zero, by default or at the observed shares, which
# random tables seldom are. Rows actual, columns predicted; up, flat, down.
ONE_ACTUAL_CLASS = [0, 0, 0, 10, 12, 8, 0, 0, 0]
ONE_PREDICTED_CLASS = [10, 0, 0, 12, 0, 0, 8, 0, 0]
ALL_RIGHT = [10, 0, 0, 0, 10, 0, 0, 0, 10]
CYCLE = [0, 10, 0, 0, 0, 10, 10, 0, 0]
PARTLY_RIGHT = [20, 0, 0, 0, 0, 5, 0, 5, 0]
TWO_EACH = [15, 0, 0, 0, 0, 15, 0, 0, 0]

# The warnings pt_test gives, by the start of their message.
ZERO_VARIANCE = "PT test variance is zero"
COARSE = "PT test p-value is coarse"
LEFT_OUT = "PT test left out"


def _arrays(table: list[list[int]], classes: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Actual and predicted values with the given table of counts (rows actual)."""
    actual: list[float] = []
    predicted: list[float] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            actual += [classes[i]] * count
            predicted += [classes[j]] * count
    return np.array(actual), np.array(predicted)


def _square(counts: list[int]) -> list[list[int]]:
    m = math.isqrt(len(counts))
    return [counts[k * m : (k + 1) * m] for k in range(m)]


def _section_2(
    table: list[list[int]], variance_method: VarianceMethod
) -> tuple[Fraction, Fraction, int]:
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
    elif variance_method == "observed":
        p = {(i, j): shares[i][j] for i, j in cells}
    else:
        raise ValueError(f"unknown variance_method: {variance_method!r}")
    mean = sum((p[i, j] * g[i][j] for i, j in cells), zero)
    variance = sum((p[i, j] * g[i][j] ** 2 for i, j in cells), zero) - mean**2
    return s_n, variance, n


def _statistic(table: list[list[int]], variance_method: VarianceMethod = "independence") -> float:
    s_n, variance, n = _section_2(table, variance_method)
    return float(s_n) * math.sqrt(n / variance)


def _margins(table: list[list[int]]) -> tuple[list[int], list[int]]:
    m = len(table)
    return [sum(row) for row in table], [sum(row[j] for row in table) for j in range(m)]


def _classes_taken(table: list[list[int]]) -> tuple[int, int]:
    """The number of actual classes and of predicted classes that occur."""
    rows, columns = _margins(table)
    return sum(r > 0 for r in rows), sum(c > 0 for c in columns)


def _permutation_moments(table: list[list[int]]) -> tuple[Fraction, Fraction]:
    """
    The mean and variance of ``D`` over the permutations of the predicted classes.

    From the moments of the multivariate hypergeometric distribution, cell by cell:
    ``E n_ii = r_i c_i / N``, ``Var n_ii = r_i c_i (N - r_i)(N - c_i) / (N**2 (N - 1))`` and,
    for ``i != k``, ``Cov(n_ii, n_kk) = r_i r_k c_i c_k / (N**2 (N - 1))``.
    """
    rows, columns = _margins(table)
    m, n = len(table), sum(rows)
    scale = Fraction(1, n * n * (n - 1))
    mean = sum((Fraction(rows[i] * columns[i], n) for i in range(m)), Fraction(0))
    variance = sum(
        (rows[i] * columns[i] * (n - rows[i]) * (n - columns[i]) * scale for i in range(m)),
        Fraction(0),
    )
    variance += sum(
        (
            rows[i] * rows[k] * columns[i] * columns[k] * scale
            for i in range(m)
            for k in range(m)
            if i != k
        ),
        Fraction(0),
    )
    return mean, variance


def _tables_with_margins(rows: list[int], columns: list[int]) -> list[list[list[int]]]:
    """Every table of counts with the given row and column totals."""
    if len(rows) == 1:
        return [[list(columns)]]
    found = []
    for first in itertools.product(*(range(min(rows[0], c) + 1) for c in columns)):
        if sum(first) == rows[0]:
            rest = [c - f for c, f in zip(columns, first)]
            found += [[list(first), *tail] for tail in _tables_with_margins(rows[1:], rest)]
    return found


def _exact_pvalue(table: list[list[int]]) -> Fraction:
    """
    P(D >= the observed D) over the permutations of the predicted classes, the counts held fixed.

    A table arises from ``prod_i r_i! / prod_ij n_ij!`` of the ``N! / prod_j c_j!`` distinct
    orders of the predicted classes.
    """
    rows, columns = _margins(table)
    m = len(table)
    observed = sum(table[i][i] for i in range(m))
    orders = Fraction(math.factorial(sum(rows)), math.prod(math.factorial(c) for c in columns))
    tail = Fraction(0)
    for candidate in _tables_with_margins(rows, columns):
        if sum(candidate[i][i] for i in range(m)) >= observed:
            ways = math.prod(
                math.factorial(r) // math.prod(math.factorial(k) for k in row)
                for r, row in zip(rows, candidate)
            )
            tail += Fraction(ways) / orders
    return tail


def _warnings_of(test: Callable[[], PTTestResult]) -> tuple[PTTestResult, list[str]]:
    """Run ``test``; return its result and the messages of the warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = test()
    return result, [str(w.message) for w in caught]


class TestPublishedValues:
    """The figures printed in Pesaran and Timmermann (1992)."""

    def test_table_1_three_classes_at_the_observed_shares(self) -> None:
        """
        Table 2 prints s_n**2 = 285.6 for Table 1; the printed table gives 284.68.

        The 0.3% gap is in the printed table, not in the formula: Pearson's chi-square of the
        same table is 0.3% below the 410.7 printed beside it
        (``test_the_printed_table_misses_the_printed_chi_square_by_as_much``).
        """
        actual, predicted = _arrays(INSEE, UP_FLAT_DOWN)

        result = pt_test(
            actuals=actual, predictions=predicted, move_threshold=0.5, variance_method="observed"
        )

        assert result.n == 1628
        assert result.n_classes == 3
        assert result.variance_method == "observed"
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
        """The variance under independence is smaller on this table: s_n**2 = 336.90."""
        result = by_keyword(pt_test, *_arrays(INSEE, UP_FLAT_DOWN), move_threshold=0.5)

        assert result.variance_method == "independence"
        assert result.statistic == pytest.approx(_statistic(INSEE), rel=1e-12)
        assert result.statistic**2 == pytest.approx(336.8974, abs=1e-4)

    def test_the_printed_table_misses_the_printed_chi_square_by_as_much(self) -> None:
        """Pearson's chi-square of Table 1 is 409.5, against 410.7 printed in Table 2."""
        chi_square = stats.chi2_contingency(np.array(INSEE), correction=False)[0]

        assert chi_square == pytest.approx(409.545, abs=1e-3)
        assert chi_square == pytest.approx(410.7, rel=0.005)

    def test_cbi_example_two_classes(self) -> None:
        """Section 1's statistic on the CBI counts is the 5.44 the paper prints."""
        result = by_keyword(pt_test, *_arrays(CBI, (1.0, -1.0)))

        assert result.n == 95
        assert result.n_classes == 2
        assert result.variance_method == "independence"
        assert round(result.accuracy, 4) == 0.7684
        assert round(result.expected, 4) == 0.5286
        assert round(result.statistic, 2) == 5.44

    def test_cbi_counts_in_three_classes(self) -> None:
        """
        Without flat values the default three-class statistic is section 1's times
        ``sqrt((n - 1)/n)``: both variances are taken under independence, and section 1's
        variance of ``P_hat - P*`` is ``(n - 1)/n`` times this one's. At the observed shares
        it is 5.91.
        """
        actual, predicted = _arrays(CBI, (1.0, -1.0))
        two = pt_test(actuals=actual, predictions=predicted)

        default = pt_test(actuals=actual, predictions=predicted, move_threshold=0.5)
        observed = pt_test(
            actuals=actual, predictions=predicted, move_threshold=0.5, variance_method="observed"
        )

        assert default.n_classes == 3
        assert default.statistic == pytest.approx(two.statistic * math.sqrt(94 / 95), rel=1e-12)
        assert default.statistic == pytest.approx(5.4149, abs=1e-4)
        assert observed.statistic == pytest.approx(_statistic(CBI, "observed"), rel=1e-12)
        assert observed.statistic == pytest.approx(5.9123, abs=1e-4)


class TestAgainstTheFormula:
    """Every 3-by-3 table gives section 2's statistic, or a warning where it has none."""

    @pytest.mark.parametrize("variance_method", METHODS)
    @given(counts=TABLES)
    @example(counts=ONE_ACTUAL_CLASS)
    @example(counts=ONE_PREDICTED_CLASS)
    @example(counts=ALL_RIGHT)
    @example(counts=CYCLE)
    @example(counts=PARTLY_RIGHT)
    @example(counts=TWO_EACH)
    @settings(max_examples=150, deadline=None)
    def test_matches_exact_arithmetic(
        self, variance_method: VarianceMethod, counts: list[int]
    ) -> None:
        table = _square(counts)
        s_n, variance, n = _section_2(table, variance_method)

        result, messages = _warnings_of(
            lambda: by_keyword(
                pt_test,
                *_arrays(table, UP_FLAT_DOWN),
                move_threshold=0.5,
                variance_method=variance_method,
            )
        )

        rows, columns = _margins(table)
        expected = sum((Fraction(rows[i] * columns[i], n * n) for i in range(3)), Fraction(0))
        assert result.n == n
        assert result.accuracy == pytest.approx(sum(table[i][i] for i in range(3)) / n, rel=1e-15)
        assert result.expected == pytest.approx(float(expected), rel=1e-15)
        assert result.variance_method == variance_method
        zero = [m for m in messages if m.startswith(ZERO_VARIANCE)]
        constant = 1 in _classes_taken(table)
        if variance == 0:
            assert len(zero) == 1
            assert math.isnan(result.statistic)
            if constant:
                assert result.pvalue == 1.0
            else:  # only at the observed shares; the table can hold evidence either way
                assert math.isnan(result.pvalue)
        else:
            assert not zero
            assert result.statistic == pytest.approx(
                float(s_n) * math.sqrt(n / variance), rel=1e-12
            )
            assert result.pvalue == stats.norm.sf(result.statistic)
        # D moves in steps of 2 where the series use two classes between them, else of 1.
        step = 2 if sum(r > 0 or c > 0 for r, c in zip(rows, columns)) <= 2 else 1
        coarse = not constant and 0 < _permutation_moments(table)[1] < step**2
        assert sum(m.startswith(COARSE) for m in messages) == int(coarse)
        assert len(messages) == len(zero) + int(coarse)

    @given(counts=TABLES)
    @example(counts=ONE_ACTUAL_CLASS)
    @example(counts=ONE_PREDICTED_CLASS)
    @example(counts=TWO_EACH)
    @settings(max_examples=150, deadline=None)
    def test_under_independence_only_a_constant_series_has_no_variance(
        self, counts: list[int]
    ) -> None:
        """The default variance is zero only where one of the series takes a single class."""
        table = _square(counts)
        rows, columns = _classes_taken(table)
        constant = rows == 1 or columns == 1

        variance = _section_2(table, "independence")[1]
        statistic = _pt_general_statistic(np.array(table))[2]

        assert (variance == 0) == constant
        assert math.isnan(statistic) == constant

    @pytest.mark.parametrize("variance_method", METHODS)
    @given(counts=TABLES)
    @settings(max_examples=40, deadline=None)
    def test_transposed_and_relabelled_tables_give_the_same_statistic(
        self, variance_method: VarianceMethod, counts: list[int]
    ) -> None:
        """Swapping actual and predicted, or relabelling the classes in both, changes nothing."""
        table = _square(counts)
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
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method=variance_method,
            )
            statistics = [
                pt_test(
                    actuals=a, predictions=p, move_threshold=0.5, variance_method=variance_method
                ).statistic
                for a, p in cases
            ]

        if math.isnan(reference.statistic):
            assert all(math.isnan(s) for s in statistics)
        else:
            assert statistics == pytest.approx([reference.statistic] * len(cases), rel=1e-12)

    @given(
        counts=st.lists(st.integers(0, 40), min_size=4, max_size=4).filter(lambda c: sum(c) >= 30)
    )
    @example(counts=[20, 0, 0, 15])  # every forecast right, unequal classes
    @example(counts=[0, 20, 15, 0])  # every forecast wrong
    @example(counts=[20, 15, 0, 0])  # the actual direction never changes
    @settings(max_examples=100, deadline=None)
    def test_without_flat_values_the_default_is_section_1_times_a_factor(
        self, counts: list[int]
    ) -> None:
        """
        On any 2-by-2 table section 1's variance of ``P_hat - P*`` is ``(n - 1)/n`` times
        section 2's under independence; where a direction never changes, both are zero.
        """
        table = _square(counts)
        actual, predicted = _arrays(table, (1.0, -1.0))
        n = actual.size

        two, _ = _warnings_of(lambda: pt_test(actuals=actual, predictions=predicted))
        three, _ = _warnings_of(
            lambda: pt_test(actuals=actual, predictions=predicted, move_threshold=0.5)
        )

        if 1 in _classes_taken(table):
            assert math.isnan(two.statistic) and math.isnan(three.statistic)
            assert two.pvalue == three.pvalue == 1.0
        else:
            assert three.statistic == pytest.approx(
                two.statistic * math.sqrt((n - 1) / n), rel=1e-11
            )


class TestThePermutationDistribution:
    """
    Under independence ``V/(n - 1)`` is the variance of ``S_n`` over the permutations of the
    predicted classes, so the default statistic is ``sqrt(n/(n - 1))`` times the number of
    correct forecasts standardized by its permutation mean and standard deviation.
    """

    @pytest.mark.parametrize(
        "table",
        [[[2, 1], [1, 3]], [[1, 1, 0], [0, 2, 1], [1, 0, 1]], [[3, 0, 1], [0, 1, 0], [1, 0, 1]]],
    )
    def test_the_moments_are_those_of_every_order_of_the_predictions(
        self, table: list[list[int]]
    ) -> None:
        """Every order of the predicted classes of a small table, against the formula."""
        m = len(table)
        actual, predicted = _arrays(table, tuple(float(k) for k in range(m)))
        orders = list(itertools.permutations(predicted))
        correct = [sum(a == p for a, p in zip(actual, order)) for order in orders]
        mean = Fraction(sum(correct), len(orders))
        variance = Fraction(sum(d * d for d in correct), len(orders)) - mean**2

        assert (mean, variance) == _permutation_moments(table)
        assert _correct_forecast_sd(np.array(table)) == pytest.approx(
            math.sqrt(variance), rel=1e-12
        )

    @pytest.mark.parametrize(
        ("table", "step"),
        [
            ([[2, 1], [1, 3]], 2),
            ([[3, 0, 1], [0, 0, 0], [1, 0, 2]], 2),  # three classes, the flat one unused
            ([[0, 0, 3], [0, 0, 0], [2, 2, 0]], 1),  # each series uses two, three between them
            ([[1, 1, 0], [0, 2, 1], [1, 0, 1]], 1),
            ([[3, 0, 1], [0, 1, 0], [1, 0, 1]], 1),
        ],
    )
    def test_the_step_is_that_of_every_order_of_the_predictions(
        self, table: list[list[int]], step: int
    ) -> None:
        """
        The values ``D`` takes over every order of the predicted classes differ by multiples
        of the step, and by the step itself somewhere. The step and the standard deviation do
        not change when the table is transposed or its classes relabelled.
        """
        m = len(table)
        actual, predicted = _arrays(table, tuple(float(k) for k in range(m)))
        values = sorted(
            {
                sum(a == p for a, p in zip(actual, order))
                for order in itertools.permutations(predicted)
            }
        )
        gaps = {b - a for a, b in itertools.pairwise(values)}
        relabelled = [[table[i][j] for j in reversed(range(m))] for i in reversed(range(m))]

        assert math.gcd(*gaps) == step == min(gaps)
        for other in (np.array(table).T, np.array(relabelled)):
            assert _correct_forecast_step(other) == step
            assert _correct_forecast_sd(other) == pytest.approx(
                _correct_forecast_sd(np.array(table)), rel=1e-15
            )

    @pytest.mark.parametrize(
        "counts",
        [
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.ones((2, 3), dtype=int),
            np.array([[5, -1], [2, 3]]),
            np.eye(2, dtype="timedelta64[D]"),
            np.array([[1]]),
            np.array([[0, 1], [0, 0]]),
        ],
        ids=["floats", "not square", "negative", "timedelta", "one period", "sum of 1"],
    )
    def test_the_standard_deviation_needs_a_table_of_two_periods(self, counts: np.ndarray) -> None:
        with pytest.raises(ValueError, match="counts must"):
            _correct_forecast_sd(counts)

    @given(m=st.integers(2, 5), data=st.data())
    @settings(max_examples=100, deadline=None)
    def test_the_default_statistic_is_the_standardized_count(
        self, m: int, data: st.DataObject
    ) -> None:
        counts = data.draw(st.lists(st.integers(0, 15), min_size=m * m, max_size=m * m))
        assume(sum(counts) >= 2)
        table = _square(counts)
        n = sum(counts)
        mean, variance = _permutation_moments(table)
        correct = sum(table[i][i] for i in range(m))

        statistic = _pt_general_statistic(np.array(table))[2]

        assert _correct_forecast_sd(np.array(table)) == pytest.approx(
            math.sqrt(variance), rel=1e-12, abs=0
        )
        if variance == 0:
            assert math.isnan(statistic)
        else:
            standardized = float(correct - mean) / math.sqrt(variance)
            assert statistic == pytest.approx(
                math.sqrt(n / (n - 1)) * standardized, rel=1e-11, abs=1e-12
            )


class TestCoarseTables:
    """
    Where the number of correct forecasts varies by less than one of its steps over the
    permutations (two periods where the series use two classes between them, else one), the
    normal p-value can be far from an exact one; the test warns. The threshold is a heuristic:
    above it a table can still be far from normal.
    """

    def test_a_sparse_table_warns_and_names_the_exact_test(self) -> None:
        """
        24 of 25 up forecasts right, with a single flat and a single down period: by default
        p = 0.033, against the exact 1/6 (only those two periods vary under permutation).
        """
        table = [[24, 3, 1], [1, 0, 0], [0, 0, 1]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        default, messages = _warnings_of(
            lambda: pt_test(actuals=actual, predictions=predicted, move_threshold=0.5)
        )
        observed, more = _warnings_of(
            lambda: pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method="observed",
            )
        )

        assert _exact_pvalue(table) == Fraction(1, 6)
        assert default.pvalue == pytest.approx(0.03304, abs=1e-5)
        assert observed.pvalue == pytest.approx(0.18736, abs=1e-5)
        for warned in (messages, more):
            assert len(warned) == 1
            assert warned[0].startswith(COARSE)
            assert "actual [28, 1, 1], predicted [25, 3, 2]" in warned[0]
            assert "moves in steps of 1" in warned[0]
            assert "its standard deviation, 0.83 periods, is below one step of 1" in warned[0]
            assert "at least 25 correct forecasts is an exact conditional p-value" in warned[0]

    def test_sparse_margins_mislead_the_observed_variance(self) -> None:
        """
        Margins 5/94/1 against 94/5/1: the table below is the most likely, with probability
        C(94, 6)/C(100, 6) = 0.683 that the 6 periods not flat are all forecast up. At the
        observed shares p = 0.038; by default p = 0.277; exactly 0.6907.
        """
        table = [[5, 0, 0], [88, 5, 1], [1, 0, 0]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        default, messages = _warnings_of(
            lambda: pt_test(actuals=actual, predictions=predicted, move_threshold=0.5)
        )
        observed, _ = _warnings_of(
            lambda: pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method="observed",
            )
        )

        assert math.comb(94, 6) / math.comb(100, 6) == pytest.approx(0.6830, abs=1e-4)
        assert float(_exact_pvalue(table)) == pytest.approx(0.6907, abs=1e-4)
        assert default.pvalue == pytest.approx(0.2766, abs=1e-4)
        assert observed.pvalue == pytest.approx(0.0378, abs=1e-4)
        assert [m[: len(COARSE)] for m in messages] == [COARSE]

    def test_two_classes_name_fishers_exact_test(self) -> None:
        """Fisher's one-sided test is the exact test of the 2-by-2 table: here 0.253."""
        table = [[25, 3], [1, 1]]

        result, messages = _warnings_of(lambda: by_keyword(pt_test, *_arrays(table, (1.0, -1.0))))

        _, fisher = stats.fisher_exact(table, alternative="greater")  # a tuple before SciPy 1.11
        assert fisher == pytest.approx(float(_exact_pvalue(table)), rel=1e-12)
        assert fisher == pytest.approx(0.2529, abs=1e-4)
        assert result.pvalue == pytest.approx(0.0541, abs=1e-4)
        assert len(messages) == 1
        assert "scipy.stats.fisher_exact([[25, 3], [1, 1]], alternative='greater')" in messages[0]
        assert "rows actual (up, down) and columns predicted (up, down)" in messages[0]

    @pytest.mark.parametrize(
        ("three", "pvalue"),
        [(False, 0.0443), (True, 0.0471)],
        ids=["two classes", "three, flat unused"],
    )
    def test_two_classes_warn_below_two_periods(self, three: bool, pvalue: float) -> None:
        """
        With two classes D moves in steps of 2: here its standard deviation is 1.377, above
        one period, and the normal p-value 0.044 against Fisher's 0.179 (0.047 with three
        classes, whose default is smaller by the factor sqrt(29/30)).
        """
        table = [[2, 0], [11, 17]]
        if three:
            values = _arrays([[2, 0, 0], [0, 0, 0], [11, 0, 17]], UP_FLAT_DOWN)
            result, messages = _warnings_of(
                lambda: by_keyword(pt_test, *values, move_threshold=0.5)
            )
        else:
            result, messages = _warnings_of(
                lambda: by_keyword(pt_test, *_arrays(table, (1.0, -1.0)))
            )

        _, fisher = stats.fisher_exact(table, alternative="greater")
        assert _correct_forecast_sd(np.array(table)) == pytest.approx(1.3772, abs=1e-4)
        assert fisher == pytest.approx(0.1793, abs=1e-4)
        assert result.pvalue == pytest.approx(pvalue, abs=1e-4)
        assert len(messages) == 1
        assert "moves in steps of 2" in messages[0]
        assert "1.37 periods, is below one step of 2" in messages[0]

    def test_the_standard_deviation_shown_is_never_rounded_up_to_the_step(self) -> None:
        """0.9978 periods would show as 1.00, which a reader would not take for below 2/2."""
        table = [[1, 0], [13, 16]]

        _, messages = _warnings_of(lambda: by_keyword(pt_test, *_arrays(table, (1.0, -1.0))))

        assert _correct_forecast_sd(np.array(table)) == pytest.approx(0.9978, abs=1e-4)
        assert "its standard deviation, 0.99 periods" in messages[0]

    def test_above_the_threshold_a_table_can_still_be_far_from_normal(self) -> None:
        """
        Two periods forecast flat and right, 28 periods down of which 10 forecast down:
        the standard deviation is 1.145, above one step, and no warning is given, yet the
        normal p-value 0.038 is a third of the exact 0.115 (#200).
        """
        table = [[1, 0, 0], [0, 1, 0], [9, 9, 10]]

        result, messages = _warnings_of(
            lambda: by_keyword(pt_test, *_arrays(table, UP_FLAT_DOWN), move_threshold=0.5)
        )

        assert messages == []
        assert _correct_forecast_sd(np.array(table)) == pytest.approx(1.1447, abs=1e-4)
        assert result.pvalue == pytest.approx(0.0378, abs=1e-4)
        assert float(_exact_pvalue(table)) == pytest.approx(0.1149, abs=1e-4)

    def test_ordinary_tables_do_not_warn(self) -> None:
        for table, classes in ((INSEE, UP_FLAT_DOWN), (CBI, (1.0, -1.0))):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                by_keyword(pt_test, *_arrays(table, classes), move_threshold=0.5)

    @given(counts=st.lists(st.integers(0, 6), min_size=4, max_size=4), bulk=st.integers(30, 60))
    @settings(max_examples=100, deadline=None)
    def test_two_classes_warn_exactly_below_one_step(self, counts: list[int], bulk: int) -> None:
        """
        One dominant direction in both series, so the threshold is crossed both ways: D moves
        in steps of 2, and the test warns where its variance is below 4.
        """
        table = [[bulk + counts[0], counts[1]], [counts[2], counts[3]]]
        mean, variance = _permutation_moments(table)
        assume(variance > 0)

        result, messages = _warnings_of(lambda: by_keyword(pt_test, *_arrays(table, (1.0, -1.0))))

        assert math.isfinite(result.statistic)
        assert any(m.startswith(COARSE) for m in messages) == (variance < 4)


class TestZeroVariance:
    """
    A variance of zero leaves the statistic undefined: nan, and a warning. By default that
    happens only where a class never changes, and the p-value is 1. At the observed shares it
    happens also on tables where both series change class and which can hold strong evidence;
    the p-value is nan too, and the warning gives the default's statistic and p-value.
    """

    @pytest.mark.parametrize("variance_method", METHODS)
    def test_a_class_that_never_changes(self, variance_method: VarianceMethod) -> None:
        rng = np.random.default_rng(0)
        actual = np.full(40, 2.0)
        predicted = rng.choice(UP_FLAT_DOWN, 40)

        with pytest.warns(UserWarning, match="never changes"):
            result = pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method=variance_method,
            )

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0
        assert result.n == 40

    def test_every_forecast_right_with_equal_class_frequencies(self) -> None:
        """
        At the observed shares ``g_ii = 1 - 2/3`` in every occupied cell, so the variance is
        exactly zero; a table one step away gives 19.785. The exact conditional p-value is
        ``(10!)**3 / 30!``, 1.8e-13. Under independence the variance is positive, and the
        statistic is ``sqrt(60) = 7.746``.
        """
        actual = np.tile(UP_FLAT_DOWN, 10)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            default = pt_test(actuals=actual, predictions=actual.copy(), move_threshold=0.5)
        with pytest.warns(UserWarning, match=r"zero.*gives statistic=7\.7460"):
            observed = pt_test(
                actuals=actual,
                predictions=actual.copy(),
                move_threshold=0.5,
                variance_method="observed",
            )
        one_error = actual.copy()
        one_error[-1] = 0.0
        near = pt_test(
            actuals=actual, predictions=one_error, move_threshold=0.5, variance_method="observed"
        )

        assert _exact_pvalue(_square(ALL_RIGHT)) == Fraction(
            math.factorial(10) ** 3, math.factorial(30)
        )
        assert default.statistic == pytest.approx(math.sqrt(60), rel=1e-12)
        assert default.pvalue < 1e-14
        assert observed.accuracy == 1.0
        assert math.isnan(observed.statistic)
        assert math.isnan(observed.pvalue)
        assert not observed.significant_at_05
        assert near.statistic == pytest.approx(19.785, abs=1e-3)

    def test_every_forecast_wrong_in_a_cycle_with_equal_class_frequencies(self) -> None:
        """Up forecast flat, flat forecast down, down forecast up: ``g = -2/3`` throughout."""
        actual, predicted = _arrays(_square(CYCLE), UP_FLAT_DOWN)

        with pytest.warns(UserWarning, match="variance is zero"):
            observed = pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method="observed",
            )
        default = pt_test(actuals=actual, predictions=predicted, move_threshold=0.5)

        assert math.isnan(observed.statistic)
        assert math.isnan(observed.pvalue)
        assert default.statistic == pytest.approx(_statistic(_square(CYCLE)), rel=1e-12)
        assert default.pvalue > 0.99

    def test_a_cycle_with_unequal_class_frequencies_has_a_variance(self) -> None:
        """15, 10 and 5 periods around the cycle: the gradients differ, so V > 0."""
        table = [[0, 15, 0], [0, 0, 10], [5, 0, 0]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            observed = pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method="observed",
            )

        assert observed.statistic == pytest.approx(_statistic(table, "observed"), rel=1e-12)
        assert observed.statistic == pytest.approx(-13.4722, abs=1e-4)

    def test_a_table_partly_right(self) -> None:
        """
        Up forecast right, flat and down swapped: ``g = -1/3`` in each occupied cell. The
        exact p-value is 0.020; the default gives 2.449, p = 0.0072.
        """
        table = _square(PARTLY_RIGHT)
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        with pytest.warns(UserWarning, match=r"gives statistic=2\.4495 and pvalue=0\.007153"):
            observed = pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method="observed",
            )
        default = pt_test(actuals=actual, predictions=predicted, move_threshold=0.5)

        assert math.isnan(observed.statistic)
        assert math.isnan(observed.pvalue)
        assert default.statistic == pytest.approx(math.sqrt(6), rel=1e-12)
        assert float(_exact_pvalue(table)) == pytest.approx(0.0202, abs=1e-4)

    def test_two_balanced_classes_all_forecast_right(self) -> None:
        """Two-class data in three-class mode: the default agrees with the two-class test."""
        actual = np.tile([1.0, -1.0], 15)

        two = pt_test(actuals=actual, predictions=actual.copy())
        default = pt_test(actuals=actual, predictions=actual.copy(), move_threshold=0.5)
        with pytest.warns(UserWarning, match="variance is zero"):
            observed = pt_test(
                actuals=actual,
                predictions=actual.copy(),
                move_threshold=0.5,
                variance_method="observed",
            )

        assert default.statistic == pytest.approx(two.statistic * math.sqrt(29 / 30), rel=1e-12)
        assert two.pvalue < 1e-7
        assert math.isnan(observed.statistic)

    def test_a_nan_pvalue_in_the_result(self) -> None:
        """The result keeps the nan: it is not significant, and prints and serializes as nan."""
        actual = np.tile(UP_FLAT_DOWN, 10)

        with pytest.warns(UserWarning, match=r"returning statistic=nan and pvalue=nan"):
            result = pt_test(
                actuals=actual,
                predictions=actual.copy(),
                move_threshold=0.5,
                variance_method="observed",
            )

        assert not result.significant_at_05
        assert "p=nan" in str(result)
        assert math.isnan(result.to_dict()["pvalue"])

    def test_the_default_quoted_is_flagged_when_coarse(self) -> None:
        """
        Up forecast right and flat forecast down, five periods each: zero at the observed
        shares, and the default's p-value, quoted in the warning, rests on a standard deviation
        of 0.83. Below the 30 periods ``pt_test`` needs, so the helper is called directly.
        """
        actual, predicted = _arrays([[5, 0, 0], [0, 0, 5], [0, 0, 0]], UP_FLAT_DOWN)

        result, messages = _warnings_of(
            lambda: _pt_three_classes(actual, predicted, 0.5, "observed")
        )

        assert math.isnan(result.pvalue)
        assert [m[:24] for m in messages] == [ZERO_VARIANCE, COARSE[:24]]
        assert "0.83 periods" in messages[1]

    @pytest.mark.parametrize("variance_method", METHODS)
    def test_every_forecast_right_with_unequal_class_frequencies(
        self, variance_method: VarianceMethod
    ) -> None:
        table = [[15, 0, 0], [0, 10, 0], [0, 0, 5]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method=variance_method,
            )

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
            by_keyword(pt_test, *self._data(), move_threshold=threshold)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "threshold",
        [
            math.nan,
            math.inf,
            -math.inf,
            10**400,
            pytest.param(10**5000, id="10**5000"),
            pytest.param(int(sys.float_info.max) + 1, id="max+1"),
            pytest.param(Fraction(int(sys.float_info.max)) + Fraction(1, 2), id="max+1/2"),
        ],
    )
    def test_not_finite_is_refused(self, threshold: float) -> None:
        """Also an integer or a fraction just above the largest float, which rounds down to it."""
        with pytest.raises(ValueError, match="move_threshold must be a finite number"):
            by_keyword(pt_test, *self._data(), move_threshold=threshold)

    def test_the_largest_float_is_accepted(self) -> None:
        """Every value is then flat: a class that never changes."""
        with pytest.warns(UserWarning, match="never changes"):
            result = by_keyword(pt_test, *self._data(), move_threshold=sys.float_info.max)

        assert math.isnan(result.statistic)

    @pytest.mark.parametrize(
        "threshold",
        [
            -0.1,
            -(10**400),
            pytest.param(-(10**5000), id="-10**5000"),
            Fraction(-1, 10**400),
            pytest.param(Fraction(-1, 10**5000), id="-1/10**5000"),
        ],
    )
    def test_negative_is_refused(self, threshold: object) -> None:
        """Also below the floats, and where the value rounds to -0.0."""
        with pytest.raises(ValueError, match="move_threshold must be non-negative"):
            by_keyword(pt_test, *self._data(), move_threshold=threshold)  # type: ignore[arg-type]

    def test_negative_zero_is_zero(self) -> None:
        """On values with exact zeros of both signs, which are flat under either."""
        table = [[8, 3, 2], [3, 9, 2], [2, 3, 8]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)
        zeros = actual == 0.0
        actual[zeros] = np.tile([0.0, -0.0], 7)[: int(np.sum(zeros))]

        negative = pt_test(actuals=actual, predictions=predicted, move_threshold=-0.0)
        positive = pt_test(actuals=actual, predictions=predicted, move_threshold=0.0)

        assert 0 < np.count_nonzero(np.signbit(actual[zeros])) < np.count_nonzero(zeros)
        assert negative == positive
        assert positive.statistic == pytest.approx(_statistic(table), rel=1e-12)  # all flat
        assert not np.signbit(checked_threshold(-0.0, "move_threshold"))

    def test_the_least_int64_is_refused_without_overflow(self) -> None:
        """Its absolute value does not exist in int64; nothing here takes it."""
        with np.errstate(all="raise"), warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="move_threshold must be non-negative"):
                by_keyword(pt_test, *self._data(), move_threshold=np.int64(-(2**63)))

    @pytest.mark.parametrize(
        "threshold",
        [np.timedelta64(1, "D"), np.timedelta64(0, "ns"), np.timedelta64("NaT")],
        ids=["one day", "zero", "NaT"],
    )
    def test_a_duration_is_refused(self, threshold: object) -> None:
        """NumPy registers timedelta64 as a signed integer, and so as a numbers.Real."""
        with pytest.raises(TypeError, match="move_threshold must be a real number"):
            by_keyword(pt_test, *self._data(), move_threshold=threshold)  # type: ignore[arg-type]

    def test_a_number_whose_float_is_nan_is_refused(self) -> None:
        """Its comparisons are those of 0.5; its conversion is not."""

        class Inconsistent(float):
            def __float__(self) -> float:
                return math.nan

        with pytest.raises(ValueError, match="disagrees with itself"):
            by_keyword(pt_test, *self._data(), move_threshold=Inconsistent(0.5))

    def test_a_number_beyond_the_floats_that_compares_below_them_is_refused(self) -> None:
        """Its conversion to float overflows, which is reported as the value beyond them."""

        class Inconsistent(Fraction):
            def __le__(self, other: object) -> bool:
                return True

        with pytest.raises(ValueError, match="beyond the largest float"):
            by_keyword(pt_test, *self._data(), move_threshold=Inconsistent(10**400))

    @pytest.mark.parametrize(
        ("threshold", "error"),
        [
            (np.int8(-128), "non-negative"),
            (np.float16(-0.5), "non-negative"),
            (np.longdouble("1e400"), "finite number"),  # finite where long double is wider
        ],
        ids=["int8 least", "float16 negative", "long double beyond the floats"],
    )
    def test_other_types_out_of_range_are_refused(self, threshold: object, error: str) -> None:
        with pytest.raises(ValueError, match=f"move_threshold must be (a )?{error}"):
            by_keyword(pt_test, *self._data(), move_threshold=threshold)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "threshold",
        [
            np.float16(0.5),
            np.float32(0.5),
            np.float64(0.5),
            np.longdouble(0.5),
            Fraction(1, 2),
            np.int64(0),
            np.uint8(1),
            np.uint64(1),
        ],
        ids=repr,
    )
    def test_other_real_numbers_are_accepted(self, threshold: object) -> None:
        reference = by_keyword(pt_test, *self._data(), move_threshold=float(threshold))  # type: ignore[arg-type]

        result = by_keyword(pt_test, *self._data(), move_threshold=threshold)  # type: ignore[arg-type]

        assert result.statistic == reference.statistic

    @pytest.mark.parametrize(("threshold", "error"), [(True, TypeError), (math.nan, ValueError)])
    def test_checked_before_the_sample_size(self, threshold: object, error: type) -> None:
        with pytest.raises(error, match="move_threshold"):
            pt_test(actuals=np.ones(5), predictions=np.ones(5), move_threshold=threshold)  # type: ignore[arg-type]

    def test_zero_makes_exact_zeros_the_flat_class(self) -> None:
        table = [[10, 2, 3], [1, 12, 2], [4, 1, 11]]
        actual, predicted = _arrays(table, UP_FLAT_DOWN)

        result = pt_test(actuals=actual, predictions=predicted, move_threshold=0)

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

        result = pt_test(actuals=actual, predictions=predicted, move_threshold=0.25)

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
            np.zeros((0, 0), dtype=int),
            np.ones((2, 2, 2), dtype=int),
            np.eye(3, dtype="timedelta64[ns]"),
            np.eye(3, dtype="timedelta64[D]"),
        ],
        ids=[
            "one-dimensional",
            "not square",
            "floats",
            "booleans",
            "negative",
            "empty",
            "zero by zero",
            "three-dimensional",
            "timedelta in ns",
            "timedelta in days",
        ],
    )
    def test_anything_but_a_table_of_counts_is_refused(self, counts: np.ndarray) -> None:
        with pytest.raises(ValueError, match="counts must be a square table"):
            _pt_general_statistic(counts)

    def test_a_masked_table_is_refused(self) -> None:
        """Whatever the hidden value, a masked cell is not a count."""
        for hidden in (0, 120):
            counts = np.ma.array([[10, hidden], [0, 10]], mask=[[False, True], [False, False]])
            with pytest.raises(ValueError, match="masked"):
                _pt_general_statistic(counts)

    def test_one_class_has_no_variance(self) -> None:
        assert math.isnan(_pt_general_statistic(np.array([[30]]))[2])

    @pytest.mark.parametrize(
        ("counts", "statistic"),
        [
            (np.diag(np.array([2**62, 2**62], dtype=np.int64)), math.sqrt(2**63)),
            (np.diag(np.array([2**63, 2**63], dtype=np.uint64)), 2.0**32),
        ],
        ids=["int64 total beyond its range", "uint64 total of 2**64"],
    )
    def test_totals_beyond_the_integer_type_are_exact(
        self, counts: np.ndarray, statistic: float
    ) -> None:
        """A NumPy sum of these wraps to a negative number or zero; the arithmetic is exact."""
        accuracy, expected, result = _pt_general_statistic(counts)

        assert (accuracy, expected) == (1.0, 0.5)
        assert result == pytest.approx(statistic, rel=1e-12)

    def test_an_unknown_variance_is_refused(self) -> None:
        with pytest.raises(ValueError, match="variance_method must be one of"):
            _pt_general_statistic(np.eye(3, dtype=int), "hac")

    def test_with_four_classes_disjoint_series_have_no_variance_under_independence(self) -> None:
        """
        Actual values in classes 0 and 1, predicted ones in 2 and 3: every occupied cell
        has the gradient 0. With three classes this cannot happen while both series vary.
        """
        table = np.array([[0, 0, 5, 5], [0, 0, 5, 5], [0, 0, 0, 0], [0, 0, 0, 0]])

        accuracy, expected, statistic = _pt_general_statistic(table)

        assert (accuracy, expected) == (0.0, 0.0)
        assert math.isnan(statistic)

    @staticmethod
    def _check(table: list[list[int]], variance_method: VarianceMethod) -> None:
        s_n, variance, n = _section_2(table, variance_method)

        accuracy, expected, statistic = _pt_general_statistic(np.array(table), variance_method)

        rows, columns = _margins(table)
        assert accuracy == pytest.approx(sum(table[i][i] for i in range(len(table))) / n)
        assert expected == pytest.approx(sum(r * c for r, c in zip(rows, columns)) / n**2)
        if variance == 0:
            assert math.isnan(statistic)
        else:
            assert statistic == pytest.approx(float(s_n) * math.sqrt(n / variance), rel=1e-12)

    @pytest.mark.parametrize("variance_method", METHODS)
    @given(m=st.integers(2, 5), data=st.data())
    @settings(max_examples=60, deadline=None)
    def test_any_size_of_table_matches_exact_arithmetic(
        self, variance_method: VarianceMethod, m: int, data: st.DataObject
    ) -> None:
        counts = data.draw(st.lists(st.integers(0, 12), min_size=m * m, max_size=m * m))
        assume(sum(counts) > 0)

        self._check(_square(counts), variance_method)

    @pytest.mark.parametrize("variance_method", METHODS)
    @pytest.mark.parametrize(
        "counts",
        [ONE_ACTUAL_CLASS, ALL_RIGHT, CYCLE, PARTLY_RIGHT, TWO_EACH],
        ids=["one actual class", "all right", "cycle", "partly right", "two classes each"],
    )
    def test_tables_without_a_variance_match_exact_arithmetic(
        self, variance_method: VarianceMethod, counts: list[int]
    ) -> None:
        """Random tables seldom have a zero variance; these have, by default or observed."""
        self._check(_square(counts), variance_method)


class TestVarianceMethod:
    """The option names a variance of the three-class statistic, and the result records it."""

    def test_an_unknown_method_is_refused(self) -> None:
        actual = np.tile(UP_FLAT_DOWN, 10)
        with pytest.raises(ValueError, match="variance_method must be one of"):
            pt_test(actuals=actual, predictions=actual, move_threshold=0.5, variance_method="hac")  # type: ignore[arg-type]

    def test_an_unknown_method_is_refused_with_two_classes(self) -> None:
        actual = np.tile([1.0, -1.0], 20)
        with pytest.raises(ValueError, match="variance_method must be one of"):
            pt_test(actuals=actual, predictions=actual, variance_method="hac")  # type: ignore[arg-type]

    def test_an_unknown_method_is_refused_before_the_sample_size(self) -> None:
        with pytest.raises(ValueError, match="variance_method must be one of"):
            pt_test(actuals=np.ones(5), predictions=np.ones(5), variance_method="hac")  # type: ignore[arg-type]

    def test_observed_needs_three_classes(self) -> None:
        actual = np.tile([1.0, -1.0], 20)
        with pytest.raises(ValueError, match="applies to three classes"):
            pt_test(actuals=actual, predictions=actual, variance_method="observed")

    def test_independence_with_two_classes_is_the_default(self) -> None:
        actual, predicted = _arrays(CBI, (1.0, -1.0))

        explicit = pt_test(actuals=actual, predictions=predicted, variance_method="independence")

        assert explicit == pt_test(actuals=actual, predictions=predicted)
        assert explicit.variance_method == "independence"

    @pytest.mark.parametrize("variance_method", METHODS)
    def test_the_result_records_the_method(self, variance_method: VarianceMethod) -> None:
        result = by_keyword(
            pt_test,
            *_arrays(INSEE, UP_FLAT_DOWN),
            move_threshold=0.5,
            variance_method=variance_method,
        )

        assert result.variance_method == variance_method
        assert result.to_dict()["variance_method"] == variance_method
        assert PTTestResult.SCHEMA_VERSION == 2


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
            pt_test(actuals=actual, predictions=predicted)

    def test_all_zero_actuals_are_refused(self) -> None:
        """Until 2.6.0 this warned and returned nan."""
        with pytest.raises(ValueError, match="both non-zero, got 0 of 40"):
            pt_test(actuals=np.zeros(40), predictions=np.ones(40))

    def test_zero_predictions_are_left_out(self) -> None:
        """
        #196: a zero prediction counted as wrong in P_hat but as "not up" in P*. Release
        2.5.0 gave accuracy 0.5 against 0.5 expected here, where independence implies 0.25.
        """
        actual = np.tile([1.0, -1.0], 15)
        predicted = np.tile([1.0, 0.0], 15)

        with pytest.raises(ValueError, match="got 15 of 30"):
            pt_test(actuals=actual, predictions=predicted)

    @pytest.mark.parametrize(
        ("actual_zeros", "predicted_zeros"),
        [(slice(0, None, 6), slice(0, None, 6)), (slice(1, None, 6), slice(4, None, 6))],
        ids=["at the same periods", "at different periods"],
    )
    def test_the_statistic_is_that_of_the_periods_kept(
        self, actual_zeros: slice, predicted_zeros: slice
    ) -> None:
        rng = np.random.default_rng(6)
        actual = rng.normal(size=60)
        predicted = actual + rng.normal(size=60)
        actual[actual_zeros] = 0.0
        predicted[predicted_zeros] = 0.0
        kept = (actual != 0.0) & (predicted != 0.0)

        with pytest.warns(UserWarning, match=f"left out {60 - kept.sum()} of 60 periods"):
            result = pt_test(actuals=actual, predictions=predicted)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reference = pt_test(actuals=actual[kept], predictions=predicted[kept])

        assert result.n == kept.sum()
        assert result.statistic == reference.statistic
        assert result.pvalue == reference.pvalue
        assert result.accuracy == reference.accuracy
        assert result.expected == reference.expected

    def test_twenty_nine_periods_are_too_few_and_thirty_enough(self) -> None:
        rng = np.random.default_rng(3)
        nonzero = rng.normal(size=30)
        predicted = rng.normal(size=31)

        with pytest.raises(ValueError, match="got 29 of 31"):
            pt_test(actuals=np.concatenate([[0.0, 0.0], nonzero[:29]]), predictions=predicted)
        with pytest.warns(UserWarning, match="left out 1 of 31"):
            result = pt_test(actuals=np.concatenate([[0.0], nonzero]), predictions=predicted)

        assert result.n == 30

    def test_a_zero_in_each_series_counts_twice(self) -> None:
        """31 periods, 30 non-zero in each series, but only 29 in both."""
        rng = np.random.default_rng(7)
        actual = rng.normal(size=31)
        predicted = rng.normal(size=31)
        actual[0] = 0.0
        predicted[1] = 0.0

        with pytest.raises(ValueError, match="got 29 of 31"):
            pt_test(actuals=actual, predictions=predicted)

    def test_three_classes_keep_every_observation(self) -> None:
        rng = np.random.default_rng(4)
        actual = np.concatenate([np.zeros(25), rng.normal(size=5)])
        predicted = rng.normal(size=30)

        result = pt_test(actuals=actual, predictions=predicted, move_threshold=0.0)

        assert result.n == 30
        assert result.n_classes == 3


Draw = Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]]


class TestSize:
    """Under independence the test rejects at about its nominal level (4,000 draws)."""

    @staticmethod
    def _rate(draw: Draw, test: Callable[[np.ndarray, np.ndarray], PTTestResult]) -> float:
        """The share of draws rejected at 5%; a zero variance gives a p-value of 1."""
        rng = np.random.default_rng(20261223)
        draws = 4000
        rejected = 0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for message in (ZERO_VARIANCE, COARSE, LEFT_OUT):
                warnings.filterwarnings("ignore", message=message, category=UserWarning)
            for _ in range(draws):
                rejected += by_keyword(test, *draw(rng)).pvalue < 0.05
        return rejected / draws

    @pytest.mark.parametrize("variance_method", METHODS)
    @pytest.mark.parametrize(
        ("shares_actual", "shares_predicted"),
        [
            ((1 / 3, 1 / 3, 1 / 3),) * 2,
            ((0.2, 0.6, 0.2),) * 2,
            ((0.7, 0.2, 0.1), (0.1, 0.2, 0.7)),
        ],
        ids=["balanced", "flat-heavy", "opposed"],
    )
    def test_three_classes_at_five_percent(
        self,
        shares_actual: tuple[float, float, float],
        shares_predicted: tuple[float, float, float],
        variance_method: VarianceMethod,
    ) -> None:
        def draw(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            return (
                rng.choice(UP_FLAT_DOWN, 100, p=shares_actual),
                rng.choice(UP_FLAT_DOWN, 100, p=shares_predicted),
            )

        def test(actual: np.ndarray, predicted: np.ndarray) -> PTTestResult:
            return pt_test(
                actuals=actual,
                predictions=predicted,
                move_threshold=0.5,
                variance_method=variance_method,
            )

        assert 0.035 <= self._rate(draw, test) <= 0.07

    def test_two_classes_with_zero_predictions_at_five_percent(self) -> None:
        """#196: with 30% zero predictions 2.5.0 rejected in none of 20,000 samples."""

        def draw(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            actual = rng.choice([1.0, -1.0], 200)
            return actual, rng.choice(UP_FLAT_DOWN, 200, p=(0.35, 0.30, 0.35))

        assert 0.035 <= self._rate(draw, pt_test) <= 0.065
