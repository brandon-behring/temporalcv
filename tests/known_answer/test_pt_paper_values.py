"""
Known-answer tests for the two-class Pesaran-Timmermann test.

Reference: Pesaran, M.H. & Timmermann, A. (1992). A simple nonparametric test of
predictive performance. Journal of Business & Economic Statistics, 10(4), 461-465.

With P_y and P_x the shares of positive actuals and predictions, n the sample size and
P_hat the share of correct directions, the paper defines

    P*        = P_y P_x + (1 - P_y)(1 - P_x)
    V(P_hat)  = P* (1 - P*) / n
    V(P*_hat) = (2 P_y - 1)^2 P_x (1 - P_x) / n + (2 P_x - 1)^2 P_y (1 - P_y) / n
                + 4 P_y P_x (1 - P_y)(1 - P_x) / n^2
    S_n       = (P_hat - P*) / sqrt(V(P_hat) - V(P*_hat))

V(P*_hat) is subtracted, because P* is estimated from the same sample. Every test here
calls ``pt_test``. The expected values come from this formula worked by hand, from
``statsmodels.stats.diagnostic.pesaran_timmermann``, and from the test's size under
the null.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from temporalcv.statistical_tests import pt_test
from tests._keyword_calls import by_keyword


def _from_table(pp: int, pn: int, np_: int, nn: int) -> tuple[np.ndarray, np.ndarray]:
    """Actual and predicted signs with the given 2 x 2 counts (actual sign, predicted sign)."""
    actual = np.concatenate([np.ones(pp + pn), -np.ones(np_ + nn)])
    predicted = np.concatenate([np.ones(pp), -np.ones(pn), np.ones(np_), -np.ones(nn)])
    return actual, predicted


def _pt_1992(pp: int, pn: int, np_: int, nn: int) -> tuple[float, float]:
    """(P*, S_n) from the formulas of Pesaran and Timmermann (1992), written out."""
    n = pp + pn + np_ + nn
    p_y = (pp + pn) / n
    p_x = (pp + np_) / n
    p_hat = (pp + nn) / n
    p_star = p_y * p_x + (1 - p_y) * (1 - p_x)
    v_hat = p_star * (1 - p_star) / n
    v_star = (
        (2 * p_y - 1) ** 2 * p_x * (1 - p_x) / n
        + (2 * p_x - 1) ** 2 * p_y * (1 - p_y) / n
        + 4 * p_y * p_x * (1 - p_y) * (1 - p_x) / n**2
    )
    return p_star, (p_hat - p_star) / math.sqrt(v_hat - v_star)


class TestHandComputedValues:
    """The statistic for 2 x 2 tables whose value can be worked by hand."""

    def test_balanced_table(self) -> None:
        """
        n = 200, counts 65 / 35 / 35 / 65, so P_y = P_x = 0.5 and P_hat = 0.65.

        P* = 0.5. V(P_hat) = 0.25 / 200 = 0.00125. The first two terms of V(P*_hat) vanish
        and the third is 4 * 0.0625 / 200^2 = 6.25e-6. S_n = 0.15 / sqrt(0.00124375).
        """
        result = by_keyword(pt_test, *_from_table(65, 35, 35, 65))

        assert result.n == 200
        assert_allclose(result.accuracy, 0.65, rtol=1e-12)
        assert_allclose(result.expected, 0.5, rtol=1e-12)
        assert_allclose(result.statistic, 0.15 / math.sqrt(0.00124375), rtol=1e-12)
        assert_allclose(result.statistic, 4.253291, rtol=1e-6)
        assert_allclose(result.pvalue, stats.norm.sf(result.statistic), rtol=1e-12)

    def test_unbalanced_table(self) -> None:
        """
        n = 100, counts 48 / 22 / 12 / 18: P_y = 0.7, P_x = 0.6, P_hat = 0.66.

        P* = 0.42 + 0.12 = 0.54. V(P_hat) = 0.54 * 0.46 / 100 = 0.002484.
        V(P*_hat) = 0.16 * 0.24 / 100 + 0.04 * 0.21 / 100 + 4 * 0.0504 / 100^2
                  = 0.000384 + 0.000084 + 0.00002016 = 0.00048816.
        S_n = 0.12 / sqrt(0.002484 - 0.00048816) = 0.12 / sqrt(0.00199584).
        """
        result = by_keyword(pt_test, *_from_table(48, 22, 12, 18))

        assert_allclose(result.expected, 0.54, rtol=1e-12)
        assert_allclose(result.statistic, 0.12 / math.sqrt(0.00199584), rtol=1e-10)
        assert_allclose(result.statistic, 2.686077, rtol=1e-6)

    @pytest.mark.parametrize(
        "table",
        [(30, 20, 20, 30), (55, 5, 25, 15), (10, 40, 15, 35), (400, 300, 250, 350)],
    )
    def test_matches_formula(self, table: tuple[int, int, int, int]) -> None:
        """The statistic equals the paper's formula for assorted tables."""
        p_star, s_n = _pt_1992(*table)
        result = by_keyword(pt_test, *_from_table(*table))

        assert_allclose(result.expected, p_star, rtol=1e-12)
        assert_allclose(result.statistic, s_n, rtol=1e-10)

    def test_variance_is_subtracted(self) -> None:
        """
        Adding V(P*_hat), as the code did until 2.4.1, gives 2.1213 on the balanced table.

        The statistic must be the larger 4.2533: with balanced signs the two variances are
        almost equal, so their sum is about twice V(P_hat).
        """
        result = by_keyword(pt_test, *_from_table(65, 35, 35, 65))

        assert result.statistic > 4.0


class TestStatsmodelsParity:
    """Agreement with statsmodels, which drops the n^-2 term of V(P*_hat)."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    @pytest.mark.parametrize("n", [60, 250, 1000])
    def test_statistic_within_order_n_squared(self, seed: int, n: int) -> None:
        diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")
        if not hasattr(diagnostic, "pesaran_timmermann"):
            pytest.skip("statsmodels.stats.diagnostic.pesaran_timmermann needs statsmodels 0.15")

        rng = np.random.default_rng(seed)
        actual = 0.3 + rng.standard_normal(n)
        predicted = 0.3 * actual + rng.standard_normal(n)

        ours = pt_test(actuals=actual, predictions=predicted)
        theirs = diagnostic.pesaran_timmermann(actual, predicted)

        # Dropping the term 4 P_y P_x (1-P_y)(1-P_x) / n^2 changes the variance by a
        # relative amount of order 1/n, and the statistic by half of that.
        assert_allclose(ours.statistic, float(theirs.statistic), rtol=2.0 / n)
        assert abs(ours.statistic) >= abs(float(theirs.statistic))


def _rejection_rate(mu: float, beta: float, n: int, reps: int, seed: int) -> float:
    """Share of p-values at or below 0.05 when predicted = mu + beta * (actual - mu) + noise."""
    rng = np.random.default_rng(seed)
    rejections = 0
    for _ in range(reps):
        actual = mu + rng.standard_normal(n)
        predicted = mu + beta * (actual - mu) + rng.standard_normal(n)
        rejections += pt_test(actuals=actual, predictions=predicted).pvalue <= 0.05
    return rejections / reps


class TestSizeAndPower:
    """
    Rejection rates at the 5% level, n = 100 (design of the audit of 2026-12-08, STAT-02).

    With 2,000 replications the standard error at 0.05 is 0.0049. Until 2.4.1 the size
    was 0.011 with balanced signs and 0.002 with skewed signs.
    """

    def test_size_with_balanced_signs(self) -> None:
        rate = _rejection_rate(mu=0.0, beta=0.0, n=100, reps=2000, seed=20261221)

        assert 0.035 <= rate <= 0.065, f"size {rate:.4f} is not near 0.05"

    def test_size_with_skewed_signs(self) -> None:
        rate = _rejection_rate(mu=0.8, beta=0.0, n=100, reps=2000, seed=20261222)

        assert 0.035 <= rate <= 0.080, f"size {rate:.4f} is not near 0.05"

    def test_power_against_directional_skill(self) -> None:
        """Power was 0.22 until 2.4.1; the paper's statistic gives about 0.47."""
        rate = _rejection_rate(mu=0.0, beta=0.25, n=100, reps=1000, seed=20261223)

        assert rate > 0.38, f"power {rate:.3f} is too low"


class TestBehaviour:
    """Direction of the test and degenerate inputs."""

    def test_perfect_predictions_highly_significant(self) -> None:
        rng = np.random.default_rng(42)
        actual = rng.choice([-1.0, 1.0], size=100)

        result = pt_test(actuals=actual, predictions=actual.copy())

        assert result.accuracy == 1.0
        assert result.pvalue < 1e-10

    def test_small_pvalue_is_not_rounded_to_zero(self) -> None:
        """The p-value comes from the survival function, so a tiny tail is not 0."""
        rng = np.random.default_rng(7)
        actual = rng.choice([-1.0, 1.0], size=400)

        result = pt_test(actuals=actual, predictions=actual.copy())

        assert result.statistic > 15
        assert 0.0 < result.pvalue < 1e-50

    def test_opposite_predictions_not_significant(self) -> None:
        """The test is one-sided: accuracy below P* gives a p-value near 1."""
        rng = np.random.default_rng(42)
        actual = rng.choice([-1.0, 1.0], size=100)

        result = pt_test(actuals=actual, predictions=-actual)

        assert result.accuracy == 0.0
        assert result.pvalue > 0.99

    def test_minimum_sample_size(self) -> None:
        rng = np.random.default_rng(42)
        actual = rng.choice([-1.0, 1.0], size=30)
        predicted = rng.choice([-1.0, 1.0], size=30)

        assert pt_test(actuals=actual, predictions=predicted).n == 30
        with pytest.raises(ValueError, match="Insufficient samples"):
            pt_test(actuals=actual[:29], predictions=predicted[:29])

    @pytest.mark.parametrize("constant", ["predicted", "actual", "both"])
    def test_constant_direction_carries_no_evidence(self, constant: str) -> None:
        """
        If a direction never changes, V(P_hat) - V(P*_hat) is zero: warn, p-value 1.

        Until 2.4.1 a constant prediction returned p = 0.5 without a warning.
        """
        rng = np.random.default_rng(3)
        actual = np.ones(50) if constant in ("actual", "both") else rng.standard_normal(50)
        predicted = np.ones(50) if constant in ("predicted", "both") else rng.standard_normal(50)

        with pytest.warns(UserWarning, match="variance is non-positive"):
            result = pt_test(actuals=actual, predictions=predicted)

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0

    def test_constant_direction_is_caught_whatever_the_rounding(self) -> None:
        """
        The zero variance is decided from the marginals, not from a difference of floats.

        V(P_hat) - V(P*_hat) is exactly zero when a direction is constant, but in floating
        point it came out as a small positive number in about 8% of samples, which gave a
        statistic near 0 and p near 0.5 with no warning.
        """
        misses = 0
        for seed in range(300):
            rng = np.random.default_rng(seed)
            n = int(rng.integers(30, 400))
            varying = rng.standard_normal(n) + rng.uniform(-1, 1)
            for constant in (-1.0, 1.0):
                for actual, predicted in (
                    (varying, np.full(n, constant)),
                    (np.full(n, constant), varying),
                ):
                    with pytest.warns(UserWarning, match="variance is non-positive"):
                        result = pt_test(actuals=actual, predictions=predicted)
                    misses += not (math.isnan(result.statistic) and result.pvalue == 1.0)

        assert misses == 0

    def test_zeros_excluded_in_two_class_mode(self) -> None:
        actual = np.array([1.0, -1.0, 0.0, 1.0, -1.0, 0.0] * 10)
        predicted = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0] * 10)

        assert pt_test(actuals=actual, predictions=predicted).n == 40
