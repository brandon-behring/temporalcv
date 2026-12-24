"""
Known-answer tests for the self-normalized Diebold-Mariano and Clark-West tests.

The self-normalized statistic is

    t = sqrt(n) * mean(d) / sqrt(V),   V = n^-2 * sum_k S_k^2,   S_k = sum_{t<=k} (d_t - mean(d)),

and its limit under the null is W(1) / sqrt(int_0^1 B(r)^2 dr), with W a Brownian
motion and B its bridge (Lobato 2001; Shao 2010).

References
----------
- Lobato, I.N. (2001). Testing that a dependent process is uncorrelated. JASA, 96(455),
  1066-1076. Table 1 gives 28.31, 45.40 and 99.76 as the 90%, 95% and 99% points of the
  squared statistic.
- Shao, X. (2010). A self-normalized approach to confidence interval construction in
  time series. JRSSB, 72(3), 343-366.
- One-sided values: docs/audits/2026-12-08/evidence/resolve/r3_sn_critical_values.py
  (400,000 paths of 2,000 steps).
- Points below 1%: ``_simulate_limit(4_000_000, 2_000, seed=20261221)`` in this file, whose
  two-sided 0.5%, 0.2% and 0.1% points are 11.42, 13.25 and 14.62.

Every test calls the library. Until 2.4.1 the statistic lacked the factor sqrt(n) and the
table held 1.82 / 2.22 / 3.24, so the test rejected 0% of the time under the null.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from temporalcv.statistical_tests import (
    _SN_CRITICAL_VALUES,
    _SN_FAR_TAIL,
    _SN_TAIL_POINTS,
    _sn_pvalue,
    compute_self_normalized_variance,
    cw_test,
    dm_test,
)

LOBATO_SQUARED = {0.10: 28.31, 0.05: 45.40, 0.01: 99.76}
ONE_SIDED_SIMULATED = {0.10: 3.876, 0.05: 5.331, 0.01: 8.572}


def _simulate_limit(paths: int, steps: int, seed: int) -> np.ndarray:
    """Draws of sqrt(n) * mean / sqrt(V) for Gaussian white noise of length ``steps``."""
    rng = np.random.default_rng(seed)
    out = np.empty(paths)
    chunk = 5000
    for start in range(0, paths, chunk):
        z = rng.standard_normal((chunk, steps))
        mean = z.mean(axis=1, keepdims=True)
        partial = np.cumsum(z - mean, axis=1)
        v = (partial**2).sum(axis=1) / steps**2
        out[start : start + chunk] = math.sqrt(steps) * mean[:, 0] / np.sqrt(v)
    return out


class TestCriticalValueTable:
    """The table the library ships."""

    @pytest.mark.parametrize("alpha", [0.10, 0.05, 0.01])
    def test_two_sided_values_are_lobato(self, alpha: float) -> None:
        """Two-sided values are the square roots of Lobato's Table 1: 5.321, 6.738, 9.988."""
        expected = math.sqrt(LOBATO_SQUARED[alpha])

        assert_allclose(_SN_CRITICAL_VALUES[("two-sided", alpha)], expected, atol=5e-4)

    @pytest.mark.parametrize("alpha", [0.10, 0.05, 0.01])
    def test_one_sided_values_are_the_recorded_simulation(self, alpha: float) -> None:
        assert _SN_CRITICAL_VALUES[("one-sided", alpha)] == ONE_SIDED_SIMULATED[alpha]

    def test_one_sided_five_percent_is_two_sided_ten_percent(self) -> None:
        """The limit is symmetric: the two differ only by simulation error (0.03)."""
        one_sided = _SN_CRITICAL_VALUES[("one-sided", 0.05)]
        two_sided = _SN_CRITICAL_VALUES[("two-sided", 0.10)]

        assert abs(one_sided - two_sided) < 0.03

    def test_table_matches_an_independent_simulation(self) -> None:
        """40,000 paths of 500 steps reproduce every tabulated value within 4%."""
        draws = _simulate_limit(paths=40_000, steps=500, seed=20261221)

        for alpha in (0.10, 0.05, 0.01):
            assert_allclose(
                np.quantile(np.abs(draws), 1 - alpha),
                _SN_CRITICAL_VALUES[("two-sided", alpha)],
                rtol=0.04,
            )
            assert_allclose(
                np.quantile(draws, 1 - alpha),
                _SN_CRITICAL_VALUES[("one-sided", alpha)],
                rtol=0.04,
            )

    def test_points_below_one_percent_match_an_independent_simulation(self) -> None:
        """200,000 paths of 500 steps reproduce 11.42, 13.25 and 14.62 within 4%."""
        draws = np.abs(_simulate_limit(paths=200_000, steps=500, seed=20261222))

        assert _SN_FAR_TAIL == {0.005: 11.42, 0.002: 13.25, 0.001: 14.62}
        for alpha, value in _SN_FAR_TAIL.items():
            assert_allclose(np.quantile(draws, 1 - alpha), value, rtol=0.04)

    @pytest.mark.parametrize("sided", ["two-sided", "one-sided"])
    def test_tail_points_are_ordered(self, sided: str) -> None:
        """Statistics strictly increase and levels strictly decrease, from 0 to the last point."""
        statistics, levels = _SN_TAIL_POINTS[sided]

        assert statistics[0] == 0.0
        assert levels[0] == (1.0 if sided == "two-sided" else 0.5)
        assert np.all(np.diff(statistics) > 0)
        assert np.all(np.diff(levels) < 0)
        assert len(statistics) == 9

    def test_values_are_far_above_the_normal_ones(self) -> None:
        """The denominator is random, so the tails are much heavier than the normal's 1.96."""
        assert _SN_CRITICAL_VALUES[("two-sided", 0.05)] > 3 * 1.96


class TestStatistic:
    """The statistic carries the factor sqrt(n)."""

    def test_dm_statistic_formula(self) -> None:
        rng = np.random.default_rng(1)
        e1, e2 = rng.normal(0, 1.2, 150), rng.normal(0, 1.0, 150)
        d = e1**2 - e2**2

        result = dm_test(errors_1=e1, errors_2=e2, variance_method="self_normalized")

        expected = math.sqrt(150) * d.mean() / math.sqrt(compute_self_normalized_variance(d))
        assert_allclose(result.statistic, expected, rtol=1e-12)
        assert result.harvey_adjusted is False
        assert result.variance_method == "self_normalized"

    def test_cw_statistic_formula(self) -> None:
        rng = np.random.default_rng(2)
        n = 120
        y, x = rng.standard_normal(n), rng.standard_normal(n)
        pred_u, pred_r = 0.2 * x, np.zeros(n)
        d = (y - pred_u) ** 2 - (y - pred_r) ** 2 - (pred_r - pred_u) ** 2

        result = cw_test(
            errors_unrestricted=y - pred_u,
            errors_restricted=y - pred_r,
            predictions_unrestricted=pred_u,
            predictions_restricted=pred_r,
            variance_method="self_normalized",
        )

        expected = math.sqrt(n) * d.mean() / math.sqrt(compute_self_normalized_variance(d))
        assert_allclose(result.statistic, expected, rtol=1e-12)

    def test_cw_has_no_harvey_adjustment(self) -> None:
        """The Harvey factor corrects a HAC variance; it is not applied here, at any horizon."""
        rng = np.random.default_rng(3)
        n = 120
        y, x = rng.standard_normal(n), rng.standard_normal(n)
        pred_u, pred_r = 0.2 * x, np.zeros(n)
        d = (y - pred_u) ** 2 - (y - pred_r) ** 2 - (pred_r - pred_u) ** 2

        result = cw_test(
            errors_unrestricted=y - pred_u,
            errors_restricted=y - pred_r,
            predictions_unrestricted=pred_u,
            predictions_restricted=pred_r,
            horizon=3,
            variance_method="self_normalized",
        )

        expected = math.sqrt(n) * d.mean() / math.sqrt(compute_self_normalized_variance(d))
        assert_allclose(result.statistic, expected, rtol=1e-12)
        assert result.harvey_adjusted is False

    @pytest.mark.parametrize("scale", [1e-3, 1e3])
    def test_statistic_has_no_units(self, scale: float) -> None:
        rng = np.random.default_rng(4)
        e1, e2 = rng.normal(0, 1.2, 100), rng.normal(0, 1.0, 100)

        base = dm_test(errors_1=e1, errors_2=e2, variance_method="self_normalized")
        scaled = dm_test(
            errors_1=scale * e1, errors_2=scale * e2, variance_method="self_normalized"
        )

        assert_allclose(scaled.statistic, base.statistic, rtol=1e-9)
        assert scaled.pvalue == pytest.approx(base.pvalue, rel=1e-9)

    def test_statistic_grows_with_n_under_the_alternative(self) -> None:
        """
        The median |statistic| grows like sqrt(n) when the models differ.

        Without the factor sqrt(n) it stayed constant, so the test had no power.
        """
        rng = np.random.default_rng(5)

        def median_abs(n: int) -> float:
            return float(
                np.median(
                    [
                        abs(
                            dm_test(
                                errors_1=1.5 * rng.standard_normal(n),
                                errors_2=rng.standard_normal(n),
                                variance_method="self_normalized",
                            ).statistic
                        )
                        for _ in range(300)
                    ]
                )
            )

        ratio = median_abs(1600) / median_abs(100)
        assert 3.0 < ratio < 5.0, f"expected about 4 (sqrt of 16), got {ratio:.2f}"


class TestPValue:
    """The interpolated p-value is exact at the tabulated levels."""

    @pytest.mark.parametrize("alpha", [0.10, 0.05, 0.01])
    def test_exact_at_two_sided_critical_values(self, alpha: float) -> None:
        cv = _SN_CRITICAL_VALUES[("two-sided", alpha)]

        assert _sn_pvalue(cv, "two-sided") == pytest.approx(alpha, abs=1e-12)
        assert _sn_pvalue(-cv, "two-sided") == pytest.approx(alpha, abs=1e-12)

    @pytest.mark.parametrize("alpha", [0.10, 0.05, 0.01])
    def test_exact_at_one_sided_critical_values(self, alpha: float) -> None:
        cv = _SN_CRITICAL_VALUES[("one-sided", alpha)]

        assert _sn_pvalue(cv, "greater") == pytest.approx(alpha, abs=1e-12)
        assert _sn_pvalue(-cv, "less") == pytest.approx(alpha, abs=1e-12)

    def test_zero_statistic(self) -> None:
        assert _sn_pvalue(0.0, "two-sided") == 1.0
        assert _sn_pvalue(0.0, "greater") == 0.5
        assert _sn_pvalue(0.0, "less") == 0.5

    def test_opposite_sign_is_the_complement(self) -> None:
        """A one-sided p-value for a statistic of the wrong sign is 1 minus the tail."""
        cv = _SN_CRITICAL_VALUES[("one-sided", 0.10)]

        assert _sn_pvalue(-cv, "greater") == pytest.approx(0.90, abs=1e-12)
        assert _sn_pvalue(cv, "less") == pytest.approx(0.90, abs=1e-12)

    @pytest.mark.parametrize("alternative", ["two-sided", "greater"])
    def test_monotone_in_the_statistic(self, alternative: str) -> None:
        grid = np.linspace(-20.0, 20.0, 801)
        pvalues = np.array([_sn_pvalue(float(s), alternative) for s in grid])

        if alternative == "two-sided":
            assert np.all(np.diff(pvalues[grid >= 0]) <= 1e-15)
        else:
            assert np.all(np.diff(pvalues) <= 1e-15)
        assert pvalues.min() >= 0.0005
        assert pvalues.max() <= 1.0

    def test_table_ends_at_a_two_sided_level_of_one_in_a_thousand(self) -> None:
        """Beyond the last point the p-value stays at that point's level."""
        assert _sn_pvalue(50.0, "two-sided") == 0.001
        assert _sn_pvalue(50.0, "greater") == 0.0005
        assert _sn_pvalue(-50.0, "greater") == 0.9995

    def test_one_sided_is_half_of_two_sided(self) -> None:
        """
        The limit is symmetric, so both alternatives read one tail.

        The interpolations were separate: at 3.876 the one-sided p-value was 0.10 and the
        two-sided one 0.344. The exception is the band 5.321-5.331, where the two tables
        record one quantile to different accuracy.
        """
        grid = np.linspace(0.0, 20.0, 2001)
        grid = grid[(grid < 3.876) | (grid > 6.738)]

        for statistic in grid:
            two_sided = _sn_pvalue(float(statistic), "two-sided")
            assert _sn_pvalue(float(statistic), "greater") == pytest.approx(
                two_sided / 2, rel=1e-12
            )
            assert _sn_pvalue(float(-statistic), "less") == pytest.approx(two_sided / 2, rel=1e-12)
        assert _sn_pvalue(3.876, "two-sided") == pytest.approx(0.20, abs=1e-12)
        for statistic in np.linspace(3.876, 6.738, 200):
            ratio = _sn_pvalue(float(statistic), "two-sided") / _sn_pvalue(
                float(statistic), "greater"
            )
            assert ratio == pytest.approx(2.0, rel=0.007)

    def test_pvalue_is_an_upper_bound_on_the_tail(self) -> None:
        """
        Between the tabulated points the straight line lies above the convex tail.

        At 2.5 the true two-sided tail is about 0.38; the function reports 0.484, and
        reported 0.577 when its first point was the 10% value.
        """
        draws = np.abs(_simulate_limit(paths=200_000, steps=500, seed=20261223))

        assert _sn_pvalue(2.5, "two-sided") == pytest.approx(1 - 0.8 * 2.5 / 3.876, abs=1e-12)
        assert np.mean(draws > 2.5) == pytest.approx(0.378, abs=0.006)
        for statistic in np.linspace(0.25, 14.5, 58):
            simulated = float(np.mean(draws > statistic))
            margin = 4 * math.sqrt(simulated * (1 - simulated) / draws.size) + 0.02 * simulated
            assert _sn_pvalue(float(statistic), "two-sided") >= simulated - margin, statistic

    def test_strong_evidence_is_significant_at_one_percent(self) -> None:
        """With the p-value held at 0.01, ``pvalue < 0.01`` was False whatever the statistic."""
        rng = np.random.default_rng(5)

        result = dm_test(
            errors_1=0.1 * rng.standard_normal(300),
            errors_2=3.0 * rng.standard_normal(300),
            variance_method="self_normalized",
        )

        assert result.statistic < -_SN_CRITICAL_VALUES[("two-sided", 0.01)]
        assert result.pvalue < 0.01
        assert result.significant_at_01


def _dm_rejections(
    n: int, sd_1: float, reps: int, seed: int, alternative: str = "two-sided"
) -> float:
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        result = dm_test(
            errors_1=sd_1 * rng.standard_normal(n),
            errors_2=rng.standard_normal(n),
            variance_method="self_normalized",
            alternative=alternative,  # type: ignore[arg-type]
        )
        hits += result.pvalue <= 0.05
    return hits / reps


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    e = rng.standard_normal(n + 50)
    x = np.empty(n + 50)
    x[0] = e[0]
    for t in range(1, n + 50):
        x[t] = phi * x[t - 1] + e[t]
    return x[50:]


class TestSizeAndPower:
    """
    Rejection rates at the 5% level (design of the audit of 2026-12-08, STAT-01).

    With 2,000 replications the standard error at 0.05 is 0.0049, so the bands below are
    about three standard errors wide. Until 2.4.1 every size here was 0.000.
    """

    @pytest.mark.parametrize("n", [100, 400])
    def test_two_sided_size(self, n: int) -> None:
        rate = _dm_rejections(n, sd_1=1.0, reps=2000, seed=20261221 + n)

        assert 0.035 <= rate <= 0.065, f"size {rate:.4f} at n={n}"

    def test_one_sided_size(self) -> None:
        rate = _dm_rejections(100, sd_1=1.0, reps=2000, seed=7, alternative="greater")

        assert 0.035 <= rate <= 0.065, f"one-sided size {rate:.4f}"

    def test_size_with_autocorrelated_errors(self) -> None:
        """AR(1) errors with coefficient 0.5: no bandwidth is needed for a size near 5%."""
        rng = np.random.default_rng(11)
        reps = 2000
        hits = sum(
            dm_test(
                errors_1=_ar1(rng, 200, 0.5),
                errors_2=_ar1(rng, 200, 0.5),
                variance_method="self_normalized",
            ).pvalue
            <= 0.05
            for _ in range(reps)
        )

        assert 0.030 <= hits / reps <= 0.070, f"size {hits / reps:.4f}"

    def test_power_grows_with_n(self) -> None:
        """Standard deviations 1.3 against 1: power was 0.005 at n=100 and 0.001 at n=400."""
        power_100 = _dm_rejections(100, sd_1=1.3, reps=600, seed=21)
        power_400 = _dm_rejections(400, sd_1=1.3, reps=600, seed=22)

        assert power_100 > 0.40
        assert power_400 > 0.85
        assert power_400 > power_100

    def test_cw_size_for_nested_models(self) -> None:
        """The restricted model is true and the larger one adds a noise coefficient."""
        rng = np.random.default_rng(31)
        n, reps, hits = 200, 2000, 0
        for _ in range(reps):
            y, x = rng.standard_normal(n), rng.standard_normal(n)
            pred_u, pred_r = 0.15 * x, np.zeros(n)
            result = cw_test(
                errors_unrestricted=y - pred_u,
                errors_restricted=y - pred_r,
                predictions_unrestricted=pred_u,
                predictions_restricted=pred_r,
                variance_method="self_normalized",
            )
            hits += result.pvalue <= 0.05

        assert 0.030 <= hits / reps <= 0.070, f"size {hits / reps:.4f}"


class TestSelfNormalizer:
    """``compute_self_normalized_variance`` returns V = n^-2 * sum_k S_k^2."""

    def test_formula(self) -> None:
        d = np.array([1.0, 3.0, 2.0, 6.0])
        # mean 3; deviations -2, 0, -1, 3; partial sums -2, -2, -3, 0; squares sum to 17.
        assert compute_self_normalized_variance(d) == pytest.approx(17 / 16)

    def test_mean_is_one_sixth_of_the_variance(self) -> None:
        """E[int_0^1 B(r)^2 dr] = 1/6, so V averages sigma^2 / 6 for white noise."""
        rng = np.random.default_rng(42)
        values = [
            compute_self_normalized_variance(2.0 * rng.standard_normal(500)) for _ in range(2000)
        ]

        assert_allclose(np.mean(values), 4.0 / 6.0, rtol=0.05)

    def test_does_not_shrink_with_n(self) -> None:
        """V estimates a multiple of the long-run variance, not the variance of the mean."""
        rng = np.random.default_rng(43)
        small = np.mean(
            [compute_self_normalized_variance(rng.standard_normal(100)) for _ in range(1000)]
        )
        large = np.mean(
            [compute_self_normalized_variance(rng.standard_normal(1600)) for _ in range(1000)]
        )

        assert_allclose(large, small, rtol=0.15)

    def test_always_positive(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(20):
            assert compute_self_normalized_variance(rng.standard_normal(100)) > 0

    def test_constant_series_gives_zero(self) -> None:
        assert compute_self_normalized_variance(np.full(100, 5.0)) < 1e-10

    def test_larger_for_autocorrelated_series(self) -> None:
        """AR(1) with coefficient 0.9 has long-run variance 100 times its innovation variance."""
        rng = np.random.default_rng(44)
        iid = np.mean(
            [compute_self_normalized_variance(rng.standard_normal(400)) for _ in range(300)]
        )
        ar = np.mean([compute_self_normalized_variance(_ar1(rng, 400, 0.9)) for _ in range(300)])

        assert ar > 20 * iid

    @pytest.mark.parametrize("scale", [1e-6, 1e6])
    def test_scales_with_the_square_of_the_units(self, scale: float) -> None:
        rng = np.random.default_rng(45)
        d = rng.standard_normal(100)

        assert_allclose(
            compute_self_normalized_variance(scale * d),
            scale**2 * compute_self_normalized_variance(d),
            rtol=1e-9,
        )
