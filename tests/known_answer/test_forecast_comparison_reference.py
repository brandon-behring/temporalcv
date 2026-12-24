"""
Reference tests for the forecast-comparison fixes of 2.5.0.

Each class states its reference: a formula written out from the paper, another
implementation (R's ``forecast::dm.test``, statsmodels OLS), or a rejection rate under
a null hypothesis that holds exactly. The designs are those of the audit of 2026-12-08
(``docs/audits/2026-12-08/evidence``): ``multistep/e3_gw_size.py``,
``multistep/e4_enc_size.py``, ``resolve/r7_compare_multiple.py`` and
``tooling/e13_dm_vs_r.py``.
"""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

from temporalcv import statistical_tests
from temporalcv.statistical_tests import (
    compare_multiple_models,
    cw_test,
    dm_test,
    forecast_encompassing_bidirectional,
    forecast_encompassing_test,
    gw_test,
)
from tests._keyword_calls import by_keyword

# =============================================================================
# Giacomini-White at h = 1
# =============================================================================


def _gw_reference(e1: np.ndarray, e2: np.ndarray) -> float:
    """
    n R^2 of Giacomini and White's Corollary 2, with test function h_t = (1, d_{t-1}).

    The regression is of a constant 1 on Z_t = h_t * d_t. The loss differential is not
    demeaned, and R^2 is uncentered: 1 - SSR / n.
    """
    d = e1**2 - e2**2
    z = d[1:, None] * np.column_stack([np.ones(d.size - 1), d[:-1]])
    ones = np.ones(z.shape[0])
    beta = np.linalg.solve(z.T @ z, z.T @ ones)
    ssr = float(np.sum((ones - z @ beta) ** 2))
    return z.shape[0] * (1.0 - ssr / z.shape[0])


class TestGiacominiWhiteOneStep:
    """Until 2.4.1 the code demeaned d, which removed the moment E[d] = 0 from the test."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_statistic_is_n_r_squared_of_the_undemeaned_regression(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        e1, e2 = rng.standard_normal(200), 1.2 * rng.standard_normal(200)

        result = gw_test(errors_1=e1, errors_2=e2, n_lags=1)

        expected = _gw_reference(e1, e2)
        assert_allclose(result.statistic, expected, rtol=1e-9)
        assert_allclose(result.pvalue, stats.chi2.sf(expected, df=2), rtol=1e-9)

    def test_statistic_equals_the_wald_form(self) -> None:
        """n R^2 = n * Zbar' (Z'Z / n)^-1 Zbar, the Wald statistic of the same corollary."""
        rng = np.random.default_rng(5)
        e1, e2 = rng.standard_normal(150), rng.standard_normal(150)
        d = e1**2 - e2**2
        z = d[1:, None] * np.column_stack([np.ones(d.size - 1), d[:-1]])
        n = z.shape[0]
        zbar = z.mean(axis=0)
        wald = n * zbar @ np.linalg.solve(z.T @ z / n, zbar)

        assert_allclose(gw_test(errors_1=e1, errors_2=e2, n_lags=1).statistic, wald, rtol=1e-9)

    @pytest.mark.parametrize("n", [100, 250])
    def test_size(self, n: int) -> None:
        """Size was 0.009-0.014; the chi-squared test is slightly conservative at these n."""
        rng = np.random.default_rng(20261209 + n)
        reps = 2000
        hits = sum(
            gw_test(
                errors_1=rng.standard_normal(n), errors_2=rng.standard_normal(n), n_lags=1
            ).pvalue
            <= 0.05
            for _ in range(reps)
        )

        assert 0.028 <= hits / reps <= 0.065, f"size {hits / reps:.4f} at n={n}"

    def test_unconditional_difference_is_rejected(self) -> None:
        """
        Errors with standard deviations 0.85 and 1, n = 500: the models differ on average.

        The conditional null excludes that too. The rejection rate was 0.013 until 2.4.1;
        the paper's statistic gives about 0.91.
        """
        rng = np.random.default_rng(20261210)
        reps = 400
        hits = sum(
            gw_test(
                errors_1=0.85 * rng.standard_normal(500),
                errors_2=rng.standard_normal(500),
                n_lags=1,
            ).pvalue
            <= 0.05
            for _ in range(reps)
        )

        assert hits / reps > 0.80, f"power {hits / reps:.3f}"

    def test_small_pvalue_is_not_rounded_to_zero(self) -> None:
        rng = np.random.default_rng(1)

        result = gw_test(
            errors_1=0.2 * rng.standard_normal(300),
            errors_2=3.0 * rng.standard_normal(300),
            n_lags=1,
        )

        assert 0.0 < result.pvalue < 1e-20


# =============================================================================
# Forecast encompassing at h > 1 (MHLN)
# =============================================================================


def _encompassing_null(
    rng: np.random.Generator, n: int, h: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Actuals and two forecasts with overlapping h-step errors; A encompasses B exactly."""
    kernel = np.ones(h) / math.sqrt(h)
    e_a = np.convolve(rng.standard_normal(n + h - 1), kernel, mode="valid")
    e_b = e_a + np.convolve(rng.standard_normal(n + h - 1), kernel, mode="valid")
    y = rng.standard_normal(n)
    return y, y - e_a, y - e_b


def _mhln_reference(e_a: np.ndarray, e_b: np.ndarray, h: int) -> float:
    """MHLN of Harvey, Leybourne and Newbold (1998), written out."""
    d = e_a * (e_a - e_b)
    n = d.size
    dd = d - d.mean()
    gamma = [float(np.dot(dd[k:], dd[: n - k]) / n) for k in range(h)]
    variance = gamma[0] + 2 * sum(gamma[1:])
    factor = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return d.mean() / math.sqrt(variance / n) * factor


class TestEncompassingMultiStep:
    """Until 2.4.1 the h > 1 statistic depended on the units of the data."""

    @pytest.mark.parametrize("h", [2, 4])
    def test_statistic_is_mhln(self, h: int) -> None:
        rng = np.random.default_rng(11)
        y, f_a, f_b = _encompassing_null(rng, 200, h)

        result = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=h)

        expected = _mhln_reference(y - f_a, y - f_b, h)
        assert_allclose(result.statistic, expected, rtol=1e-10)
        assert_allclose(result.pvalue, 2 * stats.t.sf(abs(expected), df=199), rtol=1e-10)

    def test_recorded_value(self) -> None:
        """The audit's case (seed 11, n = 200, h = 4): MHLN = -0.871116."""
        rng = np.random.default_rng(11)
        y, f_a, f_b = _encompassing_null(rng, 200, 4)

        assert_allclose(
            forecast_encompassing_test(
                actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=4
            ).statistic,
            -0.871116,
            atol=5e-7,
        )

    @pytest.mark.parametrize(
        ("horizon", "error", "message"),
        [
            (True, TypeError, "horizon must be a whole number, got bool"),
            (1.5, ValueError, "horizon must be a whole number, got 1.5"),
            (math.nan, ValueError, "horizon must be a whole number, got nan"),
        ],
    )
    def test_the_horizon_is_checked_as_dm_test_checks_it(
        self, horizon: object, error: type[Exception], message: str
    ) -> None:
        """Until 2.6.0, True ran as 1, and 1.5 and NaN failed inside the statistic."""
        y, f_a, f_b = _encompassing_null(np.random.default_rng(11), 200, 2)

        with pytest.raises(error, match=message):
            forecast_encompassing_test(
                actuals=y,
                forecast_a=f_a,
                forecast_b=f_b,
                horizon=horizon,  # type: ignore[arg-type]
            )

    def test_a_whole_float_horizon_counts_as_its_int(self) -> None:
        y, f_a, f_b = _encompassing_null(np.random.default_rng(11), 200, 2)

        by_float = forecast_encompassing_test(
            actuals=y,
            forecast_a=f_a,
            forecast_b=f_b,
            horizon=2.0,  # type: ignore[arg-type]
        )
        by_int = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=2)

        assert by_float.statistic == by_int.statistic
        assert by_float.horizon == 2 and type(by_float.horizon) is int

    @pytest.mark.parametrize("scale", [0.01, 100.0])
    def test_statistic_has_no_units(self, scale: float) -> None:
        """The statistic was -7975.2, -6.24 and -0.0007 at scales 0.01, 1 and 100."""
        rng = np.random.default_rng(11)
        y, f_a, f_b = _encompassing_null(rng, 200, 4)

        base = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=4)
        scaled = forecast_encompassing_test(
            actuals=scale * y, forecast_a=scale * f_a, forecast_b=scale * f_b, horizon=4
        )

        assert_allclose(scaled.statistic, base.statistic, rtol=1e-9)
        assert_allclose(scaled.pvalue, base.pvalue, rtol=1e-9)
        assert_allclose(scaled.lambda_coef, base.lambda_coef, rtol=1e-9)
        assert scaled.encompasses == base.encompasses

    @pytest.mark.parametrize("scale", [0.01, 100.0])
    def test_bidirectional_recommendation_has_no_units(self, scale: float) -> None:
        rng = np.random.default_rng(12)
        y = rng.standard_normal(200)
        f_a = y + np.convolve(rng.standard_normal(201), [0.7, 0.7], mode="valid")
        f_b = 0.5 * y + np.convolve(rng.standard_normal(201), [0.7, 0.7], mode="valid")

        base = forecast_encompassing_bidirectional(
            actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=2
        )
        scaled = forecast_encompassing_bidirectional(
            actuals=scale * y, forecast_a=scale * f_a, forecast_b=scale * f_b, horizon=2
        )

        assert scaled.recommendation == base.recommendation

    @pytest.mark.parametrize(("h", "n"), [(2, 100), (4, 100), (4, 200)])
    def test_size(self, h: int, n: int) -> None:
        """Two-sided size was 0.69-0.80 on these cells; MHLN gives 0.053-0.061."""
        rng = np.random.default_rng(20261210 + 10 * h + n)
        reps = 2000
        hits = sum(
            by_keyword(forecast_encompassing_test, *_encompassing_null(rng, n, h), horizon=h).pvalue
            <= 0.05
            for _ in range(reps)
        )

        assert 0.035 <= hits / reps <= 0.080, f"size {hits / reps:.4f} at h={h}, n={n}"

    def test_one_sided_alternative(self) -> None:
        """B adds information: the one-sided p-value is the upper tail of t(n - 1)."""
        rng = np.random.default_rng(13)
        y = rng.standard_normal(150)
        f_a = y + np.convolve(rng.standard_normal(151), [0.7, 0.7], mode="valid")
        f_b = y + 0.3 * np.convolve(rng.standard_normal(151), [0.7, 0.7], mode="valid")

        result = forecast_encompassing_test(
            actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=2, alternative="a-encompasses-b"
        )

        assert result.statistic > 0
        assert_allclose(result.pvalue, stats.t.sf(result.statistic, df=149), rtol=1e-10)
        assert not result.encompasses

    def test_identical_forecasts_warn(self) -> None:
        rng = np.random.default_rng(14)
        y = rng.standard_normal(60)
        f = y + rng.standard_normal(60)

        with pytest.warns(UserWarning, match="zero throughout"):
            result = forecast_encompassing_test(
                actuals=y, forecast_a=f, forecast_b=f.copy(), horizon=2
            )

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0
        assert result.encompasses

    def test_constant_nonzero_moment_is_not_encompassing(self) -> None:
        """
        e_A * (e_A - e_B) = 1 at every date contradicts the null without sampling error.

        With no variance the statistic has no denominator. It was reported as "no
        variance, A encompasses B"; it is infinite, with p = 0.
        """
        diff = np.tile([0.5, 1.0, 2.0, 4.0], 10)  # powers of two: 1 / diff is exact
        error_a = 1.0 / diff
        f_a = np.zeros(40)
        y, f_b = f_a + error_a, f_a + diff

        with pytest.warns(UserWarning, match="constant and not zero"):
            result = forecast_encompassing_test(
                actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=2
            )

        assert result.statistic == math.inf
        assert result.pvalue == 0.0
        assert not result.encompasses

    def test_coefficient_is_the_one_the_statistic_tests(self) -> None:
        """Lambda is the no-constant estimate, so its sign and zero are MHLN's."""
        rng = np.random.default_rng(17)
        y, f_a, f_b = _encompassing_null(rng, 200, 2)
        f_a = f_a - 0.5  # A is biased
        f_b = f_b + 0.3
        error_a, diff = y - f_a, f_b - f_a

        result = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=2)

        assert_allclose(result.lambda_coef, np.dot(error_a, diff) / np.dot(diff, diff), rtol=1e-12)
        assert_allclose(np.mean(error_a * diff), result.lambda_coef * np.mean(diff**2), rtol=1e-12)
        assert np.sign(result.statistic) == np.sign(result.lambda_coef)

    def test_bias_that_b_offsets_is_rejected(self) -> None:
        """
        The null has no constant: a biased A is not encompassing if B offsets the bias.

        e_A and (f_B - f_A) are independent here, each with mean 0.5, so their covariance
        is zero and the regression with a constant has slope zero. The combination
        (1 - w) f_A + w f_B still beats A, with weight 0.5 * 0.5 / (1 + 0.25) = 0.2.
        """
        rng = np.random.default_rng(18)
        n, h, reps = 200, 2, 500
        hits, coefs = 0, []
        for _ in range(reps):
            e_a = 0.5 + np.convolve(rng.standard_normal(n + 1), [0.5**0.5] * 2, mode="valid")
            diff = 0.5 + np.convolve(rng.standard_normal(n + 1), [0.5**0.5] * 2, mode="valid")
            y = rng.standard_normal(n)
            result = forecast_encompassing_test(
                actuals=y, forecast_a=y - e_a, forecast_b=y - e_a + diff, horizon=h
            )
            hits += result.pvalue <= 0.05
            coefs.append(result.lambda_coef)

        assert hits / reps > 0.5, f"rejection rate {hits / reps:.3f}"
        assert_allclose(np.mean(coefs), 0.2, atol=0.02)

    def test_integer_inputs_are_computed_in_floating_point(self) -> None:
        """int64 products of values near 3e9 overflowed before the mean was taken."""
        rng = np.random.default_rng(19)
        y = (3e9 * rng.standard_normal(60)).astype(np.int64)
        f_a = y + (3e9 * rng.standard_normal(60)).astype(np.int64)
        f_b = y + (3e9 * rng.standard_normal(60)).astype(np.int64)

        as_int = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=2)
        as_float = forecast_encompassing_test(
            actuals=y.astype(float),
            forecast_a=f_a.astype(float),
            forecast_b=f_b.astype(float),
            horizon=2,
        )

        assert_allclose(as_int.statistic, as_float.statistic, rtol=1e-12)
        assert_allclose(as_int.pvalue, as_float.pvalue, rtol=1e-12)

    @pytest.mark.parametrize("h", [1, 2])
    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    @pytest.mark.parametrize("which", ["actuals", "forecast_a", "forecast_b"])
    def test_non_finite_input_raises(self, h: int, bad: float, which: str) -> None:
        """A NaN reached the regression and raised numpy's LinAlgError."""
        rng = np.random.default_rng(20)
        arrays = {
            "actuals": rng.standard_normal(40),
            "forecast_a": rng.standard_normal(40),
            "forecast_b": rng.standard_normal(40),
        }
        arrays[which][7] = bad

        with pytest.raises(ValueError, match=f"{which} contains NaN or infinite"):
            forecast_encompassing_test(**arrays, horizon=h)

    def test_horizon_must_be_positive(self) -> None:
        rng = np.random.default_rng(15)
        y = rng.standard_normal(40)

        with pytest.raises(ValueError, match="horizon must be >= 1"):
            forecast_encompassing_test(actuals=y, forecast_a=y + 1.0, forecast_b=y - 1.0, horizon=0)

    def test_horizon_must_be_below_the_sample_size(self) -> None:
        """At h >= n the small-sample factor is zero or undefined."""
        rng = np.random.default_rng(16)
        y = rng.standard_normal(40)

        with pytest.raises(
            ValueError, match="horizon must be less than the number of observations"
        ):
            forecast_encompassing_test(
                actuals=y, forecast_a=y + rng.standard_normal(40), forecast_b=y - 1.0, horizon=40
            )


class TestEncompassingOneStep:
    """
    At h = 1 MHLN is the one-sample t-statistic of d = e_A (e_A - e_B), with t(n - 1).

    Until 2.4.1 the h = 1 statistic was the t-statistic of an OLS regression with a
    constant, compared with t(n - 2).
    """

    def test_is_the_one_sample_t_test_of_d(self) -> None:
        rng = np.random.default_rng(21)
        y = rng.standard_normal(120)
        f_a = y + rng.standard_normal(120)
        f_b = y + rng.standard_normal(120)

        result = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=1)

        reference = stats.ttest_1samp((y - f_a) * (f_b - f_a), 0.0)
        assert_allclose(result.statistic, reference.statistic, rtol=1e-12)
        assert_allclose(result.pvalue, reference.pvalue, rtol=1e-10)

    def test_recorded_value(self) -> None:
        """Seed 21, n = 120: t = 6.114526 (p = 1.268e-08). The OLS statistic was 9.526757."""
        rng = np.random.default_rng(21)
        y = rng.standard_normal(120)
        f_a = y + rng.standard_normal(120)
        f_b = y + rng.standard_normal(120)

        result = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=1)

        assert_allclose(result.statistic, 6.114526471, rtol=1e-9)
        assert_allclose(result.pvalue, 1.2684112e-08, rtol=1e-6)
        assert_allclose(result.lambda_coef, 0.5259489697, rtol=1e-9)

    def test_differs_from_the_regression_with_a_constant(self) -> None:
        """The old statistic, from statsmodels, is not the one returned."""
        sm = pytest.importorskip("statsmodels.api")
        rng = np.random.default_rng(21)
        y = rng.standard_normal(120)
        f_a = y + rng.standard_normal(120)
        f_b = y + rng.standard_normal(120)

        result = forecast_encompassing_test(actuals=y, forecast_a=f_a, forecast_b=f_b, horizon=1)

        fit = sm.OLS(y - f_a, sm.add_constant(f_b - f_a)).fit()
        assert_allclose(fit.tvalues[1], 9.526757117, rtol=1e-9)
        assert abs(result.statistic - fit.tvalues[1]) > 3.0

    @pytest.mark.parametrize("design", ["gaussian", "common volatility"])
    def test_size(self, design: str) -> None:
        """
        Size under a volatility common to both forecasts' errors.

        e_A = s z1 and e_B = e_A + s z2, so A encompasses B. With s constant both the
        old and the new statistic reject about 5%. With s = exp(0.75 z) the OLS t-test
        rejected 36% at n = 100; MHLN rejects 2.6%.
        """
        rng = np.random.default_rng(20261221)
        n, reps, hits = 100, 2000, 0
        for _ in range(reps):
            s = np.ones(n) if design == "gaussian" else np.exp(0.75 * rng.standard_normal(n))
            e_a = s * rng.standard_normal(n)
            e_b = e_a + s * rng.standard_normal(n)
            y = rng.standard_normal(n)
            hits += (
                forecast_encompassing_test(
                    actuals=y, forecast_a=y - e_a, forecast_b=y - e_b, horizon=1
                ).pvalue
                <= 0.05
            )

        low, high = (0.035, 0.065) if design == "gaussian" else (0.010, 0.060)
        assert low <= hits / reps <= high, f"size {hits / reps:.4f} ({design})"

    def test_identical_forecasts_warn(self) -> None:
        """With no forecast differential the old code divided by a zero standard error."""
        rng = np.random.default_rng(22)
        y = rng.standard_normal(60)
        f = y + rng.standard_normal(60)

        with pytest.warns(UserWarning, match="zero throughout"):
            result = forecast_encompassing_test(
                actuals=y, forecast_a=f, forecast_b=f.copy(), horizon=1
            )

        assert math.isnan(result.statistic)
        assert result.pvalue == 1.0
        assert result.lambda_coef == 0.0


# =============================================================================
# compare_multiple_models: two-sided tests with Holm's step-down
# =============================================================================


class TestCompareMultipleModels:
    """Until 2.4.1 each pair was tested one-sided in the direction read from the data."""

    def test_pairs_are_tested_two_sided(self) -> None:
        rng = np.random.default_rng(42)
        errors = {"A": rng.normal(0, 1, 100), "B": rng.normal(0, 1.5, 100)}

        result = compare_multiple_models(errors)

        pair = result.pairwise_results[("A", "B")]
        assert pair.alternative == "two-sided"
        assert_allclose(
            pair.pvalue, dm_test(errors_1=errors["A"], errors_2=errors["B"]).pvalue, rtol=1e-12
        )

    def test_family_wise_error_under_the_null(self) -> None:
        """
        k equally good models, n = 100, 2,000 replications each for k = 2, 3 and 5.

        The stream is that of the audit's script: one generator seeded 20261208, k in
        ascending order. The rates were 0.113, 0.075 and 0.072; they are now 0.050, 0.036
        and 0.036. Accept at most 0.05 plus two standard errors (0.0049 each).
        """
        reps = 2000
        rng = np.random.default_rng(20261208)
        bound = 0.05 + 2 * math.sqrt(0.05 * 0.95 / reps)
        rates = {}
        for k in (2, 3, 5):
            false_alarms = 0
            for _ in range(reps):
                errors = {f"m{j}": rng.standard_normal(100) for j in range(k)}
                false_alarms += bool(compare_multiple_models(errors, alpha=0.05).significant_pairs)
            rates[k] = false_alarms / reps

        assert all(rate <= bound for rate in rates.values()), rates
        assert rates == pytest.approx({2: 0.050, 3: 0.036, 5: 0.036}, abs=0.0015)

    def test_holm_step_down(self) -> None:
        """
        Holm compares the i-th smallest p-value with alpha / (m - i + 1).

        The significant pairs must equal those of a direct application to the
        two-sided p-values.
        """
        rng = np.random.default_rng(3)
        errors = {
            "good": rng.normal(0, 1.0, 300),
            "fair": rng.normal(0, 1.25, 300),
            "poor": rng.normal(0, 1.6, 300),
            "fair2": rng.normal(0, 1.3, 300),
        }

        result = compare_multiple_models(errors, alpha=0.05)

        pvalues = {
            (a, b): dm_test(errors_1=errors[a], errors_2=errors[b], alternative="two-sided").pvalue
            for a, b in result.pairwise_results
        }
        m = len(pvalues)
        expected: set[tuple[str, str]] = set()
        for i, pair in enumerate(sorted(pvalues, key=pvalues.__getitem__)):
            if pvalues[pair] > 0.05 / (m - i):
                break
            expected.add(pair)
        assert m == 6
        assert set(result.significant_pairs) == expected
        assert result.bonferroni_alpha == pytest.approx(0.05 / 6)

    def test_a_pvalue_that_is_not_a_number_is_not_a_rejection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        ``nan > threshold`` is False, so a loop that stops on it would reject a nan.

        ``dm_test`` does not return a nan p-value today. The loop must not depend on that.
        """
        rng = np.random.default_rng(4)
        errors = {"good": rng.normal(0, 1.0, 300), "poor": rng.normal(0, 2.0, 300)}
        real = statistical_tests.dm_test

        def nan_pvalue(*args: object, **kwargs: object) -> object:
            return dataclasses.replace(real(*args, **kwargs), pvalue=float("nan"))  # type: ignore[arg-type]

        assert compare_multiple_models(errors).significant_pairs == [("good", "poor")]
        monkeypatch.setattr(statistical_tests, "dm_test", nan_pvalue)

        assert compare_multiple_models(errors).significant_pairs == []

    def test_holm_rejects_more_than_bonferroni_when_it_can(self) -> None:
        """A p-value above alpha/m is still rejected if smaller ones were rejected first."""
        rng = np.random.default_rng(0)
        found = False
        for _ in range(200):
            errors = {
                "a": rng.normal(0, 1.0, 150),
                "b": rng.normal(0, 1.35, 150),
                "c": rng.normal(0, 1.8, 150),
            }
            result = compare_multiple_models(errors, alpha=0.05)
            beyond = [
                pair
                for pair in result.significant_pairs
                if result.pairwise_results[pair].pvalue > result.bonferroni_alpha
            ]
            if beyond:
                found = True
                break

        assert found, "no case where Holm's later thresholds mattered"

    def test_keys_put_the_lower_loss_model_first(self) -> None:
        rng = np.random.default_rng(7)
        errors = {"worse": rng.normal(0, 2, 100), "better": rng.normal(0, 1, 100)}

        result = compare_multiple_models(errors)

        assert list(result.pairwise_results) == [("better", "worse")]
        assert result.pairwise_results[("better", "worse")].statistic < 0

    def test_summary_names_the_procedure(self) -> None:
        rng = np.random.default_rng(8)
        errors = {"a": rng.normal(0, 1, 100), "b": rng.normal(0, 1, 100)}

        summary = compare_multiple_models(errors).summary()

        assert "Holm" in summary
        assert "Bonferroni-corrected" not in summary


# =============================================================================
# Clark-West: squared loss only
# =============================================================================


class TestClarkWestLoss:
    def _inputs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(20261208)
        y, x = rng.standard_normal(200), rng.standard_normal(200)
        pred_u, pred_r = 0.3 * x, np.zeros(200)
        return y - pred_u, y - pred_r, pred_u, pred_r

    def test_absolute_loss_raises(self) -> None:
        """With absolute loss the statistic was +60.05 at scale 1 and -18.48 at scale 100."""
        with pytest.raises(ValueError, match="supports loss='squared' only"):
            by_keyword(cw_test, *self._inputs(), loss="absolute")  # type: ignore[arg-type]

    def test_array_loss_names_the_parameter(self) -> None:
        """An array reached ``loss == "absolute"`` and raised numpy's ambiguous-truth error."""
        with pytest.raises(ValueError, match="loss must be one of 'squared'"):
            by_keyword(cw_test, *self._inputs(), loss=np.array(["squared", "absolute"]))  # type: ignore[arg-type]

    def test_squared_loss_statistic_formula(self) -> None:
        """Squared loss is unchanged: mean(d) / sqrt(var(d) / n) with the adjusted d."""
        e_u, e_r, p_u, p_r = self._inputs()
        d = e_u**2 - e_r**2 - (p_r - p_u) ** 2

        result = cw_test(
            errors_unrestricted=e_u,
            errors_restricted=e_r,
            predictions_unrestricted=p_u,
            predictions_restricted=p_r,
        )

        expected = d.mean() / math.sqrt(np.mean((d - d.mean()) ** 2) / d.size)
        assert_allclose(result.statistic, expected, rtol=1e-10)
        assert_allclose(result.pvalue, 2 * stats.norm.sf(abs(expected)), rtol=1e-10)

    def test_constant_differential_reports_no_harvey_adjustment(self) -> None:
        """The degenerate return agrees with the normal one: no adjustment at h = 1."""
        y = np.linspace(0.0, 1.0, 40)
        pred = np.zeros(40)

        with pytest.warns(UserWarning, match="CW test variance is zero"):
            result = cw_test(
                errors_unrestricted=y,
                errors_restricted=y,
                predictions_unrestricted=pred,
                predictions_restricted=pred,
                horizon=1,
            )

        assert result.harvey_adjusted is False
        assert result.pvalue == 1.0

    @pytest.mark.parametrize("scale", [0.01, 100.0])
    def test_squared_loss_has_no_units(self, scale: float) -> None:
        inputs = self._inputs()

        base = by_keyword(cw_test, *inputs)
        scaled = by_keyword(cw_test, *(scale * a for a in inputs))

        assert_allclose(scaled.statistic, base.statistic, rtol=1e-9)


# =============================================================================
# Tail p-values against R
# =============================================================================


def _moving_average(rng: np.random.Generator, n: int, theta: list[float]) -> np.ndarray:
    eps = rng.normal(size=n + len(theta) - 1)
    weights = np.asarray(theta) / np.sqrt(np.sum(np.square(theta)))
    return np.convolve(eps, weights, mode="valid")


def _e13_cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The data of ``evidence/tooling/e13_dm_vs_r.py``, drawn in the same order."""
    rng = np.random.default_rng(20261208)
    cases = {
        "iid_equal": (rng.normal(0, 1, 100), rng.normal(0, 1, 100)),
        "model1_better": (rng.normal(0, 0.5, 100), rng.normal(0, 1.5, 100)),
        "ma3_biased": (
            _moving_average(rng, 100, [1, 0.8, 0.6, 0.4]),
            _moving_average(rng, 100, [1, 0.8, 0.6, 0.4]) + 0.3,
        ),
        "ma1_n500": (
            _moving_average(rng, 500, [1, 0.5]),
            1.1 * _moving_average(rng, 500, [1, 0.5]),
        ),
        "small_n30": (rng.normal(0, 1, 30), rng.normal(0, 1.5, 30)),
        "extreme": (rng.normal(0, 0.2, 200), rng.normal(0, 2, 200)),
    }
    return cases


# forecast::dm.test(e1, e2, alternative = "two.sided", h = 1, power = p), R 4.5.2 with
# forecast 9.1.0, on the same float64 values. Statistic and p-value as C99 hex floats.
R_TWO_SIDED = {
    ("model1_better", "absolute"): ("-0x1.994aa553192d1p+2", "0x1.6e086f811da27p-28"),
    ("model1_better", "squared"): ("-0x1.46d2d5fce6deap+2", "0x1.ab68f41641de2p-20"),
    ("extreme", "absolute"): ("-0x1.0389da5cb156fp+4", "0x1.3d974a208c7dep-125"),
    ("extreme", "squared"): ("-0x1.36e7c79146b8bp+3", "0x1.e76d39329a843p-60"),
}


class TestTailPValuesAgainstR:
    """
    Two-sided p-values far in the tail, against R's ``forecast::dm.test``.

    Until 2.4.1 the p-value was ``2 * (1 - cdf)``: 0 for the two "extreme" rows (true
    values 2.9e-38 and 1.7e-18) and off by a relative 2e-8 for the first row.
    """

    @pytest.mark.parametrize(("case", "loss"), sorted(R_TWO_SIDED))
    def test_matches_r(self, case: str, loss: str) -> None:
        e1, e2 = _e13_cases()[case]
        r_statistic, r_pvalue = (float.fromhex(v) for v in R_TWO_SIDED[(case, loss)])

        result = dm_test(errors_1=e1, errors_2=e2, horizon=1, loss=loss)  # type: ignore[arg-type]

        assert_allclose(result.statistic, r_statistic, rtol=1e-12)
        assert result.pvalue > 0
        assert_allclose(result.pvalue, r_pvalue, rtol=1e-10)

    @pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
    def test_student_t_tails(self, alternative: str) -> None:
        """Each alternative equals the tail of Student's t on n - 1 degrees of freedom."""
        e1, e2 = _e13_cases()["small_n30"]

        result = dm_test(errors_1=e1, errors_2=e2, horizon=1, alternative=alternative)  # type: ignore[arg-type]

        t_dist = stats.t(df=29)
        expected = {
            "two-sided": 2 * t_dist.sf(abs(result.statistic)),
            "less": t_dist.cdf(result.statistic),
            "greater": t_dist.sf(result.statistic),
        }[alternative]
        assert_allclose(result.pvalue, expected, rtol=1e-12)

    def test_normal_branch_keeps_the_tail(self) -> None:
        e1, e2 = _e13_cases()["extreme"]

        result = dm_test(errors_1=e1, errors_2=e2, horizon=1, harvey_correction=False)

        assert_allclose(result.pvalue, 2 * stats.norm.sf(abs(result.statistic)), rtol=1e-12)
        assert 0.0 < result.pvalue < 1e-18

    def test_clark_west_keeps_the_tail(self) -> None:
        """Two-sided p-value of a statistic near -13: 4.6e-38, which ``1 - cdf`` gave as 0."""
        rng = np.random.default_rng(1)
        n = 400
        x = rng.standard_normal(n)
        y = 2.0 * x + 0.1 * rng.standard_normal(n)
        pred_u, pred_r = 2.0 * x, np.zeros(n)

        result = cw_test(
            errors_unrestricted=y - pred_u,
            errors_restricted=y - pred_r,
            predictions_unrestricted=pred_u,
            predictions_restricted=pred_r,
        )

        assert result.statistic < -10
        assert_allclose(result.pvalue, 2 * stats.norm.sf(abs(result.statistic)), rtol=1e-12)
        assert 0.0 < result.pvalue < 1e-20


def test_model_pairs_cover_all_combinations() -> None:
    """Guard for the family size used above: k models give k (k - 1) / 2 pairs."""
    rng = np.random.default_rng(1)
    errors = {f"m{j}": rng.standard_normal(60) for j in range(5)}

    result = compare_multiple_models(errors)

    assert set(map(frozenset, result.pairwise_results)) == set(
        map(frozenset, itertools.combinations(errors, 2))
    )
