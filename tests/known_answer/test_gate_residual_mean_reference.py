"""
Reference tests for the test of a zero mean in ``gate_residual_diagnostics`` (issue 132).

Through 2.5.0 the gate tested the mean of the residuals with the one-sample t test, which
assumes independent residuals, and a rejection was a HALT. Zero-mean AR(1) residuals of
200 rows were HALTed in 32.5% of series at coefficient 0.6 and in 65.7% at 0.9 (audit of
2026-12-08, C05 CVG-10; ``docs/audits/evidence_2.6.0/gates/residual_mean_test.py``).

The gate now regresses the residuals on a constant and their own lags and tests the
intercept. The expected values below come from sources other than the gate:

- ``scipy.stats.ttest_1samp`` for residuals without lags;
- ``statsmodels`` ordinary least squares on a design built here, for the statistic;
- ``statsmodels.tsa.ar_model.ar_select_order`` for the order;
- ``statsmodels.tsa.stattools.adfuller`` for the unit-root statistic and its critical
  value, and an F test between two ``statsmodels`` fits for the lags left out.

The second half of the file holds the cases of the review of the first version (PR 173):
units, residuals without a fixed mean, exact fits, a season longer than the lags, and
the arguments.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.ar_model import ar_select_order
from statsmodels.tsa.stattools import adfuller

from temporalcv.gates import (
    GateStatus,
    _ar_order_by_aic,
    _mean_zero_test,
    gate_residual_diagnostics,
)
from temporalcv.lag_selection import select_lag_aic


def ar_series(coefficients: tuple[float, ...], n: int, seed: int, mean: float = 0.0) -> np.ndarray:
    """An AR(p) path of ``n`` values after a burn-in of 300, shifted by ``mean``."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n + 300)
    path = np.zeros(n + 300)
    for t in range(len(coefficients), n + 300):
        path[t] = sum(c * path[t - lag - 1] for lag, c in enumerate(coefficients)) + shocks[t]
    return path[300:] + mean


def moving_sum(width: int, n: int, seed: int) -> np.ndarray:
    """Sums of ``width`` consecutive shocks: the errors of a ``width``-step forecast."""
    shocks = np.random.default_rng(seed).standard_normal(n + width - 1)
    return np.convolve(shocks, np.ones(width), mode="valid")


SERIES = {
    "white noise": ar_series((0.0,), 200, 1),
    "AR(1) 0.8, mean 0.5": ar_series((0.8,), 300, 2, mean=0.5),
    "AR(2) 0.5, 0.3": ar_series((0.5, 0.3), 400, 3),
    "AR(1) -0.6": ar_series((-0.6,), 150, 4),
    "three-step errors": moving_sum(3, 250, 5),
}


def ols_intercept(x: np.ndarray, order: int) -> tuple[float, float, float]:
    """The intercept's t statistic, p-value and degrees of freedom, from statsmodels."""
    if order == 0:
        design = np.ones((len(x), 1))
    else:
        lags = np.column_stack([x[order - lag : len(x) - lag] for lag in range(1, order + 1)])
        design = sm.add_constant(lags)
    fit = sm.OLS(x[order:], design).fit()
    return float(fit.tvalues[0]), float(fit.pvalues[0]), float(fit.df_resid)


class TestTheStatistic:
    """The statistic is the t statistic of the intercept of the autoregression."""

    @pytest.mark.parametrize("name", list(SERIES))
    def test_no_lag_is_the_one_sample_t_test(self, name: str) -> None:
        x = SERIES[name]
        expected = stats.ttest_1samp(x, 0.0)

        result = _mean_zero_test(x, max_order=0)

        assert result["ar_order"] == 0
        assert result["statistic"] == pytest.approx(expected.statistic, rel=1e-10, abs=0)
        assert result["p_value"] == pytest.approx(expected.pvalue, rel=1e-10, abs=0)
        assert result["degrees_of_freedom"] == len(x) - 1

    @pytest.mark.parametrize("name", list(SERIES))
    def test_statistic_and_p_value_equal_statsmodels_ols(self, name: str) -> None:
        x = SERIES[name]

        result = _mean_zero_test(x, max_order=10)

        statistic, p_value, dof = ols_intercept(x, result["ar_order"])
        assert result["statistic"] == pytest.approx(statistic, rel=1e-8)
        assert result["p_value"] == pytest.approx(p_value, rel=1e-8)
        assert result["degrees_of_freedom"] == dof

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("max_order", [3, 10])
    def test_order_equals_statsmodels_and_select_lag_aic(self, name: str, max_order: int) -> None:
        x = SERIES[name]
        selected = ar_select_order(x, maxlag=max_order, ic="aic", trend="c").ar_lags

        order = _ar_order_by_aic(x, max_order)

        assert order == (max(selected) if selected else 0)
        assert order == select_lag_aic(x, max_lag=max_order).optimal_lag

    def test_the_orders_are_what_the_processes_have(self) -> None:
        """AIC finds no lag in white noise, and at least the true order elsewhere."""
        assert _ar_order_by_aic(SERIES["white noise"], 10) == 0
        assert _ar_order_by_aic(SERIES["AR(1) 0.8, mean 0.5"], 10) >= 1
        assert _ar_order_by_aic(SERIES["AR(2) 0.5, 0.3"], 10) >= 2

    def test_the_gate_reports_the_test(self) -> None:
        x = SERIES["AR(2) 0.5, 0.3"]
        expected = _mean_zero_test(x, max_order=10)

        reported = gate_residual_diagnostics(x).details["tests"]["mean_zero"]

        assert reported["statistic"] == expected["statistic"]
        assert reported["p_value"] == expected["p_value"]
        assert reported["ar_order"] == expected["ar_order"]
        assert reported["mean"] == pytest.approx(float(np.mean(x)))
        assert reported["std"] == pytest.approx(float(np.std(x, ddof=1)))
        assert "autoregression" in reported["method"]

    def test_the_order_is_capped_at_a_tenth_of_the_rows(self) -> None:
        """With 40 rows no more than 4 lags are tried, whatever ``max_lag`` says."""
        x = ar_series((0.5,), 40, 6)

        reported = gate_residual_diagnostics(x, max_lag=13).details["tests"]["mean_zero"]

        assert reported["ar_order"] == _ar_order_by_aic(x, 4)


class TestAutocorrelatedResidualsWithZeroMean:
    """The defect: autocorrelation alone was read as bias, and bias was a HALT."""

    SEEDS = range(40)

    def halts(self, coefficient: float) -> int:
        statuses = [
            gate_residual_diagnostics(ar_series((coefficient,), 200, 1000 + seed)).status
            for seed in self.SEEDS
        ]
        return sum(status == GateStatus.HALT for status in statuses)

    def one_sample_rejections(self, coefficient: float) -> int:
        """What the test of 2.5.0 does on the same series, computed here with scipy."""
        return sum(
            stats.ttest_1samp(ar_series((coefficient,), 200, 1000 + seed), 0.0).pvalue < 0.05
            for seed in self.SEEDS
        )

    @pytest.mark.parametrize("coefficient", [0.6, 0.9])
    def test_few_of_forty_zero_mean_series_are_halted(self, coefficient: float) -> None:
        """0 and 1 of 40 are HALTed. At the measured rate of 7.1%, more than 8 has probability 0.002."""
        assert self.halts(coefficient) <= 8

    @pytest.mark.parametrize(("coefficient", "rejected"), [(0.6, 16), (0.9, 25)])
    def test_the_one_sample_t_test_rejects_many_of_them(
        self, coefficient: float, rejected: int
    ) -> None:
        """The test the gate used through 2.5.0 rejects 16 and 25 of the same 40 series."""
        assert self.one_sample_rejections(coefficient) == rejected

    def test_a_series_the_old_test_rejected_is_not_halted(self) -> None:
        x = ar_series((0.9,), 200, 1001)
        assert stats.ttest_1samp(x, 0.0).pvalue < 0.05  # the HALT of 2.5.0

        result = gate_residual_diagnostics(x)

        assert result.status == GateStatus.WARN  # the Ljung-Box test still rejects
        assert "mean_zero" not in result.details["failing_tests"]
        assert "ljung_box" in result.details["failing_tests"]


class TestBiasIsStillFound:
    """A mean that differs from zero is a HALT, with or without autocorrelation."""

    @pytest.mark.parametrize("coefficient", [0.0, 0.6, 0.9])
    def test_a_shift_of_six_standard_errors_halts(self, coefficient: float) -> None:
        n = 400
        shift = 6.0 / ((1.0 - coefficient) * np.sqrt(n))
        x = ar_series((coefficient,), n, 7, mean=shift)

        result = gate_residual_diagnostics(x)

        assert result.status == GateStatus.HALT
        assert "mean_zero" in result.details["failing_tests"]
        assert "bias" in result.message

    def test_halt_on_bias_false_gives_a_warning(self) -> None:
        x = ar_series((0.0,), 200, 8, mean=1.0)

        result = gate_residual_diagnostics(x, halt_on_bias=False)

        assert result.status == GateStatus.WARN
        assert "mean_zero" in result.details["failing_tests"]

    def test_halt_on_bias_is_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            gate_residual_diagnostics(SERIES["white noise"], 10, 0.05, False, False, False)  # type: ignore[misc]


class TestInputsWithoutSpread:
    """Constant residuals have no standard error; the answer is stated, not computed."""

    def test_all_zero_residuals_pass(self) -> None:
        result = gate_residual_diagnostics(np.zeros(60))

        test = result.details["tests"]["mean_zero"]
        assert (test["statistic"], test["p_value"], test["ar_order"]) == (0.0, 1.0, 0)
        assert "mean_zero" not in result.details["failing_tests"]

    @pytest.mark.parametrize("value", [1.0, -2.5])
    def test_a_constant_other_than_zero_is_bias(self, value: float) -> None:
        result = gate_residual_diagnostics(np.full(60, value))

        test = result.details["tests"]["mean_zero"]
        assert test["p_value"] == 0.0
        assert test["statistic"] == np.sign(value) * np.inf
        assert result.status == GateStatus.HALT

    @pytest.mark.parametrize("level", [0.0, -24.5])
    def test_a_straight_line_has_no_mean_to_test(self, level: float) -> None:
        """
        An autoregression fits a line exactly, with a coefficient of 1 and an intercept
        equal to the slope. ``np.arange(50.0) - 24.5`` has a sample mean of exactly zero
        and was a HALT for bias with p = 0: the intercept is the drift there, not a mean.
        """
        result = gate_residual_diagnostics(np.arange(50.0) + level)

        test = result.details["tests"]["mean_zero"]
        assert test["conclusive"] is False
        assert "unit root" in test["reason"]
        assert result.details["inconclusive_tests"] == ["mean_zero"]
        assert "mean_zero" not in result.details["failing_tests"]
        assert result.status == GateStatus.WARN
        assert "inconclusive" in result.message

    def test_residuals_in_two_columns_are_refused(self) -> None:
        columns = np.random.default_rng(0).standard_normal((40, 2))

        with pytest.raises(ValueError, match="residuals must be one-dimensional"):
            gate_residual_diagnostics(columns)


# =============================================================================
# The cases of the review of the first version
# =============================================================================


def lagged_series(coefficient: float, lag: int, n: int, seed: int) -> np.ndarray:
    """``x[t] = coefficient * x[t - lag] + e[t]``: ``n`` values after a burn-in of 300."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n + 300)
    path = np.zeros(n + 300)
    for t in range(lag, n + 300):
        path[t] = coefficient * path[t - lag] + shocks[t]
    return path[300:]


def further_lags_p_value(x: np.ndarray, order: int, top: int) -> float:
    """The F test that lags ``order + 1`` to ``top`` add nothing, by statsmodels OLS."""
    target = x[top:]
    lags = np.column_stack([x[top - j : len(x) - j] for j in range(1, top + 1)])
    full = sm.OLS(target, sm.add_constant(lags)).fit()
    small = sm.OLS(target, sm.add_constant(lags)[:, : order + 1]).fit()
    return float(full.compare_f_test(small)[1])


class TestUnits:
    """The decision does not depend on the units the residuals are measured in."""

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("factor", [1e-170, 1e-15, 1e-3, 1e8, 1e150])
    def test_a_change_of_units_changes_nothing(self, name: str, factor: float) -> None:
        """
        Two cases of the review: times 1e8, the fixture with mean 0.5 went from p = 0.61
        to p = 0 and from WARN to HALT; times 1e-15, an AR(1) lost its lags.
        """
        x = SERIES[name]
        base = gate_residual_diagnostics(x)

        scaled = gate_residual_diagnostics(x * factor)

        assert scaled.status == base.status
        assert scaled.details["failing_tests"] == base.details["failing_tests"]
        for test in ("ljung_box", "jarque_bera", "mean_zero"):
            for key in ("statistic", "p_value"):
                assert scaled.details["tests"][test][key] == pytest.approx(
                    base.details["tests"][test][key], rel=1e-8, abs=1e-300
                ), (test, key)
        assert (
            scaled.details["tests"]["mean_zero"]["ar_order"]
            == (base.details["tests"]["mean_zero"]["ar_order"])
        )

    def test_the_statistic_is_right_at_a_level_far_from_zero(self) -> None:
        """A mean of 1e6 with a spread of 1: the design is all but collinear."""
        x = ar_series((0.5,), 300, 21, mean=1e6)

        result = _mean_zero_test(x, max_order=5)

        statistic, _, dof = ols_intercept(x, result["ar_order"])
        assert result["statistic"] == pytest.approx(statistic, rel=1e-5)
        assert result["degrees_of_freedom"] == dof
        assert result["p_value"] < 1e-10


class TestResidualsWithoutAFixedMean:
    """With a unit root the intercept is a drift, and there is no mean to test."""

    @pytest.mark.parametrize("name", ["AR(1) 0.8, mean 0.5", "AR(2) 0.5, 0.3", "AR(1) -0.6"])
    def test_the_statistic_is_the_dickey_fuller_statistic(self, name: str) -> None:
        x = SERIES[name]

        result = _mean_zero_test(x, max_order=10)

        order = result["ar_order"]
        with warnings.catch_warnings():
            # statsmodels announces a change of adfuller's return type
            warnings.simplefilter("ignore", FutureWarning)
            reference = adfuller(x, maxlag=order - 1, regression="c", autolag=None)
        assert result["unit_root_statistic"] == pytest.approx(reference[0], rel=1e-6)
        assert result["unit_root_critical_value"] == pytest.approx(reference[4]["5%"], rel=1e-9)
        assert result["conclusive"] is bool(reference[0] < reference[4]["5%"])

    def test_without_a_lag_there_is_no_unit_root_to_test(self) -> None:
        result = _mean_zero_test(SERIES["white noise"], max_order=10)

        assert result["ar_order"] == 0
        assert result["unit_root_statistic"] is None
        assert result["conclusive"] is True

    @pytest.mark.parametrize("seed", range(5))
    def test_a_centred_trend_with_noise_is_inconclusive(self, seed: int) -> None:
        """Not only the exact line: the sample mean is zero, the intercept is the slope."""
        rng = np.random.default_rng(seed)
        x = np.arange(120.0) - 59.5 + rng.standard_normal(120)

        result = gate_residual_diagnostics(x)

        test = result.details["tests"]["mean_zero"]
        assert test["p_value"] < 0.05  # the intercept alone would be a HALT
        assert test["conclusive"] is False
        assert test["significant"] is False
        assert result.status == GateStatus.WARN

    def test_few_of_forty_random_walks_are_halted(self) -> None:
        """A random walk has no mean. The one-sample t test rejects all of these 40."""
        walks = [
            np.random.default_rng(2000 + seed).standard_normal(200).cumsum() for seed in range(40)
        ]

        halted = sum(gate_residual_diagnostics(walk).status == GateStatus.HALT for walk in walks)
        one_sample = sum(stats.ttest_1samp(walk, 0.0).pvalue < 0.05 for walk in walks)

        assert one_sample == 40
        assert halted <= 6


class TestExactFits:
    """A series the autoregression fits exactly leaves no error to test against."""

    @pytest.mark.parametrize(("repeats", "max_lag"), [(25, 1), (100, 10), (25, 10)])
    def test_balanced_alternating_residuals_are_not_bias(self, repeats: int, max_lag: int) -> None:
        """
        ``[-1, 1, -1, ...]`` has a mean of zero. Its fitted intercept was 1e-18, which
        an exact comparison with 0 turned into an infinite statistic and a HALT.
        """
        result = gate_residual_diagnostics(np.tile([-1.0, 1.0], repeats), max_lag=max_lag)

        test = result.details["tests"]["mean_zero"]
        assert (test["statistic"], test["p_value"]) == (0.0, 1.0)
        assert "mean_zero" not in result.details["failing_tests"]
        assert result.status == GateStatus.WARN  # the Ljung-Box test rejects

    def test_alternating_residuals_about_a_half_are_bias(self) -> None:
        result = gate_residual_diagnostics(np.tile([0.0, 1.0], 30))

        test = result.details["tests"]["mean_zero"]
        assert test["p_value"] == 0.0
        assert test["statistic"] == np.inf
        assert result.status == GateStatus.HALT

    def test_the_degrees_of_freedom_count_the_rank(self) -> None:
        """200 alternating values: one lag fits them, and 199 rows less 2 columns are left."""
        test = _mean_zero_test(np.tile([-1.0, 1.0], 100), max_order=10)

        assert test["ar_order"] == 1
        assert test["degrees_of_freedom"] == 197

    def test_nearly_exact_is_not_exact(self) -> None:
        """Noise of 1e-8 is real: the statistic is finite and comes from the errors."""
        rng = np.random.default_rng(0)
        x = np.tile([-1.0, 1.0], 100) + 1e-8 * rng.standard_normal(200)

        test = _mean_zero_test(x, max_order=10)

        assert np.isfinite(test["statistic"])
        assert 0.0 < test["p_value"] < 1.0


class TestASeasonLongerThanTheLags:
    """The lags must reach the season; the test of the mean says so when they do not."""

    @pytest.mark.parametrize("name", list(SERIES))
    def test_the_check_is_an_f_test_of_the_further_lags(self, name: str) -> None:
        x = SERIES[name]

        result = _mean_zero_test(x, max_order=10)

        top = min(10 + 10, (len(x) - result["ar_order"]) // 4)
        assert result["adequacy_lags"] == top
        assert result["adequacy_pvalue"] == pytest.approx(
            further_lags_p_value(x, result["ar_order"], top), rel=1e-6
        )

    def test_a_season_of_twelve_is_inconclusive_with_ten_lags(self) -> None:
        """
        Zero-mean residuals with ``x[t] = 0.8 x[t - 12] + e[t]``, 240 rows. The intercept
        alone rejects in 21 of these 40 series, which was 21 HALTs; none is a HALT now.
        """
        series = [lagged_series(0.8, 12, 240, 3000 + seed) for seed in range(40)]

        results = [gate_residual_diagnostics(x) for x in series]

        tests = [result.details["tests"]["mean_zero"] for result in results]
        assert sum(test["p_value"] < 0.05 for test in tests) == 21
        assert all(not test["conclusive"] for test in tests)
        assert all("further back" in test["reason"] for test in tests)
        assert all(result.status == GateStatus.WARN for result in results)
        assert "max_lag" in results[0].recommendation

    def test_weekly_residuals_of_fifty_rows(self) -> None:
        """The cap of a tenth of the rows leaves 5 lags for a season of 7."""
        series = [lagged_series(0.9, 7, 50, 4000 + seed) for seed in range(40)]

        halted = sum(gate_residual_diagnostics(x).status == GateStatus.HALT for x in series)

        assert halted <= 4

    def test_with_the_season_among_the_lags_the_lags_are_enough(self) -> None:
        x = lagged_series(0.5, 12, 600, 5)

        test = gate_residual_diagnostics(x, max_lag=12).details["tests"]["mean_zero"]

        assert test["ar_order"] == 12
        assert test["adequacy_pvalue"] > 0.01
        assert test["conclusive"] is True
        assert test["significant"] is False


class TestTheArguments:
    """``max_lag`` and the residuals are checked before anything is computed."""

    def test_max_lag_of_zero_is_the_one_sample_t_test(self) -> None:
        """It was raised to 1 for the Ljung-Box test and reached the test of the mean as 1."""
        x = ar_series((0.9,), 200, 1001)
        expected = stats.ttest_1samp(x, 0.0)

        result = gate_residual_diagnostics(x, max_lag=0)

        test = result.details["tests"]["mean_zero"]
        assert test["ar_order"] == 0
        assert test["p_value"] == pytest.approx(expected.pvalue, rel=1e-10)
        assert result.details["tests"]["ljung_box"]["max_lag"] == 1

    @pytest.mark.parametrize("bad", [-1, 2.5, "10", True, None])
    def test_max_lag_must_be_an_integer_of_at_least_zero(self, bad: object) -> None:
        with pytest.raises(ValueError, match="max_lag"):
            gate_residual_diagnostics(SERIES["white noise"], max_lag=bad)  # type: ignore[arg-type]

    def test_complex_residuals_are_refused(self) -> None:
        """Cast to float64 they lost their imaginary parts and passed with a mean of zero."""
        with pytest.raises(ValueError, match="residuals must hold real numbers"):
            gate_residual_diagnostics(np.full(100, 1j))

    def test_a_numpy_integer_is_a_lag(self) -> None:
        result = gate_residual_diagnostics(SERIES["white noise"], max_lag=np.int8(5))

        assert result.details["tests"]["ljung_box"]["max_lag"] == 5
