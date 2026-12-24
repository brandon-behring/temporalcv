"""
Reference tests for the threshold of ``gate_theoretical_bounds`` (issue 128).

Through 2.5.0 the gate HALTed below ``0.90 * sigma * sqrt(2 / pi)``, with ``sigma`` the
standard deviation of the residuals of an AR(1). The rule had no margin for sampling
error, assumed Gaussian innovations, and fitted one lag whatever the series: the forecast
whose errors are the true innovations was HALTed in 13 to 14% of Gaussian AR(1) series of
200 rows, in 50 to 67% with Laplace innovations, and in 76% of AR(2) series (audit of
2026-12-08, C05 CVG-08; ``docs/audits/evidence_2.6.0/gates/theoretical_bounds_oracle.py``).

The rule now is
``model_mae < bound / tolerance - z * s * sqrt(1 / (m * tolerance**2) + 1 / n_test)``,
with the bound the mean absolute residual, about the median, of an autoregression. The
expected values below are computed here, from ``statsmodels`` fits and the normal
quantile of the standard library, and not by the gate.

The second half of the file holds the cases of the review of the first version (PR 173):
units and level, exact fits, skewed innovations, a season longer than the lags,
volatility that clusters, a margin too wide to decide, and the two meanings of
``tolerance``.
"""

from __future__ import annotations

import warnings
from statistics import NormalDist

import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.ar_model import AutoReg, ar_select_order

from temporalcv.gates import GateStatus, gate_theoretical_bounds


def ar_path(
    coefficients: tuple[float, ...], n: int, seed: int, laplace: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """An AR(p) path of ``n`` values after a burn-in of 300, and its innovations (variance 1)."""
    rng = np.random.default_rng(seed)
    size = n + 300
    shocks = rng.laplace(0.0, 1.0 / np.sqrt(2.0), size) if laplace else rng.standard_normal(size)
    path = np.zeros(size)
    for t in range(len(coefficients), size):
        path[t] = sum(c * path[t - lag - 1] for lag, c in enumerate(coefficients)) + shocks[t]
    return path[300:], shocks[300:]


def expected_rule(
    y_train: np.ndarray,
    n_test: int | None,
    tolerance: float = 1.1,
    alpha: float = 0.05,
    max_lag: int = 10,
) -> dict[str, float]:
    """The bound, the margin and the threshold, from a statsmodels autoregression."""
    maxlag = min(max_lag, len(y_train) // 10)
    selected = ar_select_order(y_train, maxlag=maxlag, ic="aic", trend="c")
    order = max(selected.ar_lags) if selected.ar_lags else 0
    if order == 0:
        residuals = y_train - y_train.mean()
    else:
        residuals = AutoReg(y_train, lags=order, trend="c").fit().resid
    # The forecast with the smallest absolute error is the median
    absolute = np.abs(residuals - np.median(residuals))
    # Var(bound / tolerance - model_mae) = s^2 * (1 / (m * tolerance^2) + 1 / n_test)
    terms = 1.0 / (len(absolute) * tolerance**2) + (1.0 / n_test if n_test is not None else 0.0)
    standard_error = float(np.std(absolute, ddof=1) * np.sqrt(terms))
    # The upper quantile by symmetry, from the standard library: not the gate's route
    margin = -NormalDist().inv_cdf(alpha) * standard_error
    bound = float(absolute.mean())
    return {
        "ar_order": order,
        "n_residuals": len(absolute),
        "theoretical_mae": bound,
        "sigma_innovation": float(np.std(residuals, ddof=1)),
        "standard_error": standard_error,
        "margin": margin,
        "threshold": bound / tolerance - margin,
    }


SERIES = {
    "AR(1) 0.7": ar_path((0.7,), 300, 11)[0],
    "AR(1) 0.7, Laplace": ar_path((0.7,), 400, 12, laplace=True)[0],
    "AR(2) 1.2, -0.5": ar_path((1.2, -0.5), 500, 13)[0],
    "white noise": ar_path((0.0,), 200, 14)[0],
    "AR(1) -0.6, 60 rows": ar_path((-0.6,), 60, 15)[0],
}


class TestTheThreshold:
    """``details`` and ``threshold`` equal the rule computed from a statsmodels fit."""

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("n_test", [25, 400])
    def test_details_equal_the_rule(self, name: str, n_test: int) -> None:
        y_train = SERIES[name]
        expected = expected_rule(y_train, n_test)

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=n_test)

        for key in ("ar_order", "n_residuals"):
            assert result.details[key] == expected[key], key
        for key in ("theoretical_mae", "sigma_innovation", "standard_error", "margin"):
            assert result.details[key] == pytest.approx(expected[key], rel=1e-8), key
        assert result.threshold == pytest.approx(expected["threshold"], rel=1e-8)
        assert result.details["threshold"] == result.threshold
        assert result.details["n_test"] == n_test

    def test_the_orders_are_what_the_processes_have(self) -> None:
        orders = {
            name: gate_theoretical_bounds(model_mae=1.0, y_train=y, n_test=100).details["ar_order"]
            for name, y in SERIES.items()
        }

        assert orders["white noise"] == 0
        assert orders["AR(1) 0.7"] >= 1
        assert orders["AR(2) 1.2, -0.5"] >= 2

    @pytest.mark.parametrize(("alpha", "tolerance"), [(0.01, 1.1), (0.10, 1.0), (0.5, 1.25)])
    def test_alpha_and_tolerance_enter_as_stated(self, alpha: float, tolerance: float) -> None:
        y_train = SERIES["AR(1) 0.7"]
        expected = expected_rule(y_train, 80, tolerance=tolerance, alpha=alpha)

        result = gate_theoretical_bounds(
            model_mae=1.0, y_train=y_train, tolerance=tolerance, n_test=80, alpha=alpha
        )

        assert result.threshold == pytest.approx(expected["threshold"], rel=1e-8)
        assert result.details["tolerance"] == tolerance
        assert result.details["alpha"] == alpha

    def test_alpha_of_one_half_leaves_no_margin(self) -> None:
        """The normal quantile of 0.5 is 0: the threshold is the bound over the tolerance."""
        y_train = SERIES["AR(1) 0.7"]

        result = gate_theoretical_bounds(
            model_mae=1.0, y_train=y_train, tolerance=1.25, n_test=80, alpha=0.5
        )

        assert result.details["margin"] == pytest.approx(0.0, abs=1e-12)
        assert result.threshold == pytest.approx(result.details["theoretical_mae"] / 1.25)

    def test_fewer_test_rows_mean_a_wider_margin(self) -> None:
        y_train = SERIES["AR(1) 0.7"]
        margins = [
            gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=n_test).details["margin"]
            for n_test in (10, 100, 1000, 100_000)
        ]

        assert margins == sorted(margins, reverse=True)
        # With very many test rows only the sampling error of the bound is left
        train_only = expected_rule(y_train, None)["margin"]
        assert margins[-1] == pytest.approx(train_only, rel=2e-3)

    def test_the_status_follows_the_threshold(self) -> None:
        y_train = SERIES["AR(1) 0.7"]
        threshold = expected_rule(y_train, 100)["threshold"]

        assert gate_theoretical_bounds(
            model_mae=threshold + 1e-9, y_train=y_train, n_test=100
        ).status == (GateStatus.PASS)
        halted = gate_theoretical_bounds(model_mae=threshold - 1e-9, y_train=y_train, n_test=100)
        assert halted.status == GateStatus.HALT
        assert "is below the threshold" in halted.message
        assert "leakage" in halted.recommendation


class TestForecastsThatAreCorrect:
    """The defect: the forecast whose errors are the innovations was HALTed."""

    @staticmethod
    def rule_of_2_5_0(y_train: np.ndarray) -> float:
        """``0.90 * sigma * sqrt(2 / pi)``, with the AR(1) of release 2.5.0, computed here."""
        centred = y_train - y_train.mean()
        phi = float(centred[1:] @ centred[:-1]) / float(centred @ centred)
        residuals = centred[1:] - phi * centred[:-1]
        return float(0.90 * np.std(residuals, ddof=1) * np.sqrt(2.0 / np.pi))

    @pytest.mark.parametrize("seed", [5, 10])
    def test_laplace_innovations(self, seed: int) -> None:
        """E|e| of a Laplace variable is 0.707 sigma, below 0.90 * 0.798 sigma = 0.718 sigma."""
        y, innovations = ar_path((0.7,), 2000, seed, laplace=True)
        y_train, oracle_mae = y[:1000], float(np.mean(np.abs(innovations[1000:])))
        assert oracle_mae < self.rule_of_2_5_0(y_train)  # the HALT of 2.5.0

        result = gate_theoretical_bounds(model_mae=oracle_mae, y_train=y_train, n_test=1000)

        assert result.status == GateStatus.PASS
        # The bound is the mean absolute innovation of the training rows, which the
        # Gaussian formula overstates by 13% (0.798 against 0.707)
        true_mean_absolute = float(np.mean(np.abs(innovations[:1000])))
        assert result.details["theoretical_mae"] == pytest.approx(true_mean_absolute, rel=0.02)
        gaussian = result.details["sigma_innovation"] * np.sqrt(2 / np.pi)
        assert result.details["theoretical_mae"] < 0.95 * gaussian

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_second_lag(self, seed: int) -> None:
        """An AR(1) fitted to this AR(2) has residuals 15% larger than the innovations."""
        y, innovations = ar_path((1.2, -0.5), 1000, seed)
        y_train, oracle_mae = y[:500], float(np.mean(np.abs(innovations[500:])))

        result = gate_theoretical_bounds(model_mae=oracle_mae, y_train=y_train, n_test=500)

        assert result.status == GateStatus.PASS
        assert result.details["ar_order"] >= 2
        assert result.details["theoretical_mae"] == pytest.approx(np.sqrt(2 / np.pi), rel=0.08)

    def test_a_short_test_period_needs_n_test(self) -> None:
        """50 test rows: the MAE itself has a standard error of 0.085."""
        y, innovations = ar_path((0.7,), 1050, 4)
        y_train, oracle_mae = y[:1000], float(np.mean(np.abs(innovations[1000:])))

        with pytest.warns(FutureWarning, match="n_test"):
            without = gate_theoretical_bounds(model_mae=oracle_mae, y_train=y_train)
        counted = gate_theoretical_bounds(model_mae=oracle_mae, y_train=y_train, n_test=50)

        assert without.status == GateStatus.HALT
        assert without.details["n_test"] is None
        assert counted.status == GateStatus.PASS
        assert counted.details["margin"] > 3 * without.details["margin"]


class TestForecastsThatSawTheOutcome:
    """A forecast with half its weight on the outcome has errors half the innovations."""

    @pytest.mark.parametrize("coefficients", [(0.7,), (1.2, -0.5), (0.0,)])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_the_leak_halts(self, coefficients: tuple[float, ...], seed: int) -> None:
        y, innovations = ar_path(coefficients, 400, seed)
        y_train, leaked_mae = y[:200], float(np.mean(np.abs(0.5 * innovations[200:])))

        result = gate_theoretical_bounds(model_mae=leaked_mae, y_train=y_train, n_test=200)

        assert result.status == GateStatus.HALT


class TestTolerance:
    """``tolerance`` is a ratio, as in ``gate_synthetic_ar1`` and ``check_against_ar1_bounds``."""

    Y_TRAIN = SERIES["AR(1) 0.7"]

    def test_a_ratio_gives_no_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gate_theoretical_bounds(
                model_mae=1.0, y_train=self.Y_TRAIN, tolerance=1.0, n_test=100
            )

        assert result.details["tolerance"] == 1.0

    @pytest.mark.parametrize("fraction", [0.10, 0.05, 0.5, 0.0])
    def test_a_fraction_is_read_as_before_with_a_warning(self, fraction: float) -> None:
        """Through 2.5.0: HALT below ``(1 - fraction) * bound``."""
        with pytest.warns(FutureWarning, match="tolerance is a ratio now"):
            result = gate_theoretical_bounds(
                model_mae=1.0, y_train=self.Y_TRAIN, tolerance=fraction, n_test=100
            )

        bound, margin = result.details["theoretical_mae"], result.details["margin"]
        assert result.details["tolerance"] == pytest.approx(1.0 / (1.0 - fraction))
        assert result.threshold == pytest.approx((1.0 - fraction) * bound - margin)

    def test_the_warning_names_a_ratio_that_gives_the_same_threshold(self) -> None:
        """
        The ratio is printed in full. Rounded to six digits, 1.11111, it moved the
        threshold: with 1,000 standard normal rows (seed 0), ``n_test=1000`` and an MAE
        of 0.6539605, ``tolerance=0.10`` passed and the value the warning named HALTed.
        """
        with pytest.warns(FutureWarning, match="for the same rule") as caught:
            old = gate_theoretical_bounds(
                model_mae=1.0, y_train=self.Y_TRAIN, tolerance=0.10, n_test=100
            )
        message = str(caught[0].message)
        named = float(message.split("pass tolerance=")[1].split(" for the same rule")[0])

        new = gate_theoretical_bounds(
            model_mae=1.0, y_train=self.Y_TRAIN, tolerance=named, n_test=100
        )

        assert named == 1.0 / (1.0 - 0.10)
        assert new.threshold == old.threshold

    @pytest.mark.parametrize("bad", [-0.1, -1.0, float("-inf")])
    def test_a_negative_tolerance_is_refused(self, bad: float) -> None:
        with pytest.raises(ValueError, match="tolerance must be a ratio of at least 1"):
            gate_theoretical_bounds(model_mae=1.0, y_train=self.Y_TRAIN, tolerance=bad, n_test=100)

    def test_an_infinite_tolerance_never_halts(self) -> None:
        result = gate_theoretical_bounds(
            model_mae=0.0, y_train=self.Y_TRAIN, tolerance=float("inf"), n_test=100
        )

        assert result.status == GateStatus.PASS
        assert result.threshold == pytest.approx(-result.details["margin"])


class TestArguments:
    """``n_test`` and ``alpha`` are keyword-only and checked."""

    Y_TRAIN = SERIES["white noise"]

    def test_n_test_and_alpha_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            gate_theoretical_bounds(1.0, self.Y_TRAIN, 1.1, 100)  # type: ignore[misc]

    @pytest.mark.parametrize("bad", [0, -5, 2.5, "10", True, float("nan")])
    def test_n_test_must_be_a_positive_integer(self, bad: object) -> None:
        with pytest.raises(ValueError, match="n_test"):
            gate_theoretical_bounds(model_mae=1.0, y_train=self.Y_TRAIN, n_test=bad)  # type: ignore[arg-type]

    def test_n_test_may_be_a_numpy_integer(self) -> None:
        result = gate_theoretical_bounds(model_mae=1.0, y_train=self.Y_TRAIN, n_test=np.int64(40))

        assert result.details["n_test"] == 40

    @pytest.mark.parametrize("bad", [0, 0.0, -0.05, 0.51, 1, float("nan"), True, "0.05", None])
    def test_alpha_must_be_in_the_half_open_interval(self, bad: object) -> None:
        with pytest.raises(ValueError, match="alpha"):
            gate_theoretical_bounds(model_mae=1.0, y_train=self.Y_TRAIN, n_test=50, alpha=bad)  # type: ignore[arg-type]

    def test_a_call_without_n_test_warns_and_counts_the_training_rows_only(self) -> None:
        expected = expected_rule(self.Y_TRAIN, None)

        with pytest.warns(FutureWarning, match="without n_test"):
            result = gate_theoretical_bounds(model_mae=1.0, y_train=self.Y_TRAIN)

        assert result.threshold == pytest.approx(expected["threshold"], rel=1e-8)

    def test_two_columns_are_refused(self) -> None:
        with pytest.raises(ValueError, match="y_train must be one-dimensional"):
            gate_theoretical_bounds(model_mae=1.0, y_train=np.zeros((40, 2)), n_test=10)

    def test_too_few_rows_skip_without_a_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gate_theoretical_bounds(model_mae=1.0, y_train=self.Y_TRAIN[:29])

        assert result.status == GateStatus.SKIP


# =============================================================================
# The cases of the review of the first version
# =============================================================================


def lagged_path(coefficient: float, lag: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``y[t] = coefficient * y[t - lag] + e[t]``: ``n`` values after a burn-in of 300."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n + 300)
    path = np.zeros(n + 300)
    for t in range(lag, n + 300):
        path[t] = coefficient * path[t - lag] + shocks[t]
    return path[300:], shocks[300:]


def further_lags_p_value(y: np.ndarray, order: int, top: int) -> float:
    """The F test that lags ``order + 1`` to ``top`` add nothing, by statsmodels OLS."""
    target = y[top:]
    lags = np.column_stack([y[top - j : len(y) - j] for j in range(1, top + 1)])
    full = sm.OLS(target, sm.add_constant(lags)).fit()
    small = sm.OLS(target, sm.add_constant(lags)[:, : order + 1]).fit()
    return float(full.compare_f_test(small)[1])


class TestUnitsAndLevel:
    """A change of units or of level is not a change of the series."""

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("factor", [1e-12, 1e-3, 1e6, 1e150])
    def test_the_decision_does_not_depend_on_the_units(self, name: str, factor: float) -> None:
        y_train = SERIES[name]
        base = gate_theoretical_bounds(model_mae=0.5, y_train=y_train, n_test=100)

        scaled = gate_theoretical_bounds(
            model_mae=0.5 * factor, y_train=y_train * factor, n_test=100
        )

        assert scaled.status == base.status
        assert scaled.details["ar_order"] == base.details["ar_order"]
        assert scaled.threshold == pytest.approx(base.threshold * factor, rel=1e-9, abs=0)
        assert scaled.details["ar_coefficients"] == pytest.approx(
            base.details["ar_coefficients"], rel=1e-7, abs=1e-9
        )

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("level", [-1e6, 1e3, 1e8])
    def test_the_decision_does_not_depend_on_the_level(self, name: str, level: float) -> None:
        y_train = SERIES[name]
        base = gate_theoretical_bounds(model_mae=0.5, y_train=y_train, n_test=100)

        shifted = gate_theoretical_bounds(model_mae=0.5, y_train=y_train + level, n_test=100)

        assert shifted.status == base.status
        assert shifted.details["ar_order"] == base.details["ar_order"]
        # Adding 1e8 leaves 8 of the 16 digits for the series itself
        assert shifted.threshold == pytest.approx(base.threshold, rel=1e-6)

    def test_the_case_of_the_review(self) -> None:
        """Adding 1e8 took the order from 1 to 10 and an MAE of 0.67 from PASS to HALT."""
        y_train = ar_path((0.7,), 1000, 0)[0]

        plain = gate_theoretical_bounds(model_mae=0.67, y_train=y_train, n_test=1000)
        shifted = gate_theoretical_bounds(model_mae=0.67, y_train=y_train + 1e8, n_test=1000)

        assert shifted.details["ar_order"] == plain.details["ar_order"]
        assert shifted.status == plain.status == GateStatus.PASS


class TestSeriesTheAutoregressionFitsExactly:
    """Rounding error of 1e-16 is not a bound: no error is left to be below."""

    @pytest.mark.parametrize(
        "y_train",
        [np.tile([0.0, 1.0], 15), np.arange(40.0), 3.0 * 0.9 ** np.arange(40.0), np.full(40, 2.5)],
        ids=["alternating", "line", "decay", "constant"],
    )
    def test_a_perfect_forecast_passes(self, y_train: np.ndarray) -> None:
        """An MAE of 0 was HALTed against a threshold of 5e-16 on the alternating series."""
        result = gate_theoretical_bounds(model_mae=0.0, y_train=y_train, n_test=100)

        assert result.status == GateStatus.PASS
        assert result.details["theoretical_mae"] == 0.0
        assert result.threshold == 0.0

    def test_noise_of_one_part_in_a_hundred_million_is_not_an_exact_fit(self) -> None:
        rng = np.random.default_rng(0)
        y_train = np.tile([0.0, 1.0], 150) + 1e-8 * rng.standard_normal(300)

        result = gate_theoretical_bounds(model_mae=0.0, y_train=y_train, n_test=100)

        assert 1e-9 < result.details["theoretical_mae"] < 1e-7
        assert result.status != GateStatus.PASS


class TestSkewedInnovations:
    """Least squares fits the mean; the smallest absolute error belongs to the median."""

    def test_the_best_forecast_of_a_binary_series(self) -> None:
        """
        4,000 draws of a Bernoulli variable with p = 0.375. Forecasting 0, the median,
        has an MAE equal to the share of ones. The mean forecast has a mean absolute
        residual of 2p(1 - p) = 0.47, and the best forecast was HALTed against it.
        """
        y = np.random.default_rng(0).binomial(1, 0.375, 4000).astype(float)
        y_train, zero_forecast_mae = y[:2000], float(np.mean(np.abs(y[2000:])))

        result = gate_theoretical_bounds(model_mae=zero_forecast_mae, y_train=y_train, n_test=2000)

        # The share of ones, where the mean forecast gave 2p(1 - p) = 0.47
        assert result.details["theoretical_mae"] == pytest.approx(float(np.mean(y_train)), rel=0.03)
        assert result.status == GateStatus.PASS

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_an_autoregression_with_exponential_innovations(self, seed: int) -> None:
        """The conditional median is the conditional mean plus the median of the innovations."""
        rng = np.random.default_rng(seed)
        shocks = rng.exponential(1.0, 2300) - 1.0
        y = np.zeros(2300)
        for t in range(1, 2300):
            y[t] = 0.6 * y[t - 1] + shocks[t]
        y, shocks = y[300:], shocks[300:]
        median_forecast_mae = float(np.mean(np.abs(shocks[1000:] - (np.log(2.0) - 1.0))))

        result = gate_theoretical_bounds(
            model_mae=median_forecast_mae, y_train=y[:1000], n_test=1000
        )

        # E|e - median| of an exponential variable is log 2
        assert result.details["theoretical_mae"] == pytest.approx(np.log(2.0), rel=0.08)
        assert result.status == GateStatus.PASS


class TestASeasonLongerThanTheLags:
    """The lags must reach the season, and the gate says so when they do not."""

    def test_the_check_is_an_f_test_of_the_further_lags(self) -> None:
        for name, y_train in SERIES.items():
            details = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=100).details
            top = min(10 + 10, (len(y_train) - details["ar_order"]) // 4)

            assert details["adequacy_lags"] == top, name
            assert details["adequacy_p_value"] == pytest.approx(
                further_lags_p_value(y_train, details["ar_order"], top), rel=1e-6
            ), name
            assert details["ar1_assumption_warning"] is (details["adequacy_p_value"] < 0.01)

    def test_a_season_of_twelve_with_ten_lags_is_warn_not_halt(self) -> None:
        """Seed 3 of the review: the forecast with the innovations as errors was HALTed."""
        y, innovations = lagged_path(0.7, 12, 2000, 3)
        y_train, oracle_mae = y[:1000], float(np.mean(np.abs(innovations[1000:])))

        result = gate_theoretical_bounds(model_mae=oracle_mae, y_train=y_train, n_test=1000)

        assert oracle_mae < result.threshold
        assert result.status == GateStatus.WARN
        assert result.details["ar1_assumption_warning"] is True
        assert result.details["adequacy_p_value"] < 1e-6
        assert "max_lag" in result.recommendation

    def test_with_the_season_among_the_lags_it_passes_and_a_leak_halts(self) -> None:
        y, innovations = lagged_path(0.7, 12, 2000, 4)
        y_train, oracle_mae = y[:1000], float(np.mean(np.abs(innovations[1000:])))

        result = gate_theoretical_bounds(
            model_mae=oracle_mae, y_train=y_train, n_test=1000, max_lag=12
        )
        leaked = gate_theoretical_bounds(
            model_mae=0.5 * oracle_mae, y_train=y_train, n_test=1000, max_lag=12
        )

        assert result.details["ar_order"] == 12
        assert result.details["max_lag"] == 12
        assert result.details["ar1_assumption_warning"] is False
        assert result.status == GateStatus.PASS
        assert result.details["theoretical_mae"] == pytest.approx(np.sqrt(2 / np.pi), rel=0.05)
        assert leaked.status == GateStatus.HALT

    def test_the_rule_with_more_lags_equals_the_statsmodels_fit(self) -> None:
        y_train = lagged_path(0.7, 12, 600, 5)[0]
        expected = expected_rule(y_train, 200, max_lag=24)

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=200, max_lag=24)

        assert result.details["ar_order"] == expected["ar_order"]
        assert result.threshold == pytest.approx(expected["threshold"], rel=1e-8)

    @pytest.mark.parametrize(("rows", "seed"), [(31, 12), (60, 140)])
    def test_a_weekly_series_too_short_for_seven_lags(self, rows: int, seed: int) -> None:
        """
        Two cases of the review. With 31 rows the residuals were fewer than 30 and the
        check was skipped as if it had passed; with 60 rows it ran with too many degrees
        of freedom. Both were HALT below the threshold.
        """
        y_train = lagged_path(0.8, 7, rows, seed)[0]

        result = gate_theoretical_bounds(model_mae=0.01, y_train=y_train, n_test=30)

        assert result.details["ar_order"] < 7
        assert result.details["ar1_assumption_warning"] is True
        assert result.status == GateStatus.WARN


class TestVolatilityThatClusters:
    """Absolute errors that depend on one another have a mean that varies more."""

    @staticmethod
    def switching(seed: int, n: int = 1000) -> np.ndarray:
        """Gaussian noise whose standard deviation is 1 or 3, changing with probability 0.02."""
        rng = np.random.default_rng([73, seed])
        state = np.zeros(n + 300, dtype=int)
        for t in range(1, n + 300):
            state[t] = state[t - 1] if rng.random() > 0.02 else 1 - state[t - 1]
        return (rng.standard_normal(n + 300) * np.where(state == 1, 3.0, 1.0))[300:]

    def test_the_check_is_a_ljung_box_test_of_the_absolute_residuals(self) -> None:
        y_train = self.switching(0)[:500]

        details = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=500).details

        assert details["ar_order"] == 0
        absolute = np.abs(y_train - np.mean(y_train) - np.median(y_train - np.mean(y_train)))
        reference = acorr_ljungbox(absolute, lags=[details["adequacy_lags"]])
        assert details["margin_p_value"] == pytest.approx(float(reference["lb_pvalue"].iloc[0]))
        assert details["margin_assumption_warning"] is True

    def test_a_correct_forecast_below_the_threshold_is_warn_not_halt(self) -> None:
        """Of the first 40 such series, the zero forecast fell below the threshold in 3."""
        statuses = []
        for seed in range(40):
            y = self.switching(seed)
            zero_forecast_mae = float(np.mean(np.abs(y[500:])))
            result = gate_theoretical_bounds(
                model_mae=zero_forecast_mae, y_train=y[:500], n_test=500
            )
            statuses.append((zero_forecast_mae < result.threshold, result.status))

        below = [status for is_below, status in statuses if is_below]
        assert len(below) == 3
        assert set(below) == {GateStatus.WARN}

    def test_independent_absolute_errors_raise_no_flag(self) -> None:
        for name, y_train in SERIES.items():
            details = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=100).details
            assert details["margin_assumption_warning"] is False, name


class TestAMarginTooWideToDecide:
    """When no MAE could HALT, the gate says that it cannot tell."""

    Y_TRAIN = np.random.default_rng(0).standard_normal(1000)

    def test_one_forecast_is_too_few(self) -> None:
        """With ``n_test=1`` the threshold was -0.27: an MAE of 0 passed, and so did -0.1."""
        result = gate_theoretical_bounds(model_mae=0.0, y_train=self.Y_TRAIN, n_test=1)

        assert result.threshold < 0
        assert result.status == GateStatus.SKIP
        assert "cannot tell" in result.message
        assert "n_test" in result.recommendation

    def test_an_mae_above_the_bound_still_passes(self) -> None:
        result = gate_theoretical_bounds(model_mae=5.0, y_train=self.Y_TRAIN, n_test=1)

        assert result.status == GateStatus.PASS

    @pytest.mark.parametrize(("n_test", "status"), [(1, "WARN"), (29, "WARN"), (30, "HALT")])
    def test_fewer_than_thirty_forecasts_cannot_halt(self, n_test: int, status: str) -> None:
        """
        Innovations of -1, 0 and 1 with probabilities 0.45, 0.10 and 0.45. One forecast
        in ten has an error of exactly 0, and with ``n_test=1`` that was a HALT: the
        margin is a normal approximation, which one error does not support.
        """
        rng = np.random.default_rng(0)
        y_train = rng.choice([-1.0, 0.0, 1.0], size=1000, p=[0.45, 0.10, 0.45])

        result = gate_theoretical_bounds(model_mae=0.0, y_train=y_train, n_test=n_test)

        assert result.threshold > 0
        assert result.status.name == status
        assert result.details["few_forecasts_warning"] is (n_test < 30)
        if n_test < 30:
            assert f"mean of {n_test} forecast error(s), fewer than 30" in result.message
            assert "at least 30 forecasts" in result.recommendation

    def test_without_n_test_the_number_of_forecasts_is_not_judged(self) -> None:
        with pytest.warns(FutureWarning, match="without n_test"):
            result = gate_theoretical_bounds(model_mae=0.0, y_train=SERIES["AR(1) 0.7"])

        assert result.details["few_forecasts_warning"] is False
        assert result.status == GateStatus.HALT

    @pytest.mark.parametrize("bad", [-0.1, -1e-12, float("-inf"), float("nan")])
    def test_a_negative_mae_is_refused(self, bad: float) -> None:
        with pytest.raises(ValueError, match="model_mae"):
            gate_theoretical_bounds(model_mae=bad, y_train=self.Y_TRAIN, n_test=100)

    @pytest.mark.parametrize(
        ("alpha", "status"),
        [(1e-20, GateStatus.HALT), (np.float32(1e-8), GateStatus.HALT), (1e-300, GateStatus.SKIP)],
    )
    def test_a_very_small_alpha_gives_a_finite_margin(
        self, alpha: float, status: GateStatus
    ) -> None:
        """
        ``ppf(1 - 1e-20)`` is infinite: the threshold was -inf and an MAE of 0 passed.

        The quantile of 1e-20 is 9.3 and that of 1e-300 is 37: with the second the
        margin is wider than the bound, which is a SKIP and not a PASS.
        """
        y_train = SERIES["AR(1) 0.7"]
        expected = expected_rule(y_train, 10**9, alpha=float(alpha))

        result = gate_theoretical_bounds(model_mae=0.0, y_train=y_train, n_test=10**9, alpha=alpha)

        assert np.isfinite(result.threshold)
        assert result.details["margin"] == pytest.approx(expected["margin"], rel=1e-8)
        assert result.status == status

    def test_a_constant_series_with_a_small_alpha(self) -> None:
        """An infinite quantile times a spread of zero was NaN."""
        result = gate_theoretical_bounds(
            model_mae=0.0, y_train=np.ones(100), n_test=10, alpha=1e-20
        )

        assert result.threshold == 0.0
        assert result.status == GateStatus.PASS


class TestToleranceOfOneOrMore:
    """Through 2.5.0 such a value could not HALT; now it is the ratio."""

    Y_TRAIN = SERIES["AR(1) 0.7"]

    @pytest.mark.parametrize("tolerance", [1.0, 1.5, 3])
    def test_a_halt_comes_with_a_notice(self, tolerance: float) -> None:
        with pytest.warns(FutureWarning, match="could not HALT") as caught:
            result = gate_theoretical_bounds(
                model_mae=0.0, y_train=self.Y_TRAIN, tolerance=tolerance, n_test=100
            )

        assert result.status == GateStatus.HALT
        assert "float('inf')" in str(caught[0].message)

    def test_a_pass_comes_without(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gate_theoretical_bounds(
                model_mae=5.0, y_train=self.Y_TRAIN, tolerance=1.0, n_test=100
            )

        assert result.status == GateStatus.PASS

    def test_the_default_and_infinity_come_without(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            halted = gate_theoretical_bounds(model_mae=0.0, y_train=self.Y_TRAIN, n_test=100)
            off = gate_theoretical_bounds(
                model_mae=0.0, y_train=self.Y_TRAIN, tolerance=float("inf"), n_test=100
            )

        assert halted.status == GateStatus.HALT
        assert halted.details["tolerance"] == 1.1
        assert off.status == GateStatus.PASS


class TestMaxLagAndTheSeries:
    """``max_lag`` is keyword-only and checked; the series must be real."""

    Y_TRAIN = SERIES["AR(2) 1.2, -0.5"]

    @pytest.mark.parametrize("bad", [-1, 2.5, "10", True, None, float("nan")])
    def test_max_lag_must_be_an_integer_of_at_least_zero(self, bad: object) -> None:
        with pytest.raises(ValueError, match="max_lag"):
            gate_theoretical_bounds(model_mae=1.0, y_train=self.Y_TRAIN, n_test=50, max_lag=bad)  # type: ignore[arg-type]

    def test_max_lag_caps_the_order(self) -> None:
        orders = [
            gate_theoretical_bounds(
                model_mae=1.0, y_train=self.Y_TRAIN, n_test=50, max_lag=cap
            ).details["ar_order"]
            for cap in (0, 1, np.int8(2), 10)
        ]

        assert orders[:2] == [0, 1]
        assert orders[2] == 2
        assert orders[3] >= 2

    def test_complex_values_are_refused(self) -> None:
        with pytest.raises(ValueError, match="y_train must hold real numbers"):
            gate_theoretical_bounds(model_mae=1.0, y_train=np.full(100, 1j), n_test=50)
