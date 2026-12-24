"""
Monte Carlo rates of the gates on forecasts that are correct.

Tier 2: statistical calibration tests.

A gate that HALTs a correct forecast is wrong in the direction that costs trust. Each
class states a design, the rate measured with a large simulation
(``docs/audits/evidence_2.6.0/gates/``), and the rate of release 2.5.0 on the same design.
Bands are four standard errors wide, and every series has its own fixed seed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from temporalcv.gates import (
    GateStatus,
    gate_residual_diagnostics,
    gate_suspicious_improvement,
    gate_theoretical_bounds,
    run_gates_stratified,
)


def ar_path(
    coefficients: tuple[float, ...], n: int, rng: np.random.Generator, laplace: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """An AR(p) path of ``n`` values after a burn-in of 300, and its innovations (variance 1)."""
    size = n + 300
    shocks = rng.laplace(0.0, 1.0 / np.sqrt(2.0), size) if laplace else rng.standard_normal(size)
    path = np.zeros(n + 300)
    for t in range(len(coefficients), n + 300):
        path[t] = sum(c * path[t - lag - 1] for lag, c in enumerate(coefficients)) + shocks[t]
    return path[300:], shocks[300:]


def standard_error(rate: float, series: int) -> float:
    """Standard error of an observed rate when the true rate is ``rate``."""
    return float(np.sqrt(rate * (1.0 - rate) / series))


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestResidualDiagnosticsOnZeroMeanResiduals:
    """
    ``gate_residual_diagnostics`` with its defaults on AR(1) residuals whose mean is zero.

    200 rows; only the test of the mean can HALT. Measured over 20,000 series per
    coefficient (``residual_mean_test.py``): 5.5% at 0, 5.9% at 0.6 and 7.1% at 0.9.
    Release 2.5.0, whose test assumed independent residuals: 4.9%, 32.5% and 65.7%.
    """

    SERIES = 600
    ROWS = 200

    def halt_rate(self, coefficient: float, shift: float = 0.0) -> float:
        halts = 0
        for seed in range(self.SERIES):
            rng = np.random.default_rng([132, int(round(coefficient * 100)), seed])
            residuals, _ = ar_path((coefficient,), self.ROWS, rng)
            halts += gate_residual_diagnostics(residuals + shift).status == GateStatus.HALT
        return halts / self.SERIES

    @pytest.mark.parametrize("coefficient", [0.0, 0.6])
    def test_halt_rate_is_the_level(self, coefficient: float) -> None:
        """Inside 0.05 plus or minus four standard errors (0.014 to 0.086)."""
        rate = self.halt_rate(coefficient)

        assert abs(rate - 0.05) <= 4 * standard_error(0.05, self.SERIES), rate

    def test_halt_rate_near_a_unit_root_is_at_most_twice_the_level(self) -> None:
        """At coefficient 0.9 the test is oversized (7.1%); 2.5.0 HALTed 65.7%."""
        rate = self.halt_rate(0.9)

        assert rate <= 0.10, rate

    @pytest.mark.parametrize(("coefficient", "measured"), [(0.0, 0.84), (0.6, 0.81), (0.9, 0.66)])
    def test_a_mean_three_standard_errors_from_zero_is_found(
        self, coefficient: float, measured: float
    ) -> None:
        """
        Power is 84%, 81% and 66% over 20,000 series; the normal limit gives 85%.

        The standard error is the exact one of the mean of 200 values of an AR(1). At
        coefficient 0.9 the test is inconclusive in 17% of series, which costs power.
        """
        k = np.arange(1, self.ROWS)
        weights = 1.0 + 2.0 * float(np.sum((1.0 - k / self.ROWS) * coefficient**k))
        shift = 3.0 * float(np.sqrt(weights / ((1.0 - coefficient**2) * self.ROWS)))

        rate = self.halt_rate(coefficient, shift)

        assert rate >= measured - 4 * standard_error(measured, self.SERIES), rate

    def test_white_noise_is_flagged_by_one_of_three_tests_at_most_15_percent(self) -> None:
        """Three tests at 5% each: WARN or HALT in 14.5% of 20,000 series (3 x 5% is 15%)."""
        flagged = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in range(self.SERIES):
                noise = np.random.default_rng([132, 7, seed]).standard_normal(self.ROWS)
                flagged += gate_residual_diagnostics(noise).status != GateStatus.PASS
        rate = flagged / self.SERIES

        assert rate <= 0.15 + 4 * standard_error(0.15, self.SERIES), rate
        assert rate >= 0.05, rate

    def test_a_season_the_lags_do_not_reach_is_not_a_bias_halt(self) -> None:
        """
        ``x[t] = 0.8 x[t - 12] + e[t]``, 240 rows, the default ``max_lag=10``.

        Measured over 20,000 series: HALT in 0.0% (2.5.0: 46.3%), and the test of the
        mean inconclusive in 100.0%.
        """
        series = self.SERIES // 3
        halts = inconclusive = 0
        for seed in range(series):
            shocks = np.random.default_rng([132, 12, seed]).standard_normal(540)
            path = np.zeros(540)
            for t in range(12, 540):
                path[t] = 0.8 * path[t - 12] + shocks[t]
            result = gate_residual_diagnostics(path[300:])
            halts += result.status == GateStatus.HALT
            inconclusive += "mean_zero" in result.details["inconclusive_tests"]

        assert halts == 0
        assert inconclusive >= 0.98 * series

    def test_a_random_walk_is_halted_no_more_often_than_the_level(self) -> None:
        """Residuals without a mean: HALT in 4.8% of 20,000 series (2.5.0: 94.5%)."""
        halts = 0
        for seed in range(self.SERIES):
            walk = np.cumsum(np.random.default_rng([132, 1, seed]).standard_normal(self.ROWS))
            halts += gate_residual_diagnostics(walk).status == GateStatus.HALT
        rate = halts / self.SERIES

        assert rate <= 0.05 + 4 * standard_error(0.05, self.SERIES), rate


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestTheoreticalBoundsOnTheOracle:
    """
    ``gate_theoretical_bounds`` on the forecast whose errors are the true innovations.

    The first rows of a series are ``y_train``; the oracle's MAE is the mean absolute
    innovation of the rest. Measured over 20,000 series per case
    (``theoretical_bounds_oracle.py``), HALT rates of release 2.5.0 and now:

    - Gaussian AR(1), 100 + 100 rows: 13.3 to 14.2%, now 0.2 to 0.3%
    - Laplace AR(1), 500 + 500 rows: 56.8 to 58.1%, now at most 0.1%
    - AR(2) with coefficients 1.2 and -0.5, 500 + 500 rows: 76.2%, now 0.0%
    - Gaussian AR(1), 1,000 + 50 rows: 17.1%, now 0.4%
    - a season of 12 with 150 + 100 rows: 99.7%, now 0.0% (and WARN in 67.7%)
    - noise with a switching standard deviation, 500 + 500 rows: 49.5%, now 0.5%
    """

    SERIES = 600

    def tally(self, results: list[GateStatus]) -> dict[GateStatus, float]:
        return {status: results.count(status) / len(results) for status in GateStatus}

    def rates(
        self,
        coefficients: tuple[float, ...],
        n_train: int,
        n_test: int,
        *,
        laplace: bool = False,
        error_scale: float = 1.0,
        pass_n_test: bool = True,
        tolerance: float = 1.1,
        series: int | None = None,
        **keywords: int,
    ) -> dict[GateStatus, float]:
        statuses = []
        if pass_n_test:
            keywords["n_test"] = n_test
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for seed in range(series or self.SERIES):
                rng = np.random.default_rng([128, n_train, n_test, seed])
                y, innovations = ar_path(coefficients, n_train + n_test, rng, laplace)
                mae = float(np.mean(np.abs(error_scale * innovations[n_train:])))
                statuses.append(
                    gate_theoretical_bounds(
                        model_mae=mae, y_train=y[:n_train], tolerance=tolerance, **keywords
                    ).status
                )
        return self.tally(statuses)

    @pytest.mark.parametrize("coefficient", [0.0, 0.7, 0.95])
    def test_gaussian_oracle_at_200_rows_is_halted_in_fewer_than_5_percent(
        self, coefficient: float
    ) -> None:
        """The acceptance line of issue 128."""
        rates = self.rates((coefficient,), 100, 100)

        assert rates[GateStatus.HALT] < 0.05, rates

    def test_the_call_of_2_5_0_is_under_5_percent_too(self) -> None:
        """Without ``n_test`` the margin is narrower: 1.0% of 20,000 series (2.5.0: 14.2%)."""
        rates = self.rates((0.7,), 100, 100, pass_n_test=False)

        assert rates[GateStatus.HALT] < 0.05, rates

    def test_with_a_tolerance_of_one_the_rate_is_at_most_alpha(self) -> None:
        """
        ``tolerance=1`` leaves the sampling margin alone, at the level ``alpha`` = 0.05.

        Measured: 2.4 to 2.9% at this size. Below the level, because the residuals of a
        fitted autoregression are a little smaller than the errors of a forecast; above
        1%, so the margin has not switched the gate off.
        """
        rates = self.rates((0.7,), 100, 100, tolerance=1.0)
        not_pass = 1.0 - rates[GateStatus.PASS]

        assert not_pass <= 0.05 + 4 * standard_error(0.05, self.SERIES), rates
        assert not_pass >= 0.01, rates

    def test_laplace_oracle(self) -> None:
        rates = self.rates((0.7,), 500, 500, laplace=True)

        assert rates[GateStatus.HALT] < 0.05, rates

    def test_oracle_of_a_series_with_two_lags(self) -> None:
        rates = self.rates((1.2, -0.5), 500, 500)

        assert rates[GateStatus.HALT] < 0.05, rates
        assert rates[GateStatus.WARN] < 0.05, rates

    def test_oracle_with_a_short_test_period(self) -> None:
        rates = self.rates((0.7,), 1000, 50)

        assert rates[GateStatus.HALT] < 0.05, rates

    @pytest.mark.parametrize("coefficients", [(0.7,), (1.2, -0.5)])
    def test_a_forecast_with_half_its_weight_on_the_outcome_is_halted(
        self, coefficients: tuple[float, ...]
    ) -> None:
        """
        Errors half the innovations: HALT in 97.3 to 97.4% of 20,000 series (2.5.0: 100%).

        The rest is WARN, from the two checks at the 1% level each; PASS in 0.0%.
        """
        rates = self.rates(coefficients, 100, 100, error_scale=0.5)

        assert rates[GateStatus.HALT] >= 0.973 - 4 * standard_error(0.973, self.SERIES), rates
        assert rates[GateStatus.PASS] <= 0.01, rates

    def test_a_season_the_lags_do_not_reach_is_warn_for_the_oracle_and_the_leak(self) -> None:
        """
        ``y[t] = 0.8 y[t - 12] + e[t]``, 150 + 100 rows, the default ``max_lag=10``.

        Over 20,000 series the oracle is HALT in 0.0% and WARN in 67.7% (2.5.0: HALT in
        99.7%), and the leak is WARN in 100.0%: the gate says that it cannot tell.
        """
        season = (0.0,) * 11 + (0.8,)
        series = self.SERIES // 3

        oracle = self.rates(season, 150, 100, series=series)
        leak = self.rates(season, 150, 100, series=series, error_scale=0.5)

        assert oracle[GateStatus.HALT] <= 0.01, oracle
        assert abs(oracle[GateStatus.WARN] - 0.677) <= 4 * standard_error(0.677, series), oracle
        assert leak[GateStatus.HALT] <= 0.01, leak
        assert leak[GateStatus.WARN] >= 0.98, leak

    def test_with_max_lag_at_the_season_the_oracle_passes_and_the_leak_halts(self) -> None:
        """Over 20,000 series: the oracle HALT in 0.1%, the leak HALT in 97.3%."""
        season = (0.0,) * 11 + (0.8,)
        series = self.SERIES // 3

        oracle = self.rates(season, 150, 100, series=series, max_lag=12)
        leak = self.rates(season, 150, 100, series=series, error_scale=0.5, max_lag=12)

        assert oracle[GateStatus.HALT] <= 0.02, oracle
        assert oracle[GateStatus.PASS] >= 0.95, oracle
        assert leak[GateStatus.HALT] >= 0.973 - 4 * standard_error(0.973, series), leak

    def test_volatility_that_clusters_is_a_warn(self) -> None:
        """
        Gaussian noise whose standard deviation is 1 or 3, in spells of 50 rows on average.

        500 + 500 rows, forecast by 0. The absolute errors are autocorrelated, so the
        margin is too small. Over 20,000 series the oracle is HALT in 0.5% and WARN in
        16.6% (2.5.0: HALT in 49.5%), and the leak is HALT in 0.6% and WARN in 97.4%.
        """
        series = self.SERIES // 3
        oracle, leak = [], []
        for seed in range(series):
            rng = np.random.default_rng([128, 3, seed])
            state = np.cumsum(rng.random(1300) < 0.02) % 2
            y = (rng.standard_normal(1300) * np.where(state == 1, 3.0, 1.0))[300:]
            mae = float(np.mean(np.abs(y[500:])))
            oracle.append(
                gate_theoretical_bounds(model_mae=mae, y_train=y[:500], n_test=500).status
            )
            leak.append(
                gate_theoretical_bounds(model_mae=0.5 * mae, y_train=y[:500], n_test=500).status
            )
        oracle_rates, leak_rates = self.tally(oracle), self.tally(leak)

        assert oracle_rates[GateStatus.HALT] <= 0.005 + 4 * standard_error(0.005, series)
        assert oracle_rates[GateStatus.WARN] <= 0.166 + 4 * standard_error(0.166, series)
        assert leak_rates[GateStatus.PASS] <= 0.03, leak_rates
        assert leak_rates[GateStatus.WARN] >= 0.974 - 4 * standard_error(0.974, series)

    @pytest.mark.parametrize(("n_test", "halt_at_most"), [(1, 0.0), (5, 0.0), (30, 0.02)])
    def test_few_forecasts_with_errors_that_are_often_zero(
        self, n_test: int, halt_at_most: float
    ) -> None:
        """
        Innovations of -1, 0 and 1 with probabilities 0.45, 0.10 and 0.45; 1,000 training rows.

        With one forecast the error is exactly 0 in a tenth of the series, below any
        threshold: over 20,000 series (``theoretical_bounds_short_test.py``) release
        2.5.0 HALTs 10.3% of them and, with 5 forecasts, 8.4%. Below 30 forecasts the
        gate now gives WARN (10.2% and 4.3%), and with 30 it HALTs 0.4%.
        """
        statuses = []
        for seed in range(self.SERIES):
            rng = np.random.default_rng([128, 9, n_test, seed])
            y = rng.choice([-1.0, 0.0, 1.0], size=1000 + n_test, p=[0.45, 0.10, 0.45])
            mae = float(np.mean(np.abs(y[1000:])))
            statuses.append(
                gate_theoretical_bounds(model_mae=mae, y_train=y[:1000], n_test=n_test).status
            )
        rates = self.tally(statuses)

        assert rates[GateStatus.HALT] <= halt_at_most, rates
        if n_test == 1:
            assert abs(rates[GateStatus.WARN] - 0.10) <= 4 * standard_error(0.10, self.SERIES)


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestSuspiciousImprovementOnTheConditionalMean:
    """
    ``gate_suspicious_improvement`` on the conditional mean of an AR(1), against persistence.

    The acceptance line of issue 113: at 500 rows the gate HALTs the conditional mean in
    at most 5% of series for coefficients 0, 0.3, 0.5 and 0.9, and still HALTs a forecast
    with half its weight on the outcome. Measured over 4,000 series per coefficient
    (``suspicious_improvement_oracle.py``): with ``actuals``, HALT in 0.0% and WARN in
    0.0% everywhere; without it, as in release 2.5.0, HALT in 100.0%, 37.4%, 0.0% and 0.0%.
    The leak is HALTed in 99.7% to 99.9% of series and WARN in the rest.
    """

    SERIES = 300
    ROWS = 500

    def statuses(
        self, coefficient: float, *, error_scale: float = 1.0, with_actuals: bool = True
    ) -> dict[GateStatus, float]:
        counts = dict.fromkeys(GateStatus, 0)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "gate_suspicious_improvement was called without")
            for seed in range(self.SERIES):
                rng = np.random.default_rng([113, int(round(coefficient * 100)), seed])
                y, innovations = ar_path((coefficient,), self.ROWS, rng)
                model_mae = float(np.mean(np.abs(error_scale * innovations[1:])))
                persistence_mae = float(np.mean(np.abs(np.diff(y))))
                keywords = {"actuals": y} if with_actuals else {}
                result = gate_suspicious_improvement(
                    model_metric=model_mae, baseline_metric=persistence_mae, **keywords
                )
                counts[result.status] += 1
        return {status: count / self.SERIES for status, count in counts.items()}

    @pytest.mark.parametrize("coefficient", [0.0, 0.3, 0.5, 0.9])
    def test_the_conditional_mean_is_halted_in_at_most_5_percent(self, coefficient: float) -> None:
        rates = self.statuses(coefficient)

        assert rates[GateStatus.HALT] <= 0.05, rates
        assert rates[GateStatus.WARN] <= 0.05, rates

    @pytest.mark.parametrize("coefficient", [0.0, 0.3, 0.5, 0.9])
    def test_half_the_weight_on_the_outcome_is_halted(self, coefficient: float) -> None:
        rates = self.statuses(coefficient, error_scale=0.5)

        assert rates[GateStatus.HALT] >= 0.998 - 4 * standard_error(0.998, self.SERIES), rates
        assert rates[GateStatus.PASS] == 0.0, rates

    def test_without_actuals_the_mean_forecast_of_white_noise_is_halted(self) -> None:
        """What the docstring says of the call without ``actuals``: the rule of 2.5.0."""
        rates = self.statuses(0.0, with_actuals=False)

        assert rates[GateStatus.HALT] >= 0.95, rates

    @pytest.mark.parametrize(("coefficient", "warn_at_most"), [(0.0, 0.02), (0.3, 0.02)])
    def test_the_stratified_report_does_not_halt_the_conditional_mean(
        self, coefficient: float, warn_at_most: float
    ) -> None:
        """
        ``run_gates_stratified`` takes the worst of three per-regime gates.

        Release 2.5.0: HALT in 100% of series at coefficient 0 and in 85% at 0.3. Now, over
        4,000 series: HALT in 0.0% and WARN in 0.0%, each regime being judged against
        what the series' own past predicts on its rows.
        """
        series = self.SERIES // 2
        halts = warns = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for seed in range(series):
                rng = np.random.default_rng([113, 7, int(round(coefficient * 100)), seed])
                y, innovations = ar_path((coefficient,), self.ROWS, rng)
                report = run_gates_stratified(
                    overall_gates=[], actuals=y, predictions=y - innovations, regimes="auto"
                )
                halts += report.status == "HALT"
                warns += report.status == "WARN"

        assert halts / series <= 0.05, halts
        assert warns / series <= warn_at_most, warns

    def test_a_season_the_lags_do_not_reach_is_warn_and_with_max_lag_it_is_judged(self) -> None:
        """
        ``y[t] = 0.8 y[t - 12] + e[t]``, 400 rows; the best forecast and a leak.

        Measured over 4,000 series. Default ``max_lag=10``: the best forecast is WARN in
        100.0% and HALT in 0.0% (2.5.0: HALT in 100.0%), and so is the leak. With
        ``max_lag=12``: the best forecast is PASS in 100.0% and the leak HALT in 99.3%.
        """
        series = self.SERIES // 2
        default = dict.fromkeys(GateStatus, 0)
        reaching = dict.fromkeys(GateStatus, 0)
        leaked = dict.fromkeys(GateStatus, 0)
        for seed in range(series):
            shocks = np.random.default_rng([113, 12, seed]).standard_normal(700)
            path = np.zeros(700)
            for t in range(12, 700):
                path[t] = 0.8 * path[t - 12] + shocks[t]
            y, innovations = path[300:], shocks[300:]
            model_mae = float(np.mean(np.abs(innovations[1:])))
            persistence_mae = float(np.mean(np.abs(np.diff(y))))
            default[
                gate_suspicious_improvement(
                    model_metric=model_mae, baseline_metric=persistence_mae, actuals=y
                ).status
            ] += 1
            reaching[
                gate_suspicious_improvement(
                    model_metric=model_mae, baseline_metric=persistence_mae, actuals=y, max_lag=12
                ).status
            ] += 1
            leaked[
                gate_suspicious_improvement(
                    model_metric=0.5 * model_mae,
                    baseline_metric=persistence_mae,
                    actuals=y,
                    max_lag=12,
                ).status
            ] += 1

        assert default[GateStatus.HALT] == 0, default
        assert default[GateStatus.WARN] >= 0.98 * series, default
        assert reaching[GateStatus.PASS] >= 0.98 * series, reaching
        assert leaked[GateStatus.HALT] / series >= 0.993 - 4 * standard_error(0.993, series), leaked

    def test_a_long_horizon_with_thirty_one_rows_per_step(self) -> None:
        """
        A random walk forecast 12 steps ahead, 372 rows. Persistence is the best forecast.

        Measured over 4,000 series: it is HALTed in 0.0%, and a forecast with half its
        weight on the outcome in 99.8%.
        """
        series = self.SERIES // 2
        halted_best = halted_leak = 0
        for seed in range(series):
            walk = np.cumsum(np.random.default_rng([113, 372, seed]).standard_normal(372))
            persistence_mae = float(np.mean(np.abs(walk[12:] - walk[:-12])))
            best = gate_suspicious_improvement(
                model_metric=persistence_mae,
                baseline_metric=persistence_mae,
                actuals=walk,
                horizon=12,
            )
            leak = gate_suspicious_improvement(
                model_metric=0.5 * persistence_mae,
                baseline_metric=persistence_mae,
                actuals=walk,
                horizon=12,
            )
            halted_best += best.status == GateStatus.HALT
            halted_leak += leak.status == GateStatus.HALT

        assert halted_best == 0
        assert halted_leak / series >= 0.998 - 4 * standard_error(0.998, series), halted_leak

    def test_regimes_in_which_persistence_is_poor_or_good(self) -> None:
        """
        White noise of 5,000 rows, regimes by the size of the previous value.

        Measured over 4,000 series. The forecast 0, the best there is, gains 70% on
        persistence after a large value: the report is HALT in 0.0% (2.5.0: 100.0%).
        A forecast with 30% of the outcome where the previous value is small, and
        persistence elsewhere, is HALT in 99.7%.
        """
        series = 40
        halted_best = halted_leak = 0
        for seed in range(series):
            y = np.random.default_rng([113, 5000, seed]).standard_normal(5000)
            previous = np.concatenate(([0.0], y[:-1]))
            size = np.abs(previous)
            labels = np.where(size > 2.0, "BIG", np.where(size < 0.2, "SMALL", "MID"))
            best = run_gates_stratified(
                overall_gates=[], actuals=y, predictions=np.zeros(5000), regimes=labels
            )
            leak = run_gates_stratified(
                overall_gates=[],
                actuals=y,
                predictions=np.where(labels == "SMALL", 0.3 * y, previous),
                regimes=labels,
            )
            halted_best += best.status == "HALT"
            halted_leak += leak.status == "HALT"

        assert halted_best == 0
        assert halted_leak >= series - 2, halted_leak
