"""
Reference tests for ``gate_suspicious_improvement`` with ``actuals`` (issue 113).

The gate HALTs a model more than 20% better than persistence. For a stationary AR(1) with
coefficient ``phi`` the conditional mean, the best forecast there is, improves on
persistence by ``1 - sqrt((1 + phi) / 2)`` in RMSE: 29.3% at ``phi = 0``. Release 2.5.0
HALTed it in 100% of series of 500 rows at ``phi = 0`` and in 37.4% at ``phi = 0.3`` (audit
of 2026-12-08, C05 CVG-09;
``docs/audits/evidence_2.6.0/gates/suspicious_improvement_oracle.py``).

With ``actuals`` the gate measures the model against a forecast from the series' own past.
The expected values below are closed forms of AR(1) theory and ``statsmodels`` fits.

The second half of the file holds the cases of the review of the first version (PR 173):
units and level, exact fits, skewed series, long horizons, a season longer than the
lags, regimes, and the arguments.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from statsmodels.tsa.ar_model import AutoReg, ar_select_order

from temporalcv.gates import GateStatus, gate_suspicious_improvement, run_gates_stratified


def ar_path(coefficients: tuple[float, ...], n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """An AR(p) path of ``n`` values after a burn-in of 300, and its innovations."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n + 300)
    path = np.zeros(n + 300)
    for t in range(len(coefficients), n + 300):
        path[t] = sum(c * path[t - lag - 1] for lag, c in enumerate(coefficients)) + shocks[t]
    return path[300:], shocks[300:]


def maes(y: np.ndarray, errors: np.ndarray, horizon: int = 1) -> tuple[float, float]:
    """MAE of a forecast with these errors, and of persistence, over the rows that have one."""
    model = float(np.mean(np.abs(errors[horizon:])))
    persistence = float(np.mean(np.abs(y[horizon:] - y[:-horizon])))
    return model, persistence


PHIS = [0.0, 0.3, 0.5, 0.9]


class TestExpectedImprovement:
    """``expected_improvement`` is what the conditional mean gains over persistence."""

    @pytest.mark.parametrize("phi", PHIS)
    @pytest.mark.parametrize(
        ("metric", "closed_form"),
        [
            ("RMSE", lambda rho: 1 - np.sqrt((1 + rho) / 2)),
            ("MAE", lambda rho: 1 - np.sqrt((1 + rho) / 2)),  # Gaussian: MAE is 0.798 RMSE
            ("MSE", lambda rho: 1 - (1 + rho) / 2),
        ],
    )
    def test_closed_form_of_an_ar1(self, phi: float, metric: str, closed_form) -> None:
        """Persistence has MSE ``2 g (1 - phi)`` and the conditional mean ``g (1 - phi^2)``."""
        y, _ = ar_path((phi,), 20_000, 21)

        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, metric_name=metric, actuals=y
        )

        assert result.details["expected_improvement"] == pytest.approx(closed_form(phi), abs=0.01)
        assert result.details["lag_autocorrelation"] == pytest.approx(phi, abs=0.02)

    @pytest.mark.parametrize("phi", [0.3, 0.5, 0.9])
    def test_closed_form_two_steps_ahead(self, phi: float) -> None:
        """Two steps ahead the autocorrelation that counts is ``phi ** 2``."""
        y, _ = ar_path((phi,), 20_000, 22)

        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, metric_name="RMSE", actuals=y, horizon=2
        )

        expected = 1 - np.sqrt((1 + phi**2) / 2)
        assert result.details["expected_improvement"] == pytest.approx(expected, abs=0.01)
        assert result.details["lag_autocorrelation"] == pytest.approx(phi**2, abs=0.02)
        assert result.details["horizon"] == 2

    @pytest.mark.parametrize("coefficients", [(0.0,), (0.6,), (1.2, -0.5), (-0.4,)])
    @pytest.mark.parametrize("metric", ["MAE", "RMSE"])
    def test_equals_a_statsmodels_autoregression(
        self, coefficients: tuple[float, ...], metric: str
    ) -> None:
        """Fitted to the rows it is scored on; for MAE, about the median of its residuals."""
        y, _ = ar_path(coefficients, 400, 23)
        selected = ar_select_order(y, maxlag=10, ic="aic", trend="c").ar_lags
        order = max(selected) if selected else 0
        start = max(order, 1)
        if order:
            residuals = AutoReg(y, lags=order, trend="c").fit().resid
        else:
            residuals = y[start:] - y[start:].mean()
        persistence = y[start:] - y[start - 1 : -1]
        if metric == "MAE":
            ratio = np.mean(np.abs(residuals - np.median(residuals))) / np.mean(np.abs(persistence))
        else:
            ratio = np.sqrt(np.mean(residuals**2) / np.mean(persistence**2))

        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, metric_name=metric, actuals=y
        )

        assert result.details["ar_order"] == order
        assert result.details["reference_ratio"] == pytest.approx(float(ratio), rel=1e-8)
        assert result.details["expected_improvement"] == pytest.approx(1 - float(ratio), rel=1e-7)
        assert result.details["n_actuals"] == 400

    def test_a_random_walk_leaves_the_rule_of_2_5_0(self) -> None:
        """On a random walk persistence is the best forecast: nothing is expected."""
        walk = np.cumsum(np.random.default_rng(24).standard_normal(5000))

        result = gate_suspicious_improvement(model_metric=0.9, baseline_metric=1.0, actuals=walk)

        assert result.details["expected_improvement"] == pytest.approx(0.0, abs=0.005)
        assert result.details["halt_above"] == pytest.approx(0.20, abs=0.005)
        assert result.details["warn_above"] == pytest.approx(0.10, abs=0.005)

    def test_a_series_with_two_lags(self) -> None:
        """
        AR(2) with coefficients 1.2 and -0.5: variance 3.704, lag-1 autocorrelation 0.8.

        Persistence has MSE ``2 * 3.704 * 0.2 = 1.481`` and the conditional mean 1, so
        the conditional mean improves the RMSE by ``1 - sqrt(1 / 1.481)`` = 17.8%. One
        lag alone would give ``1 - sqrt(0.9)`` = 5.1%.
        """
        y, _ = ar_path((1.2, -0.5), 20_000, 25)

        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, metric_name="RMSE", actuals=y
        )

        assert result.details["expected_improvement"] == pytest.approx(0.178, abs=0.01)
        assert result.details["ar_order"] >= 2


class TestTheLevels:
    """HALT when the model's error is more than ``threshold`` below the own-past forecast's."""

    Y = ar_path((0.3,), 500, 31)[0]

    @pytest.mark.parametrize(("threshold", "warn_threshold"), [(0.20, 0.10), (0.5, 0.25)])
    def test_levels_follow_the_formula(self, threshold: float, warn_threshold: float) -> None:
        expected = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, actuals=self.Y
        ).details["expected_improvement"]

        result = gate_suspicious_improvement(
            model_metric=0.9,
            baseline_metric=1.0,
            threshold=threshold,
            warn_threshold=warn_threshold,
            actuals=self.Y,
        )

        halt_above = 1 - (1 - expected) * (1 - threshold)
        assert result.details["halt_above"] == pytest.approx(halt_above)
        assert result.details["warn_above"] == pytest.approx(
            1 - (1 - expected) * (1 - warn_threshold)
        )
        assert result.threshold == result.details["halt_above"]

    def test_the_status_follows_the_levels(self) -> None:
        details = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, actuals=self.Y
        ).details
        halt_above, warn_above = details["halt_above"], details["warn_above"]

        def status(improvement: float) -> GateStatus:
            return gate_suspicious_improvement(
                model_metric=1.0 - improvement, baseline_metric=1.0, actuals=self.Y
            ).status

        assert status(halt_above + 0.001) == GateStatus.HALT
        assert status(halt_above - 0.001) == GateStatus.WARN
        assert status(warn_above + 0.001) == GateStatus.WARN
        assert status(warn_above - 0.001) == GateStatus.PASS
        assert status(details["expected_improvement"]) == GateStatus.PASS

    def test_improvement_beyond_expected(self) -> None:
        """A model as good as the own-past forecast is 0 beyond it; a perfect one is 1."""
        expected = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, actuals=self.Y
        ).details["expected_improvement"]

        level = gate_suspicious_improvement(
            model_metric=1.0 - expected, baseline_metric=1.0, actuals=self.Y
        )
        perfect = gate_suspicious_improvement(model_metric=0.0, baseline_metric=1.0, actuals=self.Y)

        assert level.details["improvement_beyond_expected"] == pytest.approx(0.0, abs=1e-12)
        assert perfect.details["improvement_beyond_expected"] == pytest.approx(1.0)
        assert perfect.status == GateStatus.HALT

    def test_the_messages_name_the_expectation(self) -> None:
        halted = gate_suspicious_improvement(model_metric=0.2, baseline_metric=1.0, actuals=self.Y)
        passed = gate_suspicious_improvement(model_metric=0.9, baseline_metric=1.0, actuals=self.Y)

        assert halted.message.startswith("Model 80.0% better than baseline (max: ")
        assert "a forecast from the series' own past is expected to be" in halted.message
        assert "is reasonable" in passed.message
        assert halted.metric_value == pytest.approx(0.8)

    def test_infinite_thresholds_switch_the_levels_off(self) -> None:
        off = float("inf")

        result = gate_suspicious_improvement(
            model_metric=0.0, baseline_metric=1.0, threshold=off, warn_threshold=off, actuals=self.Y
        )

        assert result.status == GateStatus.PASS
        assert result.details["halt_above"] == off

    @pytest.mark.parametrize(
        "series",
        [np.arange(50.0), np.tile([-1.0, 1.0], 250), 5.0 * 0.95 ** np.arange(60.0)],
        ids=["line", "alternating", "decay"],
    )
    @pytest.mark.parametrize("metric", ["MAE", "RMSE", "MSE"])
    def test_a_series_the_autoregression_fits_exactly(
        self, series: np.ndarray, metric: str
    ) -> None:
        """
        No error is left to be below: a perfect forecast is what the series' own past
        gives. The line was a HALT, because least squares left a residual of 1e-16.
        """
        persistence = np.diff(series)
        baseline = float(
            np.mean(np.abs(persistence)) if metric == "MAE" else np.mean(persistence**2)
        )
        baseline = float(np.sqrt(baseline)) if metric == "RMSE" else baseline

        result = gate_suspicious_improvement(
            model_metric=0.0, baseline_metric=baseline, metric_name=metric, actuals=series
        )

        assert result.status == GateStatus.PASS
        assert result.details["reference_ratio"] == 0.0
        assert result.details["expected_improvement"] == 1.0
        assert result.details["halt_above"] == 1.0
        assert result.details["improvement_beyond_expected"] == 0.0

    @pytest.mark.parametrize("metric", ["MAE", "RMSE", "MSE"])
    def test_a_series_fitted_nearly_exactly_is_not_fitted_exactly(self, metric: str) -> None:
        """
        Alternating values with noise of 1e-8. The share of the persistence error that
        is left is 1e-8 (1e-16 for MSE), and one minus it rounds to an improvement of
        1.0: judged on that, a forecast with no error at all passed.
        """
        rng = np.random.default_rng(0)
        series = np.tile([-1.0, 1.0], 250) + 1e-8 * rng.standard_normal(500)
        persistence = np.diff(series)
        baseline = float(
            np.mean(np.abs(persistence)) if metric == "MAE" else np.mean(persistence**2)
        )
        baseline = float(np.sqrt(baseline)) if metric == "RMSE" else baseline

        result = gate_suspicious_improvement(
            model_metric=0.0, baseline_metric=baseline, metric_name=metric, actuals=series
        )

        assert 0.0 < result.details["reference_ratio"] < 1e-7
        assert result.status == GateStatus.HALT


class TestTheConditionalMeanAndTheLeak:
    """The defect, on one series per coefficient."""

    @pytest.mark.parametrize("phi", PHIS)
    def test_the_conditional_mean_passes(self, phi: float) -> None:
        y, innovations = ar_path((phi,), 500, 41)
        model_mae, persistence_mae = maes(y, innovations)

        result = gate_suspicious_improvement(
            model_metric=model_mae, baseline_metric=persistence_mae, actuals=y
        )

        assert result.status == GateStatus.PASS
        closed_form = 1 - np.sqrt((1 + phi) / 2)
        assert result.metric_value == pytest.approx(closed_form, abs=0.04)
        assert result.details["expected_improvement"] == pytest.approx(closed_form, abs=0.04)

    def test_white_noise_was_a_halt_and_still_is_without_actuals(self) -> None:
        """The mean forecast of white noise is 29% better than persistence."""
        y, innovations = ar_path((0.0,), 500, 41)
        model_mae, persistence_mae = maes(y, innovations)
        assert 1 - model_mae / persistence_mae > 0.20  # the rule of 2.5.0

        with pytest.warns(FutureWarning, match="without actuals"):
            without = gate_suspicious_improvement(
                model_metric=model_mae, baseline_metric=persistence_mae
            )

        assert without.status == GateStatus.HALT
        assert "actuals=" in without.recommendation
        assert "random walk" in without.recommendation

    @pytest.mark.parametrize("phi", PHIS)
    def test_half_the_weight_on_the_outcome_halts(self, phi: float) -> None:
        """Errors half the innovations: an improvement of 51% (phi 0.9) to 65% (phi 0)."""
        y, innovations = ar_path((phi,), 500, 41)
        model_mae, persistence_mae = maes(y, 0.5 * innovations)

        result = gate_suspicious_improvement(
            model_metric=model_mae, baseline_metric=persistence_mae, actuals=y
        )

        assert result.status == GateStatus.HALT
        assert result.metric_value == pytest.approx(1 - 0.5 * np.sqrt((1 + phi) / 2), abs=0.04)

    def test_two_steps_ahead(self) -> None:
        """``y[t] - 0.25 * y[t - 2] = e[t] + 0.5 * e[t - 1]`` for an AR(1) with 0.5."""
        y, innovations = ar_path((0.5,), 500, 42)
        errors = innovations + 0.5 * np.concatenate(([0.0], innovations[:-1]))
        model_mae, persistence_mae = maes(y, errors, horizon=2)

        informed = gate_suspicious_improvement(
            model_metric=model_mae, baseline_metric=persistence_mae, actuals=y, horizon=2
        )
        leaked = gate_suspicious_improvement(
            model_metric=0.5 * model_mae, baseline_metric=persistence_mae, actuals=y, horizon=2
        )

        with pytest.warns(FutureWarning, match="without actuals"):
            plain = gate_suspicious_improvement(
                model_metric=model_mae, baseline_metric=persistence_mae
            )
        assert plain.status == GateStatus.HALT
        assert informed.status == GateStatus.PASS
        assert leaked.status == GateStatus.HALT


class TestWithoutActuals:
    """A call without ``actuals`` gives the results of 2.5.0, and a ``FutureWarning``."""

    @pytest.mark.parametrize(
        ("model_metric", "status", "message", "threshold"),
        [
            (0.75, GateStatus.HALT, "Model 25.0% better than baseline (max: 20%)", 0.20),
            (0.85, GateStatus.WARN, "Model 15.0% better than baseline - verify carefully", 0.10),
            (0.95, GateStatus.PASS, "Improvement 5.0% is reasonable", 0.20),
        ],
    )
    def test_statuses_messages_and_thresholds(
        self, model_metric: float, status: GateStatus, message: str, threshold: float
    ) -> None:
        with pytest.warns(FutureWarning, match="without actuals") as caught:
            result = gate_suspicious_improvement(model_metric=model_metric, baseline_metric=1.0)

        assert (result.status, result.message, result.threshold) == (status, message, threshold)
        assert set(result.details) == {"model_mae", "baseline_mae", "improvement_ratio"}
        warning = str(caught[0].message)
        assert "close to a random walk" in warning
        assert "required in 3.0.0" in warning
        assert caught[0].filename == __file__  # the warning points at the caller

    def test_the_halt_and_the_warn_say_what_the_threshold_assumes(self) -> None:
        for model_metric in (0.75, 0.85):
            with pytest.warns(FutureWarning, match="without actuals"):
                recommendation = gate_suspicious_improvement(
                    model_metric=model_metric, baseline_metric=1.0
                ).recommendation
            assert "close to a random walk" in recommendation
            assert "pass actuals=" in recommendation

    def test_any_metric_name_is_accepted(self) -> None:
        with pytest.warns(FutureWarning, match="without actuals"):
            result = gate_suspicious_improvement(
                model_metric=0.95, baseline_metric=1.0, metric_name="MAPE"
            )

        assert "model_mape" in result.details

    def test_a_skip_applies_no_threshold_and_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = gate_suspicious_improvement(model_metric=0.9, baseline_metric=0.0)

        assert result.status == GateStatus.SKIP

    def test_a_call_with_actuals_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=ar_path((0.3,), 200, 51)[0]
            )


class TestArguments:
    """What the series arguments accept."""

    Y = ar_path((0.3,), 200, 51)[0]

    def test_actuals_and_horizon_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            gate_suspicious_improvement(0.9, 1.0, 0.2, 0.1, "MAE", self.Y)  # type: ignore[misc]

    @pytest.mark.parametrize("horizon", [1, 3])
    def test_too_few_values_are_refused(self, horizon: int) -> None:
        """30 forecast origins that do not overlap: 31 values per step of the horizon."""
        needed = 31 * horizon
        with pytest.raises(ValueError, match=f"at least 31 \\* horizon = {needed} values"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=self.Y[: needed - 1], horizon=horizon
            )

        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, actuals=self.Y[:needed], horizon=horizon
        )
        assert result.details["n_actuals"] == needed

    def test_two_columns_are_refused(self) -> None:
        with pytest.raises(ValueError, match="actuals must be one-dimensional"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=np.zeros((40, 2))
            )

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_values_that_are_not_finite_are_refused(self, bad: float) -> None:
        y = self.Y.copy()
        y[7] = bad
        with pytest.raises(ValueError, match="actuals"):
            gate_suspicious_improvement(model_metric=0.9, baseline_metric=1.0, actuals=y)

    def test_a_constant_series_is_refused(self) -> None:
        with pytest.raises(ValueError, match="persistence has no error on it"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=np.full(50, 3.0)
            )

    def test_a_series_that_repeats_every_horizon_rows_is_refused(self) -> None:
        """Persistence two steps ahead has no error on a series of period 2."""
        with pytest.raises(ValueError, match="does not change over 2 row"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=np.tile([0.0, 1.0], 50), horizon=2
            )

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, "1", None])
    def test_horizon_must_be_a_positive_integer(self, bad: object) -> None:
        with pytest.raises(ValueError, match="horizon"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=self.Y, horizon=bad
            )  # type: ignore[arg-type]

    def test_a_horizon_without_actuals_is_refused(self) -> None:
        with pytest.raises(ValueError, match="horizon=2 has an effect only together with actuals"):
            gate_suspicious_improvement(model_metric=0.9, baseline_metric=1.0, horizon=2)

    def test_a_max_lag_without_actuals_is_refused(self) -> None:
        with pytest.raises(ValueError, match="max_lag=12 has an effect only together with actuals"):
            gate_suspicious_improvement(model_metric=0.9, baseline_metric=1.0, max_lag=12)

    @pytest.mark.parametrize("bad", [-1, 2.5, "10", True, None])
    def test_max_lag_must_be_an_integer_of_at_least_zero(self, bad: object) -> None:
        with pytest.raises(ValueError, match="max_lag"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=self.Y, max_lag=bad
            )  # type: ignore[arg-type]

    @pytest.mark.parametrize("horizon", [np.int8(1), np.uint8(2), np.int64(1)])
    def test_a_numpy_integer_is_a_horizon(self, horizon: np.integer) -> None:
        """``n - horizon`` overflowed for ``np.int8(1)`` and 500 rows."""
        y = ar_path((0.5,), 500, 52)[0]

        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, actuals=y, horizon=horizon
        )

        assert result.details["horizon"] == int(horizon)
        assert type(result.details["horizon"]) is int

    @pytest.mark.parametrize("bad", [None, 3, ["MAE"], b"MAE"])
    @pytest.mark.parametrize("with_actuals", [True, False])
    def test_the_metric_name_must_be_a_string(self, bad: object, with_actuals: bool) -> None:
        """``None.upper()`` was an AttributeError."""
        keywords = {"actuals": self.Y} if with_actuals else {}
        with pytest.raises(ValueError, match="metric_name must be a string"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, metric_name=bad, **keywords
            )  # type: ignore[arg-type]

    def test_complex_actuals_are_refused(self) -> None:
        with pytest.raises(ValueError, match="actuals must hold real numbers"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=np.full(60, 1j)
            )

    def test_the_metric_must_be_known_when_actuals_is_given(self) -> None:
        with pytest.raises(ValueError, match="metric_name must be one of"):
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, metric_name="MAPE", actuals=self.Y
            )

    def test_the_metric_name_is_read_in_any_case_of_letters(self) -> None:
        lower = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, metric_name="rmse", actuals=self.Y
        )
        upper = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, metric_name="RMSE", actuals=self.Y
        )

        assert lower.details["expected_improvement"] == upper.details["expected_improvement"]
        assert "model_rmse" in lower.details

    def test_a_baseline_of_zero_is_still_a_skip(self) -> None:
        result = gate_suspicious_improvement(model_metric=0.9, baseline_metric=0.0, actuals=self.Y)

        assert result.status == GateStatus.SKIP

    def test_a_list_is_accepted(self) -> None:
        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, actuals=list(self.Y)
        )

        assert result.details["n_actuals"] == 200


class TestStratifiedReport:
    """``run_gates_stratified`` judges each regime against the own-past forecast on its rows."""

    def test_the_documented_example(self) -> None:
        """The conditional mean of an AR(1) with 0.5; 2.5.0 reported WARN for two regimes."""
        rng = np.random.default_rng(0)
        y = np.zeros(601)
        for t in range(1, 601):
            y[t] = 0.5 * y[t - 1] + rng.normal()
        actuals, predictions = y[1:], 0.5 * y[:-1]

        report = run_gates_stratified(
            overall_gates=[], actuals=actuals, predictions=predictions, regimes="auto"
        )

        assert report.status == "PASS"
        improvements, expected = {}, {}
        for regime, regime_report in report.by_regime.items():
            (gate,) = regime_report.gates
            improvements[regime] = round(gate.details["improvement_ratio"], 3)
            expected[regime] = gate.details["expected_improvement"]
            assert gate.details["expectation_from"] == "regime"
            assert gate.details["expectation_rows"] == gate.details["n_rows"]
            # The model is the forecast the reference estimates: nothing beyond it
            assert abs(gate.details["improvement_beyond_expected"]) < 0.005
        # The improvements are those of 2.5.0; two of them are above its 10% WARN level
        assert improvements == {"HIGH": 0.185, "LOW": 0.132, "MED": 0.094}
        # What the series' own past gains differs from regime to regime, as they do
        assert expected == pytest.approx({"HIGH": 0.1876, "LOW": 0.1355, "MED": 0.0946}, abs=2e-4)

    def test_white_noise_and_its_mean_forecast(self) -> None:
        """Every regime improves on persistence by more than 20%, and none is a HALT."""
        y = np.random.default_rng(3).standard_normal(500)

        report = run_gates_stratified(
            overall_gates=[], actuals=y, predictions=np.zeros(500), regimes="auto"
        )

        gates = [regime_report.gates[0] for regime_report in report.by_regime.values()]
        assert len(gates) == 3
        assert all(gate.details["improvement_ratio"] > 0.20 for gate in gates)
        assert all(gate.status != GateStatus.HALT for gate in gates)
        assert report.status != "HALT"

    def test_a_leak_is_still_a_halt_in_every_regime(self) -> None:
        y, innovations = ar_path((0.3,), 500, 61)

        report = run_gates_stratified(
            overall_gates=[], actuals=y, predictions=y - 0.5 * innovations, regimes="auto"
        )

        assert report.status == "HALT"
        for regime_report in report.by_regime.values():
            assert regime_report.gates[0].status == GateStatus.HALT

    def test_a_series_too_short_to_estimate_is_judged_by_the_thresholds(self) -> None:
        """30 rows: the per-regime gate runs as it did in 2.5.0, without the estimate."""
        y = np.random.default_rng(4).standard_normal(30)
        labels = np.array(["A"] * 15 + ["B"] * 15)

        report = run_gates_stratified(
            overall_gates=[], actuals=y, predictions=np.zeros(30), regimes=labels
        )

        for regime_report in report.by_regime.values():
            (gate,) = regime_report.gates
            assert "expected_improvement" not in gate.details
            assert gate.threshold in (0.20, 0.10)

    def test_the_library_does_not_warn_itself(self) -> None:
        """Too short for an estimate, the thresholds are applied: without the FutureWarning."""
        y = np.random.default_rng(4).standard_normal(30)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run_gates_stratified(
                overall_gates=[],
                actuals=y,
                predictions=np.zeros(30),
                regimes=np.array(["A"] * 15 + ["B"] * 15),
            )
            run_gates_stratified(
                overall_gates=[], actuals=np.tile(y, 4), predictions=np.zeros(120), regimes="auto"
            )

    def test_a_correct_forecast_in_a_regime_where_persistence_is_poor(self) -> None:
        """
        White noise, regimes by the size of the previous value. After a large value
        persistence is far off, and the mean forecast is 70% better there. Judged
        against the series-wide expectation of 29%, that regime was a HALT.
        """
        y = np.random.default_rng(0).standard_normal(5000)
        previous = np.abs(np.concatenate(([0.0], y[:-1])))
        labels = np.where(previous > 2, "BIG", np.where(previous < 0.2, "SMALL", "MID"))

        report = run_gates_stratified(
            overall_gates=[], actuals=y, predictions=np.zeros(5000), regimes=labels
        )

        big = report.by_regime["BIG"].gates[0]
        assert big.details["improvement_ratio"] == pytest.approx(0.70, abs=0.01)
        assert big.details["expected_improvement"] == pytest.approx(0.70, abs=0.01)
        assert big.status == GateStatus.PASS
        assert report.status == "PASS"

    def test_a_leak_in_one_regime_only(self) -> None:
        """
        Persistence everywhere, but 30% of the outcome where the previous value is
        small. Persistence is nearly the best forecast there, so 30% is a leak; under
        the series-wide expectation of 29% it passed.
        """
        y = np.random.default_rng(0).standard_normal(5000)
        lagged = np.concatenate(([0.0], y[:-1]))
        previous = np.abs(lagged)
        labels = np.where(previous > 2, "BIG", np.where(previous < 0.2, "SMALL", "MID"))
        predictions = np.where(previous < 0.2, 0.3 * y, lagged)

        report = run_gates_stratified(
            overall_gates=[], actuals=y, predictions=predictions, regimes=labels
        )

        small = report.by_regime["SMALL"].gates[0]
        assert small.details["improvement_ratio"] == pytest.approx(0.30, abs=0.01)
        assert small.details["expected_improvement"] < 0.02
        assert small.status == GateStatus.HALT
        assert report.by_regime["BIG"].gates[0].status == GateStatus.PASS
        assert report.status == "HALT"

    def test_one_early_change_and_then_a_plateau(self) -> None:
        """The run raised: the rows kept for the fit had no persistence error left."""
        y = np.r_[0.0, np.ones(49)]

        report = run_gates_stratified(
            overall_gates=[], actuals=y, predictions=np.ones(50), regimes=np.array(["A"] * 50)
        )
        alone = gate_suspicious_improvement(model_metric=0.0, baseline_metric=1 / 49, actuals=y)

        assert report.by_regime["A"].gates[0].status == GateStatus.PASS
        assert alone.status == GateStatus.PASS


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


class TestUnitsAndLevel:
    """A change of units or of level changes neither the expectation nor the decision."""

    SERIES = {
        "AR(1) 0.3": ar_path((0.3,), 500, 31)[0],
        "AR(2)": ar_path((1.2, -0.5), 400, 23)[0],
        "alternating": np.tile([-1.0, 1.0], 250),
        "random walk": np.cumsum(np.random.default_rng(24).standard_normal(300)),
    }

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("metric", ["MAE", "RMSE", "MSE"])
    @pytest.mark.parametrize("factor", [1e-14, 1e-3, 1e6, 1e120])
    def test_units(self, name: str, metric: str, factor: float) -> None:
        """Times 1e-14 the alternating series lost its lag and a 70% improvement HALTed."""
        y = self.SERIES[name]
        power = 2 if metric == "MSE" else 1
        base = gate_suspicious_improvement(
            model_metric=0.7, baseline_metric=1.0, metric_name=metric, actuals=y
        )

        scaled = gate_suspicious_improvement(
            model_metric=0.7 * factor**power,
            baseline_metric=factor**power,
            metric_name=metric,
            actuals=y * factor,
        )

        assert scaled.status == base.status
        assert scaled.details["ar_order"] == base.details["ar_order"]
        assert scaled.details["reference_ratio"] == pytest.approx(
            base.details["reference_ratio"], rel=1e-7, abs=1e-300
        )

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("level", [-1e6, 1e8])
    def test_level(self, name: str, level: float) -> None:
        y = self.SERIES[name]
        base = gate_suspicious_improvement(model_metric=0.7, baseline_metric=1.0, actuals=y)

        shifted = gate_suspicious_improvement(
            model_metric=0.7, baseline_metric=1.0, actuals=y + level
        )

        assert shifted.status == base.status
        assert shifted.details["ar_order"] == base.details["ar_order"]
        assert shifted.details["reference_ratio"] == pytest.approx(
            base.details["reference_ratio"], rel=1e-5, abs=1e-12
        )


class TestSkewedAndIntermittentSeries:
    """For MAE the forecast to beat is the median, which least squares does not fit."""

    def test_a_series_of_rare_events(self) -> None:
        """
        Independent draws with 10% ones. Forecasting 0 is the best there is and 45%
        better than persistence in MAE; against the mean forecast, which is 0.9% better,
        it was a HALT however long the series.
        """
        y = np.random.default_rng(0).binomial(1, 0.1, 5000).astype(float)
        model_mae, persistence_mae = maes(y, y)  # the errors of the forecast 0

        result = gate_suspicious_improvement(
            model_metric=model_mae, baseline_metric=persistence_mae, actuals=y
        )

        assert result.metric_value == pytest.approx(0.45, abs=0.01)
        assert result.details["expected_improvement"] == pytest.approx(0.45, abs=0.01)
        assert result.status == GateStatus.PASS

    def test_the_mean_stays_the_reference_for_squared_errors(self) -> None:
        """In RMSE the forecast 0 is worse than the mean, and the mean is what is fitted."""
        y = np.random.default_rng(0).binomial(1, 0.1, 5000).astype(float)
        rmse_of_the_mean = float(np.std(y[1:]))
        persistence_rmse = float(np.sqrt(np.mean(np.diff(y) ** 2)))

        result = gate_suspicious_improvement(
            model_metric=rmse_of_the_mean,
            baseline_metric=persistence_rmse,
            metric_name="RMSE",
            actuals=y,
        )

        assert result.details["expected_improvement"] == pytest.approx(
            1 - rmse_of_the_mean / persistence_rmse, abs=0.005
        )
        assert result.status == GateStatus.PASS

    def test_an_outlier_before_the_scored_rows_is_not_fitted(self) -> None:
        """
        ``[1, 0, 0, ...]``: every row that has a persistence forecast is 0, and
        forecasting 0 is exact. The mean was fitted with the first row in it.
        """
        y = np.r_[1.0, np.zeros(49)]

        result = gate_suspicious_improvement(model_metric=0.0, baseline_metric=1 / 49, actuals=y)

        assert result.details["reference_ratio"] == 0.0
        assert result.status == GateStatus.PASS


class TestLongHorizons:
    """Forecast errors ``horizon`` steps ahead overlap: rows are not forecast origins."""

    def test_two_origins_are_refused(self) -> None:
        """
        200 rows of a random walk at ``horizon=100``. The fit estimated that 81% could
        be gained where nothing can, and a forecast with half the outcome in it passed
        in 173 of 200 such series.
        """
        walk = np.random.default_rng(0).standard_normal(200).cumsum()

        with pytest.raises(ValueError, match=r"at least 31 \* horizon = 3100 values, got 200"):
            gate_suspicious_improvement(
                model_metric=0.5, baseline_metric=1.0, actuals=walk, horizon=100
            )

    @pytest.mark.parametrize("horizon", [2, 5, 12])
    def test_with_thirty_origins_a_random_walk_gains_little_and_a_leak_halts(
        self, horizon: int
    ) -> None:
        walk = np.random.default_rng(7).standard_normal(31 * horizon).cumsum()
        persistence = float(np.mean(np.abs(walk[horizon:] - walk[:-horizon])))

        best = gate_suspicious_improvement(
            model_metric=persistence, baseline_metric=persistence, actuals=walk, horizon=horizon
        )
        leaked = gate_suspicious_improvement(
            model_metric=0.5 * persistence,
            baseline_metric=persistence,
            actuals=walk,
            horizon=horizon,
        )

        assert best.details["expected_improvement"] < 0.20
        assert best.status == GateStatus.PASS
        assert leaked.status == GateStatus.HALT

    def test_the_order_is_capped_by_the_origins(self) -> None:
        """372 rows at ``horizon=12``: 30 origins, so 3 lags at most."""
        y = ar_path((0.5, 0.2, 0.1, 0.1), 372, 9)[0]

        result = gate_suspicious_improvement(
            model_metric=0.9, baseline_metric=1.0, actuals=y, horizon=12
        )

        assert result.details["ar_order"] <= 3


class TestASeasonLongerThanTheLags:
    """The lags must reach the season, and the gate says so when they do not."""

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_the_best_forecast_of_a_seasonal_series(self, seed: int) -> None:
        """
        ``y[t] = 0.8 y[t - 12] + e[t]``, 400 rows. Ten lags see none of it: about 30%
        was expected, the forecast with the innovations as errors gains 55% to 58%,
        and that was a HALT.
        """
        y, innovations = lagged_path(0.8, 12, 400, seed)
        model_mae, persistence_mae = maes(y, innovations)

        default = gate_suspicious_improvement(
            model_metric=model_mae, baseline_metric=persistence_mae, actuals=y
        )
        reaching = gate_suspicious_improvement(
            model_metric=model_mae, baseline_metric=persistence_mae, actuals=y, max_lag=12
        )
        leaked = gate_suspicious_improvement(
            model_metric=0.5 * model_mae, baseline_metric=persistence_mae, actuals=y, max_lag=12
        )

        assert default.details["autoregression_adequate"] is False
        assert default.status == GateStatus.WARN
        assert "max_lag" in default.recommendation
        assert reaching.details["ar_order"] == 12
        assert reaching.details["autoregression_adequate"] is True
        assert reaching.details["expected_improvement"] > default.details["expected_improvement"]
        assert reaching.status == GateStatus.PASS
        assert leaked.status == GateStatus.HALT

    def test_max_lag_caps_the_order(self) -> None:
        y = ar_path((1.2, -0.5), 400, 23)[0]

        orders = [
            gate_suspicious_improvement(
                model_metric=0.9, baseline_metric=1.0, actuals=y, max_lag=cap
            ).details["ar_order"]
            for cap in (0, 1, 10)
        ]

        assert orders[:2] == [0, 1]
        assert orders[2] >= 2
