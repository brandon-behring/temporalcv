"""
A validation gate must not report PASS when it has judged nothing.

Covers three ways the 2.3.0 gates failed open (audit 2026-12-08, rows 11, 15 and 24):

- an empty or all-SKIP report was PASS, and a status never equalled its own name;
- a NaN made every ``<`` and ``>`` comparison false, and the gate fell through to PASS;
- a permutation test with too few shuffles could never HALT, and its warning said it could.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from temporalcv.gates import (
    GateResult,
    GateStatus,
    StratifiedValidationReport,
    ValidationReport,
    gate_residual_diagnostics,
    gate_signal_verification,
    gate_suspicious_improvement,
    gate_synthetic_ar1,
    gate_temporal_boundary,
    gate_theoretical_bounds,
    run_gates,
    run_gates_stratified,
)
from temporalcv.guardrails import check_suspicious_improvement
from temporalcv.validators.theoretical import check_against_ar1_bounds

# The calls below are of the rule without ``actuals``, which gives a FutureWarning from 2.6.0
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:gate_suspicious_improvement was called without actuals:FutureWarning"
    ),
    # The deprecated gate, tested here, is checked against its replacement on every call (#166)
    pytest.mark.filterwarnings("ignore:gate_signal_verification is deprecated:FutureWarning"),
    pytest.mark.usefixtures("signal_gate_checked_against_its_replacement"),
]

NON_FINITE = [float("nan"), float("inf"), float("-inf")]


def _gate(status: GateStatus) -> GateResult:
    return GateResult(name=status.name.lower(), status=status, message="test")


def _ar1(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lag-1 feature and target of an AR(1) series."""
    rng = np.random.default_rng(seed)
    series = np.zeros(n + 1)
    for t in range(1, n + 1):
        series[t] = 0.7 * series[t - 1] + rng.standard_normal()
    return series[:-1].reshape(-1, 1).copy(), series[1:].copy()


class NaNModel:
    """A model whose fit diverged: every prediction is NaN."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> NaNModel:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), np.nan)


class NaNOnShuffledTargets:
    """A model that fits the real lag-1 target and diverges on a shuffled one."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> NaNOnShuffledTargets:
        self.diverged = np.corrcoef(X[:, 0], y)[0, 1] < 0.4
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), np.nan) if self.diverged else 0.7 * X[:, 0]


class TestNothingJudgedIsNotPass:
    """A report passes only when at least one gate passed."""

    def test_empty_report_is_skip(self) -> None:
        assert run_gates([]).status == "SKIP"

    def test_all_skip_report_is_skip(self) -> None:
        report = run_gates([_gate(GateStatus.SKIP), _gate(GateStatus.SKIP)])
        assert report.status == "SKIP"

    def test_one_pass_among_skips_is_pass(self) -> None:
        report = run_gates([_gate(GateStatus.SKIP), _gate(GateStatus.PASS)])
        assert report.status == "PASS"

    def test_stratified_report_with_no_gate_is_skip(self) -> None:
        values = np.arange(5.0)
        assert (
            run_gates_stratified(
                overall_gates=[], actuals=values, predictions=values, regimes=None
            ).status
            == "SKIP"
        )

    def test_stratified_report_passes_on_a_regime_that_passed(self) -> None:
        report = StratifiedValidationReport(
            overall=ValidationReport(gates=[_gate(GateStatus.SKIP)]),
            by_regime={"LOW": ValidationReport(gates=[_gate(GateStatus.PASS)])},
            regime_counts={"LOW": 20},
            masked_regimes=[],
        )
        assert report.status == "PASS"


class TestStatusEqualsItsName:
    """``status == "HALT"`` and ``status == GateStatus.HALT`` hold for gates and reports."""

    @pytest.mark.parametrize("status", list(GateStatus))
    def test_gate_status_equals_its_name(self, status: GateStatus) -> None:
        assert _gate(status).status == status.name

    @pytest.mark.parametrize("status", list(GateStatus))
    def test_report_status_equals_the_enum(self, status: GateStatus) -> None:
        assert run_gates([_gate(status)]).status == status

    def test_printed_form_is_unchanged(self) -> None:
        # (str, Enum) formats differently on Python 3.10, 3.11 and 3.12 unless it is pinned.
        assert str(GateStatus.HALT) == "GateStatus.HALT"
        assert f"{GateStatus.HALT}" == "GateStatus.HALT"

    def test_serialized_form_is_the_name(self) -> None:
        assert json.loads(json.dumps(_gate(GateStatus.HALT).to_dict()))["status"] == "HALT"


class TestNonFiniteInputRaises:
    """NaN and infinity are refused, not judged."""

    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("argument", ["model_metric", "baseline_metric"])
    def test_suspicious_improvement(self, argument: str, bad: float) -> None:
        metrics = {"model_metric": 0.9, "baseline_metric": 1.0, argument: bad}
        with pytest.raises(ValueError, match=argument):
            gate_suspicious_improvement(**metrics)

    @pytest.mark.parametrize("argument", ["threshold", "warn_threshold"])
    def test_suspicious_improvement_nan_threshold(self, argument: str) -> None:
        with pytest.raises(ValueError, match=argument):
            gate_suspicious_improvement(
                model_metric=0.1, baseline_metric=1.0, **{argument: float("nan")}
            )

    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize(
        "argument", ["train_end_idx", "test_start_idx", "horizon", "extra_gap"]
    )
    def test_temporal_boundary(self, argument: str, bad: float) -> None:
        indices = {"train_end_idx": 99, "test_start_idx": 100, "horizon": 5, "extra_gap": 0}
        with pytest.raises(ValueError, match=argument):
            gate_temporal_boundary(**{**indices, argument: bad})  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_theoretical_bounds_model_mae(self, bad: float) -> None:
        with pytest.raises(ValueError, match="model_mae"):
            gate_theoretical_bounds(model_mae=bad, y_train=_ar1()[1])

    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_theoretical_bounds_y_train(self, bad: float) -> None:
        y_train = _ar1()[1]
        y_train[3] = bad
        with pytest.raises(ValueError, match="y_train"):
            gate_theoretical_bounds(model_mae=0.001, y_train=y_train)

    def test_theoretical_bounds_nan_tolerance(self) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            gate_theoretical_bounds(model_mae=0.001, y_train=_ar1()[1], tolerance=float("nan"))

    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_residual_diagnostics(self, bad: float) -> None:
        residuals = np.random.default_rng(0).standard_normal(100)
        residuals[3] = bad
        with pytest.raises(ValueError, match="residuals"):
            gate_residual_diagnostics(residuals)

    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("argument", ["X", "y"])
    def test_signal_verification(self, argument: str, bad: float) -> None:
        X, y = _ar1()
        (X if argument == "X" else y)[3] = bad
        with pytest.raises(ValueError, match=f"^{argument} contains"):
            gate_signal_verification(LinearRegression(), X, y, n_shuffles=20)

    @pytest.mark.parametrize("method", ["effect_size", "permutation"])
    def test_signal_verification_nan_predictions(self, method: str) -> None:
        X, y = _ar1()
        with pytest.raises(ValueError, match="non-finite"):
            gate_signal_verification(NaNModel(), X, y, n_shuffles=20, method=method)  # type: ignore[arg-type]

    @pytest.mark.parametrize("method", ["effect_size", "permutation"])
    def test_signal_verification_nan_predictions_on_shuffled_targets(self, method: str) -> None:
        # effect_size answered PASS, and permutation counted each NaN as a win for the model
        X, y = _ar1(200)
        with pytest.raises(ValueError, match="non-finite predictions.*shuffled"):
            gate_signal_verification(
                NaNOnShuffledTargets(),
                X,
                y,
                n_shuffles=20,
                method=method,  # type: ignore[arg-type]
                random_state=0,
            )

    def test_signal_verification_nan_threshold(self) -> None:
        X, y = _ar1()
        with pytest.raises(ValueError, match="threshold"):
            gate_signal_verification(
                LinearRegression(), X, y, method="effect_size", threshold=float("nan")
            )

    def test_synthetic_ar1_nan_predictions(self) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            gate_synthetic_ar1(NaNModel(), n_samples=120, random_state=0)

    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_synthetic_ar1_sigma(self, bad: float) -> None:
        with pytest.raises(ValueError, match="sigma must be a finite number"):
            gate_synthetic_ar1(LinearRegression(), n_samples=120, sigma=bad)

    def test_synthetic_ar1_nan_tolerance(self) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            gate_synthetic_ar1(LinearRegression(), n_samples=120, tolerance=float("nan"))

    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("argument", ["model_mse", "phi", "sigma_sq"])
    def test_ar1_bounds(self, argument: str, bad: float) -> None:
        inputs = {"model_mse": 0.1, "phi": 0.9, "sigma_sq": 1.0, argument: bad}
        with pytest.raises(ValueError, match=argument):
            check_against_ar1_bounds(**inputs)

    def test_ar1_bounds_nan_tolerance(self) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            check_against_ar1_bounds(model_mse=0.1, phi=0.9, sigma_sq=1.0, tolerance=float("nan"))

    def test_an_infinite_limit_switches_a_check_off(self) -> None:
        # It did so before, and it is the plain way to say "no limit"
        off = float("inf")
        results = [
            gate_synthetic_ar1(LinearRegression(), n_samples=120, tolerance=off, random_state=0),
            gate_theoretical_bounds(model_mae=0.001, y_train=_ar1()[1], tolerance=off),
            gate_suspicious_improvement(
                model_metric=0.1, baseline_metric=1.0, threshold=off, warn_threshold=off
            ),
            check_against_ar1_bounds(model_mse=0.1, phi=0.9, sigma_sq=1.0, tolerance=off),
        ]
        assert all(result.status != GateStatus.HALT for result in results)

    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("argument", ["model_metric", "baseline_metric"])
    def test_guardrail_suspicious_improvement(self, argument: str, bad: float) -> None:
        metrics = {"model_metric": 0.1, "baseline_metric": 1.0, argument: bad}
        with pytest.raises(ValueError, match=argument):
            check_suspicious_improvement(**metrics)

    def test_guardrail_nan_threshold(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            check_suspicious_improvement(
                model_metric=0.1, baseline_metric=1.0, threshold=float("nan")
            )

    @pytest.mark.parametrize("argument", ["actuals", "predictions"])
    def test_stratified_nan(self, argument: str) -> None:
        series = {"actuals": _ar1(60)[1], "predictions": _ar1(60)[1]}
        series[argument][3] = np.nan
        with pytest.raises(ValueError, match=f"^{argument} contains"):
            run_gates_stratified(overall_gates=[], **series, regimes=np.array(["A"] * 60))


class TestPermutationTestThatCannotHalt:
    """The gate HALTs when p < alpha, and the smallest p-value is 1 / (n_shuffles + 1)."""

    @pytest.mark.parametrize(
        ("n_shuffles", "alpha", "strict"),
        [(5, 0.05, False), (19, 0.05, False), (99, 0.01, False), (19, 0.005, True)],
    )
    def test_warns_when_halt_is_impossible(
        self, n_shuffles: int, alpha: float, strict: bool
    ) -> None:
        X, y = _ar1(60)
        with pytest.warns(UserWarning, match="can never HALT"):
            result = gate_signal_verification(
                LinearRegression(), X, y, n_shuffles=n_shuffles, alpha=alpha, strict=strict
            )
        assert result.details["min_pvalue"] >= alpha
        assert result.status == GateStatus.PASS

    @pytest.mark.parametrize(("n_shuffles", "alpha"), [(20, 0.05), (100, 0.01)])
    def test_the_recommended_count_is_silent(self, n_shuffles: int, alpha: float) -> None:
        X, y = _ar1(60)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", "gate_signal_verification is deprecated")
            result = gate_signal_verification(
                LinearRegression(), X, y, n_shuffles=n_shuffles, alpha=alpha
            )
        assert result.details["min_pvalue"] < alpha

    # 1 / (1 / 93) is 92.99999999999999 in floating point
    @pytest.mark.parametrize(("alpha", "smallest"), [(0.05, 20), (0.01, 100), (1 / 93, 93)])
    def test_the_warning_names_the_smallest_count_that_can_halt(
        self, alpha: float, smallest: int
    ) -> None:
        X, y = _ar1(60)
        with pytest.warns(UserWarning, match=rf"n_shuffles >= {smallest}\b"):
            gate_signal_verification(LinearRegression(), X, y, n_shuffles=10, alpha=alpha)

    def test_effect_size_mode_does_not_warn(self) -> None:
        X, y = _ar1(60)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.filterwarnings("ignore", "gate_signal_verification is deprecated")
            gate_signal_verification(LinearRegression(), X, y, method="effect_size")

    def test_effect_size_mode_ignores_alpha(self) -> None:
        X, y = _ar1(60)
        result = gate_signal_verification(LinearRegression(), X, y, method="effect_size", alpha=0)
        assert result.status in (GateStatus.HALT, GateStatus.PASS)

    @pytest.mark.parametrize("alpha", [float("nan"), 0.0, -0.1])
    def test_alpha_that_can_never_be_met_raises(self, alpha: float) -> None:
        X, y = _ar1(60)
        with pytest.raises(ValueError, match="alpha"):
            gate_signal_verification(LinearRegression(), X, y, alpha=alpha)
