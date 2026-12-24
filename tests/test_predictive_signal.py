"""
The shuffled-target signal test as a finding: ``predictive_signal_test``.

``gate_signal_verification`` reports signal as HALT, and a report that contains it is
HALT for every model that works (audit of 2026-12-08, C09 CLAR-02). Release 2.5.0 adds
the same test as a function that returns the finding, ``has_signal``, and a
``to_gate()`` under which signal is a pass. The gate itself is unchanged; from 2.6.0 it
warns that 3.0.0 removes it (ADR 0003, decision 6; #166).

The expected numbers are computed in this file: the folds, the shuffles and the
p-value are written out by hand from the documented rule, not taken from the gate.
"""

from __future__ import annotations

import dataclasses
import json
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from temporalcv import (
    GateStatus,
    SignalTestResult,
    gate_signal_verification,
    gate_suspicious_improvement,
    gates,
    predictive_signal_test,
    run_gates,
)

# The deprecated gate is tested here until 3.0.0 removes it; TestTheGateIsDeprecated
# records its warning
pytestmark = pytest.mark.filterwarnings(
    "ignore:gate_signal_verification is deprecated:FutureWarning"
)

N_ROWS = 200
FOLD_STARTS = (50, 100, 150)  # three expanding folds of n // 4 = 50 test rows each
FOLD_SIZE = 50


def _ar1(phi: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    series = np.zeros(n)
    for t in range(1, n):
        series[t] = phi * series[t - 1] + rng.standard_normal()
    return series


def _lagged(series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first lag as the only feature."""
    return series[:-1].reshape(-1, 1), series[1:]


def _walk_forward_errors(X: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Absolute out-of-sample errors over the three folds, written out by hand."""
    errors: list[float] = []
    for start in FOLD_STARTS:
        model = LinearRegression().fit(X[:start], target[:start])
        test = slice(start, start + FOLD_SIZE)
        errors.extend(np.abs(target[test] - model.predict(X[test])))
    return np.asarray(errors)


def _by_hand(X: np.ndarray, y: np.ndarray, n_shuffles: int, seed: int) -> dict[str, float]:
    """The test with row-wise shuffles: MAE on the target, on each shuffle, and the p-value."""
    rng = np.random.default_rng(seed)
    mae_model = float(np.mean(_walk_forward_errors(X, y)))
    shuffled = [
        float(np.mean(_walk_forward_errors(X, rng.permutation(y)))) for _ in range(n_shuffles)
    ]
    at_least_as_good = sum(1 for mae in shuffled if mae <= mae_model)
    return {
        "mae_model": mae_model,
        "mae_shuffled": float(np.mean(shuffled)),
        "pvalue": (1 + at_least_as_good) / (1 + n_shuffles),
    }


@pytest.fixture(scope="module")
def with_signal() -> tuple[np.ndarray, np.ndarray]:
    """An AR(1) series with coefficient 0.7 and its first lag: the model has signal."""
    return _lagged(_ar1(0.7, N_ROWS + 1, seed=0))


@pytest.fixture(scope="module")
def without_signal() -> tuple[np.ndarray, np.ndarray]:
    """A target that is independent of the feature: there is nothing to learn."""
    rng = np.random.default_rng(1)
    return rng.standard_normal((N_ROWS, 1)), rng.standard_normal(N_ROWS)


class TestTheNumbersAreTheDocumentedTest:
    """MAE on the target, MAE on the shuffles and the p-value, against a hand computation."""

    @pytest.mark.parametrize("data", ["with_signal", "without_signal"])
    def test_matches_the_hand_computation(self, data: str, request: pytest.FixtureRequest) -> None:
        X, y = request.getfixturevalue(data)
        expected = _by_hand(X, y, n_shuffles=39, seed=7)

        result = predictive_signal_test(
            LinearRegression(), X, y, n_shuffles=39, permutation="iid", rng=7
        )

        assert result.mae_model == pytest.approx(expected["mae_model"], rel=1e-12)
        assert result.mae_shuffled == pytest.approx(expected["mae_shuffled"], rel=1e-12)
        assert result.pvalue == pytest.approx(expected["pvalue"], rel=1e-12)
        assert result.improvement_ratio == pytest.approx(
            1 - expected["mae_model"] / expected["mae_shuffled"], rel=1e-12
        )
        assert result.n_shuffles == 39

    def test_signal_is_found_where_there_is_some(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal

        result = predictive_signal_test(LinearRegression(), X, y, n_shuffles=99, rng=0)

        assert result.has_signal is True
        assert result.pvalue == pytest.approx(1 / 100)  # no shuffle did as well as the target
        assert result.pvalue < result.alpha

    def test_no_signal_is_found_where_there_is_none(
        self, without_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = without_signal

        result = predictive_signal_test(LinearRegression(), X, y, n_shuffles=99, rng=0)

        assert result.has_signal is False
        assert result.pvalue >= result.alpha

    def test_the_effect_size_rule_compares_the_improvement_with_the_threshold(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal

        loose = predictive_signal_test(
            LinearRegression(), X, y, method="effect_size", threshold=0.05, rng=0
        )
        strict = predictive_signal_test(
            LinearRegression(), X, y, method="effect_size", threshold=0.99, rng=0
        )

        assert loose.improvement_ratio == strict.improvement_ratio
        assert 0.05 < loose.improvement_ratio < 0.99
        assert loose.has_signal is True
        assert strict.has_signal is False
        assert loose.n_shuffles == 5  # the default of the effect-size rule


class TestSignalIsAPassInAReport:
    """``to_gate()`` gives a status under which a report HALTs only when something is wrong."""

    def test_signal_is_pass_and_no_signal_is_warn(
        self,
        with_signal: tuple[np.ndarray, np.ndarray],
        without_signal: tuple[np.ndarray, np.ndarray],
    ) -> None:
        found = predictive_signal_test(
            LinearRegression(), *with_signal, n_shuffles=99, rng=0
        ).to_gate()
        missing = predictive_signal_test(
            LinearRegression(), *without_signal, n_shuffles=99, rng=0
        ).to_gate()

        assert (found.name, found.status) == ("predictive_signal", GateStatus.PASS)
        assert (missing.name, missing.status) == ("predictive_signal", GateStatus.WARN)
        assert "Signal present" in found.message
        assert "No detectable signal" in missing.message
        assert "not evidence of leakage" in found.recommendation
        assert "Check the features and the horizon" in missing.recommendation

    def test_the_gate_carries_the_statistic_and_its_level(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal
        by_p = predictive_signal_test(LinearRegression(), X, y, n_shuffles=99, rng=0)
        by_size = predictive_signal_test(
            LinearRegression(), X, y, method="effect_size", threshold=0.1, rng=0
        )

        assert (by_p.to_gate().metric_value, by_p.to_gate().threshold) == (by_p.pvalue, 0.05)
        assert by_size.to_gate().metric_value == by_size.improvement_ratio
        assert by_size.to_gate().threshold == 0.1

    def test_a_working_model_passes_the_report_and_a_leaking_one_halts_it(self) -> None:
        """The audit's prototype: the signal test cannot separate the two; persistence does."""
        series = _ar1(0.95, 203, seed=3)
        y = series[2:-1]
        lags = np.column_stack([series[1:-2], series[:-3]])
        centred_mean = (series[1:-2] + series[2:-1] + series[3:]) / 3  # holds y itself
        persistence_mae = float(
            np.mean(
                np.concatenate([np.abs(np.diff(y))[s - 1 : s - 1 + FOLD_SIZE] for s in FOLD_STARTS])
            )
        )

        reports = {}
        halting_reports = {}
        for name, X in (("clean", lags), ("leaking", np.column_stack([lags, centred_mean]))):
            model_mae = float(np.mean(_walk_forward_errors(X, y)))
            signal = predictive_signal_test(LinearRegression(), X, y, n_shuffles=99, rng=0)
            plausible = gate_suspicious_improvement(
                model_metric=model_mae, baseline_metric=persistence_mae
            )
            assert signal.has_signal is True, name
            reports[name] = run_gates([signal.to_gate(), plausible]).status
            halting_reports[name] = run_gates([signal.to_gate(on_signal="halt"), plausible]).status

        assert reports["clean"] != "HALT"
        assert reports["leaking"] == "HALT"
        # With the gate that HALTs on signal, the report cannot tell them apart.
        assert halting_reports == {"clean": "HALT", "leaking": "HALT"}

    def test_a_misspelled_on_signal_raises(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        result = predictive_signal_test(LinearRegression(), *with_signal, n_shuffles=20, rng=0)

        with pytest.raises(ValueError, match="on_signal must be one of 'pass', 'halt'; got 'Pass'"):
            result.to_gate(on_signal="Pass")  # type: ignore[arg-type]


class TestTheGateIsUnchanged:
    """``gate_signal_verification`` returns what it returned, plus three keys in ``details``.

    ``block_length`` is ``block_size`` under the canon's name (ADR 0003, decision 4).
    """

    KEYS_OF_2_4_1 = {
        "mae_real",
        "mae_shuffled_avg",
        "mae_shuffled_all",
        "improvement_ratio",
        "pvalue",
        "method",
        "n_shuffles",
        "n_shuffles_effective",
        "strict",
        "min_pvalue",
        "n_cv_splits",
        "evaluation_method",
        "permutation",
        "block_size",
    }

    @pytest.mark.parametrize("data", ["with_signal", "without_signal"])
    @pytest.mark.parametrize("method", ["permutation", "effect_size"])
    def test_halt_on_signal_and_pass_without(
        self, data: str, method: str, request: pytest.FixtureRequest
    ) -> None:
        X, y = request.getfixturevalue(data)
        expected_signal = data == "with_signal"

        gate = gate_signal_verification(
            LinearRegression(), X, y, method=method, n_shuffles=99, random_state=0
        )

        assert gate.name == "signal_verification"
        assert gate.status == (GateStatus.HALT if expected_signal else GateStatus.PASS)
        assert set(gate.details) == self.KEYS_OF_2_4_1 | {
            "signal_detected",
            "interpretation",
            "block_length",
        }
        assert gate.details["block_length"] == gate.details["block_size"]
        assert gate.details["signal_detected"] is expected_signal
        assert ("Signal present" in gate.details["interpretation"]) is expected_signal

    def test_the_messages_of_2_4_1(self, with_signal: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = with_signal

        by_p = gate_signal_verification(LinearRegression(), X, y, n_shuffles=99, random_state=0)
        by_size = gate_signal_verification(
            LinearRegression(), X, y, method="effect_size", random_state=0
        )

        assert by_p.message == "Permutation test: p=0.0100 < α=0.05 (model has signal)"
        assert (by_p.metric_value, by_p.threshold) == (pytest.approx(0.01), 0.05)
        assert by_p.recommendation.startswith("Model has predictive signal. Investigate source:")
        assert by_size.message == (
            f"Model beats shuffled by {by_size.details['improvement_ratio']:.1%} (has signal)"
        )
        assert (by_size.metric_value, by_size.threshold) == (
            by_size.details["improvement_ratio"],
            0.05,
        )

    def test_the_gate_is_the_test_read_as_halt_on_signal(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal
        settings = {"n_shuffles": 49, "bootstrap_ci": True, "n_bootstrap": 30}

        gate = gate_signal_verification(LinearRegression(), X, y, **settings, random_state=5)
        same = predictive_signal_test(LinearRegression(), X, y, **settings, rng=5).to_gate(
            on_signal="halt"
        )

        assert dataclasses.asdict(gate) == dataclasses.asdict(same)
        assert {"ci_lower", "ci_upper"} <= set(gate.details)


class TestTheGateIsDeprecated:
    """ADR 0003, decision 6: the gate warns until 3.0.0 removes it (#166)."""

    MESSAGE = (
        "gate_signal_verification is deprecated and will be removed in temporalcv 3.0.0. "
        'predictive_signal_test(model, X, y).to_gate(on_signal="halt") returns the same '
        "gate; .to_gate() returns one that passes when the model has signal."
    )

    def test_each_call_warns_once_naming_the_replacement(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(2):
                gate_signal_verification(LinearRegression(), X, y, n_shuffles=99, random_state=0)

        deprecations = [w for w in caught if w.category is FutureWarning]
        assert [str(w.message) for w in deprecations] == [self.MESSAGE, self.MESSAGE]
        assert [w.filename for w in deprecations] == [__file__, __file__]

    def test_the_replacement_does_not_warn(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = predictive_signal_test(LinearRegression(), X, y, n_shuffles=99, rng=0)
            gate = found.to_gate(on_signal="halt")

        assert (gate.name, gate.status) == ("signal_verification", GateStatus.HALT)

    @pytest.mark.parametrize("random_state", [0, None])
    def test_the_check_on_the_gates_own_cases_fails_when_the_two_differ(
        self,
        random_state: int | None,
        with_signal: tuple[np.ndarray, np.ndarray],
        monkeypatch: pytest.MonkeyPatch,
        signal_gate_checked_against_its_replacement: None,
    ) -> None:
        """The gate's test files run each call, seeded or not, through a check that can fail."""
        X, y = with_signal
        real = gates.predictive_signal_test

        def another_p_value(*args: object, **kwargs: object) -> SignalTestResult:
            return dataclasses.replace(real(*args, **kwargs), pvalue=0.5)  # type: ignore[arg-type]

        monkeypatch.setattr(gates, "predictive_signal_test", another_p_value)

        with pytest.raises(AssertionError, match="the replacement differs"):
            gate_signal_verification(
                LinearRegression(), X, y, n_shuffles=99, random_state=random_state
            )


class TestTheResult:
    def test_it_is_frozen_and_serializable(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        result = predictive_signal_test(LinearRegression(), *with_signal, n_shuffles=20, rng=0)

        assert isinstance(result, SignalTestResult)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.has_signal = False  # type: ignore[misc]
        as_dict = json.loads(json.dumps(result.to_dict()))
        assert as_dict["has_signal"] is True
        assert as_dict["n_shuffles"] == 20
        assert len(as_dict["details"]["mae_shuffled_all"]) == 20

    def test_the_gate_gets_its_own_copy_of_the_details(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        result = predictive_signal_test(LinearRegression(), *with_signal, n_shuffles=20, rng=0)

        gate = result.to_gate()
        gate.details["pvalue"] = -1.0

        assert result.details["pvalue"] == result.pvalue

    def test_the_callers_model_is_not_fitted(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        model = LinearRegression()

        predictive_signal_test(model, *with_signal, n_shuffles=20, rng=0)

        assert not hasattr(model, "coef_")

    def test_settings_after_y_are_keyword_only(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal

        with pytest.raises(TypeError, match="positional"):
            predictive_signal_test(LinearRegression(), X, y, 20)  # type: ignore[misc]


class TestWarningsPointAtTheCaller:
    """A warning names the line of the user's call, through either entry point."""

    def test_too_few_shuffles_for_the_level(
        self, with_signal: tuple[np.ndarray, np.ndarray]
    ) -> None:
        X, y = with_signal

        with pytest.warns(UserWarning, match="can never HALT at alpha=0.05") as from_test:
            predictive_signal_test(LinearRegression(), X, y, n_shuffles=5, rng=0)
        with pytest.warns(UserWarning, match="can never HALT at alpha=0.05") as from_gate:
            gate_signal_verification(LinearRegression(), X, y, n_shuffles=5, random_state=0)

        assert [w.filename for w in from_test] == [__file__]
        # The gate warns first that it is deprecated (#166), then as the test does
        assert [w.category for w in from_gate] == [FutureWarning, UserWarning]
        assert [w.filename for w in from_gate] == [__file__, __file__]
