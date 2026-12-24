"""
Reference tests for the gates, the regimes and the changepoints (release 2.5.0, group 5).

Each class states one fix of the 2026-12-08 audits, and takes its expected values from a
source other than the function under test: arithmetic done in the test, a stated rule, a
brute-force search, or ``ruptures`` called directly. The designs are the audit's evidence
scripts (``docs/audits/2026-12-08/evidence/``): ``phase2_verify/blockers2.py`` and
``refuter/c9_strat.py`` (stratified gates), ``claims_codex/x03_gap_order.py``,
``x04_block_influence.py``, ``x07_regime_indicators.py``, and
``claims_gemini/g01_g02_changepoint.py`` and ``g08_g09_gates_nonfinite.py``.

Every test here fails on 2.4.1, except the controls that say so.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest
from scipy.signal import lfilter

from temporalcv.changepoint import (
    Changepoint,
    classify_regimes_from_changepoints,
    create_regime_indicators,
    detect_changepoints,
    detect_changepoints_pelt,
    detect_changepoints_variance,
)
from temporalcv.cv import walk_forward_evaluate
from temporalcv.diagnostics import compute_dm_influence, gap_sensitivity_analysis
from temporalcv.gates import gate_signal_verification, run_gates_stratified
from temporalcv.regimes import classify_direction_regime, classify_volatility_regime
from temporalcv.stationarity import (
    adf_test,
    check_stationarity,
    difference_until_stationary,
    kpss_test,
    pp_test,
)
from temporalcv.validators.theoretical import check_against_ar1_bounds

# ---------------------------------------------------------------------------------------
# Stratified gates: the exact conditional mean is not halted (C05 CVG-02, draft D9)
# ---------------------------------------------------------------------------------------


def _ar1_as_the_audit_draws_it(seed: int, n: int, phi: float = 0.5) -> np.ndarray:
    """The series of ``phase2_verify/blockers2.py``: x[0] = 0, one normal draw per row."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    return x


class TestStratifiedGatesDoNotHaltTheOracle:
    """
    ``run_gates_stratified(regimes="auto")`` and the forecast ``phi * y[t - 1]``.

    That forecast is the conditional mean: no forecast has a lower expected error. Through
    2.4.1 the report was HALT in 32 of the 50 series.
    """

    def test_oracle_halts_in_fewer_than_5_percent_of_50_series(self) -> None:
        halted = 0
        for seed in range(50):
            x = _ar1_as_the_audit_draws_it(seed, n=600)
            report = run_gates_stratified(
                overall_gates=[], actuals=x[1:], predictions=0.5 * x[:-1], regimes="auto"
            )
            halted += report.status == "HALT"

        assert halted < 0.05 * 50  # the acceptance line; 32 on 2.4.1

    def test_a_forecast_that_sees_the_outcome_is_still_halted(self) -> None:
        """A control: half the weight on the outcome itself, and every series must HALT."""
        for seed in range(50):
            x = _ar1_as_the_audit_draws_it(seed, n=600)
            actual = x[1:]
            leaky = 0.5 * (0.5 * x[:-1]) + 0.5 * actual
            report = run_gates_stratified(
                overall_gates=[], actuals=actual, predictions=leaky, regimes="auto"
            )
            assert report.status == "HALT", f"seed {seed}"

    def test_the_persistence_error_of_a_regime_is_computed_on_its_own_rows(self) -> None:
        """
        By hand, with the regimes given: rows of one regime are not adjacent in time.

        Row t is compared with ``actuals[t - 1]``, whatever the regime of row t - 1.
        Through 2.4.1 the baseline of a regime was the mean absolute difference between
        consecutive rows *of that regime*: for regime "A" below, the differences between
        rows 0, 2, 4, ..., which are two periods apart.
        """
        actuals = np.array([0.0, 5.0, 1.0, 7.0, 2.0, 9.0, 3.0, 11.0, 4.0, 13.0, 5.0, 15.0])
        predictions = actuals + np.array([0.5, -1.0] * 6)
        labels = np.array(["A", "B"] * 6)

        model_error = {"A": [], "B": []}  # type: dict[str, list[float]]
        persistence_error = {"A": [], "B": []}  # type: dict[str, list[float]]
        for t in range(1, len(actuals)):  # row 0 has no persistence forecast
            model_error[labels[t]].append(abs(actuals[t] - predictions[t]))
            persistence_error[labels[t]].append(abs(actuals[t] - actuals[t - 1]))

        report = run_gates_stratified(
            overall_gates=[],
            actuals=actuals,
            predictions=predictions,
            regimes=labels,
            min_n_per_regime=5,
        )

        assert set(report.by_regime) == {"A", "B"}
        for regime in ("A", "B"):
            (gate,) = report.by_regime[regime].gates
            assert gate.name == "suspicious_improvement"
            assert gate.details["n_rows"] == len(model_error[regime])
            assert gate.details["model_mae"] == pytest.approx(np.mean(model_error[regime]))
            assert gate.details["baseline_mae"] == pytest.approx(np.mean(persistence_error[regime]))
        # Regime "A": rows 2, 4, ..., 10. Persistence errors 4, 5, 6, 7, 8 -> 6.0; on
        # 2.4.1 the baseline was mean(|diff([0, 1, 2, 3, 4, 5])|) = 1.0.
        assert report.by_regime["A"].gates[0].details["baseline_mae"] == pytest.approx(6.0)
        assert report.by_regime["A"].gates[0].details["n_rows"] == 5

    def test_auto_regimes_are_the_volatility_regimes_of_the_row_before(self) -> None:
        """``"auto"`` gives the report of the volatility labels moved one row forward."""
        x = _ar1_as_the_audit_draws_it(3, n=300)
        actual, predicted = x[1:], 0.5 * x[:-1]
        same_row = classify_volatility_regime(actual, window=13, basis="changes")
        row_before = np.concatenate((["MED"], same_row[:-1]))

        auto = run_gates_stratified(
            overall_gates=[], actuals=actual, predictions=predicted, regimes="auto"
        )
        explicit = run_gates_stratified(
            overall_gates=[], actuals=actual, predictions=predicted, regimes=row_before
        )

        assert auto.regime_counts == explicit.regime_counts
        for regime, regime_report in explicit.by_regime.items():
            assert auto.by_regime[regime].gates[0].details == regime_report.gates[0].details

    def test_only_the_improvement_gate_runs_per_regime(self) -> None:
        """``gate_theoretical_bounds`` fitted an AR(1) to the scattered rows of a regime."""
        x = _ar1_as_the_audit_draws_it(0, n=600)
        report = run_gates_stratified(
            overall_gates=[], actuals=x[1:], predictions=0.5 * x[:-1], regimes="auto"
        )

        names = {gate.name for regime in report.by_regime.values() for gate in regime.gates}
        assert names == {"suspicious_improvement"}

    @pytest.mark.parametrize(
        ("regimes", "message"),
        [
            ("AUTO", "regimes must be 'auto' or an array"),
            ("volatility", "regimes must be 'auto' or an array"),
            (np.array(["A"] * 10), "one label per row"),
        ],
    )
    def test_a_misspelled_keyword_or_a_short_array_raises(self, regimes: Any, message: str) -> None:
        """Through 2.4.1 a string other than "auto" became a 0-d array of one label."""
        x = _ar1_as_the_audit_draws_it(0, n=100)
        with pytest.raises(ValueError, match=message):
            run_gates_stratified(
                overall_gates=[], actuals=x[1:], predictions=0.5 * x[:-1], regimes=regimes
            )


# ---------------------------------------------------------------------------------------
# No fit changes the caller's model (16 X3; C03 CODE-06; C05 CVG-23)
# ---------------------------------------------------------------------------------------


class CountingModel:
    """The audit's model: no ``get_params``, and it predicts the number of fits so far."""

    def __init__(self) -> None:
        self.n_fits = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> CountingModel:
        self.n_fits += 1
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), float(self.n_fits))


class UncopyableModel(CountingModel):
    """Holds a lock, which ``copy.deepcopy`` cannot copy."""

    def __init__(self) -> None:
        super().__init__()
        self.lock = threading.Lock()


class FailingModel(CountingModel):
    def fit(self, X: np.ndarray, y: np.ndarray) -> FailingModel:
        raise ValueError("the solver did not converge")


class TestEachFitGetsAFreshModel:
    """
    A model fitted once predicts 1, and the target is 0: every error is exactly 1.

    Through 2.4.1 a model that ``sklearn.base.clone`` refused was fitted in place, fold
    after fold: the two gaps scored 2 and 5 in the order they were asked for.
    """

    X = np.arange(100, dtype=float).reshape(-1, 1)
    y = np.zeros(100)

    @pytest.mark.parametrize("gap_range", [[0, 2], [2, 0]])
    def test_gap_sensitivity_does_not_depend_on_the_order_of_the_gaps(
        self, gap_range: list[int]
    ) -> None:
        model = CountingModel()
        result = gap_sensitivity_analysis(model, self.X, self.y, gap_range=gap_range, n_splits=3)

        assert result.gap_values.tolist() == gap_range
        assert result.metrics.tolist() == [1.0, 1.0]  # 2.0 and 5.0 on 2.4.1
        assert model.n_fits == 0  # 6 on 2.4.1

    @pytest.mark.filterwarnings("ignore:gate_signal_verification is deprecated:FutureWarning")
    def test_the_signal_gate_leaves_the_callers_model_unfitted(self) -> None:
        rng = np.random.default_rng(0)
        model = CountingModel()
        gate_signal_verification(
            model, rng.normal(size=(160, 2)), rng.normal(size=160), n_shuffles=10, random_state=0
        )

        assert model.n_fits == 0  # 33 on 2.4.1

    def test_walk_forward_evaluate_fits_a_fresh_model_per_fold(self) -> None:
        model = CountingModel()
        results = walk_forward_evaluate(model, self.X, self.y, n_splits=3, test_size=5)

        assert results.predictions.tolist() == [1.0] * 15  # 1, 2 and 3 by fold on 2.4.1
        assert model.n_fits == 0

    def test_a_model_that_cannot_be_copied_raises(self) -> None:
        with pytest.raises(TypeError, match="Cannot make a fresh copy of a UncopyableModel"):
            gap_sensitivity_analysis(UncopyableModel(), self.X, self.y, gap_range=[0], n_splits=3)

    def test_an_error_of_the_model_is_not_reported_as_a_missing_gap(self) -> None:
        """
        A gap that leaves too few rows is NaN; a ``ValueError`` raised by the model is not.

        Through 2.4.1 the whole evaluation of a gap was inside ``except ValueError``, so
        a model that failed on every fold gave a result of NaN for every gap.
        """
        with pytest.raises(ValueError, match="did not converge"):
            gap_sensitivity_analysis(FailingModel(), self.X, self.y, gap_range=[0, 1], n_splits=3)


# ---------------------------------------------------------------------------------------
# Block influence covers every row (16 X4)
# ---------------------------------------------------------------------------------------


class TestBlockInfluenceCoversTheLastRows:
    """Through 2.4.1 there were ``n // h`` blocks, and the last ``n mod h`` rows were in none."""

    def _errors(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(20261208)
        return rng.normal(size=50), rng.normal(size=50)

    @pytest.mark.parametrize(
        ("spike_row", "its_block"),
        # Row 10 is a control. Row 49 flagged every one of the 12 blocks on 2.4.1.
        [(10, (8, 12)), (49, (48, 50))],
    )
    def test_a_spike_flags_only_the_block_that_contains_it(
        self, spike_row: int, its_block: tuple[int, int]
    ) -> None:
        errors1, errors2 = self._errors()
        errors1[spike_row] += 30.0

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=4)

        flagged = [result.block_indices[i] for i in np.flatnonzero(result.block_high_mask)]
        assert flagged == [its_block]

    @pytest.mark.parametrize(
        ("n", "h", "expected"),
        [
            (50, 4, [(4 * b, 4 * b + 4) for b in range(12)] + [(48, 50)]),
            (11, 3, [(0, 3), (3, 6), (6, 9), (9, 11)]),
            (48, 4, [(4 * b, 4 * b + 4) for b in range(12)]),  # h divides n: as on 2.4.1
            (10, 1, [(i, i + 1) for i in range(10)]),  # as on 2.4.1
        ],
    )
    def test_the_blocks_partition_the_rows(
        self, n: int, h: int, expected: list[tuple[int, int]]
    ) -> None:
        rng = np.random.default_rng(1)
        result = compute_dm_influence(
            errors_1=rng.normal(size=n), errors_2=rng.normal(size=n), horizon=h
        )

        assert result.block_indices == expected
        assert len(result.block_influence) == len(expected)
        assert len(result.block_high_mask) == len(expected)

    def test_the_influence_of_the_last_block_by_hand(self) -> None:
        """
        Codex's case: ten errors of 0 and one of 100, against zeros, in blocks of 3.

        The loss differentials are ten 0s and one 10,000, with mean 10,000 / 11. Leaving
        out a full block leaves 8 rows with mean 10,000 / 8; leaving out the last block,
        rows 9 and 10, leaves nine 0s. The influence is (full mean - mean without the
        block) * sqrt(11).
        """
        errors1 = np.array([0.0] * 10 + [100.0])
        result = compute_dm_influence(errors_1=errors1, errors_2=np.zeros(11), horizon=3)

        full_mean = 10_000 / 11
        a_full_block = (full_mean - 10_000 / 8) * np.sqrt(11)
        the_last_block = (full_mean - 0.0) * np.sqrt(11)
        np.testing.assert_allclose(
            result.block_influence, [a_full_block] * 3 + [the_last_block], rtol=1e-12
        )


# ---------------------------------------------------------------------------------------
# Regime indicators and regime classes (16 X7; G02 G2)
# ---------------------------------------------------------------------------------------


class TestRegimeIndicators:
    def test_no_changepoint_flags_no_row(self) -> None:
        """Codex's case. On 2.4.1 rows 1 and 2 were flagged: distance from the start."""
        indicators = create_regime_indicators(np.arange(10.0), changepoints=[], recent_window=2)

        assert indicators["is_regime_change"].tolist() == [0] * 10

    def test_the_detector_finding_nothing_flags_no_row(self) -> None:
        """White noise through the variance detector, the path a user takes."""
        series = np.random.default_rng(20261208).normal(size=60)
        found = detect_changepoints_variance(series)
        assert found.changepoints == ()  # the premise

        indicators = create_regime_indicators(series, changepoints=found)

        assert np.flatnonzero(indicators["is_regime_change"]).tolist() == []  # [1, 2, 3, 4]

    def test_rows_before_the_first_changepoint_are_not_flagged(self) -> None:
        changepoints = [Changepoint(index=20, cost_reduction=1.0)]
        indicators = create_regime_indicators(
            np.zeros(40), changepoints=changepoints, recent_window=3
        )

        flagged = np.flatnonzero(indicators["is_regime_change"]).tolist()
        assert flagged  # the control: a changepoint does flag rows
        assert min(flagged) >= 20  # rows 1, 2 and 3 were flagged too on 2.4.1
        assert {21, 22, 23} <= set(flagged)


class TestDirectionOfAMissingValue:
    def test_nan_raises_and_is_not_labelled_down(self) -> None:
        """``nan > threshold`` and ``nan < -threshold`` are both false: it was "DOWN"."""
        with pytest.raises(ValueError, match=r"1 NaN \(first at index 0\)"):
            classify_direction_regime(np.array([np.nan, 0.1, -0.1, 0.0]), threshold=0.05)

    def test_a_nan_threshold_raises(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            classify_direction_regime(np.array([0.1, -0.1]), threshold=float("nan"))

    def test_finite_values_keep_their_labels(self) -> None:
        """A control: unchanged from 2.4.1."""
        labels = classify_direction_regime(np.array([0.1, -0.1, 0.0, 0.05]), threshold=0.05)
        assert labels.tolist() == ["UP", "DOWN", "FLAT", "FLAT"]


def _segment_labels(series: np.ndarray, breaks: list[int], method: str) -> list[str]:
    changepoints = [Changepoint(index=i, cost_reduction=0.0) for i in breaks]
    labels = classify_regimes_from_changepoints(series, changepoints=changepoints, method=method)  # type: ignore[arg-type]
    return [str(labels[start]) for start in [0, *breaks]]


class TestRegimeClassesOfAMirroredSeries:
    """
    With fewer than three segments the thresholds were ``0.5 * mean`` and ``1.5 * mean``.

    For a negative mean the lower threshold was the larger one, and a series and its
    mirror image got different classes. A level series is its own reference: the class
    of a segment may depend on where it lies among the segments, not on the sign.
    """

    @pytest.mark.parametrize("level", [10.0, 0.5, 1e6])
    def test_one_segment_gets_the_same_class_at_plus_and_minus(self, level: float) -> None:
        positive = _segment_labels(np.full(40, level), [], "level")
        negative = _segment_labels(np.full(40, -level), [], "level")

        assert positive == negative == ["MEDIUM"]  # -10 was "LOW" on 2.4.1

    def test_two_segments_near_the_mean_by_hand(self) -> None:
        """
        Segment means 8 and 12: their mean is 10, and the thresholds are 5 and 15, half
        the size of the mean on either side. Both segments lie between: MEDIUM, MEDIUM.
        Mirrored, the mean is -10 and the thresholds are -15 and -5: MEDIUM, MEDIUM
        again. On 2.4.1 the mirrored thresholds were -5 and -15, and both were LOW.
        """
        series = np.r_[np.full(20, 8.0), np.full(20, 12.0)]

        assert _segment_labels(series, [20], "level") == ["MEDIUM", "MEDIUM"]
        assert _segment_labels(-series, [20], "level") == ["MEDIUM", "MEDIUM"]

    def test_two_segments_far_from_the_mean_are_ordered_by_their_level(self) -> None:
        """A control, the same on 2.4.1: (4, 16) is low then high, its mirror high then low."""
        series = np.r_[np.full(20, 4.0), np.full(20, 16.0)]

        assert _segment_labels(series, [20], "level") == ["LOW", "HIGH"]
        assert _segment_labels(-series, [20], "level") == ["HIGH", "LOW"]

    def test_a_rising_and_a_falling_trend_get_the_same_class(self) -> None:
        """One segment has nothing to be compared with: the falling one was LOW on 2.4.1."""
        t = np.arange(40, dtype=float)

        assert _segment_labels(t, [], "trend") == _segment_labels(-t, [], "trend") == ["MEDIUM"]


# ---------------------------------------------------------------------------------------
# PELT: a penalty in the units of the series, and an exact search (G02 G1; R1 row 36)
# ---------------------------------------------------------------------------------------


def _documented_noise_sd(series: np.ndarray) -> float:
    """MAD of the first differences / 0.6745 / sqrt(2), computed here."""
    differences = np.diff(series)
    mad = np.median(np.abs(differences - np.median(differences)))
    return float(mad / 0.6745 / np.sqrt(2.0))


def _best_segmentation(series: np.ndarray, penalty: float, min_size: int) -> list[int]:
    """
    The changepoints that minimize the squared-error cost plus ``penalty`` per changepoint.

    Dynamic programming over every admissible end of a segment, O(n^2): the problem PELT
    solves, without its pruning.
    """
    n = len(series)
    total = np.concatenate(([0.0], np.cumsum(series)))
    squares = np.concatenate(([0.0], np.cumsum(series**2)))

    def cost(start: int, end: int) -> float:
        segment_sum = total[end] - total[start]
        return float(squares[end] - squares[start] - segment_sum**2 / (end - start))

    best = np.full(n + 1, np.inf)
    best[0] = -penalty  # the first segment opens no changepoint
    previous = np.zeros(n + 1, dtype=int)
    for end in range(min_size, n + 1):
        for start in range(0, end - min_size + 1):
            if not np.isfinite(best[start]):
                continue
            candidate = best[start] + cost(start, end) + penalty
            if candidate < best[end]:
                best[end], previous[end] = candidate, start
    breaks: list[int] = []
    end = n
    while previous[end] > 0:
        end = int(previous[end])
        breaks.append(end)
    return sorted(breaks)


class TestPeltPenaltyHasTheUnitsOfTheSeries:
    """
    ``penalty="bic"`` was ``log(n)`` on a cost in squared units of the series.

    White noise of standard deviation 100 gave 38 changepoints in 200 rows, and a shift
    of three standard deviations at a scale of 0.01 gave none. Two sets of cases are
    controls, right on 2.4.1 already: the kernel cost ``"rbf"``, which never depended on
    the units, and the scale 1.0, where ``log(n)`` happened to suit a variance of 1.
    """

    pytest.importorskip("ruptures")

    SCALES = (0.01, 1.0, 100.0)

    @pytest.fixture
    def white_noise(self) -> np.ndarray:
        return np.random.default_rng(20261208).standard_normal((8, 200))

    @pytest.mark.parametrize("cost_model", ["l2", "l1", "rbf"])
    def test_white_noise_gives_the_same_changepoints_at_every_scale(
        self, white_noise: np.ndarray, cost_model: str
    ) -> None:
        for row in white_noise:
            found = [
                [
                    c.index
                    for c in detect_changepoints_pelt(row * s, cost_model=cost_model).changepoints  # type: ignore[arg-type]
                ]
                for s in self.SCALES
            ]
            assert found[0] == found[1] == found[2]

    def test_white_noise_has_few_changepoints_at_scale_100(self, white_noise: np.ndarray) -> None:
        """8 series of 200 rows. On 2.4.1: 38 of a possible 39 in each."""
        counts = [len(detect_changepoints_pelt(row * 100.0).changepoints) for row in white_noise]

        assert np.mean(counts) < 0.5

    @pytest.mark.parametrize("cost_model", ["l2", "l1", "rbf"])
    @pytest.mark.parametrize("scale", SCALES)
    def test_a_shift_of_three_standard_deviations_is_found_at_every_scale(
        self, white_noise: np.ndarray, cost_model: str, scale: float
    ) -> None:
        shift = np.r_[np.zeros(100), 3.0 * np.ones(100)]
        for row in white_noise:
            result = detect_changepoints_pelt((row + shift) * scale, cost_model=cost_model)  # type: ignore[arg-type]
            found = [c.index for c in result.changepoints]
            assert any(abs(index - 100) <= 3 for index in found), found
            assert len(found) <= 3, found  # 38 at scale 100 on 2.4.1, the shift among them

    @pytest.mark.parametrize(
        ("penalty", "per_parameter"),
        [("bic", float(np.log(200))), ("aic", 2.0)],
        ids=["bic", "aic"],
    )
    def test_the_reported_penalty_is_the_documented_one(
        self, white_noise: np.ndarray, penalty: str, per_parameter: float
    ) -> None:
        """Two parameters per changepoint, in the units of each cost."""
        series = white_noise[0] * 7.0
        sd = _documented_noise_sd(series)

        def reported(cost_model: str) -> float:
            return detect_changepoints_pelt(series, penalty=penalty, cost_model=cost_model).penalty  # type: ignore[arg-type]

        assert reported("l2") == pytest.approx(2 * per_parameter * sd**2, rel=1e-12)
        assert reported("l1") == pytest.approx(2 * per_parameter * sd, rel=1e-12)
        assert reported("rbf") == pytest.approx(per_parameter, rel=1e-12)

    def test_a_number_is_used_as_given(self, white_noise: np.ndarray) -> None:
        """A control: unchanged from 2.4.1."""
        assert detect_changepoints_pelt(white_noise[0], penalty=12.5).penalty == 12.5

    @pytest.mark.parametrize("seed", range(6))
    def test_the_changepoints_are_those_of_ruptures_with_jump_1(self, seed: int) -> None:
        """The same penalty, cost and minimum size given to ``ruptures`` directly."""
        import ruptures

        rng = np.random.default_rng(seed)
        series = np.r_[rng.normal(0, 1, 37), rng.normal(2.5, 1, 41), rng.normal(-1, 1, 33)]
        penalty = 2 * np.log(len(series)) * _documented_noise_sd(series) ** 2

        reference = ruptures.Pelt(model="l2", min_size=2, jump=1).fit(series).predict(pen=penalty)
        result = detect_changepoints_pelt(series)

        assert [c.index for c in result.changepoints] == reference[:-1]

    @pytest.mark.parametrize("seed", range(6))
    def test_the_search_is_exact(self, seed: int) -> None:
        """
        Against a search over every segmentation, on series whose shifts are not at
        multiples of 5: with ``ruptures``' default ``jump=5``, used through 2.4.1, a
        changepoint could only be placed at a multiple of 5.
        """
        rng = np.random.default_rng(100 + seed)
        series = np.r_[rng.normal(0, 1, 23), rng.normal(4, 1, 31), rng.normal(1, 1, 18)]
        penalty = 2 * np.log(len(series)) * _documented_noise_sd(series) ** 2

        result = detect_changepoints_pelt(series)

        assert [c.index for c in result.changepoints] == _best_segmentation(series, penalty, 2)

    def test_jump_restricts_the_changepoints_to_its_multiples(self) -> None:
        rng = np.random.default_rng(5)
        series = np.r_[rng.normal(0, 1, 23), rng.normal(4, 1, 31), rng.normal(1, 1, 18)]

        coarse = [c.index for c in detect_changepoints_pelt(series, jump=5).changepoints]

        assert coarse
        assert all(index % 5 == 0 for index in coarse)

    def test_a_constant_series_has_no_changepoint(self) -> None:
        """A control: the noise scale of a constant series is 0, and it must not matter."""
        result = detect_changepoints_pelt(np.full(60, 3.0))

        assert result.changepoints == ()
        assert result.n_segments == 1

    def test_the_dispatcher_passes_jump_and_the_penalty_through(self) -> None:
        rng = np.random.default_rng(9)
        series = np.r_[rng.normal(0, 1, 23), rng.normal(4, 1, 31)]

        direct = detect_changepoints_pelt(series, penalty="aic", jump=5, min_size=4)
        dispatched = detect_changepoints(
            series, method="pelt", penalty="aic", jump=5, min_segment_length=4
        )

        assert dispatched == direct


class TestPeltArguments:
    """Checked before ``ruptures`` is imported, so these run without it."""

    @pytest.mark.parametrize("jump", [0, -1])
    def test_jump_must_be_positive(self, jump: int) -> None:
        with pytest.raises(ValueError, match="jump must be >= 1"):
            detect_changepoints_pelt(np.zeros(40), jump=jump)

    def test_a_misspelled_penalty_names_the_accepted_values(self) -> None:
        with pytest.raises(ValueError, match="penalty must be 'bic', 'aic' or a number; got 'BIC'"):
            detect_changepoints_pelt(np.zeros(40), penalty="BIC")  # type: ignore[arg-type]

    def test_the_variance_method_refuses_a_misspelled_penalty(self) -> None:
        """Through 2.4.1 any string was read as the variance method's default, 3.0."""
        series = np.random.default_rng(0).normal(size=60)

        with pytest.raises(ValueError, match="penalty must be 'bic', 'aic' or a number"):
            detect_changepoints(series, method="variance", penalty="BIC")  # type: ignore[arg-type]
        assert detect_changepoints(series, method="variance", penalty="bic").penalty == 3.0


# ---------------------------------------------------------------------------------------
# check_against_ar1_bounds passes the exact conditional mean (16 G9)
# ---------------------------------------------------------------------------------------


class TestAr1BoundsPassTheOracle:
    @pytest.mark.parametrize("phi", [0.0, 0.5, 0.9])
    def test_an_mse_equal_to_the_minimum_passes(self, phi: float) -> None:
        """One-step MSE of the conditional mean is the innovation variance: WARN on 2.4.1."""
        result = check_against_ar1_bounds(model_mse=1.0, phi=phi, sigma_sq=1.0)

        assert result.status == "PASS"

    def test_the_oracle_warns_in_fewer_than_5_percent_of_runs(self) -> None:
        """
        The audit's simulation: AR(1) with coefficient 0.9, 200 one-step forecasts
        ``0.9 * y[t - 1]``, 2,000 runs, with the true parameters and with parameters
        estimated on 500 earlier rows. On 2.4.1: WARN in 97.0% and 94.3%.
        """
        rng = np.random.default_rng(20261208)
        runs, n_train, n_test = 2000, 500, 200
        counts = {"true": {"WARN": 0, "HALT": 0}, "estimated": {"WARN": 0, "HALT": 0}}
        for _ in range(runs):
            noise = rng.standard_normal(n_train + n_test + 1)
            z = lfilter([1.0], [1.0, -0.9], noise)
            train, test = z[:n_train], z[n_train - 1 :]
            mse = float(np.mean((test[1:] - 0.9 * test[:-1]) ** 2))
            phi_hat = float(np.dot(train[1:], train[:-1]) / np.dot(train[:-1], train[:-1]))
            variance_hat = float(np.var(train[1:] - phi_hat * train[:-1], ddof=1))
            for label, status in (
                ("true", check_against_ar1_bounds(model_mse=mse, phi=0.9, sigma_sq=1.0).status),
                (
                    "estimated",
                    check_against_ar1_bounds(
                        model_mse=mse, phi=phi_hat, sigma_sq=variance_hat
                    ).status,
                ),
            ):
                if status in counts[label]:
                    counts[label][str(status.value)] += 1

        for label in ("true", "estimated"):
            assert counts[label]["WARN"] / runs < 0.05, (label, counts)
            assert counts[label]["HALT"] / runs < 0.01, (label, counts)


# ---------------------------------------------------------------------------------------
# The stationarity tests refuse input that is not one series (C03 CODE-05, #98)
# ---------------------------------------------------------------------------------------


class TestStationarityTestsTakeOneSeries:
    """Through 2.4.1 a 60 by 2 array was flattened into one series of 120 rows."""

    @pytest.mark.parametrize(
        "function",
        [adf_test, kpss_test, pp_test, check_stationarity, difference_until_stationary],
    )
    def test_two_columns_raise(self, function: Any) -> None:
        columns = np.random.default_rng(0).normal(size=(60, 2))

        with pytest.raises(
            ValueError, match=r"series must be one-dimensional, got shape \(60, 2\)"
        ):
            function(columns)

    def test_a_column_vector_raises_too(self) -> None:
        with pytest.raises(ValueError, match=r"got shape \(60, 1\)"):
            adf_test(np.random.default_rng(0).normal(size=(60, 1)))

    def test_one_series_gives_the_value_it_gave(self) -> None:
        """A control: a list and an array of the same series agree."""
        series = np.random.default_rng(0).normal(size=60)

        assert adf_test(list(series)).statistic == adf_test(series).statistic
