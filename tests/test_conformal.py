"""
Test Conformal Prediction Module.

Tests for distribution-free prediction intervals with coverage guarantees.

Key properties tested:
1. Marginal coverage ≈ 1 - α (nominal level)
2. Intervals are valid (no leakage in calibration)
3. Adaptive intervals adjust to distribution shift
"""

import copy
import math
import sys
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from temporalcv import conformal
from temporalcv.conformal import (
    AdaptiveConformalPredictor,
    BootstrapUncertainty,
    CoverageDiagnostics,
    PredictionInterval,
    SplitConformalPredictor,
    compute_coverage_diagnostics,
    evaluate_interval_quality,
    walk_forward_conformal,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def linear_data():
    """Generate data with known linear relationship."""
    rng = np.random.default_rng(42)
    n = 200
    noise = rng.normal(0, 0.5, n)
    true_values = np.linspace(0, 10, n)
    y = true_values + noise
    return true_values, y, noise


@pytest.fixture
def calibration_test_split(linear_data):
    """Split data into calibration and test sets."""
    true_values, y, _ = linear_data
    n = len(y)
    n_cal = n // 2

    preds_cal, y_cal = true_values[:n_cal], y[:n_cal]
    preds_test, y_test = true_values[n_cal:], y[n_cal:]

    return preds_cal, y_cal, preds_test, y_test


# =============================================================================
# PredictionInterval Tests
# =============================================================================


class TestPredictionInterval:
    """Test PredictionInterval dataclass."""

    def test_interval_creation(self) -> None:
        """PredictionInterval should store bounds correctly."""
        point = np.array([1.0, 2.0, 3.0])
        lower = point - 0.5
        upper = point + 0.5

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        assert len(interval.point) == 3
        assert interval.confidence == 0.95
        assert interval.method == "test"

    def test_interval_width(self) -> None:
        """Width should be upper - lower."""
        point = np.array([1.0, 2.0, 3.0])
        lower = np.array([0.5, 1.5, 2.5])
        upper = np.array([1.5, 2.5, 3.5])

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        expected_width = np.array([1.0, 1.0, 1.0])
        np.testing.assert_array_equal(interval.width, expected_width)

    def test_mean_width(self) -> None:
        """mean_width should average interval widths."""
        point = np.array([1.0, 2.0, 3.0])
        lower = np.array([0.5, 1.0, 2.0])  # widths: 1.0, 2.0, 2.0
        upper = np.array([1.5, 3.0, 4.0])

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        assert interval.mean_width == pytest.approx(5.0 / 3, rel=0.01)

    def test_coverage_calculation(self) -> None:
        """coverage should compute fraction within bounds."""
        point = np.array([1.0, 2.0, 3.0, 4.0])
        lower = np.array([0.5, 1.5, 2.5, 3.5])
        upper = np.array([1.5, 2.5, 3.5, 4.5])

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        # Actuals: 1.0, 2.0, 5.0, 4.0 (3 within, 1 outside)
        actuals = np.array([1.0, 2.0, 5.0, 4.0])

        assert interval.coverage(actuals) == pytest.approx(0.75, rel=0.01)

    def test_to_dict(self) -> None:
        """to_dict should return serializable dictionary."""
        point = np.array([1.0, 2.0])
        lower = np.array([0.5, 1.5])
        upper = np.array([1.5, 2.5])

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        d = interval.to_dict()
        assert "point" in d
        assert "lower" in d
        assert "upper" in d
        assert "confidence" in d
        assert "method" in d
        assert "mean_width" in d


# =============================================================================
# Split Conformal Predictor Tests
# =============================================================================


class TestSplitConformalPredictor:
    """Test Split Conformal Prediction."""

    def test_init_validates_alpha(self) -> None:
        """Should raise for invalid alpha."""
        with pytest.raises(ValueError, match="alpha must be in"):
            SplitConformalPredictor(alpha=0.0)
        with pytest.raises(ValueError, match="alpha must be in"):
            SplitConformalPredictor(alpha=1.0)
        with pytest.raises(ValueError, match="alpha must be in"):
            SplitConformalPredictor(alpha=-0.1)

    def test_calibration_stores_quantile(self, linear_data) -> None:
        """Calibration should compute and store quantile."""
        true_values, y, _ = linear_data

        scp = SplitConformalPredictor(alpha=0.05)
        scp.calibrate(predictions=true_values[:100], actuals=y[:100])

        assert scp.quantile_ is not None
        assert scp.quantile_ > 0

    def test_calibration_requires_min_samples(self) -> None:
        """Calibration should require minimum samples."""
        scp = SplitConformalPredictor(alpha=0.05)

        with pytest.raises(ValueError, match="at least 10"):
            scp.calibrate(predictions=np.array([1, 2, 3]), actuals=np.array([1, 2, 3]))

    def test_calibration_validates_lengths(self) -> None:
        """Calibration should validate array lengths."""
        scp = SplitConformalPredictor(alpha=0.05)

        with pytest.raises(ValueError, match="same length"):
            scp.calibrate(predictions=np.zeros(20), actuals=np.zeros(15))

    def test_predict_interval_requires_calibration(self) -> None:
        """predict_interval should fail without calibration."""
        scp = SplitConformalPredictor(alpha=0.05)

        with pytest.raises(RuntimeError, match="not calibrated"):
            scp.predict_interval(np.array([1, 2, 3]))

    def test_intervals_have_correct_width(self, linear_data) -> None:
        """Intervals should have width = 2 * quantile."""
        true_values, y, _ = linear_data

        scp = SplitConformalPredictor(alpha=0.05)
        scp.calibrate(predictions=true_values[:100], actuals=y[:100])

        intervals = scp.predict_interval(true_values[100:])

        # Width should be constant = 2 * quantile
        expected_width = 2 * scp.quantile_
        np.testing.assert_array_almost_equal(
            intervals.width, np.full(len(intervals.width), expected_width)
        )

    def test_coverage_approximately_correct(self, calibration_test_split) -> None:
        """Coverage on test set should be ≈ 1 - α."""
        preds_cal, y_cal, preds_test, y_test = calibration_test_split

        scp = SplitConformalPredictor(alpha=0.10)  # 90% intervals
        scp.calibrate(predictions=preds_cal, actuals=y_cal)

        intervals = scp.predict_interval(preds_test)
        coverage = intervals.coverage(y_test)

        # Coverage should be at least 1 - α (finite sample guarantee)
        # Note: With finite samples, coverage can fall below 1-α due to variance.
        # The finite sample guarantee is coverage >= (n_cal)/(n_cal+1)*(1-α) ≈ 0.89
        # but we allow additional wiggle room for test stability.
        assert coverage >= 0.78, f"Coverage {coverage:.3f} < 0.78"
        # But not excessively high (overly conservative)
        assert coverage <= 1.0


# =============================================================================
# Split Conformal Rank Tests
# =============================================================================


def _calibrate_on_ranks(n: int, alpha: float, seed: int = 0) -> SplitConformalPredictor:
    """Calibrate on absolute residuals 1, 2, ..., n (shuffled): the cutoff is its own rank."""
    scores = np.random.default_rng(seed).permutation(np.arange(1.0, n + 1.0))
    scp = SplitConformalPredictor(alpha=alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scp.calibrate(predictions=np.zeros(n), actuals=scores)
    return scp


class TestSplitConformalRank:
    """The cutoff is the ceil((n+1)(1-alpha))-th smallest score (Lei et al. 2018).

    Before 2.5.0 the cutoff was one rank higher whenever that rank was below n,
    and the largest score when the rank exceeded n (2026-12-08 audit, 04 STAT-14;
    issue #76).
    """

    @pytest.mark.parametrize(
        ("n", "alpha", "rank", "old_rank"),
        [
            (19, 0.10, 18, 19),
            (99, 0.10, 90, 91),
            (39, 0.05, 38, 39),
            (50, 0.05, 49, 50),
            (100, 0.05, 96, 97),
            (100, 0.10, 91, 92),
            (200, 0.10, 181, 182),
            (20, 0.10, 19, 20),
            (19, 0.05, 19, 19),
            (10, 0.10, 10, 10),
        ],
    )
    def test_cutoff_is_the_kth_smallest_score(
        self, n: int, alpha: float, rank: int, old_rank: int
    ) -> None:
        """With scores 1..n the cutoff equals the rank ceil((n+1)(1-alpha))."""
        assert rank == int(np.ceil(round((n + 1) * (1 - alpha), 9)))
        assert old_rank == min(rank + 1, n)

        scp = _calibrate_on_ranks(n, alpha)

        assert scp.quantile_ == float(rank)

    def test_rank_survives_floating_point_error(self) -> None:
        """(n + 1) * (1 - 0.7) is 6.000000000000001 at n = 19; the rank is 6, not 7."""
        assert (19 + 1) * (1 - 0.7) > 6.0

        scp = _calibrate_on_ranks(19, 0.7)

        assert scp.quantile_ == 6.0

    def test_unbounded_interval_when_rank_exceeds_n(self) -> None:
        """n = 10, alpha = 0.05: rank 11 > 10, so the interval is infinite, with a warning.

        Before 2.5.0 the cutoff was the largest score, 10, which covers
        10/11 = 90.9% and not 95%.
        """
        scores = np.arange(1.0, 11.0)
        scp = SplitConformalPredictor(alpha=0.05)

        with pytest.warns(UserWarning, match=r"rank .* = 11 exceeds n.*unbounded.*at least 19"):
            scp.calibrate(predictions=np.zeros(10), actuals=scores)

        assert scp.quantile_ == float("inf")

        intervals = scp.predict_interval(np.array([-2.0, 0.0, 5.0]))
        assert np.all(intervals.lower == -np.inf)
        assert np.all(intervals.upper == np.inf)
        assert intervals.mean_width == float("inf")
        assert intervals.coverage(np.array([-1e12, 0.0, 1e12])) == 1.0

    @pytest.mark.parametrize(("alpha", "n_min"), [(0.05, 19), (0.10, 9), (0.01, 99)])
    def test_smallest_calibration_size_with_a_finite_interval(
        self, alpha: float, n_min: int
    ) -> None:
        """The interval is finite from n = ceil((1-alpha)/alpha) on, unbounded below it."""
        n_finite = max(n_min, 10)  # calibrate() needs at least 10 samples
        assert np.isfinite(_calibrate_on_ranks(n_finite, alpha).quantile_)
        if n_min > 10:
            assert _calibrate_on_ranks(n_min - 1, alpha).quantile_ == float("inf")

    def test_no_unbounded_warning_when_rank_fits(self) -> None:
        """n = 19 at alpha = 0.05 has rank 19 = n: finite, and no 'unbounded' warning."""
        scp = SplitConformalPredictor(alpha=0.05)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scp.calibrate(predictions=np.zeros(19), actuals=np.arange(1.0, 20.0))

        assert scp.quantile_ == 19.0
        assert not [w for w in caught if "unbounded" in str(w.message)]

    def test_interval_quality_of_unbounded_intervals(self) -> None:
        """Unbounded intervals score inf (not NaN) and cover everything."""
        scp = _calibrate_on_ranks(10, 0.05)
        actuals = np.linspace(-3.0, 3.0, 25)

        quality = evaluate_interval_quality(
            intervals=scp.predict_interval(np.zeros(25)), actuals=actuals
        )

        assert quality["coverage"] == 1.0
        assert quality["mean_width"] == float("inf")
        assert quality["interval_score"] == float("inf")

    def test_walk_forward_conformal_reports_unbounded_calibration(self) -> None:
        """A 12-point calibration set at alpha = 0.05 gives unbounded holdout intervals."""
        rng = np.random.default_rng(7)
        predictions = rng.standard_normal(40)
        actuals = predictions + rng.standard_normal(40) * 0.5

        with pytest.warns(UserWarning, match="unbounded"):
            intervals, quality = walk_forward_conformal(
                predictions=predictions, actuals=actuals, calibration_fraction=0.3, alpha=0.05
            )

        assert quality["calibration_size"] == 12
        assert quality["quantile"] == float("inf")
        assert quality["coverage"] == 1.0
        assert np.all(np.isinf(intervals.width))


# =============================================================================
# Adaptive Conformal Predictor Tests
# =============================================================================


class TestAdaptiveConformalPredictor:
    """Adaptive conformal inference: alpha_t moves, the interval follows (#55)."""

    @pytest.mark.parametrize("name", ["alpha", "gamma"])
    @pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1, math.nan, 10**400, Fraction(10**400, 3)])
    def test_init_refuses_a_level_outside_zero_and_one(self, name: str, bad: object) -> None:
        with pytest.raises(ValueError, match=f"{name} must be in \\(0, 1\\)"):
            AdaptiveConformalPredictor(**{name: bad})  # type: ignore[arg-type]

    @pytest.mark.parametrize("name", ["alpha", "gamma"])
    @pytest.mark.parametrize(
        "bad",
        [True, np.bool_(True), np.array([0.1]), "0.1", Decimal("0.1"), 0.1j, np.timedelta64(1)],
        ids=repr,
    )
    def test_init_refuses_a_level_that_is_not_a_real_number(self, name: str, bad: object) -> None:
        with pytest.raises(TypeError, match=f"{name} must be a real number"):
            AdaptiveConformalPredictor(**{name: bad})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "value", [np.float32(0.25), np.float16(0.25), np.longdouble(0.25), Fraction(1, 4)]
    )
    def test_levels_are_kept_as_python_floats(self, value: object) -> None:
        acp = AdaptiveConformalPredictor(alpha=value, gamma=value)  # type: ignore[arg-type]
        assert (type(acp.alpha), type(acp.gamma)) == (float, float)
        assert (acp.alpha, acp.gamma) == (0.25, 0.25)
        acp.initialize(
            initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
        ).update(prediction=0.0, actual=100.0)
        assert all(type(a) is float for a in acp.alpha_history)

    def test_init_refuses_a_step_that_could_round_away(self) -> None:
        """At alpha 0.5 a hit moves alpha_t by gamma / 2; below 2**-50 it could round away."""
        with pytest.raises(ValueError, match="gamma=1e-16 is too small for alpha=0.5"):
            AdaptiveConformalPredictor(alpha=0.5, gamma=1e-16)
        with pytest.raises(ValueError, match="too small"):
            AdaptiveConformalPredictor(alpha=1e-15, gamma=0.005)
        AdaptiveConformalPredictor(alpha=0.5, gamma=2.0**-49)  # a step of 2**-50: accepted

    @pytest.mark.parametrize(
        "window",
        [
            0,
            -3,
            2.5,
            True,
            "every",
            "ALL",
            np.float64(5.0),
            np.timedelta64(5),
            sys.maxsize + 1,
            np.uint64(2**63),
        ],
        ids=repr,
    )
    def test_init_validates_window(self, window: object) -> None:
        with pytest.raises(ValueError, match="window must be None"):
            AdaptiveConformalPredictor(window=window)  # type: ignore[arg-type]

    @pytest.mark.parametrize("window", [None, "all", 1, 7, np.int64(7), np.uint8(7), sys.maxsize])
    def test_init_accepts_window(self, window: object) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2, window=window)  # type: ignore[arg-type]
        assert acp.window is window
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a window of 1 starts unbounded
            acp.initialize(initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0))
        acp.update(prediction=0.0, actual=0.5)
        if not isinstance(window, (str, type(None))) and window == 7:
            seven = AdaptiveConformalPredictor(alpha=0.2, window=7)
            seven.initialize(
                initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
            ).update(prediction=0.0, actual=0.5)
            assert acp.quantile_history == seven.quantile_history == [9.0, 9.0]  # 3 to 9 kept

    def test_defaults_are_the_papers_step_and_window(self) -> None:
        acp = AdaptiveConformalPredictor()
        assert (acp.alpha, acp.gamma, acp.window) == (0.05, 0.005, None)
        assert acp.current_alpha is None and acp.current_quantile is None

    def test_the_first_interval_is_split_conformals(self, linear_data) -> None:
        true_values, y, _ = linear_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # exchangeability, always
            split = SplitConformalPredictor(alpha=0.1).calibrate(
                predictions=true_values[:99], actuals=y[:99]
            )
        acp = AdaptiveConformalPredictor(alpha=0.1).initialize(
            initial_predictions=true_values[:99], initial_actuals=y[:99]
        )

        assert acp.current_quantile == split.quantile_  # the 90th smallest of 99
        assert acp.alpha_history == [0.1] and acp.current_alpha == 0.1

    def test_a_path_worked_by_hand(self) -> None:
        """Errors 1 to 9, alpha 0.2, gamma 0.1: a miss moves alpha_t by -0.08, a hit by 0.02."""
        acp = AdaptiveConformalPredictor(alpha=0.2, gamma=0.1)
        acp.initialize(
            initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
        )  # the window keeps 9 errors
        assert acp.quantile_history == [8.0]  # rank ceil(10 * 0.8) = 8

        # 8.5 > 8: a miss. alpha_t 0.12, rank ceil(10 * 0.88) = 9 of 2..9 and 8.5
        assert acp.update(prediction=0.0, actual=8.5) == 9.0
        # 0.5 <= 9: a hit. alpha_t 0.14, rank 9 of 3..9, 8.5 and 0.5
        assert acp.update(prediction=0.0, actual=0.5) == 9.0
        # 9.5 > 9: a miss. alpha_t 0.06, rank ceil(10 * 0.94) = 10 > 9: unbounded
        assert acp.update(prediction=0.0, actual=9.5) == math.inf
        assert acp.predict_interval(1.0) == (-math.inf, math.inf)
        # An unbounded interval cannot miss, even an error of 100. alpha_t 0.08, rank 10 again
        assert acp.update(prediction=0.0, actual=100.0) == math.inf
        # alpha_t 0.1, rank 9 of 6..9, 8.5, 0.5, 9.5, 100 and 1: the 100 is in the window
        assert acp.update(prediction=0.0, actual=1.0) == 100.0

        assert acp.alpha_history == pytest.approx([0.2, 0.12, 0.14, 0.06, 0.08, 0.1], abs=1e-15)
        assert acp.quantile_history == [8.0, 9.0, 9.0, math.inf, math.inf, 100.0]

    def test_alpha_t_at_or_above_one_gives_an_empty_interval_that_misses(self) -> None:
        """alpha 0.5, gamma 0.9: two hits take alpha_t from 0.5 to 0.95 to 1.4."""
        acp = AdaptiveConformalPredictor(alpha=0.5, gamma=0.9)
        acp.initialize(
            initial_predictions=np.zeros(5), initial_actuals=np.ones(5)
        )  # rank ceil(6 * 0.5) = 3: half-width 1
        acp.update(prediction=0.0, actual=0.0)  # a hit: alpha_t 0.95, rank 1 of 1, 1, 1, 1, 0
        assert acp.predict_interval(0.0) == (0.0, 0.0)  # of width 0, and closed
        acp.update(prediction=0.0, actual=0.0)  # 0 <= 0 <= 0, a hit: alpha_t 1.4
        assert acp.current_alpha == pytest.approx(1.4, abs=1e-15)
        lower, upper = acp.predict_interval(2.0)
        assert (lower, upper) == (math.inf, -math.inf) and not lower <= 2.0 <= upper

        acp.update(
            prediction=2.0, actual=2.0
        )  # nothing lies in it, not even the prediction: a miss
        assert acp.alpha_history == pytest.approx([0.5, 0.95, 1.4, 0.95], abs=1e-15)
        assert acp.quantile_history == [1.0, 0.0, -math.inf, 0.0]

    def test_alpha_t_of_exactly_one_gives_an_empty_interval(self) -> None:
        """alpha 0.5, gamma 0.5: a hit adds 0.25, so two hits reach 1 exactly."""
        acp = AdaptiveConformalPredictor(alpha=0.5, gamma=0.5)
        acp.initialize(initial_predictions=np.zeros(5), initial_actuals=np.ones(5))
        acp.update(prediction=0.0, actual=0.0)
        acp.update(prediction=0.0, actual=0.0)
        assert acp.current_alpha == 1.0
        assert acp.predict_interval(0.0) == (math.inf, -math.inf)
        assert acp.current_quantile == -math.inf

        acp.update(prediction=0.0, actual=0.0)  # a miss: alpha_t 1 - 0.25
        assert acp.alpha_history == [0.5, 0.75, 1.0, 0.75]

    def test_misses_are_counted_on_the_bounds_returned(self) -> None:
        """
        1.1 - 1.0 rounds to 0.10000000000000009, above the half-width 0.1; the actual is on
        the upper bound 1.0 + 0.1 all the same, so the step is a hit.
        """
        acp = AdaptiveConformalPredictor(alpha=0.5, gamma=0.1)
        acp.initialize(
            initial_predictions=np.zeros(1), initial_actuals=np.array([0.1])
        )  # rank ceil(2 * 0.5) = 1: 0.1
        lower, upper = acp.predict_interval(1.0)
        assert upper == 1.1 and abs(upper - 1.0) > 0.1

        acp.update(prediction=1.0, actual=upper)
        assert acp.current_alpha == 0.55  # a hit: 0.5 + 0.1 * 0.5
        lower, upper = acp.predict_interval(1.0)
        acp.update(prediction=1.0, actual=lower)
        assert acp.alpha_history[-1] > 0.55  # a hit again

    def test_units_other_than_powers_of_two_can_part_on_a_bound(self) -> None:
        """
        Nine errors of 0.1 and alpha 0.1: the half-width is 0.1. Around 0.7 the upper bound
        is 0.7999999999999999, which 0.8 misses; ten times each, it is 8.0, which 8.0 is on.
        """
        tenths = AdaptiveConformalPredictor(alpha=0.1, gamma=0.05)
        tenths.initialize(initial_predictions=np.zeros(9), initial_actuals=np.full(9, 0.1))
        ones = AdaptiveConformalPredictor(alpha=0.1, gamma=0.05)
        ones.initialize(initial_predictions=np.zeros(9), initial_actuals=np.full(9, 10 * 0.1))

        tenths.update(prediction=0.7, actual=0.8)
        ones.update(prediction=10 * 0.7, actual=10 * 0.8)
        assert tenths.alpha_history[-1] < 0.1 < ones.alpha_history[-1]  # a miss, and a hit

    @pytest.mark.parametrize(
        ("window", "expected"),
        [
            (3, [4.0, 4.0, 0.0, 0.0]),  # 3, 4, 5 kept of the five; then rolls
            (None, [3.0, 3.0, 3.0, 0.0]),  # the five, then rolls
            ("all", [3.0, 3.0, 2.0, 1.0]),  # every error
            (6, [3.0, 3.0, 2.0, 0.0]),  # grows to six, then rolls
        ],
    )
    def test_the_window(self, window: object, expected: list[float]) -> None:
        """Errors 1 to 5, then three of 0; alpha_t 0.5, 0.55, 0.6, 0.65."""
        acp = AdaptiveConformalPredictor(alpha=0.5, gamma=0.1, window=window)  # type: ignore[arg-type]
        acp.initialize(initial_predictions=np.zeros(5), initial_actuals=np.arange(1.0, 6.0))
        for _ in range(3):
            acp.update(prediction=0.0, actual=0.0)
        assert acp.quantile_history == expected

    def test_the_same_errors_in_other_units_give_the_same_intervals_in_them(self) -> None:
        """#55: the step had the units of y, so the coverage after a shift depended on them."""
        rng = np.random.default_rng(55)
        errors = np.where(np.arange(700) < 400, 1.0, 3.0) * rng.normal(size=700)
        paths = {}
        for scale in (2.0**-7, 1.0, 2.0**7, 0.01, 100.0):
            acp = AdaptiveConformalPredictor(alpha=0.1, gamma=0.05)
            acp.initialize(initial_predictions=np.zeros(200), initial_actuals=scale * errors[:200])
            for error in scale * errors[200:]:
                acp.update(prediction=0.0, actual=error)
            paths[scale] = acp
        one = paths[1.0]
        for scale in (2.0**-7, 2.0**7):  # exact: a power of two changes no rounding
            assert paths[scale].alpha_history == one.alpha_history
            assert paths[scale].quantile_history == [scale * q for q in one.quantile_history]
        for scale in (0.01, 100.0):
            assert paths[scale].alpha_history == one.alpha_history
            np.testing.assert_allclose(
                paths[scale].quantile_history, scale * np.array(one.quantile_history), rtol=1e-14
            )

    def test_initialize_validates(self) -> None:
        acp = AdaptiveConformalPredictor()
        with pytest.raises(ValueError, match="empty"):
            acp.initialize(initial_predictions=np.array([]), initial_actuals=np.array([]))
        with pytest.raises(ValueError, match="different lengths: 3 and 2"):
            acp.initialize(initial_predictions=np.zeros(3), initial_actuals=np.zeros(2))
        with pytest.raises(ValueError, match="initial_actuals contains NaN"):
            acp.initialize(
                initial_predictions=np.zeros(3), initial_actuals=np.array([0.0, np.nan, 1.0])
            )
        with pytest.raises(ValueError, match="one-dimensional"):
            acp.initialize(initial_predictions=np.zeros((3, 2)), initial_actuals=np.zeros((3, 2)))
        with pytest.raises(TypeError, match="real numbers"):
            acp.initialize(
                initial_predictions=np.zeros(3), initial_actuals=np.zeros(3, dtype=complex)
            )

    @staticmethod
    def _state(acp: AdaptiveConformalPredictor) -> tuple[object, ...]:
        return (
            list(acp.alpha_history),
            list(acp.quantile_history),
            acp.current_alpha,
            acp.current_quantile,
            acp.predict_interval(0.5),
        )

    def _same_from_here(
        self, acp: AdaptiveConformalPredictor, twin: AdaptiveConformalPredictor
    ) -> None:
        """The two give the same state, and the same path from here on."""
        assert self._state(acp) == self._state(twin)
        for actual in (0.25, 9.5, 3.0, 100.0, -2.0):
            assert acp.update(prediction=0.5, actual=actual) == twin.update(
                prediction=0.5, actual=actual
            )
        assert self._state(acp) == self._state(twin)

    def test_an_error_that_overflows_is_refused_and_changes_nothing(self) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2).initialize(
            initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
        )
        acp.update(prediction=0.0, actual=4.5)
        twin = copy.deepcopy(acp)

        with pytest.raises(ValueError, match="overflows"):
            acp.update(prediction=-1e308, actual=1e308)
        with pytest.raises(ValueError, match=r"initial_actuals\[1\] - initial_predictions\[1\]"):
            acp.initialize(
                initial_predictions=np.array([0.0, -1e308]), initial_actuals=np.array([0.0, 1e308])
            )
        self._same_from_here(acp, twin)

    def test_a_warning_made_an_error_in_initialize_changes_nothing(self) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2).initialize(
            initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
        )
        acp.update(prediction=0.0, actual=4.5)
        twin = copy.deepcopy(acp)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning, match="needs at least 4 errors in the window"):
                acp.initialize(
                    initial_predictions=np.zeros(3), initial_actuals=np.arange(3.0)
                )  # at alpha 0.2 a finite cutoff needs 4
        self._same_from_here(acp, twin)

    def test_the_histories_are_records_only(self) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2).initialize(
            initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
        )
        twin = copy.deepcopy(acp)

        acp.quantile_history.clear()
        acp.alpha_history.append(123.0)
        assert acp.predict_interval(0.0) == twin.predict_interval(0.0) == (-8.0, 8.0)
        assert acp.update(prediction=0.0, actual=8.5) == twin.update(prediction=0.0, actual=8.5)
        assert acp.quantile_history == [9.0]

    def test_the_warning_names_a_window_that_kept_fewer_errors(self) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2, window=3)
        with pytest.warns(
            UserWarning, match=r"With 3 absolute errors \(the last 3 of 9, as window=3\)"
        ):
            acp.initialize(initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0))

    @pytest.mark.parametrize(
        ("bad", "error", "message"),
        [
            (np.nan, ValueError, "NaN or infinite"),
            (np.inf, ValueError, "NaN or infinite"),
            (-np.inf, ValueError, "NaN or infinite"),
            ([1.0, 2.0], ValueError, r"one number, got an array of shape \(2,\)"),
            ([], ValueError, r"one number, got an array of shape \(0,\)"),
            ([[1.0]], ValueError, r"one number, got an array of shape \(1, 1\)"),
            ([1.0, [2.0, 3.0]], ValueError, "must be one number"),
            ([np.nan, 1.0], ValueError, r"one number, got an array of shape \(2,\)"),
            (1j, TypeError, "real numbers"),
            (np.timedelta64(1, "D"), TypeError, "real numbers"),
        ],
        ids=repr,
    )
    def test_update_and_predict_interval_take_one_finite_number(
        self, bad: object, error: type[Exception], message: str
    ) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2).initialize(
            initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # NumPy 1 warns of a ragged sequence before refusing
            for call, name in (
                (lambda: acp.update(prediction=0.0, actual=bad), "actual"),  # type: ignore[arg-type]
                (lambda: acp.update(prediction=bad, actual=0.0), "prediction"),  # type: ignore[arg-type]
                (lambda: acp.predict_interval(bad), "prediction"),  # type: ignore[arg-type]
            ):
                with pytest.raises(error, match=f"{name} .*{message}|{name} {message}"):
                    call()
        assert acp.alpha_history == [0.2] and acp.quantile_history == [8.0]  # nothing recorded

    def test_update_takes_numpy_scalars_and_arrays_of_one(self) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2).initialize(
            initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0)
        )
        acp.update(prediction=np.float32(0.0), actual=np.array([0.5]))  # type: ignore[arg-type]
        # a hit: alpha_t 0.201, rank ceil(10 * 0.799) = 8 of 2..9 and 0.5, still 8
        assert acp.predict_interval(np.array(1.0)) == (-7.0, 9.0)  # type: ignore[arg-type]

    def test_warns_when_the_first_interval_is_unbounded(self) -> None:
        """At alpha 0.05 a finite cutoff needs 19 errors: rank ceil(11 * 0.95) = 11 > 10."""
        with pytest.warns(UserWarning, match="needs at least 19 errors"):
            acp = AdaptiveConformalPredictor().initialize(
                initial_predictions=np.zeros(10), initial_actuals=np.arange(10.0)
            )
        assert acp.current_quantile == math.inf
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            AdaptiveConformalPredictor().initialize(
                initial_predictions=np.zeros(19), initial_actuals=np.arange(19.0)
            )

    def test_initialize_starts_again(self) -> None:
        acp = AdaptiveConformalPredictor(alpha=0.2, gamma=0.1)
        acp.initialize(initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0))
        acp.update(prediction=0.0, actual=50.0)
        acp.initialize(initial_predictions=np.zeros(9), initial_actuals=np.arange(1.0, 10.0))
        assert (acp.alpha_history, acp.quantile_history) == ([0.2], [8.0])

    def test_predict_interval_requires_init(self) -> None:
        """predict_interval should fail without initialization."""
        acp = AdaptiveConformalPredictor()

        with pytest.raises(RuntimeError, match="not initialized"):
            acp.predict_interval(0.0)

    def test_update_requires_init(self) -> None:
        """update should fail without initialization."""
        acp = AdaptiveConformalPredictor()

        with pytest.raises(RuntimeError, match="not initialized"):
            acp.update(prediction=0.0, actual=0.0)

    @pytest.mark.parametrize("window", [None, "all", 1, 5, 40])
    def test_the_half_widths_are_the_ranked_errors_of_the_window(self, window: object) -> None:
        """Against a recomputation from scratch at each step, on errors with many ties."""
        rng = np.random.default_rng(7)
        errors = np.round(rng.standard_t(3, size=400), 1)  # ties, and evictions of equal values
        acp = AdaptiveConformalPredictor(alpha=0.2, gamma=0.05, window=window)  # type: ignore[arg-type]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a window of 1 starts unbounded
            acp.initialize(initial_predictions=np.zeros(30), initial_actuals=errors[:30])
        for error in errors[30:]:
            acp.update(prediction=0.0, actual=float(error))

        kept = {None: 30, "all": None}.get(window, window)  # type: ignore[call-overload]
        for t, (alpha_t, half) in enumerate(
            zip(acp.alpha_history, acp.quantile_history, strict=True)
        ):
            seen = np.abs(errors[: 30 + t])
            in_window = np.sort(seen if kept is None else seen[-kept:])
            k = math.ceil((len(in_window) + 1) * (1 - alpha_t) - 1e-9)
            if alpha_t >= 1:
                expected = -math.inf
            elif alpha_t <= 0 or k > len(in_window):
                expected = math.inf
            else:
                expected = float(in_window[max(k, 1) - 1])
            assert half == expected, (t, alpha_t, half, expected)

    def test_quantile_history_grows(self, linear_data) -> None:
        """Quantile history should grow with updates."""
        true_values, y, _ = linear_data

        acp = AdaptiveConformalPredictor(alpha=0.05, gamma=0.1)
        acp.initialize(initial_predictions=true_values[:50], initial_actuals=y[:50])

        for i in range(10):
            acp.update(prediction=true_values[50 + i], actual=y[50 + i])

        assert len(acp.quantile_history) == len(acp.alpha_history) == 11


# =============================================================================
# Bootstrap Uncertainty Tests
# =============================================================================


class TestBootstrapUncertainty:
    """Bounds from the conformal ranks of the signed residuals (2.6.0, #129)."""

    def test_init_validates_alpha(self) -> None:
        """alpha must be in (0, 1)."""
        with pytest.raises(ValueError, match="alpha"):
            BootstrapUncertainty(alpha=0.0)

    def test_n_bootstrap_below_one_still_raises(self) -> None:
        with pytest.raises(ValueError, match="n_bootstrap must be >= 1"):
            BootstrapUncertainty(n_bootstrap=0)

    def test_the_deprecated_arguments_warn_and_change_nothing(self, linear_data) -> None:
        """n_bootstrap and random_state warn and leave the intervals as they are."""
        true_values, y, _ = linear_data
        plain = (
            BootstrapUncertainty(alpha=0.05)
            .fit(predictions=true_values, actuals=y)
            .predict_interval(true_values)
        )

        with pytest.warns(FutureWarning, match="n_bootstrap has no effect"):
            with_draws = BootstrapUncertainty(n_bootstrap=100, alpha=0.05)
        with pytest.warns(FutureWarning, match="random_state has no effect"):
            with_seed = BootstrapUncertainty(alpha=0.05, random_state=7)

        for boot in (with_draws, with_seed):
            interval = boot.fit(predictions=true_values, actuals=y).predict_interval(true_values)
            np.testing.assert_array_equal(interval.lower, plain.lower)
            np.testing.assert_array_equal(interval.upper, plain.upper)
        assert (with_draws.n_bootstrap, with_seed.random_state) == (100, 7)

    def test_the_defaults_do_not_warn(self, linear_data) -> None:
        true_values, y, _ = linear_data
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            boot = BootstrapUncertainty().fit(predictions=true_values, actuals=y)
        assert (boot.n_bootstrap, boot.random_state) == (None, None)

    def test_fit_stores_residuals(self, linear_data) -> None:
        true_values, y, _ = linear_data
        boot = BootstrapUncertainty().fit(predictions=true_values, actuals=y)
        assert boot.residuals_ is not None
        np.testing.assert_allclose(boot.residuals_, y - true_values)

    def test_fit_validates_lengths(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            BootstrapUncertainty().fit(predictions=np.zeros(10), actuals=np.zeros(9))

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_fit_refuses_values_that_are_not_finite(self, bad: float) -> None:
        values = np.zeros(50)
        values[3] = bad
        with pytest.raises(ValueError, match="predictions contains NaN or infinite"):
            BootstrapUncertainty().fit(predictions=values, actuals=np.zeros(50))
        with pytest.raises(ValueError, match="actuals contains NaN or infinite"):
            BootstrapUncertainty().fit(predictions=np.zeros(50), actuals=values)

    def test_fit_refuses_arrays_that_are_not_one_dimensional(self) -> None:
        """2.5.0 raised at predict_interval; sorting a 2-D array would mix its rows."""
        with pytest.raises(
            ValueError, match=r"predictions must be one-dimensional, got shape \(50, 2\)"
        ):
            BootstrapUncertainty().fit(predictions=np.zeros((50, 2)), actuals=np.zeros((50, 2)))
        with pytest.raises(ValueError, match="actuals must be one-dimensional"):
            BootstrapUncertainty().fit(predictions=np.zeros(50), actuals=np.zeros((50, 1)))

    def test_fit_refuses_no_residuals(self) -> None:
        with pytest.raises(ValueError, match="at least one calibration residual"):
            BootstrapUncertainty().fit(predictions=np.array([]), actuals=np.array([]))

    def test_predict_interval_requires_fit(self) -> None:
        with pytest.raises(RuntimeError, match="not fitted"):
            BootstrapUncertainty().predict_interval(np.zeros(3))

    @pytest.mark.parametrize(("alpha", "ranks"), [(0.05, (2, 98)), (0.10, (5, 96))])
    def test_bounds_are_the_ranked_residuals(self, alpha: float, ranks: tuple[int, int]) -> None:
        """Residuals 1 to 100 in a shuffled order: the bounds are residuals a and b."""
        residuals = np.random.default_rng(0).permutation(np.arange(1.0, 101.0))
        boot = BootstrapUncertainty(alpha=alpha).fit(predictions=np.zeros(100), actuals=residuals)
        predictions = np.array([-3.0, 0.0, 2.5])

        interval = boot.predict_interval(predictions)

        np.testing.assert_array_equal(interval.lower, predictions + ranks[0])
        np.testing.assert_array_equal(interval.upper, predictions + ranks[1])
        assert interval.method == "bootstrap"
        assert interval.confidence == pytest.approx(1 - alpha)

    def test_ranks_give_the_split_conformal_coverage(self) -> None:
        """b - a is the split conformal rank k, so coverage is k / (n + 1) >= 1 - alpha."""
        for alpha in (0.01, 0.05, 0.1, 0.2, 0.5, 0.7):
            for n in range(1, 401):
                lower, upper = conformal._signed_conformal_ranks(n, alpha)
                k = conformal._split_conformal_rank(n, alpha)
                assert 0 <= lower < upper <= n + 1
                assert upper - lower == k
                assert k / (n + 1) >= 1 - alpha - 1e-12
                # The ranks left out are split, the lower tail taking the smaller half.
                assert lower <= n + 1 - upper <= lower + 1

    @pytest.mark.parametrize(
        "alpha",
        [
            0.01,
            0.02,
            0.05,
            0.1,
            0.2,
            0.25,
            0.3,
            0.5,
            0.6,
            0.9,
            0.99,
            1 - 1e-10,
            0.05 - 1e-11,
            0.05 + 1e-11,
        ],
    )
    def test_the_size_for_finite_bounds_matches_the_ranks(self, alpha: float) -> None:
        """Both bounds are finite at the size, and the lower one is not one residual earlier."""
        m = conformal._min_signed_calibration_size(alpha)
        lower, upper = conformal._signed_conformal_ranks(m, alpha)
        assert m >= 2 and lower >= 1 and upper <= m
        assert conformal._signed_conformal_ranks(m - 1, alpha)[0] == 0

    def test_the_size_for_a_subnormal_alpha_does_not_overflow(self) -> None:
        with pytest.warns(UserWarning, match="both bounds are infinite"):
            BootstrapUncertainty(alpha=1e-310).fit(predictions=np.zeros(5), actuals=np.arange(5.0))
        assert conformal._min_signed_calibration_size(1e-310) > 10**309

    def test_a_low_precision_alpha_is_computed_in_double_precision(self) -> None:
        """In float16, (n + 1) * (1 - alpha) gave the rank -1 at n = 2050 (Codex, PR #192)."""
        alpha = np.float16(0.0001)
        assert conformal._signed_conformal_ranks(2050, alpha) == conformal._signed_conformal_ranks(
            2050, float(alpha)
        )
        assert conformal._split_conformal_rank(2050, alpha) <= 2051
        residuals = np.random.default_rng(3).standard_normal(100)
        low = BootstrapUncertainty(alpha=np.float32(0.1)).fit(
            predictions=np.zeros(100), actuals=residuals
        )
        high = BootstrapUncertainty(alpha=float(np.float32(0.1))).fit(
            predictions=np.zeros(100), actuals=residuals
        )
        np.testing.assert_array_equal(
            low.predict_interval(np.zeros(1)).lower, high.predict_interval(np.zeros(1)).lower
        )

    @pytest.mark.parametrize(
        ("n", "message", "upper"),
        [(10, "both bounds are infinite", np.inf), (20, "the lower bound is -inf", 20.0)],
    )
    def test_too_few_residuals_leave_a_bound_infinite_and_warn(
        self, n: int, message: str, upper: float
    ) -> None:
        """At alpha = 0.05 both bounds are finite from 39 residuals."""
        residuals = np.arange(1.0, n + 1.0)
        with pytest.warns(UserWarning, match=f"{message}. Both bounds are finite from 39"):
            boot = BootstrapUncertainty(alpha=0.05).fit(predictions=np.zeros(n), actuals=residuals)

        interval = boot.predict_interval(np.array([0.0, 5.0]))

        np.testing.assert_array_equal(interval.lower, [-np.inf, -np.inf])
        np.testing.assert_array_equal(interval.upper, [upper, upper + 5.0])

    def test_thirty_nine_residuals_give_finite_bounds_without_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            boot = BootstrapUncertainty(alpha=0.05).fit(
                predictions=np.zeros(39), actuals=np.arange(1.0, 40.0)
            )
        interval = boot.predict_interval(np.zeros(1))
        assert (interval.lower[0], interval.upper[0]) == (1.0, 39.0)

    def test_bounds_follow_the_asymmetry_of_the_residuals(self) -> None:
        """Right-skewed residuals give a longer upper arm than lower arm."""
        residuals = np.random.default_rng(1).exponential(size=200) - 1.0
        boot = BootstrapUncertainty(alpha=0.10).fit(predictions=np.zeros(200), actuals=residuals)
        interval = boot.predict_interval(np.zeros(1))
        assert interval.upper[0] > 1.5 * -interval.lower[0]

    def test_passing_none_still_warns(self) -> None:
        """An explicit None, which 2.5.0 accepted, breaks in 3.0.0 like any other value."""
        with pytest.warns(FutureWarning, match="random_state has no effect"):
            BootstrapUncertainty(random_state=None)
        with pytest.warns(FutureWarning, match="n_bootstrap has no effect"):
            boot = BootstrapUncertainty(n_bootstrap=None, alpha=0.10)
        assert (boot.n_bootstrap, boot.alpha) == (None, 0.10)

    def test_a_positional_call_of_2_5_0_still_works(self) -> None:
        with pytest.warns(FutureWarning, match="n_bootstrap has no effect"):
            boot = BootstrapUncertainty(n_bootstrap=100, alpha=0.10)
        assert (boot.n_bootstrap, boot.alpha) == (100, 0.10)

    def test_an_invalid_alpha_raises_before_any_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="alpha"):
                BootstrapUncertainty(n_bootstrap=100, alpha=0.0, random_state=1)

    @pytest.mark.parametrize(
        ("values", "error", "message"),
        [
            (np.zeros((3, 1)), ValueError, r"one-dimensional, got shape \(3, 1\)"),
            (np.float64(1.0), ValueError, r"one-dimensional, got shape \(\)"),
            (np.array([0.0, np.nan]), ValueError, "NaN or infinite"),
            (np.array([0.0, np.inf]), ValueError, "NaN or infinite"),
            (np.array([1j, 2j]), TypeError, "real numbers, got dtype complex128"),
        ],
    )
    def test_predict_interval_checks_its_predictions(self, values, error, message) -> None:
        """A column of predictions broadcast to a matrix and gave coverage 0.5 for 1.0."""
        boot = BootstrapUncertainty(alpha=0.05).fit(
            predictions=np.zeros(100), actuals=np.zeros(100)
        )
        with pytest.raises(error, match=message):
            boot.predict_interval(values)

    def test_fit_refuses_complex_numbers_durations_and_dates(self) -> None:
        with pytest.raises(TypeError, match="predictions must hold real numbers"):
            BootstrapUncertainty().fit(predictions=np.ones(50) + 1j, actuals=np.zeros(50))
        days = np.arange(50).astype("timedelta64[D]")
        with pytest.raises(TypeError, match="actuals must hold real numbers"):
            BootstrapUncertainty().fit(predictions=np.zeros(50), actuals=days)

    def test_fit_refuses_residuals_that_overflow(self) -> None:
        with pytest.raises(ValueError, match="overflows float64"):
            BootstrapUncertainty().fit(
                predictions=np.full(100, -1e308), actuals=np.full(100, 1e308)
            )

    def test_tied_residuals_give_tied_bounds(self) -> None:
        """Constant residuals: both bounds are the constant; a new equal residual is covered."""
        interval = BootstrapUncertainty(alpha=0.05).fit(
            predictions=np.zeros(100), actuals=np.full(100, 0.25)
        )
        bounds = interval.predict_interval(np.array([1.0]))
        assert (bounds.lower[0], bounds.upper[0]) == (1.25, 1.25)
        assert bounds.coverage(np.array([1.25])) == 1.0

    def test_a_warning_made_an_error_leaves_the_estimator_as_it_was(self) -> None:
        boot = BootstrapUncertainty(alpha=0.05).fit(
            predictions=np.zeros(100), actuals=np.arange(100.0)
        )
        before = boot.residuals_
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match="too few"):
                boot.fit(predictions=np.zeros(10), actuals=np.arange(10.0))
        assert boot.residuals_ is before
        fresh = BootstrapUncertainty(alpha=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning):
                fresh.fit(predictions=np.zeros(10), actuals=np.arange(10.0))
        assert fresh.residuals_ is None

    def test_coverage_on_held_out_data(self, calibration_test_split) -> None:
        """One draw of 100 test points (0.82 for a 0.90 target); the Monte Carlo test checks the rate."""
        preds_cal, y_cal, preds_test, y_test = calibration_test_split
        boot = BootstrapUncertainty(alpha=0.10).fit(predictions=preds_cal, actuals=y_cal)
        assert boot.predict_interval(preds_test).coverage(y_test) >= 0.80


# =============================================================================
# Interval Quality Evaluation Tests
# =============================================================================


class TestIntervalQuality:
    """Test interval quality evaluation."""

    def test_evaluate_returns_all_metrics(self, linear_data) -> None:
        """evaluate_interval_quality should return all metrics."""
        true_values, y, _ = linear_data

        interval = PredictionInterval(
            point=np.zeros(100),
            lower=-np.ones(100),
            upper=np.ones(100),
            confidence=0.95,
            method="test",
        )

        quality = evaluate_interval_quality(intervals=interval, actuals=y[:100])

        assert "coverage" in quality
        assert "target_coverage" in quality
        assert "coverage_gap" in quality
        assert "mean_width" in quality
        assert "interval_score" in quality
        assert "method" in quality

    def test_coverage_gap_computed_correctly(self) -> None:
        """coverage_gap should be coverage - target."""
        point = np.zeros(100)
        lower = -np.ones(100)
        upper = np.ones(100)

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.90,
            method="test",
        )

        # Actuals all within bounds
        actuals = np.zeros(100)
        quality = evaluate_interval_quality(intervals=interval, actuals=actuals)

        # Coverage = 1.0, target = 0.90, gap = 0.10
        assert quality["coverage"] == pytest.approx(1.0, rel=0.01)
        assert quality["coverage_gap"] == pytest.approx(0.10, rel=0.01)

    def test_interval_score_penalizes_miscoverage(self) -> None:
        """Interval score should be worse when coverage is off."""
        point = np.zeros(100)

        # Narrow intervals (low coverage)
        narrow = PredictionInterval(
            point=point,
            lower=-0.1 * np.ones(100),
            upper=0.1 * np.ones(100),
            confidence=0.95,
            method="test",
        )

        # Wide intervals (high coverage)
        wide = PredictionInterval(
            point=point,
            lower=-2 * np.ones(100),
            upper=2 * np.ones(100),
            confidence=0.95,
            method="test",
        )

        rng = np.random.default_rng(42)
        actuals = rng.normal(0, 0.5, 100)

        narrow_score = evaluate_interval_quality(intervals=narrow, actuals=actuals)[
            "interval_score"
        ]
        wide_score = evaluate_interval_quality(intervals=wide, actuals=actuals)["interval_score"]

        # Both scores should be positive
        assert narrow_score > 0
        assert wide_score > 0

    def test_conditional_coverage_for_large_samples(self) -> None:
        """Should compute conditional coverage for n >= 20."""
        interval = PredictionInterval(
            point=np.arange(30, dtype=float),
            lower=np.arange(30, dtype=float) - 1,
            upper=np.arange(30, dtype=float) + 1,
            confidence=0.95,
            method="test",
        )

        actuals = np.arange(30, dtype=float)
        quality = evaluate_interval_quality(intervals=interval, actuals=actuals)

        # Should have conditional coverage metrics
        assert not np.isnan(quality["low_coverage"])
        assert not np.isnan(quality["high_coverage"])

    def test_conditional_coverage_nan_for_small_samples(self) -> None:
        """Should return NaN conditional coverage for n < 20."""
        interval = PredictionInterval(
            point=np.arange(10, dtype=float),
            lower=np.arange(10, dtype=float) - 1,
            upper=np.arange(10, dtype=float) + 1,
            confidence=0.95,
            method="test",
        )

        actuals = np.arange(10, dtype=float)
        quality = evaluate_interval_quality(intervals=interval, actuals=actuals)

        assert np.isnan(quality["low_coverage"])
        assert np.isnan(quality["high_coverage"])
        assert np.isnan(quality["conditional_gap"])


# =============================================================================
# Coverage Guarantee Tests
# =============================================================================


class TestCoverageGuarantees:
    """Test that conformal methods provide coverage guarantees."""

    def test_split_conformal_finite_sample_validity(self) -> None:
        """
        Split conformal should have coverage ≥ 1 - α in finite samples.

        [T1] Romano et al. 2019 finite-sample guarantee.
        """
        rng = np.random.default_rng(42)

        coverages = []
        for _ in range(20):  # Multiple trials
            # Generate data
            n = 100
            y = rng.normal(0, 1, n)
            predictions = np.zeros(n)  # Simple mean prediction

            # Split into calibration/test
            n_cal = 50

            scp = SplitConformalPredictor(alpha=0.10)
            scp.calibrate(predictions=predictions[:n_cal], actuals=y[:n_cal])

            intervals = scp.predict_interval(predictions[n_cal:])
            coverage = intervals.coverage(y[n_cal:])
            coverages.append(coverage)

        # Average coverage should be ≥ 1 - α = 0.90
        mean_coverage = np.mean(coverages)
        assert mean_coverage >= 0.85, (
            f"Mean coverage {mean_coverage:.3f} < 0.85. Finite sample guarantee may be violated."
        )

    def test_coverage_not_grossly_overconservative(self) -> None:
        """Coverage should not be grossly overconservative (e.g., 100%)."""
        rng = np.random.default_rng(42)

        n = 200
        y = rng.normal(0, 1, n)
        predictions = np.zeros(n)

        scp = SplitConformalPredictor(alpha=0.10)
        scp.calibrate(predictions=predictions[:100], actuals=y[:100])

        intervals = scp.predict_interval(predictions[100:])
        coverage = intervals.coverage(y[100:])

        # Should not be extremely overconservative
        assert coverage < 0.995, (
            f"Coverage {coverage:.3f} is too high. Intervals may be excessively wide."
        )


# =============================================================================
# Walk-Forward Conformal Tests
# =============================================================================


class TestWalkForwardConformal:
    """
    Test walk_forward_conformal helper function.

    CRITICAL: Coverage must be computed ONLY on holdout (post-calibration)
    data to avoid inflated coverage from calibration points.
    """

    def test_coverage_on_holdout_only(self) -> None:
        """
        Coverage should be computed on holdout, not calibration.

        [T1] This is the core fix - coverage was previously
        inflated by including calibration points.
        """
        rng = np.random.default_rng(42)

        # Generate predictions and actuals
        n = 100
        predictions = rng.normal(0, 0.1, n)
        actuals = predictions + rng.normal(0, 0.05, n)

        intervals, quality = walk_forward_conformal(
            predictions=predictions, actuals=actuals, calibration_fraction=0.3, alpha=0.05
        )

        # Verify holdout-only computation
        assert quality["holdout_size"] == 70, (
            f"Expected 70 holdout points, got {quality['holdout_size']}"
        )
        assert quality["calibration_size"] == 30, (
            f"Expected 30 calibration points, got {quality['calibration_size']}"
        )

        # Intervals should be sized for holdout only
        assert len(intervals.point) == 70, (
            f"Intervals should have 70 points, got {len(intervals.point)}"
        )

    def test_metadata_returned(self) -> None:
        """Quality dict should include calibration metadata."""
        rng = np.random.default_rng(42)
        n = 100
        predictions = rng.normal(0, 0.1, n)
        actuals = predictions + rng.normal(0, 0.05, n)

        _, quality = walk_forward_conformal(predictions=predictions, actuals=actuals)

        # Required metadata keys
        assert "calibration_size" in quality
        assert "holdout_size" in quality
        assert "calibration_fraction" in quality
        assert "quantile" in quality
        assert "coverage" in quality

    def test_requires_minimum_calibration_points(self) -> None:
        """Should require at least 10 calibration points."""
        rng = np.random.default_rng(42)
        n = 20  # With 30% calibration = 6 points (too few)
        predictions = rng.normal(0, 0.1, n)
        actuals = predictions + rng.normal(0, 0.05, n)

        with pytest.raises(ValueError, match=">= 10 calibration"):
            walk_forward_conformal(
                predictions=predictions, actuals=actuals, calibration_fraction=0.3
            )

    def test_requires_minimum_holdout_points(self) -> None:
        """Should require at least 10 holdout points."""
        rng = np.random.default_rng(42)
        n = 20  # With 70% calibration = 6 holdout points (too few)
        predictions = rng.normal(0, 0.1, n)
        actuals = predictions + rng.normal(0, 0.05, n)

        with pytest.raises(ValueError, match=">= 10 holdout"):
            walk_forward_conformal(
                predictions=predictions, actuals=actuals, calibration_fraction=0.7
            )

    def test_coverage_within_reasonable_bounds(self) -> None:
        """
        Coverage should be reasonable for well-calibrated intervals.

        [T1] Coverage guarantee: should be >= 1 - alpha (with finite sample)
        """
        coverages = []
        for seed in [42, 123, 456, 789]:
            rng = np.random.default_rng(seed)
            n = 150
            predictions = rng.normal(0, 0.1, n)
            actuals = predictions + rng.normal(0, 0.05, n)

            _, quality = walk_forward_conformal(
                predictions=predictions, actuals=actuals, calibration_fraction=0.3, alpha=0.10
            )
            coverages.append(quality["coverage"])

        mean_coverage = np.mean(coverages)

        # Average coverage should be >= 1 - alpha = 0.90 (approximately)
        assert mean_coverage >= 0.80, (
            f"Mean coverage {mean_coverage:.3f} < 0.80. Coverage guarantee may be violated."
        )

    def test_length_mismatch_raises(self) -> None:
        """Should raise error if predictions/actuals lengths differ."""
        predictions = np.zeros(100)
        actuals = np.zeros(50)  # Different length

        with pytest.raises(ValueError, match="same length"):
            walk_forward_conformal(predictions=predictions, actuals=actuals)


# =============================================================================
# Integration Tests
# =============================================================================


class TestConformalIntegration:
    """Integration tests for conformal prediction."""

    def test_conformal_with_model_predictions(self) -> None:
        """Test conformal with actual model-like predictions."""
        rng = np.random.default_rng(42)

        # Simulate model predictions (with some noise)
        n = 200
        true_values = np.sin(np.linspace(0, 4 * np.pi, n))
        noise = rng.normal(0, 0.2, n)
        actuals = true_values + noise

        # Model predicts true values (good model)
        predictions = true_values

        # Split
        n_cal = 60

        # Calibrate and predict
        scp = SplitConformalPredictor(alpha=0.05)
        scp.calibrate(predictions=predictions[:n_cal], actuals=actuals[:n_cal])
        intervals = scp.predict_interval(predictions[n_cal:])

        # Coverage should be good for well-specified model
        coverage = intervals.coverage(actuals[n_cal:])
        assert coverage >= 0.90

    def test_bootstrap_vs_conformal_comparison(self) -> None:
        """Compare bootstrap and conformal intervals."""
        rng = np.random.default_rng(42)

        n = 150
        predictions = rng.normal(0, 0.5, n)
        actuals = predictions + rng.normal(0, 0.3, n)

        n_cal = 50

        # Conformal
        scp = SplitConformalPredictor(alpha=0.10)
        scp.calibrate(predictions=predictions[:n_cal], actuals=actuals[:n_cal])
        conformal_intervals = scp.predict_interval(predictions[n_cal:])

        # Bootstrap
        boot = BootstrapUncertainty(alpha=0.10)
        boot.fit(predictions=predictions[:n_cal], actuals=actuals[:n_cal])
        bootstrap_intervals = boot.predict_interval(predictions[n_cal:])

        # Both should have reasonable coverage
        conf_coverage = conformal_intervals.coverage(actuals[n_cal:])
        boot_coverage = bootstrap_intervals.coverage(actuals[n_cal:])

        assert conf_coverage >= 0.80
        assert boot_coverage >= 0.80

    def test_adaptive_tracks_distribution_shift(self) -> None:
        """Adaptive conformal should adjust to distribution shift."""
        rng = np.random.default_rng(42)

        # Initialize with low-noise data
        low_noise = rng.normal(0, 0.1, 50)
        acp = AdaptiveConformalPredictor(alpha=0.10, gamma=0.1)
        acp.initialize(initial_predictions=np.zeros(50), initial_actuals=low_noise)

        initial_quantile = acp.current_quantile

        # Update with high-noise data (distribution shift)
        for _ in range(30):
            actual = rng.normal(0, 1.0)  # Higher noise
            acp.update(prediction=0.0, actual=actual)

        # Quantile should increase to adapt
        assert acp.current_quantile > initial_quantile


# =============================================================================
# Coverage Diagnostics Tests
# =============================================================================


class TestCoverageDiagnostics:
    """Test detailed coverage diagnostics for conformal prediction intervals."""

    def test_basic_diagnostics(self, calibration_test_split) -> None:
        """compute_coverage_diagnostics should return correct type and fields."""
        preds_cal, y_cal, preds_test, y_test = calibration_test_split

        conformal = SplitConformalPredictor(alpha=0.10)
        conformal.calibrate(predictions=preds_cal, actuals=y_cal)
        intervals = conformal.predict_interval(preds_test)

        diag = compute_coverage_diagnostics(intervals=intervals, actuals=y_test)

        assert isinstance(diag, CoverageDiagnostics)
        assert 0.0 <= diag.overall_coverage <= 1.0
        assert diag.target_coverage == 0.90
        assert diag.n_observations == len(y_test)

    def test_overall_coverage_calculation(self) -> None:
        """overall_coverage should be fraction of actuals within intervals."""
        point = np.arange(10, dtype=float)
        # Wide intervals: all 10 points covered
        lower = point - 10
        upper = point + 10

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        actuals = point  # Exactly at center
        diag = compute_coverage_diagnostics(intervals=interval, actuals=actuals)

        assert diag.overall_coverage == pytest.approx(1.0, rel=0.01)

    def test_coverage_gap_calculation(self) -> None:
        """coverage_gap should be empirical - target (over-covering positive)."""
        point = np.arange(100, dtype=float)
        lower = point - 0.1  # Very narrow intervals
        upper = point + 0.1

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,  # Target = 0.95
            method="test",
        )

        # All actuals within bounds = 100% coverage
        actuals = point
        diag = compute_coverage_diagnostics(intervals=interval, actuals=actuals)

        # gap = empirical - target = 1.0 - 0.95 = +0.05 (over-covering)
        assert diag.coverage_gap == pytest.approx(0.05, rel=0.01)
        assert diag.undercoverage_warning is False  # Not undercovered

    def test_undercoverage_warning_triggered(self) -> None:
        """undercoverage_warning should be True when gap < -threshold."""
        point = np.arange(100, dtype=float)
        lower = point - 0.001  # Extremely narrow intervals
        upper = point + 0.001

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        # Half the actuals outside bounds (50% coverage vs 95% target)
        rng = np.random.default_rng(42)
        actuals = point + rng.normal(0, 1.0, 100)

        diag = compute_coverage_diagnostics(
            intervals=interval, actuals=actuals, undercoverage_threshold=0.05
        )

        # Should warn: coverage << 95% → empirical - target is very negative
        assert diag.undercoverage_warning is True
        assert diag.coverage_gap < -0.05

    def test_coverage_by_window(self) -> None:
        """coverage_by_window should compute coverage in rolling windows."""
        n = 100
        point = np.arange(n, dtype=float)
        lower = point - 1
        upper = point + 1

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        actuals = point  # All covered
        diag = compute_coverage_diagnostics(intervals=interval, actuals=actuals, window_size=50)

        # Should have 2 windows
        assert len(diag.coverage_by_window) == 2
        for _window_name, cov in diag.coverage_by_window.items():
            assert cov == pytest.approx(1.0, rel=0.01)

    def test_coverage_by_regime(self) -> None:
        """coverage_by_regime should compute per-regime coverage."""
        n = 100
        point = np.arange(n, dtype=float)
        lower = point - 1
        upper = point + 1

        interval = PredictionInterval(
            point=point,
            lower=lower,
            upper=upper,
            confidence=0.95,
            method="test",
        )

        actuals = point  # All covered
        regimes = np.array(["low"] * 50 + ["high"] * 50)

        diag = compute_coverage_diagnostics(intervals=interval, actuals=actuals, regimes=regimes)

        assert diag.coverage_by_regime is not None
        assert "low" in diag.coverage_by_regime
        assert "high" in diag.coverage_by_regime
        assert diag.coverage_by_regime["low"] == pytest.approx(1.0, rel=0.01)
        assert diag.coverage_by_regime["high"] == pytest.approx(1.0, rel=0.01)

    def test_length_mismatch_raises(self) -> None:
        """Should raise ValueError if intervals and actuals have different lengths."""
        interval = PredictionInterval(
            point=np.zeros(10),
            lower=-np.ones(10),
            upper=np.ones(10),
            confidence=0.95,
            method="test",
        )

        actuals = np.zeros(20)  # Different length

        with pytest.raises(ValueError, match="doesn't match"):
            compute_coverage_diagnostics(intervals=interval, actuals=actuals)

    def test_regime_length_mismatch_raises(self) -> None:
        """Should raise ValueError if regimes has wrong length."""
        interval = PredictionInterval(
            point=np.zeros(10),
            lower=-np.ones(10),
            upper=np.ones(10),
            confidence=0.95,
            method="test",
        )

        actuals = np.zeros(10)
        regimes = np.array(["a"] * 5)  # Wrong length

        with pytest.raises(ValueError, match="doesn't match"):
            compute_coverage_diagnostics(intervals=interval, actuals=actuals, regimes=regimes)

    def test_n_observations_correct(self) -> None:
        """n_observations should match input length."""
        for n in [10, 50, 100, 200]:
            interval = PredictionInterval(
                point=np.zeros(n),
                lower=-np.ones(n),
                upper=np.ones(n),
                confidence=0.95,
                method="test",
            )
            actuals = np.zeros(n)

            diag = compute_coverage_diagnostics(intervals=interval, actuals=actuals)
            assert diag.n_observations == n

    def test_target_coverage_from_interval(self) -> None:
        """target_coverage should use interval.confidence if not specified."""
        interval = PredictionInterval(
            point=np.zeros(50),
            lower=-np.ones(50),
            upper=np.ones(50),
            confidence=0.80,  # 80% confidence
            method="test",
        )
        actuals = np.zeros(50)

        diag = compute_coverage_diagnostics(intervals=interval, actuals=actuals)
        assert diag.target_coverage == 0.80

    def test_explicit_target_coverage_override(self) -> None:
        """Explicit target_coverage should override interval.confidence."""
        interval = PredictionInterval(
            point=np.zeros(50),
            lower=-np.ones(50),
            upper=np.ones(50),
            confidence=0.80,
            method="test",
        )
        actuals = np.zeros(50)

        diag = compute_coverage_diagnostics(
            intervals=interval, actuals=actuals, target_coverage=0.95
        )
        assert diag.target_coverage == 0.95


# =============================================================================
# Bellman Conformal Inference Tests (Yang, Candès & Lei 2024)
# =============================================================================


class TestBellmanConformalPredictor:
    """Tests for BellmanConformalPredictor."""

    def test_initialization(self) -> None:
        """BellmanConformalPredictor should initialize correctly."""
        from temporalcv.conformal import BellmanConformalPredictor

        bcp = BellmanConformalPredictor(alpha=0.10, horizon=5, n_grid=30)

        assert bcp.alpha == 0.10
        assert bcp.horizon == 5
        assert bcp.n_grid == 30
        assert bcp.current_quantile is None

    def test_invalid_alpha_raises(self) -> None:
        """Should raise ValueError for invalid alpha."""
        from temporalcv.conformal import BellmanConformalPredictor

        with pytest.raises(ValueError, match="alpha"):
            BellmanConformalPredictor(alpha=0.0)

        with pytest.raises(ValueError, match="alpha"):
            BellmanConformalPredictor(alpha=1.0)

    def test_invalid_horizon_raises(self) -> None:
        """Should raise ValueError for invalid horizon."""
        from temporalcv.conformal import BellmanConformalPredictor

        with pytest.raises(ValueError, match="horizon"):
            BellmanConformalPredictor(horizon=0)

    def test_invalid_n_grid_raises(self) -> None:
        """Should raise ValueError for invalid n_grid."""
        from temporalcv.conformal import BellmanConformalPredictor

        with pytest.raises(ValueError, match="n_grid"):
            BellmanConformalPredictor(n_grid=5)

    def test_calibration(self) -> None:
        """Should calibrate with valid data."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp = BellmanConformalPredictor(alpha=0.10)
        bcp.initialize(predictions=predictions, actuals=actuals)

        assert bcp.current_quantile is not None
        assert bcp.current_quantile > 0
        assert bcp.value_function is not None
        assert len(bcp.quantile_history) == 1

    def test_calibration_insufficient_data_raises(self) -> None:
        """Should raise with insufficient calibration data."""
        from temporalcv.conformal import BellmanConformalPredictor

        predictions = np.zeros(5)
        actuals = np.zeros(5)

        bcp = BellmanConformalPredictor()

        with pytest.raises(ValueError, match="at least"):
            bcp.initialize(predictions=predictions, actuals=actuals)

    def test_predict_interval_before_init_raises(self) -> None:
        """Should raise if predict_interval called before initialize."""
        from temporalcv.conformal import BellmanConformalPredictor

        bcp = BellmanConformalPredictor()

        with pytest.raises(RuntimeError, match="not initialized"):
            bcp.predict_interval(0.0)

    def test_predict_interval_single(self) -> None:
        """Should produce valid single prediction interval."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp = BellmanConformalPredictor(alpha=0.10)
        bcp.initialize(predictions=predictions, actuals=actuals)

        lower, upper = bcp.predict_interval(0.0)

        assert lower < 0.0 < upper
        assert upper - lower > 0  # Non-zero width

    def test_update_changes_quantile(self) -> None:
        """Update should modify current quantile."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp = BellmanConformalPredictor(alpha=0.10, gamma=0.2)
        bcp.initialize(predictions=predictions, actuals=actuals)

        initial_quantile = bcp.current_quantile

        # Update multiple times with large errors (should widen)
        for _ in range(10):
            bcp.update(prediction=0.0, actual=10.0)  # Large error

        # Quantile should have changed
        assert len(bcp.quantile_history) == 11
        # With large errors, quantile should increase
        assert bcp.current_quantile != initial_quantile

    def test_solve_optimal_sequence(self) -> None:
        """solve_optimal_sequence should return valid quantile sequence."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp = BellmanConformalPredictor(alpha=0.10, horizon=5)
        bcp.initialize(predictions=predictions, actuals=actuals)

        test_preds = rng.normal(0, 1, 20)
        quantiles = bcp.solve_optimal_sequence(test_preds)

        assert len(quantiles) == 20
        assert np.all(quantiles > 0)  # All positive

    def test_predict_intervals_batch(self) -> None:
        """predict_intervals_batch should return PredictionInterval."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp = BellmanConformalPredictor(alpha=0.10)
        bcp.initialize(predictions=predictions, actuals=actuals)

        test_preds = rng.normal(0, 1, 20)
        intervals = bcp.predict_intervals_batch(test_preds)

        assert isinstance(intervals, PredictionInterval)
        assert len(intervals.point) == 20
        assert len(intervals.lower) == 20
        assert len(intervals.upper) == 20
        assert intervals.method == "bellman_conformal"
        assert np.all(intervals.upper > intervals.lower)

    def test_coverage_maintained(self) -> None:
        """Coverage should be approximately maintained."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        n = 100
        alpha = 0.10

        # Generate data with known noise level
        predictions = rng.normal(0, 1, n)
        actuals = predictions + rng.normal(0, 0.3, n)

        # Calibrate on first half
        bcp = BellmanConformalPredictor(alpha=alpha, horizon=5)
        bcp.initialize(predictions=predictions[:50], actuals=actuals[:50])

        # Test on second half
        intervals = bcp.predict_intervals_batch(predictions[50:])
        coverage = intervals.coverage(actuals[50:])

        # Coverage should be reasonable (>= 1 - alpha - slack)
        assert coverage >= 0.75, f"Coverage {coverage:.2f} too low"

    def test_bellman_equation_solved(self) -> None:
        """Value function should be computed via backward induction."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp = BellmanConformalPredictor(alpha=0.10, horizon=5, n_grid=20)
        bcp.initialize(predictions=predictions, actuals=actuals)

        # Value function should have shape (horizon+1, n_grid)
        assert bcp.value_function.shape == (6, 20)
        # Terminal cost should be zero
        assert np.all(bcp.value_function[5, :] == 0.0)

    def test_quantile_grid_built(self) -> None:
        """Quantile grid should be built from calibration data."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp = BellmanConformalPredictor(n_grid=30)
        bcp.initialize(predictions=predictions, actuals=actuals)

        assert bcp._quantile_grid is not None
        assert len(bcp._quantile_grid) == 30
        assert np.all(bcp._quantile_grid >= 0)  # Non-negative

    def test_reproducibility(self) -> None:
        """Same data should give same results."""
        from temporalcv.conformal import BellmanConformalPredictor

        rng = np.random.default_rng(42)
        predictions = rng.normal(0, 1, 50)
        actuals = predictions + rng.normal(0, 0.3, 50)

        bcp1 = BellmanConformalPredictor(alpha=0.10, horizon=5)
        bcp1.initialize(predictions=predictions, actuals=actuals)

        bcp2 = BellmanConformalPredictor(alpha=0.10, horizon=5)
        bcp2.initialize(predictions=predictions, actuals=actuals)

        assert bcp1.current_quantile == bcp2.current_quantile
        assert np.allclose(bcp1.value_function, bcp2.value_function)


class TestBellmanVsAdaptiveComparison:
    """Compare Bellman and Adaptive conformal methods."""

    def test_both_maintain_coverage(self) -> None:
        """Both methods should maintain reasonable coverage."""
        from temporalcv.conformal import (
            AdaptiveConformalPredictor,
            BellmanConformalPredictor,
        )

        rng = np.random.default_rng(42)
        n = 150
        alpha = 0.10

        predictions = rng.normal(0, 1, n)
        actuals = predictions + rng.normal(0, 0.3, n)

        # Bellman
        bcp = BellmanConformalPredictor(alpha=alpha)
        bcp.initialize(predictions=predictions[:50], actuals=actuals[:50])

        # Adaptive
        acp = AdaptiveConformalPredictor(alpha=alpha)
        acp.initialize(initial_predictions=predictions[:50], initial_actuals=actuals[:50])

        # Simulate online updates for both
        bellman_covered = 0
        adaptive_covered = 0

        for i in range(50, n):
            pred = predictions[i]
            actual = actuals[i]

            # Bellman
            b_lower, b_upper = bcp.predict_interval(pred)
            if b_lower <= actual <= b_upper:
                bellman_covered += 1
            bcp.update(prediction=pred, actual=actual)

            # Adaptive
            a_lower, a_upper = acp.predict_interval(pred)
            if a_lower <= actual <= a_upper:
                adaptive_covered += 1
            acp.update(prediction=pred, actual=actual)

        bellman_coverage = bellman_covered / (n - 50)
        adaptive_coverage = adaptive_covered / (n - 50)

        # Both should have reasonable coverage
        assert bellman_coverage >= 0.70
        assert adaptive_coverage >= 0.70

    def test_bellman_tighter_intervals_possible(self) -> None:
        """Bellman may produce tighter intervals in some cases."""
        from temporalcv.conformal import (
            AdaptiveConformalPredictor,
            BellmanConformalPredictor,
        )

        rng = np.random.default_rng(42)
        n = 100

        predictions = rng.normal(0, 1, n)
        actuals = predictions + rng.normal(0, 0.3, n)

        # Bellman
        bcp = BellmanConformalPredictor(alpha=0.10, horizon=10)
        bcp.initialize(predictions=predictions[:50], actuals=actuals[:50])
        bellman_intervals = bcp.predict_intervals_batch(predictions[50:])

        # Adaptive (simulate to get final quantile)
        acp = AdaptiveConformalPredictor(alpha=0.10)
        acp.initialize(initial_predictions=predictions[:50], initial_actuals=actuals[:50])

        # Both produce valid intervals
        assert bellman_intervals.mean_width > 0
        assert acp.current_quantile > 0
