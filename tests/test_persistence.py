"""
Test High-Persistence Series Metrics Module.

Tests for move-conditional metrics, MC-SS skill score, and
direction accuracy with thresholded signs.
"""

import dataclasses
import math
import sys
import warnings
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from temporalcv._validation import checked_threshold
from temporalcv.metrics import mc_skill_score
from temporalcv.persistence import (
    MoveConditionalResult,
    MoveDirection,
    classify_moves,
    compute_direction_accuracy,
    compute_move_conditional_metrics,
    compute_move_only_mae,
    compute_move_threshold,
    compute_persistence_mae,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def sample_actuals() -> np.ndarray:
    """Sample actual changes with known distribution."""
    rng = np.random.default_rng(42)
    return rng.normal(0, 0.05, 100)


@pytest.fixture
def perfect_predictions(sample_actuals: np.ndarray) -> np.ndarray:
    """Perfect predictions (equal to actuals)."""
    return sample_actuals.copy()


@pytest.fixture
def persistence_predictions(sample_actuals: np.ndarray) -> np.ndarray:
    """Persistence predictions (all zeros)."""
    return np.zeros_like(sample_actuals)


class TestInfiniteInputs:
    """Reject infinities at the persistence boundary, before deriving a threshold (#199)."""

    @pytest.mark.parametrize("bad", [np.inf, -np.inf])
    def test_single_vector(self, bad: float) -> None:
        values = [bad, 0.1, bad, -0.2]
        with pytest.raises(ValueError, match="actuals.*infinite"):
            compute_move_threshold(values)
        with pytest.raises(ValueError, match="actuals.*infinite"):
            compute_persistence_mae(values)
        with pytest.raises(ValueError, match="values.*infinite"):
            classify_moves(values, threshold=0.05)

    @pytest.mark.parametrize("bad", [np.inf, -np.inf])
    @pytest.mark.parametrize("name", ["predictions", "actuals"])
    def test_paired_vectors(self, bad: float, name: str) -> None:
        # The invalid prediction is on a flat day. Filtering moves first would hide it.
        actuals = np.array([0.0, 0.1, -0.2, 0.3])
        predictions = actuals.copy()
        if name == "predictions":
            predictions[0] = bad
        else:
            actuals[:2] = bad

        with pytest.raises(ValueError, match=f"{name}.*infinite"):
            compute_move_conditional_metrics(predictions=predictions, actuals=actuals)
        with pytest.raises(ValueError, match=f"{name}.*infinite"):
            compute_move_only_mae(predictions=predictions, actuals=actuals, threshold=0.05)
        for threshold in (None, 0.05):
            with pytest.raises(ValueError, match=f"{name}.*infinite"):
                compute_direction_accuracy(
                    predictions=predictions, actuals=actuals, move_threshold=threshold
                )


# =============================================================================
# Move Threshold Tests
# =============================================================================


class TestComputeMoveThreshold:
    """Test move threshold computation."""

    def test_computes_percentile(self) -> None:
        """Should compute percentile of absolute values."""
        actuals = np.array([-0.1, -0.05, 0.0, 0.05, 0.1])

        threshold = compute_move_threshold(actuals, percentile=50.0)

        # 50th percentile of |values| = 0.05
        assert threshold == pytest.approx(0.05, rel=0.01)

    def test_default_percentile_is_70(self) -> None:
        """Default should be 70th percentile."""
        rng = np.random.default_rng(42)
        actuals = rng.normal(0, 1, 1000)

        threshold_default = compute_move_threshold(actuals)
        threshold_70 = compute_move_threshold(actuals, percentile=70.0)

        assert threshold_default == pytest.approx(threshold_70)

    def test_empty_array_raises(self) -> None:
        """Should raise for empty array."""
        with pytest.raises(ValueError, match="empty"):
            compute_move_threshold(np.array([]))

    def test_invalid_percentile_raises(self) -> None:
        """Should raise for invalid percentile."""
        actuals = np.array([0.1, 0.2])

        with pytest.raises(ValueError, match="percentile"):
            compute_move_threshold(actuals, percentile=0.0)

        with pytest.raises(ValueError, match="percentile"):
            compute_move_threshold(actuals, percentile=101.0)

    def test_uses_absolute_values(self) -> None:
        """Should use absolute values for percentile."""
        # All negative values
        actuals = np.array([-0.1, -0.2, -0.3])

        threshold = compute_move_threshold(actuals, percentile=50.0)

        assert threshold > 0  # Should be positive (absolute)


# =============================================================================
# Move Classification Tests
# =============================================================================


class TestClassifyMoves:
    """Test move classification."""

    def test_classifies_correctly(self) -> None:
        """Should classify UP/DOWN/FLAT correctly."""
        values = np.array([0.1, -0.1, 0.02, -0.02, 0.0])
        threshold = 0.05

        moves = classify_moves(values, threshold=threshold)

        assert moves[0] == MoveDirection.UP  # 0.1 > 0.05
        assert moves[1] == MoveDirection.DOWN  # -0.1 < -0.05
        assert moves[2] == MoveDirection.FLAT  # |0.02| <= 0.05
        assert moves[3] == MoveDirection.FLAT  # |-0.02| <= 0.05
        assert moves[4] == MoveDirection.FLAT  # |0.0| <= 0.05

    def test_boundary_is_flat(self) -> None:
        """Values exactly at threshold should be FLAT."""
        threshold = 0.05
        values = np.array([0.05, -0.05])

        moves = classify_moves(values, threshold=threshold)

        assert moves[0] == MoveDirection.FLAT
        assert moves[1] == MoveDirection.FLAT

    def test_negative_threshold_raises(self) -> None:
        """Should raise for negative threshold."""
        with pytest.raises(ValueError, match="non-negative"):
            classify_moves(np.array([0.1]), threshold=-0.05)

    def test_returns_array_of_enum(self) -> None:
        """Should return array of MoveDirection enums."""
        moves = classify_moves(np.array([0.1, -0.1, 0.0]), threshold=0.05)

        assert all(isinstance(m, MoveDirection) for m in moves)


# =============================================================================
# Move Conditional Metrics Tests
# =============================================================================


class TestMoveConditionalMetrics:
    """Test move-conditional metrics computation."""

    def test_computes_conditional_maes(self) -> None:
        """Should compute MAE for each move direction."""
        # Construct controlled data
        actuals = np.array([0.1, 0.2, -0.1, -0.2, 0.01, 0.02])  # UP, UP, DOWN, DOWN, FLAT, FLAT
        predictions = np.array([0.08, 0.18, -0.12, -0.22, 0.0, 0.01])
        threshold = 0.05

        mc = compute_move_conditional_metrics(
            predictions=predictions, actuals=actuals, threshold=threshold
        )

        # UP: errors are 0.02, 0.02 -> MAE = 0.02
        assert mc.mae_up == pytest.approx(0.02, abs=0.001)
        # DOWN: errors are 0.02, 0.02 -> MAE = 0.02
        assert mc.mae_down == pytest.approx(0.02, abs=0.001)
        # Counts
        assert mc.n_up == 2
        assert mc.n_down == 2
        assert mc.n_flat == 2

    def test_mc_ss_formula(self) -> None:
        """MC-SS = 1 - (model_mae_moves / persistence_mae_moves)."""
        # Known values for testing formula
        actuals = np.array([0.1, -0.1, 0.0])  # UP, DOWN, FLAT
        predictions = np.array([0.05, -0.05, 0.0])  # Half the actual
        threshold = 0.05

        mc = compute_move_conditional_metrics(
            predictions=predictions, actuals=actuals, threshold=threshold
        )

        # Model MAE on moves: (|0.1-0.05| + |-0.1-(-0.05)|) / 2 = 0.05
        model_mae_moves = 0.05
        # Persistence MAE on moves: (|0.1| + |-0.1|) / 2 = 0.1
        persistence_mae_moves = 0.1
        # MC-SS = 1 - (0.05 / 0.1) = 0.5
        expected_skill = 1 - (model_mae_moves / persistence_mae_moves)

        assert mc.skill_score == pytest.approx(expected_skill, rel=0.01)

    def test_persistence_gets_zero_skill(
        self, sample_actuals: np.ndarray, persistence_predictions: np.ndarray
    ) -> None:
        """Persistence baseline should get MC-SS = 0."""
        threshold = compute_move_threshold(sample_actuals)
        mc = compute_move_conditional_metrics(
            predictions=persistence_predictions, actuals=sample_actuals, threshold=threshold
        )

        # Persistence MAE = mean(|actuals|), model MAE = same
        # So skill = 1 - 1 = 0
        assert mc.skill_score == pytest.approx(0.0, abs=0.01)

    def test_perfect_model_skill(
        self, sample_actuals: np.ndarray, perfect_predictions: np.ndarray
    ) -> None:
        """Perfect model should get MC-SS = 1."""
        threshold = compute_move_threshold(sample_actuals)
        mc = compute_move_conditional_metrics(
            predictions=perfect_predictions, actuals=sample_actuals, threshold=threshold
        )

        # Perfect predictions have MAE = 0, so skill = 1 - 0 = 1
        assert mc.skill_score == pytest.approx(1.0, abs=0.01)

    def test_computes_threshold_if_not_provided(self, sample_actuals: np.ndarray) -> None:
        """Without a threshold it is computed from the actuals, with a warning (#153)."""
        predictions = np.zeros_like(sample_actuals)

        with pytest.warns(FutureWarning, match="threshold will be required"):
            mc = compute_move_conditional_metrics(predictions=predictions, actuals=sample_actuals)

        # Should have computed a threshold
        assert mc.move_threshold > 0

    def test_is_reliable_property(self) -> None:
        """is_reliable should require >= 10 per move direction."""
        # Reliable case
        actuals = np.concatenate([np.ones(15) * 0.1, np.ones(15) * -0.1])
        predictions = np.zeros(30)
        mc = compute_move_conditional_metrics(
            predictions=predictions, actuals=actuals, threshold=0.05
        )
        assert mc.is_reliable is True

        # Unreliable case (not enough DOWN)
        actuals_few_down = np.concatenate([np.ones(15) * 0.1, np.ones(5) * -0.1])
        predictions_few = np.zeros(20)
        mc_few = compute_move_conditional_metrics(
            predictions=predictions_few, actuals=actuals_few_down, threshold=0.05
        )
        assert mc_few.is_reliable is False

    def test_empty_arrays(self) -> None:
        """Should refuse empty arrays (a NaN result object in 2.4.1)."""
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_move_conditional_metrics(predictions=np.array([]), actuals=np.array([]))

    def test_length_mismatch_raises(self) -> None:
        """Should raise if arrays have different lengths."""
        with pytest.raises(ValueError, match="same length"):
            compute_move_conditional_metrics(predictions=np.array([1, 2]), actuals=np.array([1]))

    def test_to_dict(self, sample_actuals: np.ndarray) -> None:
        """Should convert to dictionary."""
        predictions = np.zeros_like(sample_actuals)
        threshold = compute_move_threshold(sample_actuals)

        mc = compute_move_conditional_metrics(
            predictions=predictions, actuals=sample_actuals, threshold=threshold
        )
        d = mc.to_dict()

        assert "mae_up" in d
        assert "mae_down" in d
        assert "skill_score" in d
        assert "is_reliable" in d
        assert "move_fraction" in d


def _skill(result: object) -> float:
    """The MC-SS of either function's result."""
    return result if isinstance(result, float) else result.skill_score  # type: ignore[attr-defined]


_MC_SS_CALLS = {
    "compute_move_conditional_metrics": lambda p, a, **kw: compute_move_conditional_metrics(
        predictions=p, actuals=a, **kw
    ),
    "mc_skill_score": lambda p, a, **kw: mc_skill_score(actuals=a, predictions=p, **kw),
}


class TestThresholdFromTheScoredActuals:
    """#153: a threshold taken from the actuals being scored warns; 3.0.0 requires one."""

    @pytest.fixture
    def data(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(153)
        actuals = rng.standard_normal(200)
        return actuals + 0.5 * rng.standard_normal(200), actuals

    @pytest.mark.parametrize("name", list(_MC_SS_CALLS))
    def test_no_threshold_warns_and_scores_as_2_5_0_did(
        self, name: str, data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        predictions, actuals = data
        call = _MC_SS_CALLS[name]
        with pytest.warns(FutureWarning) as caught:
            result = call(predictions, actuals)
        assert len(caught) == 1
        message = str(caught[0].message)
        assert message.startswith(f"{name} was called without threshold")
        assert "threshold=compute_move_threshold(train_actuals)" in message
        assert "required" in message and "3.0.0" in message and "#153" in message
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            expected = call(predictions, actuals, threshold=compute_move_threshold(actuals))
        assert _skill(result) == _skill(expected)
        if name == "compute_move_conditional_metrics":
            assert result == expected

    @pytest.mark.parametrize("name", list(_MC_SS_CALLS))
    def test_the_warning_points_at_the_callers_line(
        self, name: str, data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        predictions, actuals = data
        with pytest.warns(FutureWarning) as caught:
            _MC_SS_CALLS[name](predictions, actuals, threshold=0.5, threshold_percentile=50)
        with pytest.warns(FutureWarning) as caught_too:
            _MC_SS_CALLS[name](predictions, actuals)
        for record in (*caught, *caught_too):
            assert record.filename == __file__

    @pytest.mark.parametrize("name", list(_MC_SS_CALLS))
    def test_a_percentile_without_threshold_is_used_and_warns_once(
        self, name: str, data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        predictions, actuals = data
        call = _MC_SS_CALLS[name]
        with pytest.warns(FutureWarning) as caught:
            result = call(predictions, actuals, threshold_percentile=50)
        assert len(caught) == 1
        message = str(caught[0].message)
        assert "percentile 50 of their absolute values" in message
        assert "threshold=compute_move_threshold(train_actuals, percentile=50)" in message
        expected = call(
            predictions, actuals, threshold=compute_move_threshold(actuals, percentile=50)
        )
        assert _skill(result) == _skill(expected)

    def test_a_percentile_passed_by_position_warns_as_well(
        self, data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        predictions, actuals = data
        with pytest.warns(FutureWarning, match="percentile 50.0 of their"):
            result = compute_move_conditional_metrics(
                predictions=predictions, actuals=actuals, threshold=None, threshold_percentile=50.0
            )
        assert result.move_threshold == compute_move_threshold(actuals, percentile=50.0)
        with pytest.warns(FutureWarning, match="has no effect when threshold is given"):
            compute_move_conditional_metrics(
                predictions=predictions, actuals=actuals, threshold=0.5, threshold_percentile=70.0
            )

    @pytest.mark.parametrize("name", list(_MC_SS_CALLS))
    def test_a_percentile_beside_a_threshold_warns_that_it_has_no_effect(
        self, name: str, data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        predictions, actuals = data
        call = _MC_SS_CALLS[name]
        with pytest.warns(FutureWarning) as caught:
            result = call(predictions, actuals, threshold=0.5, threshold_percentile=50)
        assert [str(w.message) for w in caught] == [
            f"{name}: threshold_percentile has no effect when threshold is given, and will be "
            "removed in temporalcv 3.0.0 (#153)."
        ]
        assert _skill(result) == _skill(call(predictions, actuals, threshold=0.5))

    @pytest.mark.parametrize("name", list(_MC_SS_CALLS))
    def test_a_given_threshold_warns_nothing(
        self, name: str, data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        predictions, actuals = data
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _MC_SS_CALLS[name](predictions, actuals, threshold=0.5)

    @pytest.mark.parametrize("percentile", [0, 101, -5.0])
    @pytest.mark.parametrize("name", list(_MC_SS_CALLS))
    def test_an_invalid_percentile_still_raises(
        self, name: str, percentile: float, data: tuple[np.ndarray, np.ndarray]
    ) -> None:
        predictions, actuals = data
        with pytest.raises(ValueError, match="percentile"):
            _MC_SS_CALLS[name](predictions, actuals, threshold_percentile=percentile)


# =============================================================================
# Direction Accuracy Tests
# =============================================================================


class TestDirectionAccuracy:
    """Test direction accuracy computation."""

    def test_two_class_sign_based(self) -> None:
        """Without threshold, should use sign comparison."""
        predictions = np.array([0.1, -0.1, 0.1, -0.1])
        actuals = np.array([0.2, -0.2, -0.2, 0.2])  # First 2 match, last 2 don't

        acc = compute_direction_accuracy(predictions=predictions, actuals=actuals)

        assert acc == pytest.approx(0.5)  # 2/4 correct

    def test_three_class_with_threshold(self) -> None:
        """With threshold, should use UP/DOWN/FLAT comparison."""
        predictions = np.array([0.0, 0.0, 0.1, -0.1])  # FLAT, FLAT, UP, DOWN
        actuals = np.array([0.01, 0.1, 0.1, -0.1])  # FLAT, UP, UP, DOWN
        threshold = 0.05

        acc = compute_direction_accuracy(
            predictions=predictions, actuals=actuals, move_threshold=threshold
        )

        # FLAT==FLAT (correct), FLAT!=UP (wrong), UP==UP (correct), DOWN==DOWN (correct)
        assert acc == pytest.approx(0.75)  # 3/4 correct

    def test_persistence_with_threshold(self) -> None:
        """Persistence (predicts 0) should get credit for FLAT actuals."""
        # Persistence predictions (all zeros = FLAT)
        predictions = np.zeros(100)
        # Mix of actuals: some FLAT, some moves
        actuals = np.concatenate(
            [
                np.random.uniform(-0.02, 0.02, 70),  # FLAT
                np.random.uniform(0.1, 0.2, 15),  # UP
                np.random.uniform(-0.2, -0.1, 15),  # DOWN
            ]
        )
        threshold = 0.05

        acc = compute_direction_accuracy(
            predictions=predictions, actuals=actuals, move_threshold=threshold
        )

        # Persistence should get ~70% (correct on FLAT, wrong on UP/DOWN)
        assert acc == pytest.approx(0.70, abs=0.05)

    def test_persistence_without_threshold(self) -> None:
        """Persistence without threshold gets 0% (zero excluded)."""
        predictions = np.zeros(100)
        actuals = np.random.randn(100)  # Non-zero actuals

        acc = compute_direction_accuracy(predictions=predictions, actuals=actuals)

        # Sign(0) = 0, sign of non-zero != 0
        # But we exclude zeros from actuals, so all predictions of 0
        # should compare against non-zero actuals as sign mismatch
        # Actually np.sign(0) = 0, so 0 != sign(non-zero)
        assert acc == 0.0

    def test_excludes_zero_actuals_without_threshold(self) -> None:
        """Without threshold, zero actuals should be excluded."""
        predictions = np.array([0.1, 0.1, 0.1])
        actuals = np.array([0.1, 0.0, -0.1])  # Middle is zero

        acc = compute_direction_accuracy(predictions=predictions, actuals=actuals)

        # Only compare index 0 (match) and 2 (no match)
        assert acc == pytest.approx(0.5)  # 1/2

    def test_empty_arrays(self) -> None:
        """Should refuse empty arrays (0.0 in 2.4.1, which reads as "always wrong")."""
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_direction_accuracy(predictions=np.array([]), actuals=np.array([]))

    def test_length_mismatch_raises(self) -> None:
        """Should raise if arrays differ in length."""
        with pytest.raises(ValueError, match="same length"):
            compute_direction_accuracy(predictions=np.array([1, 2]), actuals=np.array([1]))


# =============================================================================
# Move-Only MAE Tests
# =============================================================================


class TestMoveOnlyMAE:
    """Test move-only MAE computation."""

    def test_excludes_flat(self) -> None:
        """Should exclude FLAT from MAE calculation."""
        actuals = np.array([0.1, -0.1, 0.02])  # UP, DOWN, FLAT
        predictions = np.array([0.08, -0.12, 0.01])
        threshold = 0.05

        mae, n = compute_move_only_mae(
            predictions=predictions, actuals=actuals, threshold=threshold
        )

        # Only UP and DOWN: errors are 0.02, 0.02
        assert mae == pytest.approx(0.02, abs=0.001)
        assert n == 2

    def test_all_flat_returns_nan(self) -> None:
        """Should return NaN if all points are FLAT."""
        actuals = np.array([0.01, -0.01, 0.0])
        predictions = np.zeros(3)
        threshold = 0.05

        mae, n = compute_move_only_mae(
            predictions=predictions, actuals=actuals, threshold=threshold
        )

        assert np.isnan(mae)
        assert n == 0

    def test_negative_threshold_raises(self) -> None:
        """Should raise for negative threshold."""
        with pytest.raises(ValueError, match="non-negative"):
            compute_move_only_mae(predictions=np.array([1]), actuals=np.array([1]), threshold=-0.05)


# =============================================================================
# Persistence MAE Tests
# =============================================================================


class TestPersistenceMAE:
    """Test persistence MAE computation."""

    def test_equals_mean_abs_actual(self) -> None:
        """Persistence MAE should equal mean(|actual|)."""
        actuals = np.array([0.1, -0.1, 0.2, -0.2])

        mae = compute_persistence_mae(actuals)

        expected = np.mean(np.abs(actuals))
        assert mae == pytest.approx(expected)

    def test_with_threshold_uses_moves_only(self) -> None:
        """With threshold, should compute on moves only."""
        actuals = np.array([0.1, -0.1, 0.01])  # UP, DOWN, FLAT
        threshold = 0.05

        mae = compute_persistence_mae(actuals, threshold=threshold)

        # Only UP and DOWN: mean(|0.1| + |-0.1|) / 2 = 0.1
        assert mae == pytest.approx(0.1)

    def test_empty_raises(self) -> None:
        """Should refuse an empty array (NaN in 2.4.1)."""
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_persistence_mae(np.array([]))

    def test_all_flat_with_threshold_returns_nan(self) -> None:
        """All FLAT with threshold should return NaN."""
        actuals = np.array([0.01, -0.01])
        threshold = 0.05

        mae = compute_persistence_mae(actuals, threshold=threshold)

        assert np.isnan(mae)


# =============================================================================
# MoveConditionalResult Tests
# =============================================================================


class TestMoveConditionalResult:
    """Test MoveConditionalResult dataclass."""

    def test_properties(self) -> None:
        """Test computed properties."""
        mc = MoveConditionalResult(
            mae_up=0.05,
            mae_down=0.06,
            mae_flat=0.01,
            n_up=15,
            n_down=12,
            n_flat=73,
            skill_score=0.25,
            move_threshold=0.03,
        )

        assert mc.n_total == 100
        assert mc.n_moves == 27
        assert mc.move_fraction == pytest.approx(0.27)
        assert mc.is_reliable is True  # Both >= 10


# =============================================================================
# Integration Tests
# =============================================================================


class TestPersistenceIntegration:
    """Integration tests for persistence metrics."""

    def test_full_evaluation_workflow(self) -> None:
        """Test full evaluation workflow."""
        rng = np.random.default_rng(42)

        # Simulate training and test data
        train_actuals = rng.normal(0, 0.05, 200)
        test_actuals = rng.normal(0, 0.05, 50)

        # Compute threshold from TRAINING data (critical!)
        threshold = compute_move_threshold(train_actuals, percentile=70.0)

        # Model predictions (slightly better than persistence)
        test_predictions = test_actuals * 0.3  # Captures some signal

        # Compute metrics
        mc = compute_move_conditional_metrics(
            predictions=test_predictions, actuals=test_actuals, threshold=threshold
        )

        # Verify reasonable results
        assert -1 < mc.skill_score < 1  # Bounded
        assert mc.n_total == 50
        assert mc.move_threshold == threshold

    def test_mc_ss_bounds(self) -> None:
        """MC-SS should be in reasonable bounds."""
        rng = np.random.default_rng(42)
        actuals = rng.normal(0, 0.1, 100)
        threshold = compute_move_threshold(actuals)

        # Various prediction scenarios
        scenarios = [
            ("perfect", actuals.copy()),
            ("persistence", np.zeros(100)),
            ("random", rng.normal(0, 0.1, 100)),
            ("inverse", -actuals),
        ]

        for name, predictions in scenarios:
            mc = compute_move_conditional_metrics(
                predictions=predictions, actuals=actuals, threshold=threshold
            )
            # Skill should be bounded (can be negative for bad models)
            assert mc.skill_score <= 1.0, f"{name} exceeded upper bound"
            # Very bad models can go negative but not infinitely
            assert mc.skill_score > -10, f"{name} too negative"


# =============================================================================
# Threshold checks
# =============================================================================


def _with_threshold(name: str, threshold: Any, zeros: bool = False) -> object:
    """
    Call one public function of the module with the given threshold.

    With ``zeros``, some actual values are exactly 0.0 or -0.0, and some predictions 0.0, so a
    threshold of zero has FLAT periods.
    """
    rng = np.random.default_rng(5)
    actuals = rng.normal(0, 0.1, 50)
    predictions = actuals + rng.normal(0, 0.05, 50)
    if zeros:
        actuals[::5] = 0.0
        actuals[1::10] = -0.0
        predictions[::7] = 0.0
    calls = {
        "classify_moves": lambda: classify_moves(actuals, threshold=threshold),
        "compute_move_conditional_metrics": lambda: compute_move_conditional_metrics(
            predictions=predictions, actuals=actuals, threshold=threshold
        ),
        "compute_direction_accuracy": lambda: compute_direction_accuracy(
            predictions=predictions, actuals=actuals, move_threshold=threshold
        ),
        "compute_move_only_mae": lambda: compute_move_only_mae(
            predictions=predictions, actuals=actuals, threshold=threshold
        ),
        "compute_persistence_mae": lambda: compute_persistence_mae(actuals, threshold=threshold),
    }
    return calls[name]()


def _fields(result: object) -> object:
    """A result's values, for ``_assert_identical``: a dataclass as a dict."""
    if dataclasses.is_dataclass(result) and not isinstance(result, type):
        return dataclasses.asdict(result)
    return result


def _assert_identical(actual: object, expected: object) -> None:
    """
    The same types and the same values: NaN equals NaN, and -0.0 differs from 0.0, in arrays too.

    ``np.testing.assert_equal`` takes ``np.float64(0.05)`` for ``0.05``, and in arrays ``-0.0``
    for ``0.0``; its ``strict`` keyword needs NumPy 2.
    """
    assert type(actual) is type(expected), (type(actual), type(expected))
    if isinstance(actual, np.ndarray):
        assert isinstance(expected, np.ndarray)
        assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
        if actual.dtype.kind == "f":
            assert np.array_equal(actual, expected, equal_nan=True)
            assert np.array_equal(np.signbit(actual), np.signbit(expected))
        else:
            assert np.array_equal(actual, expected)
    elif isinstance(actual, dict):
        assert isinstance(expected, dict) and actual.keys() == expected.keys()
        for key in actual:
            _assert_identical(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert isinstance(expected, (list, tuple)) and len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_identical(a, b)
    elif isinstance(actual, float):
        assert isinstance(expected, float)
        if math.isnan(actual):
            assert math.isnan(expected)
        else:
            assert actual == expected and math.copysign(1, actual) == math.copysign(1, expected)
    else:
        assert actual == expected


FUNCTIONS = [
    "classify_moves",
    "compute_move_conditional_metrics",
    "compute_direction_accuracy",
    "compute_move_only_mae",
    "compute_persistence_mae",
]


class TestThresholdIsChecked:
    """
    A threshold must be a real number, finite and at least 0.

    Until 2.6.0 a NaN threshold was neither above nor below any value: classify_moves labelled
    every value FLAT and compute_persistence_mae returned NaN, without an error.
    """

    @pytest.mark.parametrize("name", FUNCTIONS)
    @pytest.mark.parametrize("threshold", [np.nan, np.inf])
    def test_not_finite_is_refused(self, name: str, threshold: float) -> None:
        with pytest.raises(ValueError, match="threshold must be a finite number"):
            _with_threshold(name, threshold)

    @pytest.mark.parametrize("name", FUNCTIONS)
    def test_negative_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match="threshold must be non-negative"):
            _with_threshold(name, -0.01)

    @pytest.mark.parametrize("name", FUNCTIONS)
    @pytest.mark.parametrize("threshold", [True, "0.05"])
    def test_not_a_real_number_is_refused(self, name: str, threshold: object) -> None:
        with pytest.raises(TypeError, match="threshold must be a real number"):
            _with_threshold(name, threshold)

    def test_the_message_names_the_parameter(self) -> None:
        with pytest.raises(ValueError, match="^move_threshold must be"):
            _with_threshold("compute_direction_accuracy", np.nan)

    @pytest.mark.parametrize("name", FUNCTIONS)
    @pytest.mark.parametrize(
        "threshold",
        [
            pytest.param(Fraction(-1, 10**400), id="-1/10**400"),
            pytest.param(Fraction(-1, 10**5000), id="-1/10**5000"),
        ],
    )
    def test_a_negative_value_that_rounds_to_zero_is_refused(
        self, name: str, threshold: Fraction
    ) -> None:
        with pytest.raises(ValueError, match="non-negative, got a negative value that rounds"):
            _with_threshold(name, threshold)

    @pytest.mark.parametrize("name", FUNCTIONS)
    @pytest.mark.parametrize(
        "threshold",
        [
            pytest.param(-(int(sys.float_info.max) + 1), id="-(max+1)"),
            pytest.param(-(10**5000), id="-10**5000"),
        ],
    )
    def test_below_the_lowest_float_is_refused(self, name: str, threshold: int) -> None:
        with pytest.raises(ValueError, match="non-negative, got a value below the lowest float"):
            _with_threshold(name, threshold)

    @pytest.mark.parametrize("name", FUNCTIONS)
    @pytest.mark.parametrize(
        "threshold",
        [
            pytest.param(int(sys.float_info.max) + 1, id="max+1"),
            pytest.param(Fraction(int(sys.float_info.max)) + Fraction(1, 2), id="max+1/2"),
            pytest.param(10**5000, id="10**5000"),
        ],
    )
    def test_beyond_the_largest_float_is_refused(self, name: str, threshold: object) -> None:
        """An integer or a fraction just above the largest float rounds down to it."""
        with pytest.raises(ValueError, match="finite number, got a value beyond the largest float"):
            _with_threshold(name, threshold)

    @pytest.mark.parametrize("name", FUNCTIONS)
    def test_negative_zero_is_zero(self, name: str) -> None:
        """On values with exact zeros of both signs, FLAT under either threshold."""
        result = _with_threshold(name, -0.0, zeros=True)

        _assert_identical(_fields(result), _fields(_with_threshold(name, 0.0, zeros=True)))
        assert not np.signbit(checked_threshold(-0.0, "threshold"))

    def test_exact_zeros_of_either_sign_are_flat_at_zero(self) -> None:
        """The smallest numbers either side of zero are moves; zero itself, of either sign, not."""
        tiny = 5e-324
        values = np.array([0.0, -0.0, tiny, -tiny])
        expected = [MoveDirection.FLAT, MoveDirection.FLAT, MoveDirection.UP, MoveDirection.DOWN]

        for threshold in (0.0, -0.0, 0, Fraction(0)):
            assert classify_moves(values, threshold=threshold).tolist() == expected

    @pytest.mark.parametrize("name", FUNCTIONS)
    @pytest.mark.parametrize(
        "threshold",
        [
            np.float16(0.05),
            np.float32(0.05),
            np.float64(0.05),
            np.longdouble(0.05),
            Fraction(1, 20),
            np.int64(0),
            np.uint8(0),
            np.uint64(0),
        ],
        ids=repr,
    )
    def test_numpy_and_python_numbers_give_the_same_answer(
        self, name: str, threshold: object
    ) -> None:
        """Every real type gives what its value as a Python float gives, of the same types."""
        reference = _with_threshold(name, float(threshold))  # type: ignore[arg-type]

        result = _with_threshold(name, threshold)

        _assert_identical(_fields(result), _fields(reference))

    @pytest.mark.parametrize("name", FUNCTIONS)
    def test_the_least_int64_is_refused_without_overflow(self, name: str) -> None:
        """Its absolute value does not exist in int64; nothing here takes it."""
        with np.errstate(all="raise"), warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="threshold must be non-negative"):
                _with_threshold(name, np.int64(-(2**63)))

    @pytest.mark.parametrize("name", FUNCTIONS)
    @pytest.mark.parametrize(
        "threshold", [np.timedelta64(1, "D"), np.timedelta64("NaT")], ids=["one day", "NaT"]
    )
    def test_a_duration_is_refused(self, name: str, threshold: object) -> None:
        with pytest.raises(TypeError, match="threshold must be a real number"):
            _with_threshold(name, threshold)
