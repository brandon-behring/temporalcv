"""
Tests for influence diagnostics module.

Tests both observation-level and block-level influence computation.

Knowledge Tier: [T2] - Influence functions with HAC adjustment
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from temporalcv.diagnostics import (
    InfluenceDiagnostic,
    compute_dm_influence,
)
from temporalcv.statistical_tests import dm_test


class TestInfluenceDiagnosticsBasic:
    """Basic functionality tests for influence diagnostics."""

    def test_basic_influence_computation(self) -> None:
        """
        Basic influence computation should work without errors.
        """
        rng = np.random.default_rng(42)
        n = 100
        errors1 = rng.standard_normal(n)
        errors2 = rng.standard_normal(n)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2)

        assert isinstance(result, InfluenceDiagnostic)
        assert len(result.observation_influence) == n
        assert len(result.observation_high_mask) == n
        assert len(result.block_influence) > 0
        assert len(result.block_indices) == len(result.block_influence)

    def test_outlier_detection_observation_level(self) -> None:
        """
        Single large outlier should be detected at observation level.
        """
        rng = np.random.default_rng(42)
        n = 100
        errors1 = rng.standard_normal(n) * 0.1
        errors2 = rng.standard_normal(n) * 0.1

        # Add large outlier at position 50
        errors1[50] = 10.0  # Huge outlier

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2)

        # Observation 50 should have high influence
        assert result.observation_high_mask[50], (
            "Outlier observation should be flagged as high influence"
        )
        assert result.n_high_influence_obs >= 1

    def test_outlier_detection_block_level(self) -> None:
        """
        Block containing outlier should have high influence.
        """
        rng = np.random.default_rng(42)
        n = 100
        errors1 = rng.standard_normal(n) * 0.1
        errors2 = rng.standard_normal(n) * 0.1

        # Add outlier
        errors1[50] = 10.0

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=1)

        # At least one block should have high influence
        assert result.n_high_influence_blocks >= 1

    def test_no_outliers_few_flags(self) -> None:
        """
        Random normal errors should have few high-influence points.
        """
        rng = np.random.default_rng(42)
        n = 100
        errors1 = rng.standard_normal(n)
        errors2 = rng.standard_normal(n)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2)

        # With threshold=2σ, expect ~5% flagged at most
        flag_rate = result.n_high_influence_obs / n
        assert flag_rate < 0.15, f"Too many flags ({flag_rate:.1%}) for random normal errors"


class TestTheObservationScoresUseTheVarianceOfDMTest:
    """
    psi_i = (d_i - mean) / sqrt(n * V), with V the variance of the mean in ``dm_test``.

    Without the Harvey adjustment the DM statistic is mean / sqrt(V), so the scores are
    (d_i - mean) * DM / (mean * sqrt(n)). Through 2.5.0 the scores used another variance:
    Bartlett weights, and at h = 1 lags that ``dm_test`` never used.
    """

    @pytest.mark.parametrize("loss", ["squared", "absolute"])
    @pytest.mark.parametrize("h", [1, 2, 4])
    def test_scores_follow_from_the_statistic(self, h: int, loss: str) -> None:
        rng = np.random.default_rng(5)
        errors1, errors2 = rng.standard_normal(60), 1.3 * rng.standard_normal(60)
        d = errors1**2 - errors2**2 if loss == "squared" else np.abs(errors1) - np.abs(errors2)

        scores = compute_dm_influence(
            errors_1=errors1, errors_2=errors2, horizon=h, loss=loss
        ).observation_influence

        statistic = dm_test(
            errors_1=errors1, errors_2=errors2, horizon=h, loss=loss, harvey_correction=False
        ).statistic
        expected = (d - d.mean()) * statistic / (d.mean() * np.sqrt(60))
        np.testing.assert_allclose(scores, expected, rtol=1e-10, atol=1e-13)

    def test_at_one_step_the_scores_are_standard_scores(self) -> None:
        rng = np.random.default_rng(5)
        errors1, errors2 = rng.standard_normal(60), 1.3 * rng.standard_normal(60)
        d = errors1**2 - errors2**2

        scores = compute_dm_influence(
            errors_1=errors1, errors_2=errors2, horizon=1
        ).observation_influence

        np.testing.assert_allclose(scores, (d - d.mean()) / d.std(), rtol=1e-12, atol=1e-14)

    def test_scores_where_the_variance_of_2_5_0_was_zero(self) -> None:
        """
        A differential of 1.5, -0.5, 1.5, ... at h = 2.

        The Bartlett estimate of 2.5.0 (divisor n - j) is zero here, so every score was
        zero, while ``dm_test`` now returns a statistic of 14.25. The deviations are
        1 and -1, and V * n is 1/30: the scores are sqrt(30) and -sqrt(30).
        """
        d = np.tile([1.5, -0.5], 15)
        errors1, errors2 = np.maximum(d, 0.0), np.maximum(-d, 0.0)

        scores = compute_dm_influence(
            errors_1=errors1, errors_2=errors2, horizon=2, loss="absolute"
        ).observation_influence

        np.testing.assert_allclose(scores, np.sqrt(30.0) * np.tile([1.0, -1.0], 15), rtol=1e-12)

    def test_the_unit_of_the_errors_does_not_matter(self) -> None:
        rng = np.random.default_rng(5)
        errors1, errors2 = rng.standard_normal(60), 1.3 * rng.standard_normal(60)

        scores = compute_dm_influence(
            errors_1=1e-90 * errors1, errors_2=1e-90 * errors2, horizon=2
        ).observation_influence

        expected = compute_dm_influence(
            errors_1=errors1, errors_2=errors2, horizon=2
        ).observation_influence
        np.testing.assert_allclose(scores, expected, rtol=1e-10)


class TestLossDifferencesThatAgreeInMostDigits:
    """
    43 absolute errors of 1, the first nine raised by 9 * eps, against zeros.

    Less their mean, the nine are 9 * eps * 34/43 and the others -9 * eps * 9/43, so the
    nine lie sqrt(34/9) = 1.944 standard deviations from the mean, under the threshold of
    2. A mean computed in one pass is off by rounding of the order of eps: release 2.5.0
    put the nine at 2.185 standard deviations and flagged them, and flagged all 43 blocks.
    """

    @pytest.fixture
    def diagnostic(self) -> InfluenceDiagnostic:
        errors = np.ones(43)
        errors[:9] += 9 * 2.0**-52
        return compute_dm_influence(errors_1=errors, errors_2=np.zeros(43), loss="absolute")

    def test_the_observation_scores(self, diagnostic: InfluenceDiagnostic) -> None:
        scores = diagnostic.observation_influence

        assert np.max(np.abs(scores)) / np.std(scores) == pytest.approx(math.sqrt(34 / 9))
        assert diagnostic.n_high_influence_obs == 0

    def test_the_block_scores(self, diagnostic: InfluenceDiagnostic) -> None:
        """At h = 1 a block is one row, whose score is its centred value times sqrt(n)/42."""
        blocks = diagnostic.block_influence

        assert np.max(np.abs(blocks)) / np.std(blocks) == pytest.approx(math.sqrt(34 / 9))
        assert diagnostic.n_high_influence_blocks == 0


class TestBlocksWhoseLossesAreEqualUpToTheirPrecision:
    """
    A block's sum is known to the uncertainty of its losses (each error taken as known to one
    unit in its last place, as in ``dm_test``) and the rounding of the sum. Where one mean is
    within that of every block's sum, the blocks' losses are equal up to their precision:
    every score is zero and no block is flagged.
    """

    def test_equal_block_sums(self) -> None:
        """
        Squared errors of 0, 0, 5 in nine blocks of three rows and 0, 3, 4 in the tenth,
        against zeros: every block's differential sums to 25. The centred values are 25 less
        a mean of 25/3, which is not a float: the sums of the rounded values differed by
        3.6e-16 in the tenth block, and that rounding was taken for influence.
        """
        errors = np.array([0.0, 0.0, 5.0] * 9 + [0.0, 3.0, 4.0])

        result = compute_dm_influence(
            errors_1=errors, errors_2=np.zeros(30), horizon=3, loss="squared"
        )

        assert result.block_influence.tolist() == [0.0] * 10
        assert result.n_high_influence_blocks == 0

    @pytest.mark.parametrize("loss", ["squared", "absolute"])
    def test_the_same_errors_in_every_block(self, loss: str) -> None:
        """
        Errors of 0, 0.1 and 1 in every block of both models, in another order in the tenth
        block of the second. The losses of 0.1 are rounded, and in the tenth block their
        difference from 1 is rounded again: the exact sums of the rounded differentials
        differ by about 1e-17, and the tenth block was flagged.
        """
        errors1 = np.array([0.0, 0.1, 1.0] * 10)
        errors2 = np.array([0.1, 0.0, 1.0] * 9 + [0.1, 1.0, 0.0])

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=3, loss=loss)

        assert result.block_influence.tolist() == [0.0] * 10
        assert result.n_high_influence_blocks == 0

    @pytest.mark.parametrize(
        ("errors1", "errors2", "h"),
        [
            (
                np.array([0.0, 0.0, 5 * 2.0**300] * 9 + [1.0, 3 * 2.0**300, 4 * 2.0**300]),
                np.zeros(30),
                3,
            ),
            (
                np.r_[2.0**480, 2.0**32, 0.0, 2.0**-60, np.tile([2.0**480, 2.0**32, 0.0, 0.0], 9)],
                np.tile([2.0**480, 0.0, 2.0**32, 0.0], 10),
                4,
            ),
        ],
        ids=["one of 25 * 2**600", "2**-120 beside 2**64"],
    )
    def test_a_difference_far_below_the_precision_of_the_losses(
        self, errors1: np.ndarray, errors2: np.ndarray, h: int
    ) -> None:
        """
        Squared losses that sum alike in every block, but for 1 beside 25 * 2**600 in the
        last block of the first case, and 2**-120 beside 2**64 in the first block of the
        second: far below the precision of the large losses. In the first case the scores
        were -0.020 and 0.183, whose squares vanished in the unit of the differential, and no
        block was flagged. In the second the first block was flagged in one revision.
        """
        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=h, loss="squared")

        assert result.block_influence.tolist() == [0.0] * 10
        assert result.n_high_influence_blocks == 0

    def test_a_difference_of_one_unit_in_the_last_place(self) -> None:
        """
        The 5 of the first block raised by 2**-50, one unit in its last place: its square
        rounds to 25 + 3 * 2**-48, within the precision of a square of 25.
        """
        errors = np.array([0.0, 0.0, 5.0] * 9 + [0.0, 3.0, 4.0])
        errors[2] += 2.0**-50

        result = compute_dm_influence(
            errors_1=errors, errors_2=np.zeros(30), horizon=3, loss="squared"
        )

        assert result.block_influence.tolist() == [0.0] * 10
        assert result.n_high_influence_blocks == 0

    def test_a_difference_beyond_the_precision_keeps_its_sign(self) -> None:
        """
        Raised by 2**-30, the first block's sum exceeds the others' by 10 * 2**-30, about
        1e5 times the precision of a square of 25: it lies 0.9 of that above the mean of the
        block sums, three standard deviations of the scores, and the nine others 0.1 below.
        The sums are as computed: the tenth block's, of 9 and 16, differs from those of 25 by
        their rounding, 3.6e-16, which is within its precision.
        """
        errors = np.array([0.0, 0.0, 5.0] * 9 + [0.0, 3.0, 4.0])
        errors[2] += 2.0**-30

        result = compute_dm_influence(
            errors_1=errors, errors_2=np.zeros(30), horizon=3, loss="squared"
        )

        scores = result.block_influence
        assert scores[0] > 0 and np.all(scores[1:] < 0)
        assert scores[1:9].tolist() == [scores[1]] * 8
        assert scores[9] == pytest.approx(scores[1], rel=1e-5, abs=0)
        assert scores[0] / scores[1] == pytest.approx(-9.0, rel=1e-12)
        assert result.block_high_mask.tolist() == [True] + [False] * 9

    def test_a_difference_in_a_long_series(self) -> None:
        """
        Squared errors of 1 and 0 in turn against 0 and 1, 8,192 periods at h = 2, the first
        raised by 2**-39: the first block sums to 2**-38, some 1,365 times the precision of
        its two losses (12 eps), and lies 64 standard deviations from the others. A bound on the rounding
        of the mean, which grows with n, took it for rounding, and every score was zero.
        """
        errors1, errors2 = np.array([1.0, 0.0] * 4096), np.array([0.0, 1.0] * 4096)
        errors1[0] += 2.0**-39

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=2, loss="squared")

        scores = result.block_influence
        expected = Fraction(2) ** -38 * (1 - Fraction(2, 8192)) / 8190
        assert scores[0] == pytest.approx(float(expected) * math.sqrt(8192), rel=1e-12, abs=0)
        assert scores[1:].tolist() == [scores[1]] * 4095
        assert result.block_high_mask.tolist() == [True] + [False] * 4095

    def test_a_small_block_beside_large_ones_keeps_its_sign(self) -> None:
        """
        A differential of zeros but for 2**53 and -2**53 in periods 0 and 128, 1 in every
        eighth period from 8 to 120, and 1/64 in period 3, at h = 1. Period 3 is below the
        mean, (15 + 1/64) / 256: its exact score is -0.0027. Its centred value, beside the
        two large values that absorbed the mean, gave +0.00098.
        """
        d = np.zeros(256)
        d[0], d[128] = 2.0**53, -(2.0**53)
        d[8:128:8] = 1.0
        d[3] = 1 / 64

        result = compute_dm_influence(
            errors_1=np.maximum(d, 0), errors_2=np.maximum(-d, 0), horizon=1, loss="absolute"
        )

        expected = (Fraction(1, 64) - (15 + Fraction(1, 64)) / 256) / 255 * 16
        assert result.block_influence[3] == pytest.approx(float(expected), rel=1e-12, abs=0)
        assert float(expected) == pytest.approx(-0.0026999081, rel=1e-8)

    def test_the_uncertainty_of_one_block_does_not_make_others_equal(self) -> None:
        """
        Absolute errors of A + 8 against A, then A against A + 8 (A = 2**55), then 1 against 0
        in period 2 and 0 against 1 in period 4, at h = 2. The first block's differentials,
        8 and -8, are known to 32 each; the next two blocks sum to 1 and -1, known to 1e-16:
        no one mean is within the precision of both. Crediting the first block's uncertainty
        to the mean, and the mean's to every block, made them equal and every score zero.
        """
        big = 2.0**55
        errors1, errors2 = np.zeros(30), np.zeros(30)
        errors1[:3] = [big + 8, big, 1.0]
        errors2[:2] = [big, big + 8]
        errors2[4] = 1.0

        result = compute_dm_influence(
            errors_1=errors1, errors_2=errors2, horizon=2, loss="absolute"
        )

        scores = result.block_influence
        assert scores[1] == -scores[2] == pytest.approx(math.sqrt(30) / 28, rel=1e-12, abs=0)
        assert result.block_high_mask.tolist() == [False, True, True] + [False] * 12

    def test_a_last_block_of_one_value_has_no_rounding(self) -> None:
        """
        21 absolute errors of 1 against zeros, the last raised by 6 * 2**-52, at h = 2: ten
        blocks of two and a last block of one. That block's sum is its one value, exact. A
        bound of eps on its rounding put one mean, 1 + 3 eps, within the precision of every
        block's sum, and every score was zero; the last block is flagged.
        """
        errors = np.ones(21)
        errors[-1] += 6 * 2.0**-52

        result = compute_dm_influence(
            errors_1=errors, errors_2=np.zeros(21), horizon=2, loss="absolute"
        )

        eps = Fraction(2) ** -52
        mean = (21 + 6 * eps) / 21
        full, last = (2 - 2 * mean) / 19, (1 + 6 * eps - mean) / 20
        expected = [float(full) * math.sqrt(21)] * 10 + [float(last) * math.sqrt(21)]
        assert result.block_influence.tolist() == pytest.approx(expected, rel=1e-12, abs=0)
        assert result.block_high_mask.tolist() == [False] * 10 + [True]

    def test_equal_losses_far_larger_than_the_others_overflow_nothing(self) -> None:
        """
        Absolute errors of 2**800 in both models in every fourth period, beside errors of
        2**-273 that differ: a bound on the uncertainty that counted the equal losses
        overflowed in the unit of the differential, and np.errstate(over="raise") raised.
        """
        a, b = 2.0**800, 2.0**-273
        errors1, errors2 = np.array([a, b, 0.0, 0.0] * 10), np.array([a, 0.0, b, 0.0] * 10)

        default = compute_dm_influence(
            errors_1=errors1, errors_2=errors2, horizon=2, loss="absolute"
        )
        with np.errstate(over="raise"):
            strict = compute_dm_influence(
                errors_1=errors1, errors_2=errors2, horizon=2, loss="absolute"
            )

        assert strict.block_influence.tolist() == default.block_influence.tolist()
        assert default.n_high_influence_blocks == 0


class TestCentredSumsBesideLargeValues:
    """
    Where a block's centred sum is within the error of the mean of two passes, the values
    are centred again on a mean to twice the precision of a float. The flags compare the
    scores relative to the largest centred sum; each returned score is formed from its own.
    """

    def test_a_mean_far_below_the_values_of_a_block(self) -> None:
        """
        Absolute-loss differentials A, -A, -A and A (A = 2**60), then 16 and 0 thirteen
        times, then 17 and 0, at h = 2. The mean, 225/32, is below half a unit in the last
        place of A: subtracted from each value it was lost in the first two blocks, whose
        scores were zero, and the other 14 blocks were flagged instead of those two.
        """
        big = 2.0**60
        d = np.array([big, -big, -big, big] + [16.0, 0.0] * 13 + [17.0, 0.0])

        result = compute_dm_influence(
            errors_1=np.maximum(d, 0), errors_2=np.maximum(-d, 0), horizon=2, loss="absolute"
        )

        expected = float(-2 * Fraction(225, 32) / 30) * math.sqrt(32)
        assert result.block_influence[:2].tolist() == pytest.approx(
            [expected] * 2, rel=1e-12, abs=0
        )
        assert result.block_high_mask.tolist() == [True, True] + [False] * 14

    def test_scores_far_below_the_unit_of_the_differential(self) -> None:
        """
        Absolute-loss differentials A, -A, -A, A, b, 0, -b and 0, then zeros, 256 periods at
        h = 2, with A = 2**500 and b = 2**-568. In the unit of A the blocks of b sum to
        2**-1069, and divided by 254 they vanished: every score was zero. In the unit of the
        losses they are b / 254 * 16 and its negative, and those two blocks are flagged.
        """
        big, small = 2.0**500, 2.0**-568
        d = np.zeros(256)
        d[:8] = [big, -big, -big, big, small, 0.0, -small, 0.0]

        result = compute_dm_influence(
            errors_1=np.maximum(d, 0), errors_2=np.maximum(-d, 0), horizon=2, loss="absolute"
        )

        expected = small / 254 * 16
        assert result.block_influence[2:4].tolist() == pytest.approx(
            [expected, -expected], rel=1e-12, abs=0
        )
        assert np.flatnonzero(result.block_high_mask).tolist() == [2, 3]

    def test_scores_far_below_the_largest_centred_sum(self) -> None:
        """
        Absolute-loss differentials A, A, -A, -A, b, 0, -b and 0, then eight zeros, at h = 2,
        with A = 2**500 and b = 14 * 2**-573. The blocks of b score b / 14 * 4 = 2**-571 and
        its negative. Divided in the unit of the largest centred sum, 2A, they vanished.
        """
        big, small = 2.0**500, 14 * 2.0**-573
        d = np.array([big, big, -big, -big, small, 0.0, -small, 0.0] + [0.0] * 8)

        result = compute_dm_influence(
            errors_1=np.maximum(d, 0), errors_2=np.maximum(-d, 0), horizon=2, loss="absolute"
        )

        assert result.block_influence[2:4].tolist() == [2.0**-571, -(2.0**-571)]
        assert result.block_influence[0] == -result.block_influence[1] > 0

    def test_the_mean_where_the_roundings_exceed_the_pairwise_sum(self) -> None:
        """
        2**120, 2**60, -2**120, 0, 1, 0, 0 and 0: the pairwise sum is 1 and its roundings
        2**60. Adding the two parts by FastTwoSum, which needs the first to be the larger,
        lost the 1; the correction to the mean 2**57 is 1/8.
        """
        from temporalcv.diagnostics.influence import _mean_in_two_parts

        values = np.array([2.0**120, 2.0**60, -(2.0**120), 0.0, 1.0, 0.0, 0.0, 0.0])

        assert _mean_in_two_parts(values) == (2.0**57, 0.125)


class TestTheInfluenceFunctionChecksWhatDMTestChecks:
    def test_a_horizon_of_another_integer_type_is_that_horizon(self) -> None:
        """
        np.int8(3) made (2h - 1) * n overflow inside the variance, and 3.0 failed in range().

        The differential 10, 9, -16, then 27 ones, has a long-run variance of exactly
        zero at h = 3, so the Bartlett weights give the scores their scale.
        """
        d = np.array([10.0, 9.0, -16.0] + [1.0] * 27)
        errors1, errors2 = np.maximum(d, 0.0), np.maximum(-d, 0.0)
        expected = compute_dm_influence(
            errors_1=errors1, errors_2=errors2, horizon=3, loss="absolute"
        )

        for h in (np.int8(3), 3.0):
            result = compute_dm_influence(
                errors_1=errors1, errors_2=errors2, horizon=h, loss="absolute"
            )
            np.testing.assert_array_equal(
                result.observation_influence, expected.observation_influence
            )

        assert np.ptp(expected.observation_influence) > 1.0

    def test_a_loss_that_is_not_finite_raises(self) -> None:
        """One error of 1e200 gave scores of zero and block scores of nan, and no flag."""
        rng = np.random.default_rng(0)
        errors1 = rng.standard_normal(40)
        errors1[3] = 1e200

        with pytest.raises(ValueError, match="loss differential is not finite"):
            compute_dm_influence(errors_1=errors1, errors_2=rng.standard_normal(40))

    @pytest.mark.parametrize("h", [1, 3])
    def test_a_missing_error_in_the_second_series_raises(self, h: int) -> None:
        errors1 = np.random.default_rng(1).standard_normal(30)
        errors2 = errors1.copy()
        errors2[4] = np.nan

        with pytest.raises(ValueError, match="errors_2 must be finite"):
            compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=h)

    @pytest.mark.parametrize("h", [30, 30.0, 31.0, 32.0])
    def test_a_horizon_of_the_sample_size_or_more_raises(self, h: float) -> None:
        errors1 = np.random.default_rng(2).standard_normal(30)

        with pytest.raises(ValueError, match="horizon must be below the number of observations"):
            compute_dm_influence(errors_1=errors1, errors_2=0.5 * errors1, horizon=h)  # type: ignore[arg-type]

    def test_block_scores_of_tiny_losses_under_strict_floating_point_errors(self) -> None:
        """Errors of 0, then 29 of 2**-600: the block scores underflow to 0, as they are."""
        errors1, errors2 = np.r_[0.0, np.full(29, 2.0**-600)], np.zeros(30)

        with np.errstate(under="raise"):
            result = compute_dm_influence(errors_1=errors1, errors_2=errors2)

        unit = compute_dm_influence(errors_1=np.r_[0.0, np.ones(29)], errors_2=errors2)
        np.testing.assert_array_equal(result.block_high_mask, unit.block_high_mask)
        assert np.all(np.asarray(result.block_influence) == 0.0)

    @pytest.mark.parametrize("size", [1e105, 1e154])
    def test_block_scores_of_large_losses(self, size: float) -> None:
        """
        Errors of 0, then 29 of ``size``, against 0: the block of the 0 stands out.

        The flags are those of the same errors at unit size, and the block scores are
        theirs times ``size**2``. The spread of the scores was taken in the unit of the
        losses, where its square overflows: no block was flagged, and at 1e154 the
        scores were nan.
        """
        errors1, errors2 = np.r_[0.0, np.full(29, size)], np.zeros(30)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2)

        unit = compute_dm_influence(errors_1=np.r_[0.0, np.ones(29)], errors_2=errors2)
        np.testing.assert_array_equal(result.block_high_mask, unit.block_high_mask)
        np.testing.assert_allclose(
            result.block_influence, unit.block_influence * size**2, rtol=1e-12
        )
        assert unit.block_high_mask.tolist() == [True] + [False] * 29

    def test_the_flags_are_set_on_the_loss_differential_itself(self) -> None:
        """More than two standard deviations from the mean, whatever the variance used."""
        rng = np.random.default_rng(11)
        errors1, errors2 = rng.standard_t(3, 80), rng.standard_t(3, 80)
        d = errors1**2 - errors2**2

        for h in (1, 4):
            result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=h)
            expected = np.abs(d - d.mean()) > 2.0 * d.std()
            np.testing.assert_array_equal(result.observation_high_mask, expected)
            assert expected.sum() > 0


class TestInfluenceHorizonParameter:
    """Tests for horizon (h) parameter effects."""

    def test_h1_creates_single_obs_blocks(self) -> None:
        """With h=1, blocks should be single observations."""
        rng = np.random.default_rng(42)
        n = 50
        errors1 = rng.standard_normal(n)
        errors2 = rng.standard_normal(n)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=1)

        # With h=1, should have n blocks of size 1
        assert len(result.block_indices) == n
        for start, end in result.block_indices:
            assert end - start == 1

    def test_h4_creates_larger_blocks(self) -> None:
        """With h=4, blocks should be size 4."""
        rng = np.random.default_rng(42)
        n = 100
        errors1 = rng.standard_normal(n)
        errors2 = rng.standard_normal(n)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=4)

        # With h=4, blocks should be size 4
        expected_n_blocks = n // 4
        assert len(result.block_indices) == expected_n_blocks

        for start, end in result.block_indices[:-1]:  # All but last
            assert end - start == 4


class TestInfluenceLossFunction:
    """Tests for different loss functions."""

    def test_squared_loss(self) -> None:
        """Squared loss should use squared errors."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(50)
        errors2 = rng.standard_normal(50)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, loss="squared")

        # Should complete without error
        assert isinstance(result, InfluenceDiagnostic)

    def test_absolute_loss(self) -> None:
        """Absolute loss should use absolute errors."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(50)
        errors2 = rng.standard_normal(50)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, loss="absolute")

        # Should complete without error
        assert isinstance(result, InfluenceDiagnostic)

    def test_different_losses_different_results(self) -> None:
        """Different loss functions may give different influence patterns."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(100)
        errors2 = rng.standard_normal(100)

        result_sq = compute_dm_influence(errors_1=errors1, errors_2=errors2, loss="squared")
        result_abs = compute_dm_influence(errors_1=errors1, errors_2=errors2, loss="absolute")

        # Results should differ (not exactly equal)
        # This is a weak test - just checks they're computed differently
        assert not np.allclose(result_sq.observation_influence, result_abs.observation_influence)


class TestInfluenceThreshold:
    """Tests for influence threshold parameter."""

    def test_higher_threshold_fewer_flags(self) -> None:
        """Higher threshold should flag fewer observations."""
        rng = np.random.default_rng(42)
        n = 100
        errors1 = rng.standard_normal(n)
        errors2 = rng.standard_normal(n)

        result_2 = compute_dm_influence(errors_1=errors1, errors_2=errors2, influence_threshold=2.0)
        result_3 = compute_dm_influence(errors_1=errors1, errors_2=errors2, influence_threshold=3.0)

        assert result_3.n_high_influence_obs <= result_2.n_high_influence_obs
        assert result_3.n_high_influence_blocks <= result_2.n_high_influence_blocks

    def test_threshold_stored_in_result(self) -> None:
        """Threshold value should be stored in result."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(50)
        errors2 = rng.standard_normal(50)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, influence_threshold=2.5)

        assert result.influence_threshold == 2.5


class TestInfluenceEdgeCases:
    """Edge case tests for influence diagnostics."""

    def test_minimum_sample_size(self) -> None:
        """Should require minimum sample size."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(5)
        errors2 = rng.standard_normal(5)

        with pytest.raises(ValueError, match="at least 10"):
            compute_dm_influence(errors_1=errors1, errors_2=errors2)

    def test_mismatched_array_lengths(self) -> None:
        """Should reject arrays of different lengths."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(50)
        errors2 = rng.standard_normal(60)

        with pytest.raises(ValueError, match="same length"):
            compute_dm_influence(errors_1=errors1, errors_2=errors2)

    def test_identical_errors(self) -> None:
        """Identical errors should handle gracefully."""
        n = 50
        errors = np.ones(n)

        result = compute_dm_influence(errors_1=errors, errors_2=errors)

        # All loss differentials are zero - should handle
        assert isinstance(result, InfluenceDiagnostic)

    def test_perfect_model_vs_baseline(self) -> None:
        """
        Perfect model (errors1=0) vs baseline should work.
        """
        rng = np.random.default_rng(42)
        n = 50
        errors1 = np.zeros(n)  # Perfect predictions
        errors2 = rng.standard_normal(n)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2)

        # Should complete without error
        assert isinstance(result, InfluenceDiagnostic)


class TestInfluenceDataclassProperties:
    """Tests for InfluenceDiagnostic dataclass."""

    def test_frozen_dataclass(self) -> None:
        """InfluenceDiagnostic should be frozen (intent, not enforcement)."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(50)
        errors2 = rng.standard_normal(50)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2)

        # Should raise FrozenInstanceError on attribute assignment
        from dataclasses import FrozenInstanceError

        with pytest.raises(FrozenInstanceError):
            result.influence_threshold = 5.0

    def test_block_indices_format(self) -> None:
        """Block indices should be (start, end) tuples."""
        rng = np.random.default_rng(42)
        errors1 = rng.standard_normal(50)
        errors2 = rng.standard_normal(50)

        result = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=5)

        for start, end in result.block_indices:
            assert isinstance(start, int)
            assert isinstance(end, int)
            assert start < end
            assert start >= 0
