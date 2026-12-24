"""
Tests for wild cluster bootstrap inference.

Tests the wild bootstrap implementation for CV fold-level inference.

Knowledge Tier: [T2] - Wild bootstrap is established, testing CV adaptation
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from temporalcv.inference import (
    WildBootstrapResult,
    wild_cluster_bootstrap,
)
from temporalcv.inference.wild_bootstrap import _webb_weights


class TestWildBootstrapBasic:
    """Basic functionality tests for wild cluster bootstrap."""

    def test_basic_bootstrap_runs(self) -> None:
        """Basic bootstrap should run without errors."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99, rng=42)

        assert isinstance(result, WildBootstrapResult)
        assert result.n_clusters == 5
        assert result.n_bootstrap == 99
        assert len(result.bootstrap_distribution) == 99

    def test_estimate_is_mean(self) -> None:
        """Original estimate should be mean of fold statistics."""
        fold_stats = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        expected_mean = np.mean(fold_stats)
        assert abs(result.estimate - expected_mean) < 1e-10

    def test_standard_error_positive(self) -> None:
        """Standard error should be positive."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        assert result.se > 0

    def test_confidence_interval_reasonable(self) -> None:
        """Confidence interval should have reasonable width and bounds."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=999, rng=42)

        # CI should have reasonable properties
        assert result.ci_lower < result.ci_upper  # Lower < upper
        assert result.ci_upper - result.ci_lower > 0  # Non-zero width
        # CI should be centered roughly around estimate (within 3 SE)
        ci_center = (result.ci_lower + result.ci_upper) / 2
        assert abs(ci_center - result.estimate) < 3 * result.se

    def test_p_value_in_range(self) -> None:
        """P-value should be in [0, 1]."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        assert 0 <= result.pvalue <= 1


class TestWeightSelection:
    """Tests for automatic weight distribution selection."""

    def test_webb_weights_for_few_folds(self) -> None:
        """Webb weights should be used for < 13 folds."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])  # 5 folds
        result = wild_cluster_bootstrap(fold_stats, weight_type="auto", rng=42)

        assert result.weight_type == "webb"

    def test_rademacher_weights_for_many_folds(self) -> None:
        """Rademacher weights should be used for >= 13 folds."""
        fold_stats = np.random.default_rng(42).standard_normal(15)
        result = wild_cluster_bootstrap(fold_stats, weight_type="auto")

        assert result.weight_type == "rademacher"

    def test_explicit_rademacher(self) -> None:
        """Explicit rademacher should be used regardless of fold count."""
        fold_stats = np.array([0.1, 0.2, 0.15])  # 3 folds
        result = wild_cluster_bootstrap(fold_stats, weight_type="rademacher")

        assert result.weight_type == "rademacher"

    def test_explicit_webb(self) -> None:
        """Explicit webb should be used regardless of fold count."""
        fold_stats = np.random.default_rng(42).standard_normal(20)
        result = wild_cluster_bootstrap(fold_stats, weight_type="webb")

        assert result.weight_type == "webb"


class TestReproducibility:
    """Tests for reproducibility with random_state."""

    def test_same_seed_same_result(self) -> None:
        """Same random_state should produce identical results."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])

        result1 = wild_cluster_bootstrap(fold_stats, n_bootstrap=99, rng=42)
        result2 = wild_cluster_bootstrap(fold_stats, n_bootstrap=99, rng=42)

        assert result1.se == result2.se
        assert result1.pvalue == result2.pvalue
        np.testing.assert_array_equal(
            result1.bootstrap_distribution, result2.bootstrap_distribution
        )

    def test_different_seed_different_result(self) -> None:
        """Different random_state should produce different results."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])

        result1 = wild_cluster_bootstrap(fold_stats, n_bootstrap=99, rng=42)
        result2 = wild_cluster_bootstrap(fold_stats, n_bootstrap=99, rng=123)

        assert not np.allclose(result1.bootstrap_distribution, result2.bootstrap_distribution)


class TestEdgeCases:
    """Edge case tests for wild bootstrap."""

    def test_minimum_folds(self) -> None:
        """Should work with minimum 2 folds."""
        fold_stats = np.array([0.1, 0.2])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        assert isinstance(result, WildBootstrapResult)
        assert result.n_clusters == 2

    def test_one_fold_raises(self) -> None:
        """Should raise error with only 1 fold."""
        fold_stats = np.array([0.1])

        with pytest.raises(ValueError, match="at least 2"):
            wild_cluster_bootstrap(fold_stats)

    def test_empty_array_raises(self) -> None:
        """Should raise error with empty array."""
        fold_stats = np.array([])

        with pytest.raises(ValueError, match="at least 2"):
            wild_cluster_bootstrap(fold_stats)

    def test_all_positive_statistics(self) -> None:
        """Should handle all positive statistics."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        assert result.estimate > 0

    def test_all_negative_statistics(self) -> None:
        """Should handle all negative statistics."""
        fold_stats = np.array([-0.1, -0.2, -0.15, -0.12, -0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        assert result.estimate < 0

    def test_mixed_sign_statistics(self) -> None:
        """Should handle mixed sign statistics."""
        fold_stats = np.array([0.1, -0.2, 0.15, -0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        assert isinstance(result, WildBootstrapResult)

    def test_zero_estimate(self) -> None:
        """Should handle statistics that average to near-zero."""
        fold_stats = np.array([0.1, -0.1, 0.05, -0.05])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        # P-value should be high for near-zero estimate
        assert result.pvalue > 0.5

    def test_few_folds_warning(self) -> None:
        """Should warn for very few folds (< 6)."""
        fold_stats = np.array([0.1, 0.2, 0.15])  # 3 folds

        with pytest.warns(UserWarning, match="Only 3 folds"):
            wild_cluster_bootstrap(fold_stats)


class TestParameterValidation:
    """Tests for parameter validation."""

    def test_invalid_n_bootstrap(self) -> None:
        """Should raise error for n_bootstrap < 1."""
        fold_stats = np.array([0.1, 0.2, 0.15])

        with pytest.raises(ValueError, match="n_bootstrap"):
            wild_cluster_bootstrap(fold_stats, n_bootstrap=0)

    def test_invalid_alpha(self) -> None:
        """Should raise error for alpha outside (0, 1)."""
        fold_stats = np.array([0.1, 0.2, 0.15])

        with pytest.raises(ValueError, match="alpha"):
            wild_cluster_bootstrap(fold_stats, alpha=0)

        with pytest.raises(ValueError, match="alpha"):
            wild_cluster_bootstrap(fold_stats, alpha=1)

    def test_invalid_weight_type(self) -> None:
        """Should raise error for invalid weight_type."""
        fold_stats = np.array([0.1, 0.2, 0.15])

        with pytest.raises(ValueError, match="weight_type"):
            wild_cluster_bootstrap(fold_stats, weight_type="invalid")  # type: ignore


class TestDataclassProperties:
    """Tests for WildBootstrapResult dataclass."""

    def test_frozen_dataclass(self) -> None:
        """WildBootstrapResult should be frozen."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        from dataclasses import FrozenInstanceError

        with pytest.raises(FrozenInstanceError):
            result.se = 999.0

    def test_all_fields_present(self) -> None:
        """Result should have all expected fields."""
        fold_stats = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
        result = wild_cluster_bootstrap(fold_stats, n_bootstrap=99)

        assert hasattr(result, "estimate")
        assert hasattr(result, "se")
        assert hasattr(result, "ci_lower")
        assert hasattr(result, "ci_upper")
        assert hasattr(result, "pvalue")
        assert hasattr(result, "n_bootstrap")
        assert hasattr(result, "n_clusters")
        assert hasattr(result, "weight_type")
        assert hasattr(result, "bootstrap_distribution")


# Seven fold statistics of the 2026-12-08 audit (04 STAT-06): mean 0.3043, sd 0.0172.
AUDIT_FOLDS = np.array([0.3, 0.32, 0.29, 0.31, 0.33, 0.3, 0.28])


class TestWebbWeights:
    """The Webb six-point distribution (Webb 2014, eq. 4): mean 0, variance 1."""

    def test_webb_points_are_the_six_published_values(self) -> None:
        """Weights take exactly +/-sqrt(3/2), +/-1, +/-sqrt(1/2).

        Before 2.5.0 the points were +/-1.5, +/-1, +/-0.5.
        """
        weights = _webb_weights(6000, np.random.default_rng(0))
        expected = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])

        np.testing.assert_allclose(np.unique(weights), expected, rtol=0, atol=1e-15)

    def test_webb_weight_variance_is_one(self) -> None:
        """E[w] = 0 and E[w^2] = 1; the old points gave E[w^2] = 7/6 = 1.1667."""
        points = np.unique(_webb_weights(6000, np.random.default_rng(0)))
        assert points.mean() == pytest.approx(0.0, abs=1e-15)
        assert np.mean(points**2) == pytest.approx(1.0, abs=1e-15)

        weights = _webb_weights(600_000, np.random.default_rng(1))
        assert weights.mean() == pytest.approx(0.0, abs=0.005)
        assert np.mean(weights**2) == pytest.approx(1.0, abs=0.005)


class TestStudentTInterval:
    """The interval and SE are the Student t ones over folds (2026-12-08 audit, 16 E2)."""

    def test_interval_on_audit_folds(self) -> None:
        """Pinned values: se 0.006494, interval [0.28839, 0.32018].

        Before 2.5.0 the same call gave se 0.1179 and the interval
        [-0.241, 0.221], which excludes the estimate 0.3043.
        """
        result = wild_cluster_bootstrap(AUDIT_FOLDS, rng=0)

        assert result.estimate == pytest.approx(0.3042857, abs=1e-7)
        assert result.se == pytest.approx(0.0064944, abs=1e-7)
        assert result.ci_lower == pytest.approx(0.2883946, abs=1e-7)
        assert result.ci_upper == pytest.approx(0.3201769, abs=1e-7)
        assert result.ci_lower < result.estimate < result.ci_upper

    def test_interval_matches_scipy_t_interval(self) -> None:
        """ci = estimate +/- t(1 - alpha/2, G - 1) * s / sqrt(G) for several alpha."""
        folds = np.array([0.15, 0.22, -0.05, 0.18, 0.12])
        sem = stats.sem(folds)

        for alpha in (0.01, 0.05, 0.10, 0.20):
            result = wild_cluster_bootstrap(folds, n_bootstrap=99, alpha=alpha, rng=3)
            low, high = stats.t.interval(1 - alpha, len(folds) - 1, loc=folds.mean(), scale=sem)

            assert result.se == pytest.approx(sem, rel=1e-12)
            assert result.ci_lower == pytest.approx(low, rel=1e-12)
            assert result.ci_upper == pytest.approx(high, rel=1e-12)

    def test_interval_moves_with_the_estimate(self) -> None:
        """Adding a constant to every fold shifts the interval by it and keeps the SE.

        The old percentile interval stayed centred at 0 whatever the estimate.
        """
        base = wild_cluster_bootstrap(AUDIT_FOLDS, rng=0)
        shifted = wild_cluster_bootstrap(AUDIT_FOLDS + 10.0, rng=0)

        assert shifted.se == pytest.approx(base.se, rel=1e-9)
        assert shifted.ci_lower == pytest.approx(base.ci_lower + 10.0, rel=1e-12)
        assert shifted.ci_upper == pytest.approx(base.ci_upper + 10.0, rel=1e-12)
        centre = (shifted.ci_lower + shifted.ci_upper) / 2
        assert centre == pytest.approx(shifted.estimate, rel=1e-12)

    def test_interval_does_not_depend_on_the_bootstrap(self) -> None:
        """Seed, number of draws and weight type change the p-value only."""
        reference = wild_cluster_bootstrap(AUDIT_FOLDS, n_bootstrap=999, rng=0)

        for kwargs in (
            {"n_bootstrap": 999, "rng": 1},
            {"n_bootstrap": 49, "rng": 0},
            {"n_bootstrap": 999, "rng": 0, "weight_type": "rademacher"},
        ):
            other = wild_cluster_bootstrap(AUDIT_FOLDS, **kwargs)  # type: ignore[arg-type]
            assert other.se == reference.se
            assert other.ci_lower == reference.ci_lower
            assert other.ci_upper == reference.ci_upper

    def test_bootstrap_distribution_is_the_null_distribution(self) -> None:
        """The draws mean(w * d) are centred at 0, far from the estimate 0.3043."""
        result = wild_cluster_bootstrap(AUDIT_FOLDS, n_bootstrap=4999, rng=0)

        assert abs(np.mean(result.bootstrap_distribution)) < 0.01
        # sd of mean(w * d) is sqrt(sum(d^2)) / G = 0.1151 for variance-1 weights
        # (the old Webb points, variance 7/6, gave about 0.124).
        expected_sd = np.sqrt(np.sum(AUDIT_FOLDS**2)) / len(AUDIT_FOLDS)
        assert np.std(result.bootstrap_distribution, ddof=1) == pytest.approx(expected_sd, rel=0.03)

    def test_identical_folds_give_zero_width_interval(self) -> None:
        """With no spread across folds the SE is 0 and the interval is a point."""
        result = wild_cluster_bootstrap(np.full(6, 0.25), n_bootstrap=99, rng=0)

        assert result.se == 0.0
        assert result.ci_lower == result.ci_upper == pytest.approx(0.25)
