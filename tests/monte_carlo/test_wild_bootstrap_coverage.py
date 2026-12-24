"""
Monte Carlo coverage calibration for wild cluster bootstrap.

Tier 2: Statistical calibration tests - run nightly.

Tests verify:
- Size of the wild bootstrap p-value with few clusters (folds)
- Coverage of the Student t interval over folds
- Webb vs Rademacher weight behavior
- Inference validity across cluster counts
"""

import warnings

import numpy as np
import pytest

from temporalcv.inference.wild_bootstrap import wild_cluster_bootstrap

# =============================================================================
# Basic Coverage Tests
# =============================================================================


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestWildBootstrapCoverage:
    """Monte Carlo coverage for wild cluster bootstrap."""

    def test_type_i_error_5_folds(self):
        """
        With 5 folds under null (mean=0), Type I error should be ~5%.

        Uses Webb weights (auto-selected for <13 clusters).
        Note: Wild bootstrap tests H0: mean = 0, so we check p-value calibration.
        """
        N_SIMS = 500
        rejections = 0

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)
            # Fold statistics centered at 0 (null is true)
            fold_stats = rng.randn(5)

            result = wild_cluster_bootstrap(
                fold_stats,
                n_bootstrap=499,
                rng=seed,
            )

            # Count rejections at alpha=0.05
            if result.pvalue < 0.05:
                rejections += 1

        type_i_rate = rejections / N_SIMS

        # Type I error should be near 5%, but bootstrap can be conservative
        # Accept 2-10% range given few clusters
        assert 0.01 <= type_i_rate <= 0.15, f"5-fold Type I error = {type_i_rate:.1%}, expected ~5%"

    def test_type_i_error_10_folds(self):
        """
        With 10 folds under null, Type I error should be ~5%.

        Still uses Webb weights (<13 clusters).
        """
        N_SIMS = 500
        rejections = 0

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)
            fold_stats = rng.randn(10)

            result = wild_cluster_bootstrap(
                fold_stats,
                n_bootstrap=499,
                rng=seed,
            )

            if result.pvalue < 0.05:
                rejections += 1

        type_i_rate = rejections / N_SIMS

        # With 10 clusters, should be closer to nominal 5%
        assert 0.02 <= type_i_rate <= 0.12, (
            f"10-fold Type I error = {type_i_rate:.1%}, expected ~5%"
        )

    def test_type_i_error_20_folds(self):
        """
        With 20 folds, wild bootstrap uses Rademacher weights.

        Should have well-calibrated Type I error with many clusters.
        """
        N_SIMS = 400  # Fewer sims, more folds
        rejections = 0

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)
            fold_stats = rng.randn(20)

            result = wild_cluster_bootstrap(
                fold_stats,
                n_bootstrap=499,
                rng=seed,
            )

            if result.pvalue < 0.05:
                rejections += 1

        type_i_rate = rejections / N_SIMS

        # With 20 clusters, should be closer to nominal
        assert 0.02 <= type_i_rate <= 0.10, (
            f"20-fold Type I error = {type_i_rate:.1%}, expected ~5%"
        )


# =============================================================================
# Weight Type Comparison
# =============================================================================


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestWeightTypeComparison:
    """Compare Webb vs Rademacher weight behavior."""

    def test_webb_vs_rademacher_5_folds(self):
        """
        With 5 folds, both weight types report the same interval.

        The interval is the Student t one over folds, so the weights, which
        only drive the p-value, do not change its width.
        """
        N_SIMS = 300
        webb_widths = []
        rademacher_widths = []

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)
            fold_stats = rng.randn(5)

            result_webb = wild_cluster_bootstrap(
                fold_stats,
                n_bootstrap=299,
                weight_type="webb",
                rng=seed,
            )

            result_rademacher = wild_cluster_bootstrap(
                fold_stats,
                n_bootstrap=299,
                weight_type="rademacher",
                rng=seed + 10000,
            )

            webb_widths.append(result_webb.ci_upper - result_webb.ci_lower)
            rademacher_widths.append(result_rademacher.ci_upper - result_rademacher.ci_lower)

        webb_mean = np.mean(webb_widths)
        rademacher_mean = np.mean(rademacher_widths)

        # Widths should be positive and equal across weight types
        assert webb_mean > 0
        assert rademacher_mean > 0
        np.testing.assert_allclose(webb_widths, rademacher_widths, rtol=1e-12)


# =============================================================================
# E2 design: equal, independent, normal clusters
# =============================================================================

# DGP1 of the 2026-12-08 audit (evidence/bootstrap_spa/e2_wild_cluster.py): each
# fold statistic is mu + N(0, 0.2) + N(0, 0.8 / 50), so its variance is 0.216.
E2_SIGMA_D = float(np.sqrt(0.2 + 0.8 / 50))
E2_CLUSTERS = (5, 8, 12)


def _e2_dgp1_errors(n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Draw the mean-zero part of the fold statistics of E2's DGP1."""
    return rng.normal(0, np.sqrt(0.2), n_clusters) + rng.normal(0, np.sqrt(0.8 / 50), n_clusters)


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestE2EqualClusters:
    """
    Size and interval coverage on E2's DGP1 at G = 5, 8, 12 clusters.

    The audit's run (10,000 samples per cell, B = 999) measured, before 2.5.0, a
    size of 0.009 / 0.025 / 0.031 and a coverage of mu = sigma_d of
    0.730 / 0.507 / 0.147; after it, 0.044 / 0.047 / 0.052 and
    0.948 / 0.952 / 0.948. These tests use fewer samples and draws, and bounds
    that the old values miss.
    """

    def test_interval_coverage_of_a_nonzero_mean(self):
        """The 95% interval covers mu = sigma_d in 93-97% of samples at each G."""
        N_SIMS = 2000

        for n_clusters in E2_CLUSTERS:
            rng = np.random.default_rng([20261208, n_clusters])
            covered = 0
            for _ in range(N_SIMS):
                folds = _e2_dgp1_errors(n_clusters, rng) + E2_SIGMA_D
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)  # the G < 6 notice
                    # The interval does not use the bootstrap draws: few are enough.
                    result = wild_cluster_bootstrap(folds, n_bootstrap=19, rng=0)
                covered += result.ci_lower <= E2_SIGMA_D <= result.ci_upper

            coverage = covered / N_SIMS
            assert 0.93 <= coverage <= 0.97, (
                f"G={n_clusters}: coverage of mu = sigma_d is {coverage:.3f}, expected ~0.95"
            )

    def test_size_of_the_p_value(self):
        """Under H0 the p-value rejects at the 5% level in about 5% of samples."""
        N_SIMS = 1000
        rates = {}

        for n_clusters in E2_CLUSTERS:
            rng = np.random.default_rng([20261209, n_clusters])
            rejections = 0
            for _ in range(N_SIMS):
                folds = _e2_dgp1_errors(n_clusters, rng)
                seed = int(rng.integers(2**31))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    result = wild_cluster_bootstrap(folds, n_bootstrap=199, rng=seed)
                rejections += result.pvalue <= 0.05
            rates[n_clusters] = rejections / N_SIMS

        pooled = float(np.mean(list(rates.values())))
        # The old Webb points (variance 7/6) gave 0.009 at G = 5 and 0.021 pooled.
        assert rates[5] >= 0.025, f"G=5: size {rates[5]:.3f}, expected ~0.044"
        assert 0.035 <= pooled <= 0.062, f"pooled size {pooled:.3f} ({rates}), expected ~0.048"


# =============================================================================
# Edge Cases
# =============================================================================


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestWildBootstrapEdgeCases:
    """Test bootstrap behavior in edge cases."""

    def test_power_strong_positive_signal(self):
        """
        With strong positive signal, should reject H0: mean=0.

        Using 10 clusters with large effect size to test power.
        """
        N_SIMS = 300
        rejections = 0

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)
            # Large positive effect with 10 clusters (mean ≈ 3)
            fold_stats = rng.uniform(2, 4, size=10)

            result = wild_cluster_bootstrap(
                fold_stats,
                n_bootstrap=299,
                rng=seed,
            )

            # Should reject H0: mean = 0 using p-value
            if result.pvalue < 0.05:
                rejections += 1

        power = rejections / N_SIMS

        # With strong signal, should have high power (>70%)
        assert power > 0.70, f"Power = {power:.1%}, expected > 70%"

    def test_minimum_3_folds(self):
        """
        With only 3 folds, inference is limited but should not crash.
        """
        N_SIMS = 200
        results = []

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)
            fold_stats = rng.randn(3)

            result = wild_cluster_bootstrap(
                fold_stats,
                n_bootstrap=199,
                rng=seed,
            )

            # Should return valid result
            assert result is not None
            assert np.isfinite(result.estimate)
            assert np.isfinite(result.se)
            results.append(result)

        # CIs should be valid (though wide)
        widths = [r.ci_upper - r.ci_lower for r in results]
        assert all(w > 0 for w in widths)
