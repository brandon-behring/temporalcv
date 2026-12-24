"""
Tests for gate_theoretical_bounds.

Tests the AR(1) theoretical minimum detection gate.

Knowledge Tier: [T1] - Based on standard AR(1) theory
References:
- E[|N(0,σ²)|] = σ * sqrt(2/π) ≈ 0.7979σ
"""

from __future__ import annotations

import numpy as np
import pytest

from temporalcv.gates import (
    GateStatus,
    gate_theoretical_bounds,
)


class TestTheoreticalBoundsBasic:
    """Basic functionality tests for theoretical bounds gate."""

    def test_plausible_mae_passes(self) -> None:
        """
        Model MAE above theoretical minimum should PASS.

        Generate AR(1) data and verify a reasonable MAE passes.
        """
        rng = np.random.default_rng(42)
        n = 200
        phi = 0.7
        sigma = 1.0

        # Generate AR(1) series
        y = np.zeros(n)
        y[0] = rng.standard_normal() * sigma / np.sqrt(1 - phi**2)
        for t in range(1, n):
            y[t] = phi * y[t - 1] + sigma * rng.standard_normal()

        # Theoretical MAE for innovations
        theoretical_mae = sigma * np.sqrt(2 / np.pi)

        # Model MAE above theoretical - should PASS
        model_mae = theoretical_mae * 1.5  # 50% above theoretical

        result = gate_theoretical_bounds(model_mae=model_mae, y_train=y)

        assert result.status == GateStatus.PASS, (
            f"MAE above theoretical should pass, got {result.status}"
        )
        assert "phi_estimate" in result.details
        assert "theoretical_mae" in result.details

    def test_impossible_mae_halts(self) -> None:
        """
        Model MAE below theoretical minimum should HALT.

        This indicates potential leakage or evaluation error.
        """
        rng = np.random.default_rng(42)
        n = 200
        phi = 0.7
        sigma = 1.0

        # Generate AR(1) series
        y = np.zeros(n)
        y[0] = rng.standard_normal() * sigma / np.sqrt(1 - phi**2)
        for t in range(1, n):
            y[t] = phi * y[t - 1] + sigma * rng.standard_normal()

        # "Impossible" MAE - way below theoretical
        model_mae = 0.01  # Impossibly good

        result = gate_theoretical_bounds(model_mae=model_mae, y_train=y)

        assert result.status == GateStatus.HALT, f"Impossible MAE should HALT, got {result.status}"
        assert "is below the threshold" in result.message
        assert result.recommendation is not None
        assert "leakage" in result.recommendation.lower()

    def test_insufficient_data_skips(self) -> None:
        """Gate should SKIP with insufficient data (n < 30)."""
        rng = np.random.default_rng(42)
        y = rng.standard_normal(20)  # Too few samples

        result = gate_theoretical_bounds(model_mae=0.5, y_train=y)

        assert result.status == GateStatus.SKIP
        assert "insufficient" in result.message.lower()
        assert result.details["n_samples"] == 20

    def test_tolerance_parameter(self) -> None:
        """Custom tolerance should affect threshold."""
        rng = np.random.default_rng(42)
        y = rng.standard_normal(100)

        # Get result to find theoretical MAE
        result_default = gate_theoretical_bounds(model_mae=0.5, y_train=y, n_test=100)
        theoretical = result_default.details["theoretical_mae"]
        margin = result_default.details["margin"]

        # MAE at 70% of the bound
        model_mae = theoretical * 0.70

        # With a ratio of 2, the gate can HALT only below half the bound: PASS
        result_2 = gate_theoretical_bounds(
            model_mae=model_mae, y_train=y, tolerance=2.0, n_test=100
        )
        assert result_2.status == GateStatus.PASS
        assert result_2.threshold == pytest.approx(theoretical / 2.0 - result_2.details["margin"])
        # The sampling error of bound / 2 is half that of the bound: a narrower margin
        assert result_2.details["margin"] < margin

        # With a ratio of 1, only the sampling margin is left: HALT. A tolerance of 1 or
        # more could not HALT through 2.5.0, so this HALT comes with a notice.
        with pytest.warns(FutureWarning, match="could not HALT"):
            result_1 = gate_theoretical_bounds(
                model_mae=model_mae, y_train=y, tolerance=1.0, n_test=100
            )
        assert result_1.status == GateStatus.HALT
        assert result_1.threshold == pytest.approx(theoretical - result_1.details["margin"])
        assert result_1.details["margin"] > margin


class TestTheoreticalBoundsTheory:
    """Tests verifying correct AR(1) theory implementation."""

    def test_phi_estimation_known_value(self) -> None:
        """
        ACF(1) estimation should be close to true phi.

        Generate AR(1) with known phi and verify estimation.
        """
        rng = np.random.default_rng(42)
        n = 1000  # Large sample for accurate estimation
        true_phi = 0.8
        sigma = 1.0

        # Generate AR(1)
        y = np.zeros(n)
        y[0] = rng.standard_normal() * sigma / np.sqrt(1 - true_phi**2)
        for t in range(1, n):
            y[t] = true_phi * y[t - 1] + sigma * rng.standard_normal()

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y)

        estimated_phi = result.details["phi_estimate"]

        # Allow 10% relative error
        assert abs(estimated_phi - true_phi) / true_phi < 0.10, (
            f"Estimated phi ({estimated_phi:.3f}) should be close to true phi ({true_phi})"
        )

    def test_innovation_sigma_estimation(self) -> None:
        """
        Innovation sigma should be estimated from residuals, not series.

        For AR(1): y_t = phi * y_{t-1} + epsilon_t
        sigma_innovation = std(epsilon_t), NOT std(y_t)
        """
        rng = np.random.default_rng(42)
        n = 1000
        true_phi = 0.9  # High persistence
        true_sigma = 0.5

        # Generate AR(1)
        y = np.zeros(n)
        y[0] = rng.standard_normal() * true_sigma / np.sqrt(1 - true_phi**2)
        for t in range(1, n):
            y[t] = true_phi * y[t - 1] + true_sigma * rng.standard_normal()

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y)

        estimated_sigma = result.details["sigma_innovation"]

        # Series variance >> innovation variance for high phi
        series_std = np.std(y)
        assert estimated_sigma < series_std, (
            "Innovation sigma should be smaller than series std for high phi"
        )

        # Should be close to true innovation sigma
        assert abs(estimated_sigma - true_sigma) / true_sigma < 0.15, (
            f"Estimated sigma ({estimated_sigma:.3f}) should be close to true sigma ({true_sigma})"
        )

    def test_theoretical_mae_formula(self) -> None:
        """
        theoretical_mae is the mean absolute residual of the autoregression.

        Through 2.5.0 it was sigma_innovation * sqrt(2/pi), which is the mean
        absolute value of Gaussian innovations only. For white noise the
        autoregression has no lag, and its residuals are the deviations from
        the mean.
        """
        rng = np.random.default_rng(42)
        y = rng.standard_normal(100)

        result = gate_theoretical_bounds(model_mae=0.5, y_train=y, n_test=50)

        sigma = result.details["sigma_innovation"]
        theoretical = result.details["theoretical_mae"]

        assert result.details["ar_order"] == 0
        # About the median: the forecast with the smallest absolute error
        assert theoretical == pytest.approx(float(np.mean(np.abs(y - np.median(y)))), rel=1e-12)
        assert theoretical <= float(np.mean(np.abs(y - y.mean())))
        assert sigma == pytest.approx(float(np.std(y, ddof=1)), rel=1e-12)
        # Near the Gaussian value, and never above the standard deviation
        assert theoretical == pytest.approx(sigma * np.sqrt(2 / np.pi), rel=0.10)
        assert theoretical <= sigma


class TestAR1AssumptionWarning:
    """Tests of the check that the fitted lags describe the series (an F test on further lags)."""

    def test_ar1_data_no_warning(self) -> None:
        """
        True AR(1) data should not trigger assumption warning.
        """
        rng = np.random.default_rng(42)
        n = 200
        phi = 0.7

        # Generate AR(1)
        y = np.zeros(n)
        y[0] = rng.standard_normal()
        for t in range(1, n):
            y[t] = phi * y[t - 1] + rng.standard_normal()

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y)

        # AR(1) residuals should be white noise
        assert result.details["ar1_assumption_warning"] is False, (
            "AR(1) data should not trigger assumption warning"
        )

    def test_ar2_data_is_fitted_with_two_lags(self) -> None:
        """
        AR(2) data is described by an autoregression with a second lag: no warning.

        Through 2.5.0 the gate fitted one lag whatever the series, and the
        warning fired on every AR(2) series.
        """
        rng = np.random.default_rng(42)
        n = 300
        phi1 = 0.6
        phi2 = 0.3

        # Generate AR(2)
        y = np.zeros(n)
        y[0] = rng.standard_normal()
        y[1] = phi1 * y[0] + rng.standard_normal()
        for t in range(2, n):
            y[t] = phi1 * y[t - 1] + phi2 * y[t - 2] + rng.standard_normal()

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y, n_test=100)

        assert result.details["ar_order"] >= 2
        assert result.details["ar1_assumption_warning"] is False

    @staticmethod
    def weekly_series() -> np.ndarray:
        """60 rows that depend on the value 7 rows before: more lags than the fit may use."""
        rng = np.random.default_rng(2)
        shocks = rng.standard_normal(360)
        y = np.zeros(360)
        for t in range(7, 360):
            y[t] = 0.8 * y[t - 7] + shocks[t]
        return y[300:]

    def test_dynamics_beyond_the_fit_trigger_the_warning(self) -> None:
        """With 60 rows the autoregression has at most 6 lags; the season is at lag 7."""
        result = gate_theoretical_bounds(model_mae=10.0, y_train=self.weekly_series(), n_test=30)

        assert result.details["ar_order"] <= 6
        assert result.details["ar1_assumption_warning"] is True
        assert "ar1_assumption_message" in result.details
        assert result.status == GateStatus.PASS
        assert "lags the autoregression leaves out" in result.message

    def test_below_the_threshold_with_the_warning_is_warn_not_halt(self) -> None:
        """The bound may not apply to a series the fit does not describe."""
        result = gate_theoretical_bounds(model_mae=0.01, y_train=self.weekly_series(), n_test=30)

        assert result.metric_value < result.threshold
        assert result.status == GateStatus.WARN
        assert "may not apply" in result.message


class TestTheoreticalBoundsEdgeCases:
    """Edge case tests for theoretical bounds gate."""

    def test_constant_series(self) -> None:
        """Constant series should handle gracefully."""
        y = np.ones(50)

        result = gate_theoretical_bounds(model_mae=0.5, y_train=y)

        # Constant series has zero innovation - should handle
        assert result.status in (GateStatus.PASS, GateStatus.WARN, GateStatus.SKIP)

    def test_trending_series(self) -> None:
        """Trending series should work but may trigger warning."""
        n = 100
        y = np.arange(n, dtype=float) + np.random.default_rng(42).standard_normal(n) * 0.1

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y)

        # Should complete without error
        assert result.status in (GateStatus.PASS, GateStatus.WARN, GateStatus.HALT)

    def test_minimum_valid_sample_size(self) -> None:
        """Test with exactly 30 samples (minimum)."""
        rng = np.random.default_rng(42)
        y = rng.standard_normal(30)

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y)

        assert result.status != GateStatus.SKIP
        assert result.details["n_samples"] == 30

    def test_details_structure(self) -> None:
        """Result details should have expected structure."""
        rng = np.random.default_rng(42)
        y = rng.standard_normal(100)

        result = gate_theoretical_bounds(model_mae=0.5, y_train=y)

        # Check structure
        assert "phi_estimate" in result.details
        assert "sigma_innovation" in result.details
        assert "theoretical_mae" in result.details
        assert "threshold" in result.details
        assert "tolerance" in result.details
        assert "n_samples" in result.details
        assert "ar1_assumption_warning" in result.details

        # Check types
        assert isinstance(result.details["phi_estimate"], float)
        assert isinstance(result.details["sigma_innovation"], float)
        assert isinstance(result.details["ar1_assumption_warning"], bool)
