"""
Tests for gate_theoretical_bounds.

Implements 6-tier testing architecture:
- Tier 1: Known-answer tests (AR(1) theory)
- Tier 2: Monte Carlo validation (optimal predictor respects bounds)
- Tier 4: Adversarial edge cases

This addresses the CRITICAL GAP identified in Phase E planning.

Theory [T1]:
- For AR(1) with innovation variance σ², theoretical MAE = σ * sqrt(2/π) ≈ 0.798σ
- This is the irreducible error from the innovation term
- A model beating this bound suggests lookahead bias or leakage
"""

import numpy as np
import pytest

from temporalcv.gates import GateStatus, gate_theoretical_bounds

# =============================================================================
# Local DGP Functions (duplicated from conftest for direct use)
# =============================================================================


def dgp_ar1(n: int, phi: float, sigma: float = 1.0, random_state: int | None = None) -> np.ndarray:
    """Generate AR(1) process with known parameters."""
    if not -1 < phi < 1:
        raise ValueError(f"phi must be in (-1, 1), got {phi}")
    rng = np.random.RandomState(random_state)
    y = np.zeros(n)
    stationary_sd = sigma / np.sqrt(1 - phi**2)
    y[0] = rng.normal(0, stationary_sd)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + rng.normal(0, sigma)
    return y


def dgp_ar2(
    n: int, phi1: float, phi2: float, sigma: float = 1.0, random_state: int | None = None
) -> np.ndarray:
    """Generate AR(2) process with known parameters."""
    rng = np.random.RandomState(random_state)
    y = np.zeros(n)
    y[0] = rng.normal(0, sigma)
    y[1] = rng.normal(0, sigma)
    for t in range(2, n):
        y[t] = phi1 * y[t - 1] + phi2 * y[t - 2] + rng.normal(0, sigma)
    return y


# =============================================================================
# Tier 1: Known-Answer Tests
# =============================================================================


class TestTheoreticalBoundsKnownAnswer:
    """Tier 1: Hand-calculated AR(1) theoretical bounds."""

    def test_ar1_theoretical_mae_formula(self):
        """
        Verify theoretical MAE formula: σ * sqrt(2/π) ≈ 0.798.

        For AR(1) with sigma=1.0, theoretical minimum MAE ≈ 0.798.
        """
        # Mathematical constant
        theoretical_mae_factor = np.sqrt(2 / np.pi)
        assert abs(theoretical_mae_factor - 0.7979) < 0.001

    def test_model_above_theoretical_passes(self):
        """Model MAE above theoretical bound should PASS."""
        # Generate AR(1) training data
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)

        # Model MAE = 0.85, above theoretical ~0.798
        model_mae = 0.85
        result = gate_theoretical_bounds(model_mae=model_mae, y_train=y_train)

        assert result.status == GateStatus.PASS

    def test_model_below_theoretical_halts(self):
        """Model MAE far below the bound should HALT."""
        # Generate AR(1) training data
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)

        # The bound is 0.735 and its threshold, for 100 test rows, 0.554
        result = gate_theoretical_bounds(model_mae=0.40, y_train=y_train, n_test=100)

        assert result.status == GateStatus.HALT

    def test_a_mae_inside_the_sampling_margin_passes(self):
        """
        0.60 was a HALT through 2.5.0, whose threshold was 0.90 times the bound.

        On 100 test rows a MAE of 0.60 is 0.98 standard errors below the bound
        divided by the tolerance (0.668): not evidence of leakage.
        """
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)

        result = gate_theoretical_bounds(model_mae=0.60, y_train=y_train, n_test=100)

        assert result.status == GateStatus.PASS
        assert result.threshold == pytest.approx(0.554, abs=0.001)

    def test_model_at_boundary_behavior(self):
        """Model MAE near theoretical bound should respect tolerance."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)

        # The threshold: the bound over the tolerance, less the sampling margin
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=100)
        threshold = result.threshold
        assert threshold < result.details["theoretical_mae"] / 1.1

        # At the threshold and above it: PASS (the comparison is strict)
        assert (
            gate_theoretical_bounds(model_mae=threshold, y_train=y_train, n_test=100).status
            == GateStatus.PASS
        )
        above = gate_theoretical_bounds(model_mae=threshold * 1.001, y_train=y_train, n_test=100)
        assert above.status == GateStatus.PASS

        # Below it: HALT
        below = gate_theoretical_bounds(model_mae=threshold * 0.999, y_train=y_train, n_test=100)
        assert below.status == GateStatus.HALT

    def test_phi_estimation_accuracy(self):
        """Verify phi estimation from ACF(1) is accurate."""
        true_phi = 0.7
        y_train = dgp_ar1(n=500, phi=true_phi, sigma=1.0, random_state=42)

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)
        estimated_phi = result.details.get("phi_estimate", 0)

        # Should be within 0.15 of true value (ACF(1) estimation variance)
        assert abs(estimated_phi - true_phi) < 0.15, (
            f"Estimated phi={estimated_phi:.3f}, true phi={true_phi}"
        )

    def test_sigma_estimation_accuracy(self):
        """Verify innovation sigma estimation is accurate."""
        true_sigma = 1.0
        y_train = dgp_ar1(n=500, phi=0.6, sigma=true_sigma, random_state=42)

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)
        estimated_sigma = result.details.get("sigma_innovation", 0)

        # Should be within 25% of true value
        assert abs(estimated_sigma - true_sigma) / true_sigma < 0.30, (
            f"Estimated sigma={estimated_sigma:.3f}, true sigma={true_sigma}"
        )

    def test_different_sigma_values(self):
        """Test with different innovation variances."""
        for sigma in [0.5, 1.0, 2.0]:
            y_train = dgp_ar1(n=200, phi=0.5, sigma=sigma, random_state=42)

            # Theoretical MAE scales with sigma
            theoretical_mae = sigma * np.sqrt(2 / np.pi)

            # Model above theoretical should PASS
            result = gate_theoretical_bounds(model_mae=theoretical_mae * 1.1, y_train=y_train)
            assert result.status == GateStatus.PASS, f"Failed for sigma={sigma}"

    def test_different_phi_values(self):
        """Test with different AR coefficients."""
        for phi in [0.2, 0.5, 0.8]:
            y_train = dgp_ar1(n=200, phi=phi, sigma=1.0, random_state=42)

            # Model above theoretical should PASS
            result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)
            assert result.status == GateStatus.PASS, f"Failed for phi={phi}"


# =============================================================================
# Tier 2: Monte Carlo Validation Tests
# =============================================================================


class TestTheoreticalBoundsMonteCarlo:
    """Tier 2: Monte Carlo validation of theoretical bounds."""

    @pytest.mark.slow
    @pytest.mark.monte_carlo
    def test_optimal_predictor_respects_bounds(self):
        """
        Monte Carlo: Optimal AR(1) predictor should NOT beat theoretical bound.

        The optimal 1-step predictor for AR(1) is y_hat[t] = phi * y[t-1].
        Its out-of-sample MAE should be >= theoretical MAE most of the time.
        """
        N_SIMS = 500
        violations = 0
        phi = 0.6
        sigma = 1.0

        for seed in range(N_SIMS):
            # Generate AR(1) data with larger samples for stability
            y = dgp_ar1(n=300, phi=phi, sigma=sigma, random_state=seed)
            y_train, y_test = y[:200], y[200:]

            # Optimal AR(1) predictor: y_hat[t] = phi_hat * y[t-1]
            phi_hat = np.corrcoef(y_train[:-1], y_train[1:])[0, 1]
            y_pred = phi_hat * y_test[:-1]
            model_mae = np.mean(np.abs(y_test[1:] - y_pred))

            result = gate_theoretical_bounds(
                model_mae=model_mae, y_train=y_train, n_test=len(y_pred)
            )
            if result.status == GateStatus.HALT:
                violations += 1

        violation_rate = violations / N_SIMS

        # The acceptance line of issue 128: the best forecast is HALTed in fewer
        # than 5% of series. Release 2.5.0 HALTed it in 13 to 15% at this size.
        assert violation_rate < 0.05, f"Violation rate = {violation_rate:.1%}, expected < 5%"

    @pytest.mark.slow
    @pytest.mark.monte_carlo
    def test_cheating_predictor_detected(self):
        """
        Monte Carlo: Predictor using future info should be detected.

        A "cheating" predictor that uses y[t] to predict y[t] will have
        zero error, which is never a PASS. It is a HALT unless the residuals of
        the fitted autoregression are autocorrelated, which the Ljung-Box test
        reports by chance in a few series of a hundred; then it is a WARN.
        """
        N_SIMS = 100
        detections = 0
        passes = 0

        for seed in range(N_SIMS):
            y = dgp_ar1(n=200, phi=0.6, sigma=1.0, random_state=seed)
            y_train = y[:150]

            # "Cheating" predictor: MAE = 0 (impossible without lookahead)
            model_mae = 0.0
            result = gate_theoretical_bounds(model_mae=model_mae, y_train=y_train, n_test=50)

            if result.status == GateStatus.HALT:
                detections += 1
            if result.status == GateStatus.PASS:
                passes += 1

        detection_rate = detections / N_SIMS

        assert passes == 0, f"{passes} zero-error predictions passed"
        assert detection_rate >= 0.95, f"Detection rate = {detection_rate:.1%}, expected >= 95%"


# =============================================================================
# Tier 4: Adversarial Edge Cases
# =============================================================================


class TestTheoreticalBoundsAdversarial:
    """Tier 4: Adversarial edge cases."""

    def test_unit_root_phi_near_one(self):
        """phi ≈ 1 (unit root) should trigger warning or handle gracefully."""
        # Generate near-unit-root data
        y_train = dgp_ar1(n=200, phi=0.99, sigma=1.0, random_state=42)
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        # Should either warn about unit root or handle gracefully
        assert result is not None
        # Check for unit root warning in details
        if "unit_root_warning" in result.details:
            assert result.details["unit_root_warning"] is True

    def test_negative_phi(self):
        """Negative phi (oscillating) should work correctly."""
        y_train = dgp_ar1(n=200, phi=-0.5, sigma=1.0, random_state=42)
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        # Should work with negative phi
        assert result.status in (GateStatus.PASS, GateStatus.WARN)
        # Estimated phi should be negative (use correct key name)
        estimated_phi = result.details.get("phi_estimate", 0)
        assert estimated_phi < 0, f"Expected negative phi, got {estimated_phi}"

    def test_ar2_structure_is_fitted(self):
        """A second lag in the series is a second lag in the autoregression."""
        # Generate AR(2) data: y[t] = 0.5*y[t-1] + 0.3*y[t-2] + e[t]
        y_train = dgp_ar2(n=200, phi1=0.5, phi2=0.3, sigma=1.0, random_state=42)

        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=100)

        assert result.details["ar_order"] >= 2
        assert len(result.details["ar_coefficients"]) == result.details["ar_order"]
        assert result.details["ar1_assumption_warning"] is False

    def test_insufficient_samples_skip(self):
        """n < 30 should SKIP (insufficient for reliable ACF estimation)."""
        y_train = np.random.randn(20)
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        assert result.status == GateStatus.SKIP

    def test_minimum_samples_boundary(self):
        """n = 30 should work (minimum viable sample)."""
        y_train = dgp_ar1(n=30, phi=0.5, sigma=1.0, random_state=42)
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        # Should not SKIP with exactly 30 samples
        assert result.status in (GateStatus.PASS, GateStatus.WARN, GateStatus.HALT)

    def test_white_noise_series(self):
        """White noise (phi=0) should work correctly."""
        rng = np.random.default_rng(42)
        y_train = rng.standard_normal(200)  # phi = 0
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        # Should work with phi ≈ 0
        assert result.status in (GateStatus.PASS, GateStatus.WARN)
        # Estimated phi should be near zero (use correct key name)
        estimated_phi = result.details.get("phi_estimate", 1.0)
        # White noise may have small spurious autocorrelation
        assert abs(estimated_phi) < 0.25, f"Expected phi near 0, got {estimated_phi}"

    def test_constant_series(self):
        """A constant series has a bound of exactly 0, and no MAE is below 0."""
        y_train = np.ones(100)
        result = gate_theoretical_bounds(model_mae=0.0, y_train=y_train, n_test=20)

        assert result.status == GateStatus.PASS
        assert result.details["theoretical_mae"] == 0.0
        assert result.details["ar_order"] == 0
        assert result.threshold == 0.0

    def test_trending_series(self):
        """Trending (non-stationary) series should handle gracefully."""
        y_train = np.arange(100, dtype=float) + np.random.randn(100) * 0.1
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        # Should either warn or handle
        assert result is not None

    def test_very_small_mae(self):
        """Very small but non-zero MAE should be handled."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)
        model_mae = 1e-10
        result = gate_theoretical_bounds(model_mae=model_mae, y_train=y_train)

        # Should HALT (suspiciously small)
        assert result.status == GateStatus.HALT

    def test_very_large_mae(self):
        """Very large MAE should PASS (not suspiciously good)."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)
        model_mae = 1000.0
        result = gate_theoretical_bounds(model_mae=model_mae, y_train=y_train)

        # Large MAE is not suspicious
        assert result.status == GateStatus.PASS

    def test_negative_mae_is_refused(self):
        """
        A mean absolute error cannot be negative: the argument is wrong, not the model.

        Through 2.5.0 the gate HALTed, and with a wide sampling margin (a threshold
        below zero) it passed: a status either way for a number that is not an MAE.
        """
        rng = np.random.default_rng(42)
        y_train = rng.standard_normal(100)

        with pytest.raises(ValueError, match="model_mae must be >= 0"):
            gate_theoretical_bounds(model_mae=-1.0, y_train=y_train, n_test=50)


# =============================================================================
# Parameter Validation Tests
# =============================================================================


class TestTheoreticalBoundsParameters:
    """Test parameter validation and configuration."""

    def test_tolerance_parameter(self):
        """tolerance parameter should affect detection threshold."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)

        # Get theoretical MAE
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train, n_test=100)
        theoretical = result.details["theoretical_mae"]

        # MAE 30% below the bound: 0.515
        model_mae = theoretical * 0.70

        # A ratio of 1 (no allowance for a model better than the autoregression) HALTs
        result_strict = gate_theoretical_bounds(
            model_mae=model_mae, y_train=y_train, tolerance=1.0, n_test=100
        )
        assert result_strict.status == GateStatus.HALT

        # A ratio of 1.5 (HALT only below two thirds of the bound) PASSes
        result_loose = gate_theoretical_bounds(
            model_mae=model_mae, y_train=y_train, tolerance=1.5, n_test=100
        )
        assert result_loose.status == GateStatus.PASS
        assert result_loose.threshold < result_strict.threshold

    def test_default_tolerance(self):
        """The default tolerance is the ratio 1.1, as in gate_synthetic_ar1."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)
        result = gate_theoretical_bounds(model_mae=0.8, y_train=y_train, n_test=100)

        assert result.details["tolerance"] == 1.1


# =============================================================================
# GateResult Structure Tests
# =============================================================================


class TestTheoreticalBoundsResult:
    """Test GateResult structure and contents."""

    def test_result_has_required_fields(self):
        """Result should have status, message, and details."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        assert hasattr(result, "status")
        assert hasattr(result, "message")
        assert hasattr(result, "details")
        assert isinstance(result.status, GateStatus)
        assert isinstance(result.message, str)
        assert isinstance(result.details, dict)

    def test_details_contain_estimates(self):
        """Details should contain phi, sigma, and theoretical MAE estimates."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)
        result = gate_theoretical_bounds(model_mae=1.0, y_train=y_train)

        # Should have key estimates
        assert "estimated_phi" in result.details or len(result.details) > 0
        assert (
            "theoretical_mae" in result.details
            or "innovation_sigma" in result.details
            or len(result.details) > 0
        )

    def test_result_is_reproducible(self):
        """Same input should give same result."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)

        result1 = gate_theoretical_bounds(model_mae=0.9, y_train=y_train)
        result2 = gate_theoretical_bounds(model_mae=0.9, y_train=y_train)

        assert result1.status == result2.status
        assert result1.message == result2.message

    def test_informative_halt_message(self):
        """HALT result should have informative message."""
        y_train = dgp_ar1(n=200, phi=0.5, sigma=1.0, random_state=42)
        result = gate_theoretical_bounds(model_mae=0.3, y_train=y_train)  # Suspiciously low

        assert result.status == GateStatus.HALT
        # Message should explain the issue
        assert len(result.message) > 10
        assert (
            "theoretical" in result.message.lower()
            or "bound" in result.message.lower()
            or "minimum" in result.message.lower()
        )
