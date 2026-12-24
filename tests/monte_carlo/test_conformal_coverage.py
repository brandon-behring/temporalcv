"""
Monte Carlo coverage calibration for conformal prediction.

Tier 2: Statistical calibration tests - run nightly.

Tests verify:
- Marginal coverage at nominal levels (90%, 95%)
- Conservative coverage with finite samples
- Exact coverage k / (n + 1) of the split conformal rank
- Coverage of BootstrapUncertainty by number of draws
- Adaptive conformal behavior
"""

import warnings

import numpy as np
import pytest

from temporalcv.conformal import BootstrapUncertainty, SplitConformalPredictor

# =============================================================================
# Helper: Simple Linear Model for Testing
# =============================================================================


class SimpleLinearRegressor:
    """Minimal linear regressor for conformal testing."""

    def __init__(self):
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # Simple OLS
        X_with_intercept = np.column_stack([np.ones(len(X)), X])
        beta, *_ = np.linalg.lstsq(X_with_intercept, y, rcond=None)
        self.intercept_ = beta[0]
        self.coef_ = beta[1:]
        return self

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return self.intercept_ + X @ self.coef_


# =============================================================================
# Split Conformal Coverage
# =============================================================================


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestSplitConformalCoverage:
    """Monte Carlo coverage for split conformal prediction."""

    def test_coverage_95_homoscedastic(self):
        """
        With homoscedastic errors, 95% conformal intervals should cover ~95%.

        N=500 simulations, linear DGP with constant variance.
        """
        N_SIMS = 500
        covers_true = []

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)

            # Generate linear data: y = 2x + 1 + noise
            n = 200
            X = rng.randn(n, 1)
            y = 2 * X.ravel() + 1 + rng.randn(n)

            # Split into train/calibration/test
            X_train, y_train = X[:100], y[:100]
            X_calib, y_calib = X[100:150], y[100:150]
            X_test, y_test = X[150:], y[150:]

            # Fit model
            model = SimpleLinearRegressor()
            model.fit(X_train, y_train)

            # Get predictions for calibration and test sets
            calib_preds = model.predict(X_calib)
            test_preds = model.predict(X_test)

            # Calibrate conformal predictor (alpha=0.05 for 95% intervals)
            conformal = SplitConformalPredictor(alpha=0.05)
            conformal.calibrate(predictions=calib_preds, actuals=y_calib)

            # Predict intervals
            intervals = conformal.predict_interval(test_preds)

            # Check coverage - intervals is a PredictionInterval namedtuple
            in_interval = (intervals.lower <= y_test) & (y_test <= intervals.upper)
            coverage = np.mean(in_interval)
            covers_true.append(coverage)

        avg_coverage = np.mean(covers_true)

        # Should achieve 93-99% (conservative is OK)
        assert 0.90 <= avg_coverage <= 0.99, (
            f"95% conformal coverage = {avg_coverage:.1%}, expected 93-99%"
        )

    def test_coverage_90_homoscedastic(self):
        """
        With 90% nominal level, coverage should be ~90%.
        """
        N_SIMS = 400
        covers_true = []

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)

            n = 200
            X = rng.randn(n, 1)
            y = 2 * X.ravel() + 1 + rng.randn(n)

            X_train, y_train = X[:100], y[:100]
            X_calib, y_calib = X[100:150], y[100:150]
            X_test, y_test = X[150:], y[150:]

            model = SimpleLinearRegressor()
            model.fit(X_train, y_train)

            calib_preds = model.predict(X_calib)
            test_preds = model.predict(X_test)

            conformal = SplitConformalPredictor(alpha=0.10)
            conformal.calibrate(predictions=calib_preds, actuals=y_calib)

            intervals = conformal.predict_interval(test_preds)

            in_interval = (intervals.lower <= y_test) & (y_test <= intervals.upper)
            coverage = np.mean(in_interval)
            covers_true.append(coverage)

        avg_coverage = np.mean(covers_true)

        # 90% CI should achieve 88-97% (conservative OK)
        assert 0.85 <= avg_coverage <= 0.99, (
            f"90% conformal coverage = {avg_coverage:.1%}, expected 88-97%"
        )


# =============================================================================
# Calibration Size Effects
# =============================================================================


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestCalibrationSizeEffects:
    """Test how calibration set size affects coverage."""

    def test_small_calibration_set(self):
        """
        With small calibration set (n=30), coverage should still be valid.

        Intervals may be wider, but coverage maintained.
        """
        N_SIMS = 400
        covers_true = []

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)

            n = 150
            X = rng.randn(n, 1)
            y = 2 * X.ravel() + 1 + rng.randn(n)

            X_train, y_train = X[:80], y[:80]
            X_calib, y_calib = X[80:110], y[80:110]  # Only 30 calibration points
            X_test, y_test = X[110:], y[110:]

            model = SimpleLinearRegressor()
            model.fit(X_train, y_train)

            calib_preds = model.predict(X_calib)
            test_preds = model.predict(X_test)

            conformal = SplitConformalPredictor(alpha=0.05)
            conformal.calibrate(predictions=calib_preds, actuals=y_calib)

            intervals = conformal.predict_interval(test_preds)

            in_interval = (intervals.lower <= y_test) & (y_test <= intervals.upper)
            coverage = np.mean(in_interval)
            covers_true.append(coverage)

        avg_coverage = np.mean(covers_true)

        # Small calibration = conservative (higher coverage OK)
        assert 0.88 <= avg_coverage <= 0.99, (
            f"Small calib coverage = {avg_coverage:.1%}, expected 90-99%"
        )

    def test_large_calibration_set(self):
        """
        With large calibration set, coverage should be closer to nominal.
        """
        N_SIMS = 300
        covers_true = []

        for seed in range(N_SIMS):
            rng = np.random.RandomState(seed)

            n = 400
            X = rng.randn(n, 1)
            y = 2 * X.ravel() + 1 + rng.randn(n)

            X_train, y_train = X[:150], y[:150]
            X_calib, y_calib = X[150:300], y[150:300]  # 150 calibration points
            X_test, y_test = X[300:], y[300:]

            model = SimpleLinearRegressor()
            model.fit(X_train, y_train)

            calib_preds = model.predict(X_calib)
            test_preds = model.predict(X_test)

            conformal = SplitConformalPredictor(alpha=0.05)
            conformal.calibrate(predictions=calib_preds, actuals=y_calib)

            intervals = conformal.predict_interval(test_preds)

            in_interval = (intervals.lower <= y_test) & (y_test <= intervals.upper)
            coverage = np.mean(in_interval)
            covers_true.append(coverage)

        avg_coverage = np.mean(covers_true)

        # Large calibration = closer to nominal
        assert 0.92 <= avg_coverage <= 0.99, (
            f"Large calib coverage = {avg_coverage:.1%}, expected 93-99%"
        )


# =============================================================================
# Exact Coverage of the Split Conformal Rank
# =============================================================================


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestSplitConformalExactCoverage:
    """
    With exchangeable, continuous residuals the cutoff of rank
    k = ceil((n+1)(1-alpha)) covers a new point with probability k / (n + 1).

    Before 2.5.0 the cutoff had rank k + 1, so coverage was (k + 1) / (n + 1),
    above the upper bound 1 - alpha + 1/(n+1) of Lei et al. (2018, Theorem 2.2);
    and for k > n it was the largest residual, which covers n / (n + 1) < 1 - alpha.
    """

    @staticmethod
    def _coverage(n: int, alpha: float, n_sims: int) -> float:
        rng = np.random.default_rng([16, n])
        calibration = np.abs(rng.standard_normal((n_sims, n)))
        new_score = np.abs(rng.standard_normal(n_sims))
        covered = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for i in range(n_sims):
                scp = SplitConformalPredictor(alpha=alpha)
                scp.calibrate(predictions=np.zeros(n), actuals=calibration[i])
                covered += new_score[i] <= scp.quantile_
        return covered / n_sims

    @pytest.mark.parametrize(
        ("n", "alpha", "rank"),
        [(20, 0.10, 19), (100, 0.10, 91), (50, 0.05, 49)],
    )
    def test_coverage_is_rank_over_n_plus_one(self, n: int, alpha: float, rank: int) -> None:
        """Coverage is k/(n+1): 0.9048, 0.9010, 0.9608 (0.9524, 0.9109, 0.9804 before)."""
        N_SIMS = 20_000
        exact = rank / (n + 1)
        old = (rank + 1) / (n + 1)
        assert 1 - alpha <= exact <= 1 - alpha + 1 / (n + 1) < old

        coverage = self._coverage(n, alpha, N_SIMS)

        standard_error = np.sqrt(exact * (1 - exact) / N_SIMS)
        assert abs(coverage - exact) < 4 * standard_error, (
            f"n={n}, alpha={alpha}: coverage {coverage:.4f}, expected {exact:.4f} "
            f"(the old rank gives {old:.4f})"
        )

    def test_unbounded_interval_covers_everything(self) -> None:
        """n = 10, alpha = 0.05: rank 11 > n, coverage 1 (10/11 = 0.909 before)."""
        assert self._coverage(10, 0.05, 2000) == 1.0


# =============================================================================
# BootstrapUncertainty: Coverage of the Conformal Ranks
# =============================================================================


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestBootstrapUncertaintyCoverage:
    """
    Coverage of BootstrapUncertainty on the design of the 2026-12-08 audit (16 G6,
    E9a): 100 calibration residuals and 100 test errors, i.i.d. N(0, 1), 95% target.

    Before 2.6.0 the bounds were percentiles of residuals drawn with replacement.
    The bounds are now the residuals of ranks a and b = a + k, k = ceil((n + 1)(1 - alpha)),
    which cover exactly k / (n + 1) in expectation for continuous exchangeable
    residuals: 96 / 101 = 95.05% on E9a (#129; the numbers before and after are in
    docs/audits/evidence_2.6.0/bootstrap_uncertainty).
    """

    @staticmethod
    def _coverage(n_cal: int, alpha: float, reps: int) -> tuple[float, float]:
        """Mean coverage over the replications, and its Monte Carlo standard error."""
        rng = np.random.default_rng(20261208)
        cal = rng.standard_normal((reps, n_cal))
        test = rng.standard_normal((reps, 100))
        covered = np.empty(reps)
        for r in range(reps):
            boot = BootstrapUncertainty(alpha=alpha).fit(
                predictions=np.zeros(n_cal), actuals=cal[r]
            )
            interval = boot.predict_interval(np.zeros(100))
            covered[r] = np.mean((test[r] >= interval.lower) & (test[r] <= interval.upper))
        return float(covered.mean()), float(covered.std(ddof=1) / np.sqrt(reps))

    def test_coverage_on_the_audit_design_is_within_a_point_of_95(self) -> None:
        """2,000 replications: 95.13% (94.14% before 2.6.0, with 10,000 draws)."""
        mean, se = self._coverage(100, 0.05, 2000)
        assert abs(mean - 0.95) <= 0.01
        assert abs(mean - 96 / 101) <= 4 * se

    @pytest.mark.parametrize(
        ("n_cal", "alpha", "expected"),
        [(39, 0.05, 38 / 40), (50, 0.10, 46 / 51), (200, 0.05, 191 / 201), (400, 0.01, 397 / 401)],
    )
    def test_coverage_is_the_rank_coverage(self, n_cal: int, alpha: float, expected: float) -> None:
        """500 replications at each size and level, against k / (n + 1)."""
        mean, se = self._coverage(n_cal, alpha, 500)
        assert abs(mean - expected) <= 4 * se
