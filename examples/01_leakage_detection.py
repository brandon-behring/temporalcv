#!/usr/bin/env python3
"""
Example 01: What the Shuffled Target Test Can and Cannot Tell You
=================================================================

This example plants one leak and runs two checks on it. The shuffled target
test HALTs on the honest features and on the leaky ones alike, because both
carry signal. The comparison with persistence separates them.

Case Study: Interest Rate Forecasting
-------------------------------------
We forecast 10-Year Treasury rates using lagged features. A common bug is a
centred rolling mean, which averages values from after the forecast is made.

Key Insight
-----------
A model that works beats a shuffled target, so ``predictive_signal_test`` is
expected to find signal: the finding asks where the signal comes from.
On a persistent series, an improvement over persistence that is too large is
the symptom of a leak, and ``gate_suspicious_improvement`` checks for it.

Usage
-----
    # With FRED API key (recommended):
    export FRED_API_KEY=your_key_here
    python 01_leakage_detection.py

    # Without API key (uses synthetic data):
    python 01_leakage_detection.py

Requirements
------------
    pip install temporalcv[fred]  # For FRED data
    # or
    pip install temporalcv scikit-learn  # Minimum requirements
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import Ridge

from temporalcv import WalkForwardCV
from temporalcv.gates import (
    gate_suspicious_improvement,
    predictive_signal_test,
    run_gates,
)

# Suppress sklearn convergence warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# Data Loading: FRED or Synthetic Fallback
# =============================================================================


def load_treasury_data() -> tuple[np.ndarray, str]:
    """
    Load 10-Year Treasury rate data from FRED, or generate realistic synthetic.

    Returns
    -------
    rates : np.ndarray
        Weekly rate observations (500+ points)
    source : str
        "FRED" or "synthetic"
    """
    try:
        from temporalcv.benchmarks import load_fred_rates

        dataset = load_fred_rates(
            series="DGS10",
            start="2010-01-01",
            frequency="W",
        )
        return dataset.values, "FRED (10-Year Treasury)"
    except Exception:
        # Generate realistic synthetic data mimicking Treasury characteristics
        print("Note: Using synthetic data (set FRED_API_KEY for real data)")
        return _generate_synthetic_rates(), "Synthetic (Treasury-like)"


def _generate_synthetic_rates(
    n_samples: int = 600,
    initial_rate: float = 2.5,
    phi: float = 0.995,  # High persistence (typical for rates)
    sigma: float = 0.08,  # Weekly volatility
    seed: int = 42,
) -> np.ndarray:
    """
    Generate synthetic interest rate data with realistic characteristics.

    Mimics Treasury rate dynamics:
    - High persistence (AR(1) coefficient ~0.995)
    - Mean-reverting around long-run level
    - Realistic volatility regime
    """
    rng = np.random.default_rng(seed)
    rates = np.zeros(n_samples)
    rates[0] = initial_rate

    # AR(1) with mean reversion
    long_run_mean = 2.5

    for t in range(1, n_samples):
        innovation = sigma * rng.normal()
        rates[t] = phi * rates[t - 1] + (1 - phi) * long_run_mean + innovation

    return rates


# =============================================================================
# Feature Engineering: Clean vs Leaky
# =============================================================================


def create_clean_features(rates: np.ndarray, n_lags: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Create features WITHOUT leakage — the correct way.

    Features are computed using ONLY past data relative to each observation.
    For walk-forward validation, we split THEN compute features.
    """
    n = len(rates)
    features = []

    # Lag features (no leakage — just past values)
    for lag in range(1, n_lags + 1):
        lagged = np.full(n, np.nan)
        lagged[lag:] = rates[:-lag]
        features.append(lagged)

    # Stack and remove NaN rows
    X = np.column_stack(features)
    y = rates.copy()

    # Keep only rows with complete features
    valid_mask = ~np.isnan(X).any(axis=1)
    return X[valid_mask], y[valid_mask]


def create_leaky_features(rates: np.ndarray, n_lags: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Create features WITH leakage — the WRONG way (intentionally buggy).

    This mimics a catastrophic bug: including future target values as features.
    In real codebases, this happens through:
    - Off-by-one errors in lag computation
    - Target encoding computed on full dataset
    - Improperly aligned rolling windows
    """
    n = len(rates)
    features = []

    # Lag features (same as clean)
    for lag in range(1, n_lags + 1):
        lagged = np.full(n, np.nan)
        lagged[lag:] = rates[:-lag]
        features.append(lagged)

    # BUG: "Smoothed target" feature that accidentally includes current value
    # This mimics an off-by-one error in rolling window computation
    # Real example: using pandas rolling(..., center=True) by mistake
    smoothed = np.full(n, np.nan)
    window = 3
    for t in range(window, n - window):
        # BUG: includes rates[t] and rates[t+1], rates[t+2] (future!)
        smoothed[t] = np.mean(rates[t - window : t + window + 1])
    features.append(smoothed)

    # Stack and remove NaN rows
    X = np.column_stack(features)
    y = rates.copy()

    valid_mask = ~np.isnan(X).any(axis=1)
    return X[valid_mask], y[valid_mask]


# =============================================================================
# Demonstration: Two Feature Sets, Two Checks
# =============================================================================


def walk_forward_mae(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Out-of-sample MAE of the model and of persistence, on the same rows."""
    model_errors: list[float] = []
    persistence_errors: list[float] = []
    for train, test in WalkForwardCV(n_splits=5, horizon=1, test_size=40).split(X):
        predicted = Ridge(alpha=1.0).fit(X[train], y[train]).predict(X[test])
        model_errors.extend(np.abs(y[test] - predicted))
        persistence_errors.extend(np.abs(y[test] - X[test, 0]))  # first lag: y[t-1]
    return float(np.mean(model_errors)), float(np.mean(persistence_errors))


def demonstrate_leakage_detection():
    """Run the signal test and the improvement gate on honest and leaky features."""
    print("=" * 70)
    print("TEMPORALCV: What the Shuffled Target Test Can and Cannot Tell You")
    print("=" * 70)

    rates, source = load_treasury_data()
    print(f"\nData source: {source}")
    print(f"Observations: {len(rates)}")
    print(f"ACF(1): {np.corrcoef(rates[1:], rates[:-1])[0, 1]:.3f} (high persistence)")

    feature_sets = {
        "honest": create_clean_features(rates),  # y[t-1] ... y[t-5]
        "leaky": create_leaky_features(rates),  # the same, plus a centred mean
    }

    print("\n" + "=" * 70)
    print("CHECK 1: Does the model have signal? (shuffled target)")
    print("=" * 70)
    for name, (X, y) in feature_sets.items():
        found = predictive_signal_test(Ridge(alpha=1.0), X, y, random_state=42)
        print(f"{name:>7}: {found.to_gate()}")
    print("\nBoth have signal. This check cannot tell them apart.")

    print("\n" + "=" * 70)
    print("CHECK 2: Is the result too good to be true? (against persistence)")
    print("=" * 70)
    reports = {}
    for name, (X, y) in feature_sets.items():
        model_mae, persistence_mae = walk_forward_mae(X, y)
        result = gate_suspicious_improvement(
            model_metric=model_mae, baseline_metric=persistence_mae, actuals=y
        )
        reports[name] = run_gates([result])
        print(f"{name:>7}: {result}")
        print(f"         model MAE {model_mae:.4f}, persistence MAE {persistence_mae:.4f}")
    print("\nOnly the leaky features HALT: no honest model gains this much here.")

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print(
        """
1. The shuffled target test says whether the model has signal.
   - Signal is expected of a model that works, and is not a verdict of leakage.
   - No signal (WARN) is the result to worry about: the model learned nothing.

2. Compare with persistence, y[t-1], on the same walk-forward test rows.
   - More than 20% better on a persistent series needs an explanation.
   - A small leak can stay under the limit, so a PASS does not show that the
     features are clean.

3. Common sources of leakage in time series:
   - Centred rolling windows, and rolling windows that include the target
   - Normalization or thresholds computed on the full dataset
   - Feature selection that used the test period
"""
    )

    return reports


if __name__ == "__main__":
    reports = demonstrate_leakage_detection()
    for name, report in reports.items():
        print(f"Report on the {name} features: {report.status}")
