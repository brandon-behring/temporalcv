"""
Example 09: Multi-Horizon Comparison
====================================

Case Study on Synthetic Data: Horizon-Dependent Model Performance
-----------------------------------------------------------------
A model that excels at short-term forecasting may fail at long horizons.
This is one of the most overlooked aspects of forecast evaluation:

1. **Horizon Decay**: Most models' advantage over baselines degrades with
   forecast horizon. A model beating persistence at h=1 may be indistinguishable
   at h=12.

2. **Each Horizon Its Own Errors**: The errors of forecasts made h periods
   ahead are a different series for each h. A comparison across horizons tests
   each horizon on its own errors.

3. **Model Selection**: Different models may be optimal at different horizons.
   Complex models often win short-term, simpler models win long-term.

This example demonstrates temporalcv's multi-horizon comparison framework
using Diebold-Mariano tests with horizon-specific HAC adjustment.

Key Concepts
------------
- Direct forecasting: one model per horizon, trained on features known at the origin
- compare_horizons(): Two-model comparison, a DM test at each horizon
- compare_models_horizons(): Multi-model comparison at each horizon
- First horizon not significant: where the test first does not reject
- Degradation patterns: "degrading", "consistent", "irregular"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

# temporalcv imports
from temporalcv.statistical_tests import (
    compare_horizons,
    compare_models_horizons,
    dm_test,
)

# =============================================================================
# PART 1: Generate Multi-Horizon Forecast Data
# =============================================================================


def generate_multi_horizon_data(
    n_samples: int = 400,
    ar_coef: float = 0.8,
    ma_coef: float = 0.3,
    seasonality: int = 7,
    noise_std: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate ARMA(1,1) + seasonal data for multi-horizon forecasting.

    The data has:
    - Strong autocorrelation (AR component) → short-term predictable
    - Moving average component → smoothed shocks
    - Weekly seasonality → pattern at h=7
    - Coefficients 0.8 and 0.15 that sum to less than 1 → stationary (with 0.3, as
      before 2.6.0, the series grew without bound)

    This structure creates horizon-dependent predictability:
    - h=1: High predictability (AR dominates)
    - h=7: Moderate (seasonality helps)
    - h>10: Low (noise dominates)

    Parameters
    ----------
    n_samples : int
        Total samples to generate.
    ar_coef : float
        AR(1) coefficient (persistence).
    ma_coef : float
        MA(1) coefficient.
    seasonality : int
        Seasonal period (7 = weekly).
    noise_std : float
        Innovation standard deviation.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        DataFrame with target and lagged features.
    """
    rng = np.random.default_rng(seed)

    # Generate innovations
    innovations = rng.normal(0, noise_std, n_samples)

    # Build ARMA(1,1) + seasonal component
    y = np.zeros(n_samples)
    y[0] = innovations[0]

    for t in range(1, n_samples):
        # AR(1) component
        ar_term = ar_coef * y[t - 1]

        # MA(1) component
        ma_term = ma_coef * innovations[t - 1]

        # Seasonal component
        if t >= seasonality:
            seasonal_term = 0.15 * y[t - seasonality]
        else:
            seasonal_term = 0

        y[t] = ar_term + ma_term + seasonal_term + innovations[t]

    # Create DataFrame with lagged features
    df = pd.DataFrame({"y": y})

    # Add lagged features (strictly causal)
    for lag in [1, 2, 3, 7]:
        df[f"y_lag{lag}"] = df["y"].shift(lag)

    # Add time index
    df.index = pd.date_range("2020-01-01", periods=n_samples, freq="D")
    df = df.dropna()

    return df


print("=" * 70)
print("EXAMPLE 09: MULTI-HORIZON COMPARISON")
print("=" * 70)

# Generate data
df = generate_multi_horizon_data(n_samples=500, seed=42)

print(f"\n📊 Generated ARMA(1,1) + seasonal data: {len(df)} samples")
print("   AR coefficient: 0.8 (strong short-term persistence)")
print("   Seasonality: 7 days (weekly pattern)")

# =============================================================================
# PART 2: The Problem — Single-Horizon Evaluation Misleads
# =============================================================================

print("\n" + "=" * 70)
print("PART 2: THE PROBLEM — SINGLE-HORIZON EVALUATION MISLEADS")
print("=" * 70)

print(
    """
Common mistake: Evaluate model only at h=1 (one-step ahead).

   "Our model beats persistence by 15% at h=1!"

But this tells you nothing about h=4, h=7, or h=12. If your business
needs 7-day forecasts, the h=1 result is irrelevant.

Worse: A model tuned for h=1 may be WORSE than baseline at h=7.
"""
)

# =============================================================================
# PART 3: Generate Multi-Step Forecasts
# =============================================================================

print("\n" + "=" * 70)
print("PART 3: GENERATE MULTI-STEP FORECASTS")
print("=" * 70)

# Direct forecasting: for each horizon h, a model of y[t] from what is known at
# the origin t - h, the value there and 1, 2 and 6 periods before it.
LAGS = (0, 1, 2, 6)
horizons = (1, 2, 4, 7, 12)


def direct_dataset(y: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows of the targets, the features known at their origins, and the targets."""
    rows = np.arange(h + max(LAGS), len(y))
    X = np.column_stack([y[rows - h - lag] for lag in LAGS])
    return rows, X, y[rows]


y_all = df["y"].to_numpy()
split = int(len(y_all) * 0.7)
errors_by_model: dict[str, dict[int, np.ndarray]] = {
    "GradientBoosting": {},
    "Ridge": {},
    "Persistence": {},
}
for h in horizons:
    rows, X, target = direct_dataset(y_all, h)
    # Train on the targets before the split. Every horizon forecasts the same test
    # periods, from max(horizons) rows after it, whose origins all lie after the last
    # training target.
    train, test = rows < split, rows >= split + max(horizons)
    gb_model = GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=42)
    gb_model.fit(X[train], target[train])
    ridge_model = Ridge(alpha=1.0).fit(X[train], target[train])

    errors_by_model["GradientBoosting"][h] = target[test] - gb_model.predict(X[test])
    errors_by_model["Ridge"][h] = target[test] - ridge_model.predict(X[test])
    # Persistence: the value at the origin
    errors_by_model["Persistence"][h] = target[test] - X[test, 0]

gb_errors = errors_by_model["GradientBoosting"]
persistence_errors = errors_by_model["Persistence"]

print(f"✅ Generated forecasts for {len(gb_errors[1])} test periods at each horizon")
print("   Models: GradientBoosting, Ridge, Persistence (one model per horizon)")
print(f"   Horizons: {', '.join(str(h) for h in horizons)}")

# =============================================================================
# PART 4: WRONG Approach — Report Only h=1
# =============================================================================

print("\n" + "=" * 70)
print("PART 4: WRONG APPROACH — REPORT ONLY h=1")
print("=" * 70)

# Single-horizon DM test
dm_h1 = dm_test(errors_1=gb_errors[1], errors_2=persistence_errors[1], horizon=1)

print("\n❌ Single-horizon result (h=1 only):")
print(f"   GB vs Persistence: DM stat = {dm_h1.statistic:.3f}, p = {dm_h1.pvalue:.4f}")

if dm_h1.pvalue < 0.05:
    print("   → 'GradientBoosting significantly beats persistence!'")
    print("   → But this is ONLY for h=1 forecasts...")
else:
    print("   → 'GradientBoosting is no better than persistence.'")
    print("   → But this is ONLY for h=1 forecasts...")

# =============================================================================
# PART 5: CORRECT Approach — compare_horizons()
# =============================================================================

print("\n" + "=" * 70)
print("PART 5: CORRECT APPROACH — compare_horizons()")
print("=" * 70)

print(
    """
compare_horizons() takes the errors of each horizon and runs the DM test on
them, with:
- Horizon-specific HAC bandwidth (h-1) for MA(h-1) error structure
- Harvey et al. (1997) small-sample correction
- Pattern of the p-values: "degrading", "consistent", or "irregular"
- First horizon not significant: where the test first does not reject

The tests of the horizons are separate, not adjusted for their number. A
horizon where the test does not reject shows no significant advantage; it is
not evidence that the advantage is gone.
"""
)

# Compare GB vs Persistence: the errors of each horizon, by horizon
result_gb = compare_horizons(
    errors_1=gb_errors,
    errors_2=persistence_errors,
    alternative="less",  # Test if GB has lower error
    model_1_name="GradientBoosting",
    model_2_name="Persistence",
)

print("\n📊 GradientBoosting vs Persistence across horizons:")
print(result_gb.to_markdown())

# Key insights
print("\n🔍 Key Insights:")
print(f"   Significant horizons (p < 0.05): {result_gb.significant_horizons}")
print(f"   First insignificant horizon: {result_gb.first_insignificant_horizon}")
print(f"   Degradation pattern: {result_gb.degradation_pattern}")

# Note: If p-values are high (>0.5), it means model1 (GB) is WORSE than baseline
# The DM test with alternative="less" tests if model1 has LOWER error
# High p-values mean we can't reject that model1 is worse or equal
if len(result_gb.significant_horizons) == 0:
    print("\n⚠️  NOTE: No significant improvement at any horizon!")
    print("   This often happens when complex models overfit on simple AR data.")
first = result_gb.first_insignificant_horizon
if first is not None and any(h > first for h in result_gb.significant_horizons):
    print(f"\n   The test rejects at horizons beyond h={first}, the first where it does not:")
    print("   that first horizon marks no end of an advantage.")

# =============================================================================
# PART 6: Multi-Model Horizon Comparison
# =============================================================================

print("\n" + "=" * 70)
print("PART 6: MULTI-MODEL HORIZON COMPARISON")
print("=" * 70)

print(
    """
compare_models_horizons() compares multiple models at each horizon, on the
errors of that horizon:
- Pairwise DM tests with Holm's correction
- Identifies best model at each horizon
- Detects if one model consistently dominates
"""
)

# Multi-model, multi-horizon comparison: each model's errors, by horizon
multi_result = compare_models_horizons(
    errors_by_model,
    loss="squared",
    alpha=0.05,
)

print("\n📊 Multi-Model Comparison by Horizon:")
print("-" * 60)
print(f"{'Horizon':<10} {'Best Model':<20} {'Notes':<30}")
print("-" * 60)

for h in horizons:
    horizon_result = multi_result.pairwise_by_horizon[h]
    best = horizon_result.best_model
    n_sig = len(horizon_result.significant_pairs)
    notes = f"{n_sig} significant differences" if n_sig > 0 else "No significant differences"
    print(f"h={h:<8} {best:<20} {notes:<30}")

print("-" * 60)

# Summary
print("\n📈 Summary:")
print(f"   Best models by horizon: {multi_result.best_model_by_horizon}")
if multi_result.consistent_best:
    print(f"   Consistent winner: {multi_result.consistent_best}")
else:
    print("   No consistent winner (model selection depends on horizon)")

# =============================================================================
# PART 7: Visualizing Horizon-Dependent Performance
# =============================================================================

print("\n" + "=" * 70)
print("PART 7: HORIZON-DEPENDENT PERFORMANCE METRICS")
print("=" * 70)

# The mean squared error of each model at each horizon
print("\n📊 Mean Squared Error by Model and Horizon:")
print("-" * 60)
print(f"{'Model':<20}" + "".join(f"{'h=' + str(h):>8}" for h in horizons))
print("-" * 60)

for name, by_horizon in errors_by_model.items():
    print(f"{name:<20}" + "".join(f"{np.mean(by_horizon[h] ** 2):>8.3f}" for h in horizons))

print("-" * 60)

# Show the degradation pattern more explicitly
print("\n📉 p-values by horizon (GB vs Persistence):")
print("-" * 40)
print(f"{'Horizon':<10} {'p-value':<15} {'Significant?':<15}")
print("-" * 40)

for h in horizons:
    p_val = result_gb.dm_results[h].pvalue
    sig = "YES ✅" if p_val < 0.05 else "NO"
    print(f"h={h:<8} {p_val:<15.4f} {sig:<15}")

print("-" * 40)

# =============================================================================
# PART 8: Practical Recommendations
# =============================================================================

print("\n" + "=" * 70)
print("PART 8: PRACTICAL RECOMMENDATIONS")
print("=" * 70)

print(
    """
Based on multi-horizon analysis:

1. IDENTIFY YOUR BUSINESS HORIZON
   - What forecast horizon does your application need?
   - Evaluate models AT THAT HORIZON, not just h=1

2. READ THE FIRST HORIZON NOT SIGNIFICANT WITH CARE
   - It is where the test first does not reject, not where the advantage ends
   - Look at the losses of each horizon beside the p-values

3. CONSIDER HORIZON-SPECIFIC MODELS
   - Short-term (h≤4): Complex models (GB, LSTM) may help
   - Long-term (h>7): Simpler models (Ridge, ARIMA) often sufficient
   - Very long (h>12): Consider seasonal naive or external regressors

4. REPORT MULTIPLE HORIZONS
   - Never report just h=1 performance
   - Show degradation curve to stakeholders
   - Be honest about where model advantage ends
"""
)

# =============================================================================
# PART 9: Key Takeaways
# =============================================================================

print("\n" + "=" * 70)
print("PART 9: KEY TAKEAWAYS")
print("=" * 70)

print(
    """
1. SINGLE-HORIZON EVALUATION IS DANGEROUS
   - h=1 results don't generalize to h=7 or h=12
   - Business decisions often need longer horizons
   - Always test at your actual deployment horizon

2. USE compare_horizons() FOR TWO-MODEL COMPARISON
   - Pass the errors of each horizon: {h: errors of the h-step forecasts}
   - Horizon-specific HAC bandwidth (DM test accounts for MA(h-1))
   - Shows the pattern of the p-values

3. USE compare_models_horizons() FOR MULTIPLE MODELS
   - Pairwise comparisons with Holm's correction at each horizon
   - Identifies best model at each horizon
   - Reveals when "best model" changes with horizon

4. THE TESTS OF THE HORIZONS ARE SEPARATE
   - Their p-values are not adjusted for the number of horizons
   - A test that does not reject is not evidence of no advantage
   - Report the losses of each horizon with the tests

5. DEGRADATION PATTERNS DESCRIBE THE P-VALUES
   - "degrading": p-values grow with the horizon
   - "consistent": significant at every horizon
   - "irregular": p-values that rise and fall; look at the losses
"""
)

print("\n" + "=" * 70)
print("Example 09 complete.")
print("=" * 70)
