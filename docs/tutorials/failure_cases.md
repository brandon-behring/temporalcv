# Failure Cases Guide

Learn from common time-series ML mistakes. Each case study shows what goes wrong, why it happens, and how to fix it.

---

## Why Study Failures?

> "Good judgment comes from experience. Experience comes from bad judgment."

These five examples demonstrate the most common ways time-series ML pipelines fail. Understanding these patterns helps you:

1. **Recognize** leakage before it corrupts results
2. **Use** the right validation gates to catch issues
3. **Apply** correct fixes without over-engineering

---

## The Five Failure Modes

| # | Failure | Root Cause | What Shows It |
|---|---------|------------|---------------|
| 16 | Rolling Stats | `.rolling()` without `.shift()` | No gate reliably: shift first |
| 17 | Threshold Leak | Quantile on full series | Regime validation |
| 18 | Nested DM Test | DM bias for nested models | Statistical knowledge |
| 19 | Missing Gap | No gap for h-step; lags shorter than h | `gate_temporal_boundary`; `gate_suspicious_improvement` for the lags |
| 20 | KFold Trap | Random CV on time series | Comparing with `WalkForwardCV` |

---

## Failure 16: Rolling Stats Without Shift

**File**: [`examples/16_failure_rolling_stats.py`](../../examples/16_failure_rolling_stats.py)

### The Problem

Rolling statistics are the most common source of leakage in time-series ML:

```python
# WRONG - Leaks future information
df['ma_20'] = df['price'].rolling(20).mean()
df['volatility_20'] = df['price'].rolling(20).std()
```

At time `t`, the rolling mean includes `price[t]` in the calculation. If you're predicting `price[t+1]` based on information at `t`, this seems fine. But if your target is defined using `price[t]` (e.g., returns, classification), you've leaked.

### Why It's Dangerous

- The leakage is subtle and often passes manual review
- The test score is not the score of a forecast, because the feature contains part of the answer
- The same feature cannot be computed when the forecast is made

### The Fix

Always shift before rolling:

```python
# CORRECT - Uses only past data
df['ma_20'] = df['price'].shift(1).rolling(20).mean()
df['volatility_20'] = df['price'].shift(1).rolling(20).std()
```

### Detection

```python
from temporalcv.gates import gate_suspicious_improvement

# Both errors on the same walk-forward test rows
result = gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y)
if result.status == "HALT":
    print("Implausible improvement: leave the rolling features out one at a time")
```

This finds a large leak, such as a centred window. It does not find this one: in example 16 the leaky
model is 7.7% worse than persistence, and the gate PASSes. Read the code: each window must end before
the value being forecast.

---

## Failure 17: Threshold Computed on Full Data

**File**: [`examples/17_failure_threshold_leak.py`](../../examples/17_failure_threshold_leak.py)

### The Problem

Regime thresholds or classification boundaries computed on the full dataset leak future information:

```python
# WRONG - Uses future to define "high volatility"
threshold = df['volatility'].quantile(0.8)
df['high_vol'] = df['volatility'] > threshold
```

At any point in time, this threshold uses the full history—including future values. The model "knows" what constitutes high volatility in hindsight.

### Why It's Dangerous

- Regime transitions become artificially predictable
- Backtests show false alpha from regime-timing
- The threshold shifts in live trading, breaking the model

### The Fix

Use expanding windows for thresholds:

```python
# CORRECT - Only uses past data
expanding_threshold = df['volatility'].expanding().quantile(0.8).shift(1)
df['high_vol'] = df['volatility'] > expanding_threshold
```

### Detection

Look for suspiciously high performance during regime transitions. If your model perfectly times regime shifts, the threshold is probably leaked.

---

## Failure 18: DM Test for Nested Models

**File**: [`examples/18_failure_nested_dm.py`](../../examples/18_failure_nested_dm.py)

### The Problem

The Diebold-Mariano test is biased when comparing nested models:

```python
# Model A: y_t = c + e_t (random walk with drift)
# Model B: y_t = c + beta*x_t + e_t (adds predictor)

# WRONG - DM test is biased under H0: beta=0
dm_result = dm_test(errors_1=errors_A, errors_2=errors_B)  # Inflated rejection rate!
```

Under the null hypothesis (B adds nothing), the DM test over-rejects. It says B is "significantly better" when it's actually just capturing noise.

### Why It Happens

The loss differential variance estimator is inconsistent when one model nests the other. Clark & West (2007) proved this bias and provided a correction.

### The Fix

Use the Clark-West test for nested model comparisons:

```python
from temporalcv import cw_test

# CORRECT - CW test adjusts for nesting bias. B is the larger (unrestricted) model;
# the test needs the predictions of both models as well as their errors.
cw_result = cw_test(
    errors_unrestricted=errors_B,
    errors_restricted=errors_A,
    predictions_unrestricted=predictions_B,
    predictions_restricted=predictions_A,
)
```

### When to Use Each Test

| Situation | Test |
|-----------|------|
| Non-nested models (RF vs XGBoost) | Diebold-Mariano |
| Nested models (AR vs AR+X) | Clark-West |
| Unsure | Clark-West (conservative) |

---

## Failure 19: Missing Gap for H-Step Forecasting

**File**: [`examples/19_failure_missing_gap.py`](../../examples/19_failure_missing_gap.py)

### The Problem

A forecast made h steps ahead can use only what is known at its forecast origin, h steps
before its target. Its backtest can leak in two ways, and the gap of a splitter fixes one.

**The gap.** Each fold fits one model and forecasts its test rows with it. For h-step ahead
forecasting, you need a gap of at least h between training and test data:

```python
# WRONG - No gap for 5-step ahead forecast
cv = WalkForwardCV(n_splits=5, test_size=20)
# Train: [0, 1, ..., 99], Test: [100]
# y[100] is forecast at t=95, but the model was trained on y[96] to y[99]!
```

**The features.** A feature of the row of `y[t]` must be known at the origin `t - h`. Five
steps ahead, `y_lag1 = y[t-1]` comes four steps after the origin, whatever the gap: the gap
separates training rows from test rows and changes no feature of a test row.

### Why It's Dangerous

- Lags shorter than the horizon make an h-step backtest score a shorter forecast. In the
  example (an AR(1) with coefficient 0.85, forecast 4 steps ahead, the gap set), lags 1 to 4
  give an MAE of 0.389 and lags 4 to 7 give 0.659.
- A missing gap trains on targets observed after the forecast origin. How much that moves the
  metric depends on the model and the target. In the example it is too small to see: with
  lags 4 to 7, the MAE is 0.6591 without the gap and 0.6588 with it. Targets that overlap,
  such as sums or changes over the next h steps, can leak more.
- Backtest shows skill that evaporates in live prediction

### The Fix

Lag every feature by at least the horizon, and set the `horizon` parameter to enforce the gap:

```python
# CORRECT - Features known at the origin t - 5, and h-step separation
for lag in range(5, 9):
    df[f"y_lag{lag}"] = df["y"].shift(lag)
cv = WalkForwardCV(n_splits=5, horizon=5, test_size=20)
# Train: [0, 1, ..., 94], GAP: [95-99], Test: [100]
```

### Detection

The gap shows in the indices of each fold, and lags that are too short show in the metric:

```python
from temporalcv.gates import gate_suspicious_improvement, gate_temporal_boundary

# For each fold
result = gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=5)
if result.status == "HALT":
    print("GAP VIOLATION: Insufficient separation for h-step forecast")

# The gain over persistence y[t-5], against what the series' own past allows
result = gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y, horizon=5)
```

In the example, `gate_temporal_boundary` HALTs the splitter without the gap, whatever the
features, and `gate_suspicious_improvement` HALTs lags 1 to 4, with the gap or without it.

---

## Failure 20: KFold on Time Series (Walk-Forward MAE 47.8% Higher)

**File**: [`examples/20_failure_kfold.py`](../../examples/20_failure_kfold.py)

### The Problem

Using sklearn's `KFold` on time series destroys temporal order:

```python
from sklearn.model_selection import KFold

# WRONG - Random splits leak future into training
cv = KFold(n_splits=5, shuffle=True)
score = cross_val_score(model, X, y, cv=cv)  # Optimistically biased!
```

### Why It's Catastrophic

In the example, a simple autoregressive model shows:
- **KFold**: MAE = 0.59
- **WalkForwardCV**: MAE = 0.87

The walk-forward error is **47.8% higher** than the KFold error for the same model and data. (As a share of the walk-forward error, KFold understates it by 32.3%.)

### Why It Happens

When you shuffle:
1. Future observations end up in training data
2. The model learns temporal patterns that include future info
3. Test performance looks great because it's trained on the answer

### The Fix

Always use temporal cross-validation:

```python
from temporalcv import WalkForwardCV

# CORRECT - Temporal order preserved
cv = WalkForwardCV(n_splits=5, horizon=1, extra_gap=0, test_size=20)
score = cross_val_score(model, X, y, cv=cv)  # Realistic estimate
```

### Detection

```python
from temporalcv import WalkForwardCV

# Score the model both ways: a large difference means that KFold was seeing the future
kfold_mae = -cross_val_score(model, X, y, cv=KFold(5, shuffle=True), scoring="neg_mean_absolute_error").mean()
walk_mae = -cross_val_score(model, X, y, cv=WalkForwardCV(n_splits=5, test_size=20), scoring="neg_mean_absolute_error").mean()
```

No gate sees which splitter you used, so no gate catches this one.

---

## Summary: The Detection Arsenal

| Gate | What It Catches | When to Use |
|------|-----------------|-------------|
| `predictive_signal_test` | A model that learned nothing (`to_gate()` WARNs) | First; signal is expected of a model that works |
| `gate_temporal_boundary` | Insufficient gap | h-step forecasting |
| `gate_suspicious_improvement` | Improvement over persistence too large to be honest | After every walk-forward run |

### The Golden Rule

> If your model beats a baseline by more than 20% on first try, something is probably wrong.

---

## See Also

- [Examples Index](examples_index.md) - All 21 examples
- [Common Pitfalls](../guide/common_pitfalls.md) - 8 anti-patterns
- [Why Time Series Is Different](../guide/why_time_series_is_different.md) - Foundational concepts
