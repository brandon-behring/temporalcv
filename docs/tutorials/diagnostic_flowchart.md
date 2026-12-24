# Validation Diagnostic Flowchart

**Audience**: ML practitioners who need to debug unexpected validation results.

**Purpose**: Step-by-step decision tree for common validation failures and suspicious results.

---

## Master Flowchart

```
                    START
                      │
                      ▼
         ┌──────────────────────┐
         │  Model beats baseline │
         │      by >20%?         │
         └──────────────────────┘
                      │
           ┌──────────┴──────────┐
           │                     │
          YES                    NO
           │                     │
           ▼                     ▼
    ┌─────────────┐     ┌───────────────────┐
    │ SUSPICIOUS! │     │ MASE > 1?         │
    │ Go to       │     │ (Worse than naive)│
    │ Section A   │     └───────────────────┘
    └─────────────┘              │
                      ┌──────────┴──────────┐
                     YES                    NO
                      │                     │
                      ▼                     ▼
               ┌─────────────┐      ┌─────────────┐
               │ Go to       │      │ Test it     │
               │ Section B   │      │ (dm_test)   │
               └─────────────┘      └─────────────┘
```

---

## Section A: Suspiciously Good Results (>20% Improvement)

### Step A1: Confirm the Improvement Against Persistence

Compare the model with the real persistence forecast, `y[t-1]`, on the same test rows. A baseline of
zeros makes almost any model look suspicious.

```python
from temporalcv.gates import gate_suspicious_improvement

result = gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y)

if result.status == "HALT":
    print("More than 20% better than persistence: go to A1a")
else:
    print("The improvement is plausible: go to A2")
```

`predictive_signal_test` does not answer this question. It finds signal in every model that has
it, whether the signal is honest or leaked.

### Step A1a: Find the Leaky Feature

**Symptoms**:
- The improvement disappears when one feature is removed
- That feature could not have been computed when the forecast was made

**Common Causes**:

| Cause | Check | Fix |
|-------|-------|-----|
| Centered rolling windows | `df['x'].rolling(n, center=True)` | Use `center=False` + `shift(1)` |
| Target in features | Any feature derived from y | Remove or properly lag |
| Full-series normalization | `scaler.fit(X_all)` | Fit on training only |
| Percentiles on full data | `np.percentile(all_data, q)` | Compute on training only |
| GroupBy includes test | `df.groupby().transform()` | Aggregate training only |

**Diagnostic Code**:
```python
# Leave each feature out in turn. walk_forward_mae(X) returns the model's and
# persistence's MAE; the leakage detection tutorial defines it.
for i in range(X.shape[1]):
    model_mae, naive_mae = walk_forward_mae(np.delete(X, i, axis=1))
    print(f"without feature {i}: {1 - model_mae / naive_mae:+.0%} against persistence")
```

**Resolution**: Remove or fix leaky features, then re-run validation.

---

### Step A2: Check Gap Enforcement

If the improvement is plausible, check temporal boundaries.

```python
from temporalcv import gate_temporal_boundary

# For each CV split
for split_info in cv.get_split_info(X):
    result = gate_temporal_boundary(
        train_end_idx=split_info.train_end,
        test_start_idx=split_info.test_start,
        horizon=your_horizon,
    )

    if result.status.value == "HALT":
        print(f"Split {split_info.split_idx}: GAP VIOLATION")
        print(f"  Gap: {split_info.gap}, Required: {your_horizon}")
```

**Common Causes**:

| Cause | Check | Fix |
|-------|-------|-----|
| `horizon` omitted for h>1 forecasting | `WalkForwardCV(...)` without `horizon` | Set `horizon >= h` |
| Target includes future | `y[t] = f(y[t+h])` | Ensure y uses only past |
| Features computed wrong | Rolling windows include y[t] | Add `shift(1)` |

**Resolution**: Set `horizon >= h` in `WalkForwardCV` (or `horizon=h, extra_gap>0` for an additional safety margin).

---

### Step A3: Check Threshold/Regime Computation

```python
# WRONG: Threshold computed on all data
threshold_leaky = np.percentile(all_data, 70)  # Includes test!

# CORRECT: Threshold from training only
threshold_safe = np.percentile(train_data, 70)
```

**Common Causes**:

| Cause | Check | Fix |
|-------|-------|-----|
| Percentile on full series | Look for `np.percentile(full_series)` | Compute on training only |
| Regime labels use future | Changepoint detection on all data | Detect on training, apply to test |
| Volatility from full data | Rolling vol includes test period | Estimate from training only |

**Resolution**: All statistics must be computed on training data only.

---

### Step A4: Still Suspicious? Deep Investigation

If all gates pass but results still seem too good:

1. **Compare horizon performance**:
```python
# If h=1 >> h=2,3,4, you may have subtle leakage
for h in [1, 2, 3, 4]:
    mase_h = evaluate_at_horizon(model, X, y, horizon=h)
    print(f"h={h}: MASE={mase_h:.3f}")

# Suspicious if h=1 is dramatically better
```

2. **Check feature correlations**:
```python
# High correlation with target = possible leakage
for i in range(X.shape[1]):
    corr = np.corrcoef(X[:, i], y)[0, 1]
    if abs(corr) > 0.9:
        print(f"Feature {i}: correlation={corr:.3f} — INVESTIGATE")
```

3. **Out-of-sample validation**:
```python
# Hold out completely unseen data
train, val, test = temporal_split(data, [0.6, 0.2, 0.2])
# Train on train, tune on val, final eval on test
# If test performance drops sharply, you're overfitting to val
```

---

## Section B: Model Worse Than Naive (MASE > 1)

### Step B1: Check Persistence Level

```python
acf1 = np.corrcoef(series[1:], series[:-1])[0, 1]
print(f"ACF(1) = {acf1:.3f}")
```

| ACF(1) | Interpretation |
|--------|----------------|
| > 0.95 | MASE > 1 is **normal**. Beating persistence is very hard. |
| 0.90-0.95 | MASE > 1 is **common**. Consider move-conditional metrics. |
| < 0.90 | MASE > 1 suggests **model issues**. Continue to B2. |

**For high persistence (ACF > 0.9)**: This is expected behavior. Consider:
- Move-conditional metrics instead of MASE
- Whether prediction is even the right task
- Ensemble with persistence baseline

---

### Step B2: Check Feature Quality

```python
# Are features properly lagged?
for i in range(X.shape[1]):
    # Check if feature is just the target
    corr = np.corrcoef(X[1:, i], y[:-1])[0, 1]  # Lag correlation
    if abs(corr) > 0.95:
        print(f"Feature {i} may be improperly lagged target")
```

**Common Issues**:

| Issue | Symptom | Fix |
|-------|---------|-----|
| Using y[t] to predict y[t] | Perfect training, bad test | Use y[t-1], y[t-2], ... |
| Features not lagged | Features at t use info from t | Add `shift(1)` |
| Too few lags | Model can't capture dynamics | Increase n_lags |
| Wrong lag order | Ignoring important lags | Check PACF for significant lags |

---

### Step B3: Check Model Capacity

```python
# Is the model too simple?
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

models = {
    "Ridge": Ridge(alpha=1.0),
    "RF": RandomForestRegressor(n_estimators=100, max_depth=5),
}

for name, model in models.items():
    mase = evaluate_model(model, X, y)
    print(f"{name}: MASE={mase:.3f}")
```

**If no model beats persistence**: The data may simply not be predictable beyond persistence. This is information, not failure.

---

### Step B4: Check Sample Size

```python
# Minimum samples per fold
n_samples = len(X)
n_splits = 5
test_size = 50

min_train = n_samples - (n_splits * test_size)
print(f"Minimum training samples: {min_train}")

# Rule of thumb
if min_train < 50:
    print("WARNING: May have insufficient training data")
if min_train < 100 and X.shape[1] > 10:
    print("WARNING: High-dimensional with few samples")
```

**Guidelines**:
- Minimum 50 observations per CV fold
- n_train > 10 × n_features for reliable estimates
- High persistence needs even more data

---

## Section C: Common Error Messages

### "Gate HALT: signal_verification … (model has signal)"

**Meaning**: The model predicts better than it does on shuffled targets. This is expected of a model that works.

**Fix**: Nothing to fix by itself. Run Section A to see whether the signal is plausible.

---

### "Gate HALT: Gap < horizon"

**Meaning**: Temporal gap between train and test is insufficient.

**Fix**: Set `horizon` in `WalkForwardCV`.

---

### "Gate WARN: Suspicious improvement (10-20%)"

**Meaning**: Results are good but not alarming. Proceed with verification.

**Fix**: Double-check features, run on held-out data, document assumptions.

---

### "Gate HALT: Improvement > 20%"

**Meaning**: Results are too good. On a persistent series this usually means leakage.

**Fix**: Run through Section A flowchart.

---

## Quick Debugging Checklist

Before trusting any time-series model:

- [ ] **Signal accounted for** — `predictive_signal_test` finds signal, and you can say which features carry it
- [ ] **Gap >= horizon** — No temporal overlap
- [ ] **Thresholds from training only** — Percentiles, normalization, regimes
- [ ] **Features lagged properly** — `shift(1)` before rolling operations
- [ ] **MASE reported** — Not just raw MAE
- [ ] **Multiple horizons checked** — h=1 shouldn't be dramatically better
- [ ] **Improvement reasonable** — <20% for high-persistence data

---

## Code Template: Full Validation

```python
import numpy as np
from sklearn.base import clone

from temporalcv import WalkForwardCV, dm_test, run_gates
from temporalcv.gates import (
    gate_suspicious_improvement,
    gate_temporal_boundary,
    predictive_signal_test,
)


def full_validation_check(model, X, y, horizon=1):
    """Check the signal, the gap, the plausibility, and the comparison with persistence."""
    # 1. Does the model have signal? Expected of a model that works: PASS, and WARN without
    signal = predictive_signal_test(model, X, y, random_state=42).to_gate()
    print(signal)

    # 2. Walk-forward errors of the model and of persistence, y[t - horizon]
    model_errors, naive_errors, boundaries = [], [], []
    cv = WalkForwardCV(n_splits=5, horizon=horizon, test_size=40)
    for train, test in cv.split(X):
        predicted = clone(model).fit(X[train], y[train]).predict(X[test])
        model_errors.extend(y[test] - predicted)
        naive_errors.extend(y[test] - y[test - horizon])
        boundaries.append(gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=horizon))
    model_errors, naive_errors = np.array(model_errors), np.array(naive_errors)

    # 3. Stop on the gates whose HALT means that something is wrong
    improvement = gate_suspicious_improvement(
        model_metric=np.mean(np.abs(model_errors)), baseline_metric=np.mean(np.abs(naive_errors)), actuals=y, horizon=horizon
    )
    report = run_gates([improvement, *boundaries])
    print(report.summary())

    # 4. Is the model better than persistence?
    print(dm_test(errors_1=model_errors, errors_2=naive_errors, h=horizon, loss="absolute"))
    return report


# Usage
report = full_validation_check(Ridge(alpha=1.0), X, y, horizon=1)
if report.status == "HALT":
    raise ValueError(report.summary())
```

---

## See Also

- [Feature Engineering Safety Guide](feature_engineering_safety.md) — Fix leaky features
- [Metric Selection Guide](metric_selection.md) — Choose the right metric
- [Walk-Forward CV Tutorial](walk_forward_cv.md) — Proper temporal validation
- [Notebook 01: Why Temporal CV](../../notebooks/01_why_temporal_cv.ipynb) — Visual explanations
