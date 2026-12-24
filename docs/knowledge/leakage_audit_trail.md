# Leakage Audit Trail

**Purpose**: Document data leakage patterns, how they were discovered, and which of them temporalcv's gates can show.

**Source**: Compiled from lever_of_archimedes patterns and myga-forecasting postmortems.

---

## The 10 Bug Categories

These categories were identified through multiple production ML projects. Each bug was discovered the hard way—through suspiciously good results that couldn't replicate.

| # | Category | What Goes Wrong | What Can Show It |
|---|----------|-----------------|------------------|
| 1 | Target Alignment | Train/test date boundaries violated | `gate_temporal_boundary()` |
| 2 | Future Data in Lags | Lag features use future information | `gate_suspicious_improvement()`, when the leak is large |
| 3 | Persistence Implementation | Predicted levels instead of changes | Manual verification |
| 4 | Feature Selection on Target | Feature selection used test target | No gate: select inside each fold |
| 5 | Regime Computation | Thresholds computed from full series | No gate: use training data only |
| 6 | Weights Computation | Look-ahead in sample weighting | No gate: use training data only |
| 7 | Walk-Forward Splits | Incorrect gap calculation | `gate_temporal_boundary()` |
| 8 | Multiple Sources of Truth | Conflicting documentation | SPECIFICATION.md |
| 9 | Internal-Only Validation | No external verification | `gate_synthetic_ar1()` |
| 10 | Architecture Mismatch | Model incompatible with data frequency | Manual verification |

---

## Bug Category Details

### Category 1: Target Alignment

**Symptom**: Model accuracy far exceeds theoretical bounds.

**Root Cause**: Train/test boundary is off-by-one, allowing test target into training.

**Example (myga-forecasting-v1)**:
```python
# WRONG: test_idx includes target observation
train_idx = range(0, split_point)
test_idx = range(split_point, n)  # First test obs used for training

# RIGHT: explicit gap enforcement
train_idx = range(0, split_point - gap)
test_idx = range(split_point, n)
```

**Prevention**: `gate_temporal_boundary(train_end_idx=train_end, test_start_idx=test_start, horizon=h)` checks `test_start_idx - train_end_idx - 1 >= horizon`.

---

### Category 2: Future Data in Lags

**Symptom**: The model beats persistence by more than honest lags can explain.

**Root Cause**: The window of a rolling statistic (mean, std, EMA) contains the value being forecast, or later ones.

**Example**:
```python
# WRONG: the window at t contains target[t]
df['rolling_mean'] = df['target'].rolling(10).mean()

# RIGHT: the window at t ends at t-1
df['rolling_mean'] = df['target'].shift(1).rolling(10).mean()
```

**Prevention**: Compare with persistence (`gate_suspicious_improvement()`). `predictive_signal_test()` finds signal in honest lags too.

---

### Category 3: Persistence Implementation

**Symptom**: "Persistence" baseline shows implausible skill.

**Root Cause**: Persistence model predicts levels instead of changes.

**Example (myga-forecasting-v2)**:
```python
# WRONG: predicting levels (trivially correlated with target)
persistence_pred = y[:-1]  # Predict level from yesterday

# RIGHT: predicting changes (zero change = persistence)
persistence_pred = np.zeros_like(y_test)  # Predict no change
```

**Prevention**: Manual verification against known-answer calculations. Compare MAE against theoretical σ×√(2/π).

---

### Category 4: Feature Selection on Target

**Symptom**: Feature importance scores suspiciously high.

**Root Cause**: Feature selection (e.g., mutual information, correlation) computed using test target.

**Example**:
```python
# WRONG: feature selection on full data including test
selected = SelectKBest(k=5).fit(X_all, y_all)

# RIGHT: feature selection on training data only
selected = SelectKBest(k=5).fit(X_train, y_train)
```

**Prevention**: Select features inside each training fold.

---

### Category 5: Regime Computation

**Symptom**: Regime-conditional metrics show impossible stratification.

**Root Cause**: Regime thresholds (e.g., volatility percentiles) computed from full series including test.

**Example (myga-forecasting-v2 BUG-003)**:
```python
# WRONG: threshold from full series
threshold = np.percentile(np.abs(y_all), 70)

# RIGHT: threshold from training only
threshold = compute_move_threshold(y_train, percentile=70)
```

**Prevention**:
- Explicit training-only computation in `compute_move_threshold()`
- Documentation warning in docstrings

---

### Category 6: Weights Computation

**Symptom**: Weighted metrics show unusual patterns.

**Root Cause**: Sample weights computed using future information (e.g., importance sampling on full distribution).

**Example**:
```python
# WRONG: weights use future distribution
weights = compute_importance_weights(y_all)

# RIGHT: weights from training distribution only
weights = compute_importance_weights(y_train)
```

**Prevention**: Compute the weights inside each training fold. No gate sees them.

---

### Category 7: Walk-Forward Splits

**Symptom**: h=1 performance vastly exceeds h=2,3,4.

**Root Cause**: Gap between train and test is less than forecast horizon.

**Example**:
```python
# WRONG: no gap for 2-step forecast
train = data[:100]
test = data[100:105]  # First test uses data from train!

# RIGHT: gap = horizon
train = data[:100]
test = data[102:107]  # Gap of 2 for h=2
```

**Prevention**:
- `WalkForwardCV(horizon=horizon, extra_gap=0)` enforces correct gaps
- `gate_temporal_boundary()` validates all splits

---

### Category 8: Multiple Sources of Truth

**Symptom**: Results differ between runs with identical data.

**Root Cause**: Threshold values defined in multiple places with inconsistencies.

**Example**:
```python
# In config.py: THRESHOLD = 0.05
# In model.py:  threshold = 0.10  # Different!
```

**Prevention**:
- Single authoritative `SPECIFICATION.md`
- All thresholds frozen with Amendment Process
- No magic numbers in code—reference SPECIFICATION

---

### Category 9: Internal-Only Validation

**Symptom**: Results don't replicate on new data.

**Root Cause**: Model validated only on internal cross-validation, not external data.

**Solution Order**:
1. `gate_synthetic_ar1()` — Does the model beat a bound that no model can beat?
2. Then internal validation

**Prevention**: Always run external gates BEFORE reporting internal metrics.

---

### Category 10: Architecture Mismatch

**Symptom**: Model produces NaN or extreme values.

**Root Cause**: Model architecture incompatible with data characteristics.

**Example (myga-forecasting-v1)**:
```
MIDAS model expects mixed frequencies (daily → weekly)
Data was already weekly → model misinterpreted
```

**Prevention**: Manual verification. No automated gate—requires domain knowledge.

---

## Gate Coverage Matrix

| Gate | Categories It Can Show | How |
|------|------------------------|-----|
| `gate_temporal_boundary()` | 1, 7 | The gap is shorter than the horizon |
| `gate_suspicious_improvement()` | 1, 2, 3, 7, when the effect is large | The gain over persistence is above 20% |
| `gate_synthetic_ar1()` | 9 | The model beats a bound that no model can beat |

Categories 4, 5 and 6 have no gate. `predictive_signal_test()` is not in the table: it finds signal
whenever the model has some, with or without a bug.

---

## Verification Protocol

For any new model:

```python
from temporalcv import run_gates
from temporalcv.gates import (
    gate_suspicious_improvement,
    gate_synthetic_ar1,
    gate_temporal_boundary,
    predictive_signal_test,
)

# 1. Is there signal? Expected of a model that works: PASS, and WARN without
print(predictive_signal_test(model, X, y).to_gate())

# 2. Is something wrong? Both errors come from the same walk-forward test rows
report = run_gates([
    gate_synthetic_ar1(model),
    gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),
    *(gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=h) for train, test in cv.split(X)),
])
if report.status != "PASS":
    print(report.summary())
```

---

## Lessons Learned

### From myga-forecasting-v1 (2023-Q3)
- **Bug**: MIDAS architecture mismatch with data frequency
- **Impact**: 2 weeks debugging
- **Lesson**: Verify architecture assumptions before implementation

### From myga-forecasting-v2 (2024-Q1)
- **Bug**: Regime threshold computed from full series (BUG-003)
- **Impact**: Overstated MC-SS by ~15%
- **Lesson**: ALL thresholds must come from training data

### From myga-forecasting-v3 (2024-Q2)
- **Bug**: Rolling mean computed on full series before split
- **Impact**: Lag features encoded future information
- **Lesson**: Shift before rolling, so that no window contains the value being forecast

---

## Adding New Bugs

When a new leakage bug is discovered:

1. **Document the symptom**: What made you suspicious?
2. **Identify the root cause**: What code allowed future information?
3. **Map to category**: Does it fit existing categories or is it new?
4. **Verify gate detection**: Does an existing gate show it?
5. **Add test case**: Create regression test to prevent recurrence
6. **Update this document**: Add to Lessons Learned

Follow the Amendment Process in AI_CONTEXT.md for any changes.
