# Algorithm Decision Tree

```{admonition} Quick Reference
:class: tip

This guide helps you choose:
1. **Which cross-validation method** for your data
2. **Which performance metric** for your problem
3. **Which statistical test** to compare models
4. **What to do** when a gate returns HALT
```

## Part 1: Choosing Your Cross-Validation Method

### Decision Flowchart

```
START: Do you have time series data?
│
├─ NO → Use standard sklearn KFold
│
└─ YES → Do the labels overlap in time (e.g. 5-day forward returns)?
         │
         ├─ YES (financial) → Use PurgedKFold or PurgedWalkForward
         │   • Purging removes the training rows whose labels overlap the test block
         │   • An embargo removes a further share of rows after it
         │   • Best for: finance, trading
         │
         └─ NO → Does the relationship change over time (regimes, drift)?
              │
              ├─ YES → Use WalkForwardCV(window_type="sliding", window_size=...)
              │   • Fixed-size training window
              │   • Old data are dropped, not downweighted
              │   • Best for: large data whose recent past matters most
              │
              └─ NO → Use WalkForwardCV (expanding window, the default)
                   • Training set grows with each fold
                   • Maximizes training data usage
                   • Best for: small data, stable relationships

Autocorrelation that spans many periods → BlockedTimeSeriesCV keeps whole blocks together.
Tuning hyperparameters as well → NestedWalkForwardCV tunes inside each training window.
```

### Quick Selection Table

| Scenario | CV Method | Key Parameters |
|----------|-----------|----------------|
| Standard forecasting | `WalkForwardCV` | `n_splits`, `horizon`, `extra_gap`, `test_size` |
| Non-stationary data | `WalkForwardCV(window_type="sliding")` | `window_size`, `test_size`, `horizon` |
| Financial returns | `PurgedKFold`, `PurgedWalkForward` | `n_splits`, `purge_gap`, `embargo_pct` |
| Long-memory blocks | `BlockedTimeSeriesCV` | `block_size`, `gap_blocks`, `test_blocks` |
| Tuning and evaluating | `NestedWalkForwardCV` | `n_outer_splits`, `n_inner_splits`, `horizon` |
| Several horizons | one `WalkForwardCV(horizon=h)` per horizon | `horizon` |

The separation between training and test is counted in rows. In `WalkForwardCV` it comes from
`horizon` and `extra_gap`; in the purged splitters from `purge_gap` and `embargo_pct` (a share
of the rows, not a number of days). See the [CV reference](../api/cv.md) and the
[financial CV reference](../api/cv_financial.md).

### Code Examples

```python
from temporalcv import WalkForwardCV
from temporalcv.cv_financial import PurgedKFold

# Expanding window (default choice)
cv = WalkForwardCV(
    n_splits=5,
    window_size=100,  # the first fold trains on at least 100 rows
    horizon=1,        # 1-step ahead forecast
    extra_gap=0,
    test_size=20,
)

# Fixed sliding window (for regime-changing data)
cv = WalkForwardCV(
    window_type="sliding",
    window_size=252,  # 1 year of daily data
    test_size=21,     # 1 month test
    horizon=5,        # 5-step ahead forecast
    extra_gap=0,
)

# Financial data (label overlap concerns)
cv = PurgedKFold(
    n_splits=5,
    purge_gap=5,       # rows removed on each side of a test block
    embargo_pct=0.01,  # a further 1% of the rows after it
)
```

---

## Part 2: Choosing Your Performance Metric

### Decision Flowchart

```
START: What are you predicting?
│
├─ Point forecast → Is the series highly autocorrelated?
│   │
│   ├─ YES (persistence > 0.9) → Use MASE or Theil's U
│   │   • Compares to naive (random walk) baseline
│   │   • MASE < 1 means better than naive
│   │   • MC-SS (skill on moves) beside MAE or MASE, never in their place
│   │
│   └─ NO → Use RMSE or MAE
│       • Consider asymmetric loss if errors have different costs
│       • RMSE penalizes large errors more
│
├─ Direction/Sign → Use Directional Accuracy
│   │
│   └─ Also run PT test to verify statistical significance
│
├─ Quantile/Interval → Use Pinball Loss or Coverage
│   │
│   ├─ Point-in-interval: Use coverage (should be ~95% for a 95% interval)
│   └─ Quantile accuracy: Use pinball loss (asymmetric)
│
└─ Probability of a direction → Use the Brier Score
```

### Metric Selection Table

| Prediction Type | Primary Metric | Function | Why |
|-----------------|----------------|----------|-----|
| Level of a persistent series | **MASE** | `compute_mase` | Naive-adjusted, scale-free |
| Changes or returns | **MAE**, with MC-SS beside it | `compute_mae`, `mc_skill_score` | MC-SS alone rewards inflated forecasts ([why](../api/persistence.md#mc-ss-is-not-a-proper-score)) |
| Direction (up/down) | **Directional Accuracy** | `compute_direction_accuracy` | + PT test for significance |
| Quantiles | **Pinball Loss** | `compute_pinball_loss` | Proper scoring rule |
| Intervals | **Coverage + Interval Score** | `compute_quantile_coverage`, `compute_interval_score` | Both calibration and precision |
| Direction probabilities | **Brier Score** | `compute_direction_brier` | Scores the probability, not only the sign |

### Code Examples

```python
import numpy as np
from temporalcv.metrics import compute_mase, compute_naive_error, compute_pinball_loss
from temporalcv.persistence import compute_direction_accuracy
from temporalcv.statistical_tests import pt_test

# A persistent series whose changes are partly predictable
rng = np.random.default_rng(0)
changes = np.zeros(300)
for t in range(1, 300):
    changes[t] = 0.5 * changes[t - 1] + rng.normal()
y = np.cumsum(changes)

# Fit the one coefficient on the first 200 points, forecast the last 100 one step ahead
phi = (changes[:199] @ changes[1:200]) / (changes[:199] @ changes[:199])
y_train, y_test = y[:200], y[200:]
last_known = y[199:299]                    # y[t-1] for each test point
predicted_change = phi * changes[199:299]  # uses changes up to t-1 only
predictions = last_known + predicted_change

# For persistent series (prices, rates): scale by the naive error of the training data
score = compute_mase(predictions=predictions, actuals=y_test, naive_mae=compute_naive_error(y_train))
print(f"MASE: {score:.3f}")  # < 1 is better than naive

# For direction prediction: compare changes, not levels
actual_change = y_test - last_known
da = compute_direction_accuracy(predictions=predicted_change, actuals=actual_change)
pt_result = pt_test(actuals=actual_change, predictions=predicted_change)
print(f"Directional Accuracy: {da:.1%}")
print(f"PT test p-value: {pt_result.pvalue:.4f}")

# For quantile forecasts
quantile_preds = predictions + 1.645  # the 95% quantile under unit-variance normal errors
loss = compute_pinball_loss(actuals=y_test, quantile_preds=quantile_preds, tau=0.95)
print(f"Pinball loss at 0.95: {loss:.3f}")
```

---

## Part 3: Choosing Your Statistical Test

### Decision Flowchart

```
START: Comparing forecast accuracy?
│
├─ Equal complexity models → Use DM test
│   │
│   └─ Is h > 1 (multi-step)? → Pass the horizon; the Harvey adjustment is on by default
│       result = dm_test(e1, e2, horizon=h, harvey_correction=True)
│
├─ Nested models (Model B = Model A + features)
│   │
│   └─ Use Clark-West test (CW)
│       • DM test is biased for nested models
│       • CW adjusts for "noise estimation" under null
│
├─ Multiple models (>2)
│   │
│   ├─ All pairs → compare_multiple_models (pairwise DM tests, Holm's correction)
│   └─ Many models against one benchmark → reality_check_test or spa_test
│
└─ Conditional accuracy → Use Giacomini-White test
    │
    └─ Tests if the loss difference is predictable from its own past
        • E.g., "Does model A's advantage come and go?"
        • For errors of h-step forecasts, pass horizon=h
```

### Test Selection Table

| Comparison | Test | When to Use |
|------------|------|-------------|
| Model A vs B (equal) | **DM test** (`dm_test`) | Standard pairwise comparison |
| Model A vs B (nested) | **CW test** (`cw_test`) | B = A + extra features |
| Models A, B, C, ... | **Pairwise DM with Holm** (`compare_multiple_models`) | Every pair |
| Many models vs a benchmark | **Reality Check, SPA** (`reality_check_test`, `spa_test`) | Data-snooping control. Needs the `arch` extra |
| Conditional | **GW test** (`gw_test`) | Accuracy varies over time |
| Direction only | **PT test** (`pt_test`) | Sign prediction |

### Code Examples

```python
import numpy as np
from temporalcv.statistical_tests import dm_test, cw_test, pt_test

# Model A is the restricted model; model B adds a feature to it
rng = np.random.default_rng(0)
n = 200
feature = rng.normal(size=n)
y_true = 0.4 * feature + rng.normal(size=n)
predictions_model_a = np.zeros(n)        # restricted: no feature
predictions_model_b = 0.4 * feature      # unrestricted: uses the feature
errors_model_a = y_true - predictions_model_a
errors_model_b = y_true - predictions_model_b

# Standard comparison (non-nested models)
result = dm_test(
    errors_1=errors_model_a,
    errors_2=errors_model_b,
    horizon=1,  # pass the forecast horizon; horizon=5 for 5-step ahead forecasts
    harvey_correction=True,
)
print(f"DM statistic: {result.statistic:.3f}")
print(f"p-value: {result.pvalue:.4f}")

# Nested models (Model B adds features to Model A): errors and predictions of both
result = cw_test(
    errors_unrestricted=errors_model_b,
    errors_restricted=errors_model_a,
    predictions_unrestricted=predictions_model_b,
    predictions_restricted=predictions_model_a,
    horizon=1,
)
print(f"CW statistic: {result.statistic:.3f}")  # negative: the larger model has the lower adjusted loss

# Directional accuracy
result = pt_test(actuals=y_true, predictions=predictions_model_b)
print(f"PT statistic: {result.statistic:.3f}")
```

---

## Part 4: When Gates Return HALT

### HALT Decision Tree

```
Gate returns HALT
│
├─ gate_temporal_boundary → Train/test overlap
│   │
│   └─ FIX: Ensure max(train_time) < min(test_time) - gap
│       • Check your CV split logic
│       • Verify date indexing is correct
│       • Add gap parameter if h-step forecast
│
├─ gate_suspicious_improvement → More than 20% better than persistence
│   │
│   └─ INVESTIGATE: Look for a feature that sees the future
│       • Leave each feature out in turn
│       • Check rolling calculations (need .shift(1), never center=True)
│       • Check that the baseline is y[t-h], not zero
│
├─ gate_synthetic_ar1 → Model beats the best possible error
│   │
│   └─ FIX: The model or its fitting code sees the future
│
└─ predictive_signal_test → The model has signal
    │
    └─ EXPECTED of a model that works
        • It is not a verdict of leakage
        • No signal (a WARN from to_gate()) is the result to worry about
```

### HALT Response Protocol

```python
from temporalcv import run_gates
from temporalcv.gates import gate_suspicious_improvement, gate_temporal_boundary

report = run_gates([
    gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),  # y: the series
    gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=1),
])

if report.status == "HALT":
    for failure in report.failures:
        print(f"{failure.name}: {failure.message}. {failure.recommendation}")
    raise ValueError(report.summary())
elif report.status == "WARN":
    # Go on, but verify on other data
    print(report.summary())
```

### Common HALT Causes and Fixes

| Gate | Common Cause | Fix |
|------|--------------|-----|
| `gate_temporal_boundary` | `horizon` not set in the splitter | `WalkForwardCV(horizon=h)` |
| `gate_suspicious_improvement` | `.rolling(center=True)`, or a baseline of zeros | Shift before rolling; use persistence |

---

## Part 5: Complete Decision Workflow

```
1. PREPARE DATA
   │
   └─ Run gates early → Fix any HALT issues

2. CHOOSE CV METHOD
   │
   ├─ Small data? → WalkForwardCV (expanding)
   ├─ Regime changes? → WalkForwardCV(window_type="sliding")
   └─ Financial? → PurgedKFold (with embargo)

3. CHOOSE METRIC
   │
   ├─ Persistent series? → MASE (vs naive)
   ├─ Direction matters? → Directional Accuracy
   └─ Standard? → MAE/RMSE

4. EVALUATE
   │
   └─ Run CV → Get fold-wise scores

5. COMPARE MODELS
   │
   ├─ Two equal models? → DM test
   ├─ Nested models? → CW test
   └─ Many models? → compare_multiple_models, or spa_test against a benchmark

6. DEPLOY
   │
   └─ Monitor for regime changes → Consider adaptive retraining
```

## Quick Reference Card

```{list-table} Algorithm Selection Summary
:header-rows: 1

* - Decision
  - Default Choice
  - Alternative When
* - CV Method
  - `WalkForwardCV`
  - `PurgedKFold` for finance
* - Separation
  - `horizon = forecast horizon`
  - Add `extra_gap` when a feature or the target reaches further
* - Primary Metric
  - MASE
  - Directional Accuracy for sign prediction
* - Statistical Test
  - DM test + Harvey
  - CW test for nested models
* - On HALT
  - Stop, investigate, fix
  - Never proceed with HALT
```

## Next Steps

- **[Why Time Series Is Different](why_time_series_is_different.md)**: Conceptual foundation
- **[Common Pitfalls](common_pitfalls.md)**: Avoid these 8 mistakes
- **[API Reference](../api/cv.md)**: Full class documentation
