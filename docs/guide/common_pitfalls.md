# Common Pitfalls and Best Practices

```{admonition} About This Guide
:class: note

This page documents the most common mistakes when applying machine learning to
time series data. Each pitfall includes:
- **What goes wrong** and why
- **Don't/Do** code examples
- **Which validation gate catches it**
```

## Pitfall #1: Using KFold on Time Series

### The Problem

Standard k-fold cross-validation shuffles data randomly, mixing future observations
into the training set. This creates **temporal leakage**—the model learns patterns
it won't have access to in production.

### Don't

```python
from sklearn.model_selection import KFold, cross_val_score

# WRONG: Shuffles time series data
cv = KFold(n_splits=5, shuffle=True)
scores = cross_val_score(model, X, y, cv=cv)
```

### Do

```python
from temporalcv import WalkForwardCV

# RIGHT: Respects temporal order
cv = WalkForwardCV(n_splits=5, horizon=horizon, extra_gap=0, test_size=20)
scores = cross_val_score(model, X, y, cv=cv)
```

### Gate Detection

No gate sees which splitter you used. Score the model with `WalkForwardCV` as well: a large difference
between the two scores means that KFold was seeing the future.

---

## Pitfall #2: Rolling Features Without Shift

### The Problem

Rolling statistics (mean, std, max) include the current observation by default.
When predicting `y[t]`, using `rolling_mean[t]` includes `y[t]` in the calculation—
this is **look-ahead bias**.

### Don't

```python
# WRONG: rolling_mean[t] includes price[t]
df['rolling_mean'] = df['price'].rolling(5).mean()
df['rolling_std'] = df['price'].rolling(5).std()
```

### Do

```python
# RIGHT: Shift to exclude current observation
df['rolling_mean'] = df['price'].shift(1).rolling(5).mean()
df['rolling_std'] = df['price'].shift(1).rolling(5).std()
```

### Gate Detection

```python
from temporalcv.gates import gate_suspicious_improvement

# Compare with persistence, y[t-1], on the same walk-forward test rows.
# HALT: more than 20% better. A small leak can stay under the limit.
result = gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y)
```

---

## Pitfall #3: Normalizing on Full Dataset

### The Problem

Fitting a scaler on the entire dataset (train + test) leaks test set statistics
into training. The model learns the scale of future data it shouldn't know about.

### Don't

```python
from sklearn.preprocessing import StandardScaler

# WRONG: Scaler sees test data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # Fit on ALL data
X_train, X_test = X_scaled[:split], X_scaled[split:]
```

### Do

```python
from sklearn.preprocessing import StandardScaler

# RIGHT: Fit only on training data
scaler = StandardScaler()
X_train = scaler.fit_transform(X[:split])  # Fit on train only
X_test = scaler.transform(X[split:])       # Transform test with train params
```

### Important: Do This Per Fold

```python
from temporalcv import WalkForwardCV
from sklearn.pipeline import Pipeline

# Use a pipeline to ensure scaler fits per fold
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor())
])

cv = WalkForwardCV(n_splits=5, test_size=20)
scores = cross_val_score(pipeline, X, y, cv=cv)  # Scaler refits each fold
```

---

## Pitfall #4: Computing Thresholds on All Data

### The Problem

Regime indicators (high volatility, bull/bear market, recession) are often defined
using quantiles of the full dataset. This means future extreme values inform
historical regime classifications.

### Don't

```python
# WRONG: Threshold computed from ALL data (including future)
vol_threshold = df['volatility'].quantile(0.90)
df['high_vol'] = df['volatility'] > vol_threshold
```

### Do

```python
# RIGHT: Expanding threshold uses only past data
df['high_vol'] = df['volatility'] > (
    df['volatility'].expanding().quantile(0.90).shift(1)
)
```

### Gate Detection

No gate reads how a threshold was computed. Compute it inside each training fold.

---

## Pitfall #5: Insufficient Gap for Multi-Step Forecasting

### The Problem

When forecasting `h` steps ahead, features at time `t` should only use data through
time `t-h`. Without a gap, features implicitly contain information about the
prediction target.

### Don't

```python
# WRONG: No gap for 5-day forecast
cv = WalkForwardCV(n_splits=5, test_size=20)  # gap defaults to 0

# Features computed at t might use data through t
# But predicting y[t+5] shouldn't see data after t
```

### Do

```python
# RIGHT: Total gap (horizon + extra_gap) matches forecast horizon
cv = WalkForwardCV(n_splits=5, horizon=5, extra_gap=0, test_size=20)  # 5-step ahead

# Or as a fixed sliding window:
cv = WalkForwardCV(
    window_type="sliding",
    window_size=252,
    test_size=5,
    horizon=5,     # Matches h-step ahead forecast
    extra_gap=0,
)
```

### Gate Detection

```python
from temporalcv.gates import gate_temporal_boundary

result = gate_temporal_boundary(
    train_end_idx=train[-1],
    test_start_idx=test[0],
    horizon=5,
)
# Returns HALT if gap is insufficient
```

---

## Pitfall #6: Trusting MAE on High-Persistence Series

### The Problem

For highly autocorrelated series (e.g., stock prices, GDP), a naive "predict last value"
model achieves low MAE. Your sophisticated model may look good but add no value.

### Don't

```python
# WRONG: Raw MAE without baseline comparison
mae = mean_absolute_error(y_test, predictions)
print(f"MAE: {mae:.2f}")  # Looks good, but is it better than naive?
```

### Do

```python
from temporalcv.metrics import compute_mase, compute_naive_error, compute_theils_u

# RIGHT: Compare to naive baseline
naive_mae = compute_naive_error(y_train)  # MAE of "predict the last value", on training data
score = compute_mase(predictions=predictions, actuals=y_test, naive_mae=naive_mae)  # Mean Absolute Scaled Error
u = compute_theils_u(
    predictions=predictions,
    actuals=y_test,
    naive_predictions=y_test_shifted,  # Previous value
)

print(f"MASE: {score:.3f}")  # <1 means better than naive
print(f"Theil's U: {u:.3f}")  # RMSE over the naive RMSE; <1 means better than naive
```

### Statistical Test

```python
from temporalcv.statistical_tests import dm_test

# Is the improvement statistically significant?
result = dm_test(
    errors_1=errors_naive,
    errors_2=errors_model,
    horizon=forecast_horizon
)
print(f"p-value: {result.pvalue:.4f}")
```

---

## Pitfall #7: Using center=True for Rolling Windows

### The Problem

Pandas `rolling(..., center=True)` centers the window, using both past AND future
values. This is useful for smoothing visualizations but creates look-ahead bias
in features.

### Don't

```python
# WRONG: center=True uses future values
df['smooth_price'] = df['price'].rolling(5, center=True).mean()
```

### Do

```python
# RIGHT: Default center=False uses only past values
df['smooth_price'] = df['price'].rolling(5).mean()  # center=False is default

# Explicitly for clarity
df['smooth_price'] = df['price'].rolling(5, center=False).mean()
```

---

## Pitfall #8: GroupBy Transform Including Test Data

### The Problem

When computing group statistics (e.g., sector mean returns), using `.transform()`
on the full DataFrame includes test data in the calculation.

### Don't

```python
# WRONG: Group mean computed on ALL data
df['sector_mean'] = df.groupby('sector')['returns'].transform('mean')

# Then split
train = df[:split]
test = df[split:]  # test sector_mean includes test data!
```

### Do

```python
# RIGHT: Compute group statistics on training data only
train = df[:split]
test = df[split:]

sector_means = train.groupby('sector')['returns'].mean()
train['sector_mean'] = train['sector'].map(sector_means)
test['sector_mean'] = test['sector'].map(sector_means)
```

### For Expanding Windows

```python
# RIGHT: Expanding group mean (uses only past data)
df['sector_mean'] = (
    df.groupby('sector')['returns']
    .transform(lambda x: x.expanding().mean().shift(1))
)
```

---

## Summary: Validation Gate Coverage

| Pitfall | Gate | Status When Violated |
|---------|------|---------------------|
| #1 KFold on time series | None: compare with `WalkForwardCV` | — |
| #2 Rolling without shift | None reliably: example 16 PASSes. Shift before rolling | — |
| #3 Normalizing on full data | None: fit inside each fold | — |
| #4 Thresholds on all data | None: fit inside each fold | — |
| #5 Insufficient gap | `gate_temporal_boundary` | HALT |
| #6 Trusting raw MAE | None: use `compare_to_naive` | — |
| #7 center=True rolling | `gate_suspicious_improvement`, when the leak is large | HALT or WARN |
| #8 GroupBy with test data | None: compute on the training data | — |

`predictive_signal_test` is not in this table. It finds signal whenever the model has some, with or
without a leak.

## Running All Gates

```python
from temporalcv import run_gates
from temporalcv.gates import gate_suspicious_improvement, gate_temporal_boundary

report = run_gates([
    gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),
    gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=1),
])

if report.status == "HALT":
    raise ValueError(report.summary())
elif report.status == "WARN":
    print(report.summary())
```

## Next Steps

- **[Why Time Series Is Different](why_time_series_is_different.md)**: Conceptual foundation
- **[Algorithm Decision Tree](algorithm_decision_tree.md)**: Choose the right CV and metrics
- **[API: Validation Gates](../api/gates.md)**: Full gate reference documentation
