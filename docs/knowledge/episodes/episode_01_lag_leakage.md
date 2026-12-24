# Episode 01: Lag Feature Leakage

**Category**: Bug Category 2 (Future Data in Lags)
**Discovered**: myga-forecasting-v3, 2024-Q2
**Impact**: Overstated model skill by ~25%

---

## The Bug

Rolling statistics (mean, std, EMA) were computed on the full time series before the train/test split.

```python
# BUGGY CODE
df['rolling_mean'] = df['price'].rolling(10).mean()
df['rolling_std'] = df['price'].rolling(10).std()

# Split AFTER computing features
train = df[:split_point]
test = df[split_point:]
```

**Problem**: The rolling mean at time `t` averages `t-9` through `t`. The value at `t` is the one being forecast, so the feature contains part of the answer.

---

## How It Was Discovered

Suspiciously good results triggered investigation:
- Model beat persistence by 28% (threshold: 20%)
- Improvement held across all horizons (unusual)
- Model beat a shuffled target

The first sign is the evidence: 28% over persistence is more than honest lags explain.
`gate_suspicious_improvement()` HALTs on it. Beating a shuffled target is not evidence of a bug, because
every model with signal does.

---

## Root Cause Analysis

The bug is subtle because a trailing window looks causal: it never reaches past `t`.

1. The row for time `t` is used to forecast the value at `t`
2. `rolling(10)` at `t` includes that value, with weight 1/10
3. The same holds in training, so the model learns to use it

Earlier test values in the window are not the problem. When the forecast for `t` is made, `t-1` is known.

**The fix**: End the window one step earlier:

```python
# CORRECT CODE
df['rolling_mean'] = df['price'].shift(1).rolling(10).mean()
df['rolling_std'] = df['price'].shift(1).rolling(10).std()
```

For a forecast `h` steps ahead, shift by `h`.

---

## Why predictive_signal_test Does Not Settle It

The test shuffles the target, refits, and compares. Honest lags predict the real target better than a
shuffled one, and so do leaked values: both have signal. The test shows that there is signal; the
comparison with persistence, and leaving the features out one at a time, show whether it is
plausible. (`gate_signal_verification`, deprecated since 2.6.0, runs the same test and HALTs on
both.)

---

## Prevention Checklist

- [ ] Shift every rolling and lagged feature by at least the horizon
- [ ] Verify features don't use information from test indices
- [ ] Compare every model with persistence: `gate_suspicious_improvement()`
- [ ] Document all feature computation in the pipeline

---

## Test Case

A related leak, a centred window, is large enough for the gate to see. A trailing window that contains
`y[t]` can pass it: [`examples/16_failure_rolling_stats.py`](../../../examples/16_failure_rolling_stats.py)
shows one that does.

```python
def test_centred_mean_is_implausible():
    """The improvement gate HALTs on a centred mean, and not on honest lags."""
    rng = np.random.default_rng(0)
    series = np.zeros(400)
    for t in range(1, 400):
        series[t] = 0.95 * series[t - 1] + rng.standard_normal()
    y, lags = series[2:], np.column_stack([series[1:-1], series[:-2]])
    centred = np.convolve(series, np.ones(5) / 5, mode="same")[2:]

    def improvement_gate(X):
        model_errors, naive_errors = [], []
        for train, test in WalkForwardCV(n_splits=5, horizon=1, test_size=40).split(X):
            predicted = Ridge().fit(X[train], y[train]).predict(X[test])
            model_errors.extend(np.abs(y[test] - predicted))
            naive_errors.extend(np.abs(y[test] - lags[test, 0]))
        return gate_suspicious_improvement(
            model_metric=np.mean(model_errors), baseline_metric=np.mean(naive_errors), actuals=y
        )

    assert improvement_gate(lags).status == GateStatus.PASS
    assert improvement_gate(np.column_stack([lags, centred])).status == GateStatus.HALT
```

---

## Related

- [Leakage Audit Trail](../leakage_audit_trail.md) - Full category list
- [Episode 02: Boundary Violations](episode_02_boundary_violations.md) - Similar temporal issue
- SPECIFICATION.md Section 1.2 - Shuffled target threshold
