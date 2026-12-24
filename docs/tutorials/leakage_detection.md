# Tutorial: Leakage Detection with Validation Gates

Data leakage makes a model look better than it will ever be in use. This tutorial plants one leak,
and shows which checks find it and which cannot.

---

## The Problem

Three common leaks in time-series work:

- **Features that see the future.** A centred rolling mean at time `t` averages values after `t`.
- **Thresholds and scalers fitted on the full series.** The training folds then know the test period.
- **No gap for a forecast several steps ahead.** The last training targets are not yet known when
  the first test forecast is made.

The blocks on this page share one dataset. Run them in order.

```python
import numpy as np
from sklearn.linear_model import Ridge

# A persistent series. The task: forecast y[t] at the end of period t-1
rng = np.random.default_rng(0)
series = np.zeros(400)
for t in range(1, 400):
    series[t] = 0.95 * series[t - 1] + rng.standard_normal()
y = series[2:]
persistence = series[1:-1]  # y[t-1], the naive forecast

# Honest features: two lags, known when the forecast is made
X_lags = np.column_stack([series[1:-1], series[:-2]])

# The same, plus a centred moving average: it averages y[t-2] ... y[t+2]
centred = np.convolve(series, np.ones(5) / 5, mode="same")[2:]
X_leaky = np.column_stack([X_lags, centred])
```

---

## Gate 1: Predictive Signal (Shuffled Target)

```python
from temporalcv.gates import predictive_signal_test

signal_lags = predictive_signal_test(Ridge(), X_lags, y, random_state=0)
signal_leaky = predictive_signal_test(Ridge(), X_leaky, y, random_state=0)
print("lags: ", signal_lags.to_gate())
print("leaky:", signal_leaky.to_gate())
```

```text
lags:  [PASS] predictive_signal: Signal present (p=0.0099 < α=0.05)
leaky: [PASS] predictive_signal: Signal present (p=0.0099 < α=0.05)
```

### How It Works

1. Compute the model's walk-forward MAE on the real target.
2. Shuffle the target in blocks, which breaks its link to the features, and compute the MAE again.
   Repeat 100 times.
3. The p-value is the share of shuffled runs that do as well as the real one. The model has signal
   if it is below `alpha`.

### What It Tells You

| `has_signal` | `to_gate()` | Meaning | Next |
|--------------|-------------|---------|------|
| `True` | `PASS` | The model has signal. Expected of a model that works | Find out where the signal comes from: Gates 2 to 4 |
| `False` | `WARN` | No detectable signal | Check the features and the horizon |

The test finds signal in the honest lags and in the leak alike, so **signal is not evidence of
leakage**. `gate_signal_verification`, deprecated since 2.6.0, reports it as HALT, and a pipeline
that stops on that stops every model that works.

Keep at least 20 shuffles at `alpha=0.05` (the default is 100). The smallest p-value is
`1 / (n_shuffles + 1)`, so with fewer the test can never find signal; it warns when that is so.

---

## Gate 2: Suspicious Improvement

This is the check that separates the two feature sets. On a persistent series the naive forecast is
hard to beat, so a large improvement over it needs an explanation.

```python
from temporalcv import WalkForwardCV
from temporalcv.gates import gate_suspicious_improvement


def walk_forward_mae(X):
    """Out-of-sample MAE of the model and of persistence, on the same rows."""
    model_errors, naive_errors = [], []
    for train, test in WalkForwardCV(n_splits=5, horizon=1, test_size=40).split(X):
        predicted = Ridge().fit(X[train], y[train]).predict(X[test])
        model_errors.extend(np.abs(y[test] - predicted))
        naive_errors.extend(np.abs(y[test] - persistence[test]))
    return np.mean(model_errors), np.mean(naive_errors)


model_lags, naive_lags = walk_forward_mae(X_lags)
model_leaky, naive_leaky = walk_forward_mae(X_leaky)
# actuals=y lets the gate estimate what the series' own past predicts
improvement_lags = gate_suspicious_improvement(
    model_metric=model_lags, baseline_metric=naive_lags, actuals=y
)
improvement_leaky = gate_suspicious_improvement(
    model_metric=model_leaky, baseline_metric=naive_leaky, actuals=y
)
print("lags: ", improvement_lags)
print("leaky:", improvement_leaky)
```

```text
lags:  [PASS] suspicious_improvement: Improvement 1.5% is reasonable (a forecast from the series' own past is expected to be 1.4% better than persistence)
leaky: [HALT] suspicious_improvement: Model 38.1% better than baseline (max: 21.1%; a forecast from the series' own past is expected to be 1.4% better than persistence)
```

The baseline must be the real persistence forecast, `y[t-1]`. A baseline of zeros makes almost any
model look suspicious on a series of levels.

### Why 20%?

The limits (`threshold=0.20` for HALT, `warn_threshold=0.10` for WARN) are rules of thumb, not
statistics. A leak that improves the model by less passes, so a PASS does not show that the features
are clean. Set the limits for your domain.

With `actuals` the limits are counted from what the series' own past predicts, not from zero. The
gate fits an autoregression to `actuals` and HALTs a model whose error is more than 20% below that
forecast's. Here the series is close to a random walk, the own-past forecast is 1.4% better than
persistence, and the HALT level is 21.1%. On a series with little persistence the difference is
large: the best forecast of white noise is 29% better than persistence, and without `actuals` the
gate HALTs it. A call without `actuals` gives a `FutureWarning`; the argument will be required in
3.0.0.

---

## Gate 3: Temporal Boundary

Verify the separation between train and test:

```python
from temporalcv.gates import gate_temporal_boundary

boundary = gate_temporal_boundary(train_end_idx=99, test_start_idx=100, horizon=2)
print(boundary)
```

```text
[HALT] temporal_boundary: Gap 0 < required 2 for h=2
```

### The Rule

The gap is the number of rows left out between the two sets. It must be at least the horizon, plus
any `extra_gap` you ask for:

```
test_start_idx - train_end_idx - 1 >= horizon + extra_gap
```

`WalkForwardCV(horizon=h)` applies this rule for you.

---

## Gate 4: Synthetic AR(1) Bounds

Run the model on generated data whose best possible error is known:

```python
from temporalcv.gates import gate_synthetic_ar1

synthetic = gate_synthetic_ar1(Ridge(), phi=0.95, random_state=42)
print(synthetic)
```

```text
[PASS] synthetic_ar1: Model MAE ratio 1.02 is within bounds
```

For an AR(1) series with Gaussian innovations no 1-step forecast has an expected MAE below `σ * sqrt(2/π) ≈ 0.798 * σ`. A
model far below that bound sees the future. The gate builds its own features, so it tests the model
and its fitting code, **not your features**.

---

## Combining Gates

Put in the report the gates whose HALT means that something is wrong. The signal test can join it
as `to_gate()`, which passes on signal.

```python
from temporalcv import run_gates

report = run_gates([improvement_leaky, boundary, synthetic])
print(report.status)
for failure in report.failures:
    print(f"- {failure.name}: {failure.message}")
```

```text
HALT
- suspicious_improvement: Model 38.1% better than baseline (max: 21.1%; a forecast from the series' own past is expected to be 1.4% better than persistence)
- temporal_boundary: Gap 0 < required 2 for h=2
```

| Report status | When |
|---------------|------|
| `HALT` | Any gate HALTed |
| `WARN` | None HALTed, and at least one WARNed |
| `PASS` | None of those, and at least one PASSed |
| `SKIP` | Every gate was skipped, or the report is empty: nothing was checked |

---

## Finding the Leaky Feature

When the improvement is suspicious, take the features out one at a time, and ask of each one:
**could I have computed this value when the forecast was made?**

```python
names = ["y[t-1]", "y[t-2]", "centred mean"]
for i, name in enumerate(names):
    model_mae, naive_mae = walk_forward_mae(np.delete(X_leaky, i, axis=1))
    print(f"without {name}: {1 - model_mae / naive_mae:+.0%} against persistence")
```

```text
without y[t-1]: +37% against persistence
without y[t-2]: +34% against persistence
without centred mean: +2% against persistence
```

The improvement disappears only when the centred mean goes.

---

## Best Practices

1. **Compare with persistence** on the same test rows before trusting any result.
2. **Let the horizon set the gap**: `WalkForwardCV(horizon=h)`.
3. **Shift before rolling**, and never centre a window.
4. **Fit thresholds and scalers on the training data only.**
5. **Read a PASS as "this check found nothing"**, not as proof that there is no leak.

---

## API Reference

- [`predictive_signal_test`](../api/gates.md#predictive_signal_test)
- [`gate_suspicious_improvement`](../api/gates.md#gate_suspicious_improvement)
- [`gate_temporal_boundary`](../api/gates.md#gate_temporal_boundary)
- [`gate_synthetic_ar1`](../api/gates.md#gate_synthetic_ar1)
- [`run_gates`](../api/gates.md#run_gates)
