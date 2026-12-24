# Quickstart Guide

Get started with temporalcv in 5 minutes. The steps share one dataset: run them in order, and the
page is a complete workflow.

---

## Installation

```bash
pip install temporalcv
```

---

## Step 1: Create Sample Data

The task: at the end of period `t-1`, forecast `y[t]`. The **persistence** forecast is the last
value seen, `y[t-1]`. Any model has to beat it.

```python
import numpy as np
from sklearn.linear_model import Ridge

# AR(1) series with high persistence
rng = np.random.default_rng(0)
series = np.zeros(400)
for t in range(1, 400):
    series[t] = 0.95 * series[t - 1] + rng.standard_normal()

# Target, and two lags that are known when the forecast is made
y = series[2:]
X = np.column_stack([series[1:-1], series[:-2]])  # y[t-1], y[t-2]
persistence = X[:, 0]
```

---

## Step 2: Does the Model Carry Signal?

```python
from temporalcv.gates import predictive_signal_test

model = Ridge(alpha=1.0)

# Does the model predict better than it does when the target is shuffled?
signal = predictive_signal_test(model, X, y, random_state=0)
print(signal.to_gate())
# [PASS] predictive_signal: Signal present (p=0.0099 < α=0.05)
```

**Signal is the expected answer here.** It means that the model learned something, and that you
should know where the signal comes from. It is not a verdict of leakage: useful lags and leaked
future values both have signal. No signal (`signal.has_signal` is `False`, and `to_gate()` WARNs)
means that the model found nothing, so check the features.

Leave `n_shuffles` at its default of 100. The smallest p-value is `1 / (n_shuffles + 1)`, so with
fewer than 20 shuffles the test can never find signal at `alpha=0.05`.

---

## Step 3: Walk-Forward Cross-Validation

**Use temporal CV that respects time ordering:**

```python
from temporalcv import WalkForwardCV

cv = WalkForwardCV(
    n_splits=10,
    window_type="sliding",
    window_size=150,  # 150 observations per training window
    horizon=1,        # Gap between training and test: 1-step forecasts
    test_size=20,     # 20 test periods per split
)

actuals, predictions, baseline = [], [], []
for train, test in cv.split(X):
    model.fit(X[train], y[train])
    actuals.extend(y[test])
    predictions.extend(model.predict(X[test]))
    baseline.extend(persistence[test])

actuals, predictions, baseline = map(np.array, (actuals, predictions, baseline))
model_mae = np.mean(np.abs(actuals - predictions))
persistence_mae = np.mean(np.abs(actuals - baseline))
print(f"Model MAE: {model_mae:.3f}, persistence MAE: {persistence_mae:.3f}")
# Model MAE: 0.806, persistence MAE: 0.832
```

---

## Step 4: Is the Result Too Good to Be True?

This is the step that catches a leak. A model that beats persistence by more than 20% on a
persistent series usually sees the future.

```python
from temporalcv import run_gates
from temporalcv.gates import gate_suspicious_improvement, gate_temporal_boundary

report = run_gates([
    gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),
    gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=1),
])
if report.status == "HALT":
    raise ValueError(report.summary())
print(report.status)
# PASS
```

The [leakage tutorial](tutorials/leakage_detection.md) runs the same two steps on features with a
leak in them.

---

## Step 5: Is the Model Better Than Persistence?

```python
from temporalcv import dm_test

# Diebold-Mariano test on the paired out-of-sample errors
dm = dm_test(
    errors_1=actuals - predictions,
    errors_2=actuals - baseline,
    h=1,  # 1-step forecast
    loss="absolute",
)
print(f"DM statistic: {dm.statistic:.2f}, p-value: {dm.pvalue:.2f}")
# DM statistic: -1.27, p-value: 0.21
```

The p-value is large: these data do not show that the model beats persistence. On a persistent
series that is a common and honest result.

---

## Step 6: Uncertainty Quantification

**Add prediction intervals that adapt as the truth arrives:**

```python
from temporalcv import AdaptiveConformalPredictor

# Fit on the first part, calibrate on the second, test on the third
train_end, cal_end = 200, 300
model.fit(X[:train_end], y[:train_end])
test_preds = model.predict(X[cal_end:])

conformal = AdaptiveConformalPredictor(alpha=0.10)  # 90% intervals
conformal.initialize(initial_predictions=model.predict(X[train_end:cal_end]), initial_actuals=y[train_end:cal_end])

covered = []
for forecast, actual in zip(test_preds, y[cal_end:]):
    lower, upper = conformal.predict_interval(forecast)
    covered.append(lower <= actual <= upper)
    conformal.update(prediction=forecast, actual=actual)
print(f"Coverage on {len(covered)} test periods: {np.mean(covered):.0%}")
# Coverage on 98 test periods: 91%
```

`SplitConformalPredictor` is the simpler choice when the errors are exchangeable. It warns when you
calibrate it, because time-series errors often are not.

---

## Step 7: High-Persistence Metrics

**Standard MAE misleads for sticky series. Use move-conditional metrics:**

```python
from temporalcv.persistence import compute_move_conditional_metrics, compute_move_threshold

# The threshold comes from TRAINING changes only
threshold = compute_move_threshold(np.diff(y[:train_end]), percentile=70)

# MC-SS works on CHANGES from the last known value, not on levels
last_known = persistence[cal_end:]
mc = compute_move_conditional_metrics(
    predictions=test_preds - last_known,
    actuals=y[cal_end:] - last_known,
    threshold=threshold,
)
print(f"MC-SS (skill score): {mc.skill_score:.3f}")
# MC-SS (skill score): 0.035
```

A score near zero says the same as step 5: on the periods when the series moved, the model did
about as well as persistence.

---

## Where to Import From

The top level holds what a first pipeline needs: the splitters and walk-forward evaluation, the
gates and the signal test, the tests DM, CW, GW and PT, conformal prediction, and the HAC entry
points. Every other name comes from its module, one level down:

```python
from temporalcv import WalkForwardCV, dm_test, run_gates  # the top level
from temporalcv.metrics import compute_mae, compute_mase  # a module
```

Until 3.0.0 a name that the top level gave in 2.5.0, such as `compute_mae`, still comes from it,
with a `FutureWarning` that names the module to import it from. A name that was only ever in its
module, such as `temporalcv.metrics.mase`, comes only from there. The API guides are organised
by module.

---

## Next Steps

- **[Leakage Detection Tutorial](tutorials/leakage_detection.md)** — What each gate can and cannot tell you
- **[Walk-Forward CV Tutorial](tutorials/walk_forward_cv.md)** — Advanced CV configurations
- **[API Reference](api/gates.md)** — Complete function documentation
