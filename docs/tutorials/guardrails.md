# Guardrails: The HALT/WARN/PASS Framework

How to read temporalcv's validation gates: which HALT means that something is wrong, and which means that the model works.

---

## Philosophy

A gate judges one thing and returns a status. A HALT asks you to explain something before you go on.
A PASS says that the check found nothing; it is not clearance to deploy.

---

## The Gate Decision Tree

```{mermaid}
graph TD
    A[Walk-forward errors of the model and of persistence] --> B[predictive_signal_test]
    B -->|no signal| C[No detectable signal: check features and horizon]
    B -->|signal| D[Signal: is it plausible?]
    D --> E[gate_suspicious_improvement]
    D --> F[gate_temporal_boundary]
    E -->|HALT| G[Look for a feature that sees the future]
    F -->|HALT| H[Set the horizon parameter]
    E -->|PASS or WARN| I[Test against persistence: dm_test]
    F -->|PASS| I
```

---

## Gate Reference

### `predictive_signal_test` — Is There Signal?

**What it tests**: Whether the model predicts better than it does on shuffled targets.

**How it works**:
1. Compute the walk-forward MAE on the real target
2. Shuffle the target in blocks and compute it again, 100 times by default
3. The p-value is the share of shuffled runs that do as well

```python
from temporalcv.gates import predictive_signal_test

result = predictive_signal_test(model, X, y, random_state=0)

print(f"Signal: {result.has_signal}")
print(f"p-value: {result.pvalue:.4f}")
```

**Interpretation**:

| `has_signal` | p-value | `to_gate()` | Meaning |
|--------------|---------|-------------|---------|
| `True` | < 0.05 | PASS | The model has signal: expected of a model that works. Check that it is plausible |
| `False` | >= 0.05 | WARN | No detectable signal: check the features and the horizon |

Useful lags and leaked future values both have signal, so this test cannot tell them apart.
`gate_signal_verification`, which reported signal as HALT, is deprecated since 2.6.0 and is removed in
3.0.0: `predictive_signal_test(...).to_gate(on_signal="halt")` returns its gate.

---

### `gate_temporal_boundary` — Gap Enforcement

**What it tests**: Whether train/test splits have sufficient separation for h-step forecasting.

**The rule**: For h-step ahead forecasting, you need `gap >= h`.

```python
from temporalcv.gates import gate_temporal_boundary

result = gate_temporal_boundary(
    train_end_idx=99,
    test_start_idx=100,
    horizon=5,  # 5-step ahead forecast
)

if result.status == "HALT":
    print(f"Gap too small: {result.details['actual_gap']} < {result.details['required_gap']}")
```

**Interpretation**:

| Status | Meaning | Action |
|--------|---------|--------|
| HALT | Gap < horizon | Set `horizon` parameter in CV |
| PASS | Gap >= horizon | Continue |

---

### `gate_suspicious_improvement` — Reality Check

**What it tests**: Whether model improvement over baseline is unrealistically large.

**The heuristic**: >20% improvement on first attempt is suspicious.

```python
from temporalcv.gates import gate_suspicious_improvement

result = gate_suspicious_improvement(
    model_metric=model_mae,
    baseline_metric=persistence_mae,
    threshold=0.20,  # HALT when the error is 20% below that of the series' own past
    actuals=y,       # the series, from which that forecast is estimated
)
```

**Interpretation**:

| Improvement | Status | Meaning |
|-------------|--------|---------|
| Up to 10% | PASS | Plausible |
| 10-20% | WARN | Verify on other data |
| More than 20% | HALT | On a persistent series, usually leakage or a bug |

The limits are rules of thumb; set `threshold` and `warn_threshold` for your domain. The baseline must
be the real persistence forecast, `y[t-h]`.

---

## Running Gates in Sequence

Put in the report the signal test as a gate, under which signal is a pass, and the gates whose HALT
means that something is wrong:

```python
from temporalcv import run_gates
from temporalcv.gates import (
    gate_suspicious_improvement,
    gate_temporal_boundary,
    predictive_signal_test,
)

# 1. Is there signal? No signal is a WARN
signal = predictive_signal_test(model, X, y, random_state=0)

# 2. Is the result plausible, and the gap long enough?
report = run_gates([
    signal.to_gate(),
    gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),
    gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=1),
])
if report.status == "HALT":
    raise ValueError(report.summary())
elif report.status == "WARN":
    print(f"CAUTION: {report.summary()}")
```

A report of skipped gates, or of none, has the status `SKIP`: nothing was checked.

---

## When to Run Gates

| Phase | Gates to Run | Why |
|-------|--------------|-----|
| **Initial exploration** | `predictive_signal_test` | Did the model learn anything? |
| **Before CV** | `gate_temporal_boundary` | Verify the gap |
| **After CV** | `gate_suspicious_improvement` | Is the result plausible? |

---

## Gate False Positives

Gates can occasionally produce false signals. Here's how to diagnose:

### `signal_verification` HALTs on features you trust

This is not a false positive: the gate found the signal that the features carry. More shuffles make the
p-value smaller, not more informative about leakage. Check the improvement over persistence instead.

### `suspicious_improvement` False WARN

**Symptoms**: Gate WARNs but improvement is legitimate.

**Possible causes**:
- Weak baseline (not using best available)
- Domain where large improvements are common

**Resolution**:
1. Verify baseline is reasonable (persistence for time series)
2. Check literature for typical improvements in your domain
3. Document justification if proceeding

---

## See Also

- [Algorithm Decision Tree](../guide/algorithm_decision_tree.md) — Complete workflow
- [Common Pitfalls](../guide/common_pitfalls.md) — What gates catch
- [Failure Cases](failure_cases.md) — Examples of caught leakage
- [Example 16-20](examples_index.md#failure-cases) — Failure case studies
