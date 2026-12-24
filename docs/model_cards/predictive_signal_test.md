# predictive_signal_test Model Card

**Version**: 1.0.0
**Module**: `temporalcv.gates`
**Type**: Diagnostic test (a finding; `to_gate()` gives PASS or WARN)
**License**: MIT
**Knowledge Tier**: [T1] Permutation test principle; [T2] Shuffled target as a test for signal

---

## Component Details

`predictive_signal_test` tests whether a model has **any predictive signal**. It shuffles the target
vector to break its link to the features, then compares the model's walk-forward MAE on the real
target with its MAE on the shuffled ones. It returns the finding, `has_signal`; `to_gate()` turns it
into a gate that is PASS with signal and WARN without.

**Key Insight**: a model that works beats a shuffled target, so signal is the expected answer for a
useful model. Honest lags and leaked future values both have signal. The test asks where the signal
comes from; it does not say.

Until 2.5.0 this card described `gate_signal_verification`, which runs the same test with the same
arguments and reports signal as HALT. The gate is deprecated since 2.6.0 and is removed in 3.0.0
(ADR 0003, decision 6); `predictive_signal_test(...).to_gate(on_signal="halt")` returns it.

---

## Intended Use

### Primary Use Cases

- Confirm that a model learned something before comparing it with other models
- Open the question of where the signal comes from, to be answered by the other gates
- Permutation p-value for a report (use `method="permutation"`, `strict=True`)

### Out-of-Scope Uses

- **A verdict of leakage**: use `gate_suspicious_improvement` against persistence, and inspect the features
- **A stop condition in a pipeline**: every model that works has signal
- **Detecting overfitting**: Use held-out test set instead
- **Feature importance**: Use SHAP or permutation importance
- **Model comparison**: Use DM test instead
- **Non-temporal leakage**: e.g., target encoding in cross-sectional data

### Target Users

- ML engineers deploying time-series forecasting pipelines
- Researchers requiring rigorous validation
- **Prerequisites**: Understanding of permutation tests and temporal validation

---

## Parameters

| Parameter | Type | Default | Description | Tier |
|-----------|------|---------|-------------|------|
| `model` | SupportsFitPredict | required | sklearn-compatible model | - |
| `X` | ArrayLike | required | Feature matrix (n_samples, n_features) | - |
| `y` | ArrayLike | required | Target vector (n_samples,) | - |
| `method` | str | "permutation" | "permutation" or "effect_size" | [T1/T3] |
| `n_shuffles` | int | auto | Number of shuffles (see below) | [T1] |
| `alpha` | float | 0.05 | Significance level (permutation method) | [T3] |
| `threshold` | float | 0.05 | Improvement ratio above which there is signal (effect_size method) | [T3] |
| `permutation` | str | "block" | "iid" or "block" | [T1] |
| `block_length` | int/"auto" | "auto" | Length of the blocks of the block permutation | [T1] |
| `n_cv_splits` | int | 3 | Walk-forward CV splits | [T2] |
| `strict` | bool | False | If True, n_shuffles >= 199 | [T1] |
| `rng` | int, Generator or None | None | Seed: an int or a `numpy.random.Generator` | - |

Every argument after `y` is keyword-only.

### Default n_shuffles by Method

| Method | Default | Justification |
|--------|---------|---------------|
| `"effect_size"` | 5 | Fast heuristic check |
| `"permutation"` | 100 | Rigorous statistical test |
| `"permutation"` + `strict=True` | 199 | p-value resolution of 0.005 |

### Method Selection Guide

| Method | Answers | Speed | Use When |
|--------|---------|-------|----------|
| `"permutation"` | "What's the probability of seeing this by chance?" | Slower | Publication, production |
| `"effect_size"` | "How much better is model than shuffled?" | Fast | Development, quick checks |

---

## Assumptions

| Assumption | Required For | Violation Consequence | Validation Method |
|------------|--------------|----------------------|-------------------|
| Features relate to the target | Shuffling breaks the relation | No signal to find | Domain knowledge |
| No NaN or infinite values | Valid computation | `ValueError` raised | Validated at entry |
| Model can be cloned | Fresh fit per shuffle | State leakage | Uses `sklearn.base.clone()` |
| `X.shape[0] == len(y)` | Paired data | `ValueError` raised | Validated at entry |

---

## Performance Characteristics

### Time Complexity

- **O(n_shuffles × n_cv_splits × model_fit_time)**
- Dominant factor is model training
- Example: 100 shuffles × 3 CV splits = 300 model fits

### Space Complexity

- O(n) for data copies during permutation
- Models are cloned, not modified in place

### Sample Size Requirements

| Context | Minimum | Recommended | Justification |
|---------|---------|-------------|---------------|
| Permutation test (p < 0.05) | n_shuffles >= 20 | n_shuffles >= 100 | Min p-value = 1/(n+1) |
| Effect size mode | n_shuffles >= 3 | n_shuffles >= 5 | Variance reduction |
| Data samples | 30+ | 100+ | CV fold requirements |

---

## Output Interpretation

### The Finding

| `has_signal` | `to_gate()` | Meaning | Action |
|--------------|-------------|---------|--------|
| `True` | **PASS** | The model beats the shuffled target: it has signal | Find out where the signal comes from |
| `False` | **WARN** | The model does not beat the shuffled target: no detectable signal | Check the features and the horizon |

`to_gate(on_signal="halt")` gives the gate of `gate_signal_verification`: HALT with signal, PASS
without.

### Details Dictionary

```python
result.details = {
    "mae_real": 0.123,            # Model MAE on the real target
    "mae_shuffled_avg": 0.145,    # Mean MAE on the shuffled targets
    "mae_shuffled_all": [...],    # MAE of each shuffled run
    "improvement_ratio": 0.15,    # 1 - mae_real / mae_shuffled_avg
    "pvalue": 0.03,               # (permutation method only)
    "n_shuffles": 100,            # Shuffles requested
    "n_shuffles_effective": 100,  # Shuffles performed (at least 199 when strict)
    ...
}
```

---

## Limitations and Caveats

### Known Limitations

1. **Computationally expensive**: n_shuffles × n_cv_splits model fits required
2. **Cannot tell honest signal from leakage**: both have signal
3. **Block permutation heuristics**: Block size n^(1/3), rounded, is a rule of thumb
4. **IID permutation**: its p-value assumes exchangeable observations, and a persistent series is not exchangeable

### When NOT to Use

- Data is already known to have temporal structure destroyed
- Model training is extremely expensive (consider effect_size mode)
- You want to know whether the features leak: the answer is the same either way

### Common Misconfigurations

| Mistake | Problem | Fix |
|---------|---------|-----|
| Using `permutation="iid"` on persistent series | The p-value assumes exchangeable observations | Use `permutation="block"` (default) |
| `n_shuffles=10` for permutation test | Min p-value = 0.09, can't detect at α=0.05 | Use `n_shuffles >= 100` (or `method="effect_size"` for fast checks) |
| Raising on signal (`to_gate(on_signal="halt")` in a report) | Stops every model that works | Use `to_gate()`; stop on `gate_suspicious_improvement` and `gate_temporal_boundary` |
| Using effect_size for publication | Not statistically rigorous | Use `method="permutation", strict=True` |

---

## Examples

### Quick Check During Development

```python
from temporalcv.gates import predictive_signal_test

result = predictive_signal_test(
    model, X, y,
    method="effect_size",  # Fast heuristic
)
print(f"Signal: {result.has_signal}")
print(f"Improvement: {result.improvement_ratio:.1%}")
```

### Rigorous Testing for Publication

```python
result = predictive_signal_test(
    model, X, y,
    method="permutation",  # Statistical rigor
    strict=True,           # n_shuffles >= 199
    rng=42,       # Reproducibility
)
print(f"p-value: {result.pvalue:.4f}")
if result.has_signal:
    print("The model has signal: check that the result is plausible")
```

### In Validation Pipeline

```python
from temporalcv import run_gates
from temporalcv.gates import (
    gate_suspicious_improvement,
    gate_temporal_boundary,
    predictive_signal_test,
)

# 1. Is there signal? Signal is a PASS, no signal a WARN
signal = predictive_signal_test(model, X, y)

# 2. Is the result plausible, and the gap long enough? Stop on these
report = run_gates([
    signal.to_gate(),
    gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),
    gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=1),
])
if report.status == "HALT":
    raise ValueError(report.summary())
```

---

## References

### [T1] Academic Sources

- Kunsch, H.R. (1989). The Jackknife and the Bootstrap for General Stationary Observations. *Annals of Statistics*, 17(3), 1217-1241.
- Politis, D.N. & Romano, J.P. (1994). The Stationary Bootstrap. *JASA*, 89(428), 1303-1313.
- Phipson, B. & Smyth, G.K. (2010). Permutation P-values Should Never Be Zero. *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39.

### [T2] Empirical Sources

- External-first validation ordering validated in myga-forecasting-v2
- Block permutation default validated across multiple time-series domains

### [T3] Heuristics

- `alpha=0.05`: Conventional significance level
- `threshold=0.05`: Conservative improvement threshold
- `block_length=n^(1/3)`: the order of the block bootstrap's length (Kunsch 1989), with the constant 1

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | 2025-Q1 | Two-mode API (permutation + effect_size) |
| 0.4.0 | 2024-12 | Added `strict` mode for publication |
| 0.3.0 | 2024-11 | Block permutation default |
| 0.2.0 | 2024-10 | Initial permutation test implementation |

---

## See Also

- `gate_signal_verification`: The same test as a gate that HALTs on signal; deprecated since 2.6.0
- `gate_synthetic_ar1`: Test against theoretical AR(1) bounds
- `gate_suspicious_improvement`: Check for implausible improvement ratios
- `WalkForwardCV`: The CV strategy used internally
- `gate_temporal_boundary`: Verify gap enforcement
