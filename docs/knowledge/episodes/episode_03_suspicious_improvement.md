# Episode 03: Suspicious Improvement Threshold

**Category**: Bug Categories 1-5 (Multiple)
**Origin**: Empirical observation across 10+ projects
**Impact**: Prevents deployment of leaky models

---

## The Pattern

Across multiple forecasting projects, a consistent pattern emerged:

| Improvement over Persistence | Outcome |
|------------------------------|---------|
| < 10% | Usually legitimate |
| 10-20% | Often legitimate, verify carefully |
| > 20% | Almost always a bug |

The 20% threshold became the "too good to be true" heuristic.

---

## Why 20%?

### Theoretical Justification

For high-persistence series (ACF(1) > 0.9):
- Persistence (predict no change) is a strong baseline
- The theoretical optimal forecast is `φ × y_{t-1}` where φ ≈ 0.95
- That forecast improves on persistence by `1 - sqrt((1 + φ) / 2)`: 1.3% at φ = 0.95 and
  2.5% at φ = 0.9

Beating persistence by >20% means either:
1. Persistence is not the right baseline (rare for financial data)
2. There's information leakage (common)

### Empirical Evidence

From myga-forecasting postmortems:

| Project | Claimed Improvement | Bug? | Root Cause |
|---------|---------------------|------|------------|
| v1-beta | 35% | Yes | MIDAS architecture mismatch |
| v1-final | 18% | No | Legitimate (verified externally) |
| v2-beta | 45% | Yes | Regime threshold from full series |
| v2-final | 12% | No | After bug fix |
| v3-beta | 28% | Yes | Rolling features on full series |
| v3-final | 9% | No | After bug fix |

Every case of >20% improvement was a bug.

---

## The Gate

```python
from temporalcv import gate_suspicious_improvement

result = gate_suspicious_improvement(
    model_metric=0.042,
    baseline_metric=0.055,
    threshold=0.20,      # HALT if > 20%
    warn_threshold=0.10  # WARN if 10-20%
)

# improvement = (0.055 - 0.042) / 0.055 = 23.6%
print(result.status)   # GateStatus.HALT
print(result.message)  # "Model 23.6% better than baseline (max: 20%)"
```

This is the fixed rule, which assumes a series close to a random walk. From 2.6.0 a call without
the series gives a `FutureWarning`; pass `actuals=y`, as shown below, and it will be required in
3.0.0.

---

## Calibrating the Threshold

The 20% threshold is [T3] (assumption needing justification). You may need to adjust for your domain:

### When to Lower (Stricter)
- Very high persistence (ACF(1) > 0.98)
- Financial/economic data with efficient markets
- Data where persistence is theoretically optimal

### When to Raise (More Lenient)
- Data with strong seasonal patterns
- Situations where external information genuinely helps

### When the Series Has Little Persistence

Do not raise the threshold by hand: pass the series. For a Gaussian AR(1) with coefficient φ,
forecast one step ahead, the best forecast improves on persistence by `1 - sqrt((1 + φ) / 2)` in
MAE and in RMSE, which is 13% at φ = 0.5 and 29% at φ = 0, so the fixed 20% HALTs a correct model
whenever φ is below about 0.28. In MSE the improvement is `(1 - φ) / 2`: 25% at φ = 0.5 and 50% at
φ = 0, above 20% whenever φ is below 0.6. For other series, horizons and error distributions there
is no such formula, and the gate estimates the number from the series.

```python
result = gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y)
```

With `actuals` the gate estimates what a forecast from the series' own past gains over
persistence, and HALTs a model whose error is more than 20% below that forecast's. See the
[API page](../../api/gates.md).

**Always document your justification** in SPECIFICATION.md Amendment History.

---

## False Positive Prevention

The threshold can trigger false positives in legitimate cases:

1. **Seasonal data**: Strong seasonality can legitimately beat persistence
   - Solution: Use seasonal persistence as baseline

2. **Regime changes**: Model captures regime shifts
   - Solution: Check the improvement in each regime (`run_gates_stratified()`)

3. **External features**: Genuinely informative external data
   - Solution: Confirm that each value was published before the forecast was made

---

## The Decision Flowchart

```
Model shows 25% improvement over persistence
    |
    v
[gate_suspicious_improvement] → HALT
    |
    v
Leave each feature out in turn
    |
    ├── One feature carries the gain → Was it known at forecast time? No → BUG
    |
    └── No single culprit → Continue investigation
              |
              v
         Run gate_synthetic_ar1()
              |
              ├── HALT → Beating theoretical bounds → BUG
              |
              └── PASS → May be legitimate
                        |
                        v
                   Verify on held-out data
                        |
                        ├── Replicates → Legitimate improvement!
                        |
                        └── Doesn't replicate → Hidden bug
```

---

## Test Case

```python
def test_suspicious_improvement_detection():
    """Gate should HALT on >20% improvement where persistence is the best forecast."""
    y = np.cumsum(np.random.default_rng(0).standard_normal(500))  # a random walk
    baseline_mae = float(np.mean(np.abs(np.diff(y))))  # persistence, y[t-1]
    model_mae = 0.75 * baseline_mae  # appears to beat persistence by 25%

    result = gate_suspicious_improvement(
        model_metric=model_mae,
        baseline_metric=baseline_mae,
        threshold=0.20,
        actuals=y,  # the HALT limit becomes 20.2%: the own past adds 0.2%
    )

    assert result.status == GateStatus.HALT
    assert "25.0%" in result.message  # 25% improvement
```

---

## Related

- [Leakage Audit Trail](../leakage_audit_trail.md) - Full bug category list
- SPECIFICATION.md Section 1.1 - Threshold values
- [Episode 01: Lag Leakage](episode_01_lag_leakage.md) - Common cause of high improvement
- [Episode 02: Boundary Violations](episode_02_boundary_violations.md) - Another common cause

---

## Key Insight

> "If your time series model beats persistence by more than 20%, you probably have a bug. If it beats persistence by more than 30%, you definitely have a bug."

This heuristic has saved weeks of debugging time by catching leakage early.
