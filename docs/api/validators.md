# Validators

Validation against theoretical statistical limits, plus hard numeric guards
for impossible arithmetic.

## Overview

The validators subpackage hosts two distinct vocabularies:

1. **Theoretical bounds** (gate-returning): detect "impossibly good" results
   that indicate leakage — the right response is *investigate*, so these
   return `GateResult` (PASS/WARN/HALT, or SKIP when the bounds cannot be
   computed; the WARN/HALT thresholds are [T3] empirical heuristics).
2. **Numeric output guards** (hard raises): police arithmetically impossible
   statistical outputs — if one fires, the upstream computation is wrong, so
   these raise `ValueError` immediately.

This is also distinct from the conformance suite's `check_*` functions
(`AssertionError`, dev-facing seam contracts).

**Knowledge Tier**: [T1] — AR(p) forecast-error bounds (Hamilton 1994, Ch. 4);
elementary properties of standard errors, covariance matrices, confidence
intervals, and coverage rates.

## Theoretical bounds (gate-returning)

### `check_against_ar1_bounds`

```python
from temporalcv import GateStatus
from temporalcv.validators import check_against_ar1_bounds

result = check_against_ar1_bounds(model_mse=0.5, phi=0.9, sigma_sq=1.0)
if result.status == GateStatus.HALT:
    print("Model beats the theoretical minimum — investigate for leakage")
```

The minimum one-step MSE of an AR(1) is its innovation variance, `sigma_sq`. The result is read from
the ratio of `model_mse` to the minimum for horizon `h`:

| Ratio | Status | With the defaults |
|-------|--------|-------------------|
| below `1 / tolerance` | HALT | below 66.7% of the minimum |
| from there to `1 / warn_tolerance` | WARN | 66.7% to 80% |
| `1 / warn_tolerance` and above | PASS | 80% and above |

A measured MSE is an average over the test set, so the ratio of the best possible forecast varies
around 1 with a standard deviation of about `sqrt(2 / n)` for `n` one-step forecasts: 0.10 for 200,
0.20 for 50. The thresholds do not know `n`. Simulated with the exact conditional mean of an AR(1)
with coefficient 0.9 (2,000 runs each):

| Forecasts | Parameters | WARN | HALT |
|-----------|------------|------|------|
| 200 | true | 1.7% | 0.1% |
| 200 | estimated on 500 rows | 3.1% | 0.0% |
| 100 | estimated on 500 rows | 7.6% | 0.9% |
| 50 | estimated on 500 rows | 12.4% | 3.4% |

A HALT on a short test set is therefore weak evidence of leakage.

```{versionchanged} 2.5.0
WARN means below the minimum by a margin. Through 2.4.1 it meant below 1.2 times the minimum, so the
exact conditional mean, whose ratio is about 1, drew a WARN in 97.0% of the runs of 200 forecasts.
`warn_tolerance` is new; `warn_tolerance=1/1.2` gives the band of 2.4.1.
```

Also exported: `theoretical_ar1_mse_bound`, `theoretical_ar1_mae_bound`,
`theoretical_ar2_mse_bound`, and the synthetic-series helpers
`generate_ar1_series` / `generate_ar2_series` (which delegate to
[`simulate_ar`](simulators.md)).

## Numeric output guards (hard `ValueError` raises)

Validate-and-return guards for the arithmetic boundary of an inference
pipeline. Each returns the normalized (`np.asarray`-ed) input on success, so
it composes as a pass-through. All reject empty input (an empty statistic at
an inference boundary is an upstream bug, not a vacuous pass).

### `finite_se`

```python
from temporalcv.validators import finite_se

se = finite_se(se)                      # passes: finite and > 0
finite_se(-0.1, name="theta_se")        # raises ValueError
```

### `psd`

```python
from temporalcv.validators import psd

cov = psd(cov)                          # symmetric PSD within tol
psd([[1.0, 2.0], [2.0, 1.0]])           # raises: indefinite
```

### `ci_ordered`

```python
from temporalcv.validators import ci_ordered

lo, hi = ci_ordered(lower=lo, upper=hi)             # elementwise lower <= upper
ci_ordered(lower=-np.inf, upper=1.96)               # one-sided intervals are fine
ci_ordered(lower=2.0, upper=1.0)                    # raises: inverted bounds
```

### `coverage_in_unit`

```python
from temporalcv.validators import coverage_in_unit

cov_rate = coverage_in_unit(0.95)       # in [0, 1] inclusive
coverage_in_unit(1.05)                  # raises
```
