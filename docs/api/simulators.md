# Simulators

Generic AR/ARMA time-series path generators for testing, benchmarking, and
building downstream test DGPs.

## Overview

These are mechanism-level simulators only: no treatment effects and no causal
structure (causal known-theta DGPs are a consumer concern, e.g. `dml_ts`).

**Knowledge Tier**: [T1] — standard ARMA generation by recursion + burn-in
(Hamilton 1994; Box & Jenkins 1970).

## Conventions

- Coefficients use the **recursion convention**
  (`y_t = ar[0]*y_{t-1} + ... + e_t + ma[0]*e_{t-1} + ...`) — NOT the
  statsmodels lag-polynomial convention.
- Innovations are Gaussian `N(0, sigma^2)`.
- Paths start from zero initial conditions; a burn-in prefix
  (default `max(100, 10 * (p + q))`) is discarded, so returned paths are
  approximately stationary draws. Near a unit root they are not: see
  [The zero start](#the-zero-start).
- Output is **always** a 2-D `(n_paths, n)` matrix — index `[0]` for a single
  series.
- Non-stationary AR coefficients raise `ValueError` (fail-loud); MA
  coefficients are never stationarity-checked (MA is stationary for any
  finite coefficients).

## Functions

### `simulate_arma`

```python
from temporalcv.simulators import simulate_arma

paths = simulate_arma(
    ar=[0.5],          # phi coefficients
    ma=[0.3],          # theta coefficients
    n=500,             # observations per path
    n_paths=10,        # independent paths
    sigma=1.0,         # innovation std
    rng=42,            # Generator | int seed | None
)
paths.shape  # (10, 500)
```

### `simulate_ar`

Convenience wrapper with no MA part:

```python
from temporalcv.simulators import simulate_ar

path = simulate_ar([0.9], n=1000, rng=42)[0]   # single AR(1) series
panel = simulate_ar([0.6, -0.2], n=300, n_paths=50, rng=7)  # AR(2) panel
```

## The zero start

The recursion starts from zero, so the variance of a path grows towards its stationary value,
and the burn-in removes only part of that growth. The default burn-in does not depend on the
coefficients. For an AR(1) with coefficient `phi` and a burn-in of `b`, the first returned point
has variance `sigma**2 * (1 - phi**(2 * (b + 1))) / (1 - phi**2)`, against
`sigma**2 / (1 - phi**2)` at stationarity. With `sigma = 1` and the default burn-in of 100:

| `phi` | Stationary variance | First returned point | Share | Burn-in for a 99% share |
|-------|--------------------:|---------------------:|------:|------------------------:|
| 0.9 | 5.26 | 5.26 | 100.00% | 21 |
| 0.99 | 50.25 | 43.65 | 86.87% | 229 |
| 0.999 | 500.25 | 91.54 | 18.30% | 2,301 |
| 0.9999 | 5,000.25 | 100.00 | 2.00% | 23,024 |

A simulation of 200,000 paths at 0.9999 gives 99.5 (standard error 0.3). For a persistent
process, pass a burn-in long enough for the share you need:

```python
import numpy as np
from temporalcv.simulators import simulate_ar

phi = 0.99
burn_in = int(np.ceil(np.log(0.01) / (2 * np.log(phi)) - 1))  # 229: a 99% share
path = simulate_ar([phi], n=500, burn_in=burn_in, rng=42)[0]
```

## Relationship to `validators.generate_ar*_series`

`temporalcv.validators.generate_ar1_series` / `generate_ar2_series` (the
theoretical-bounds test helpers) delegate to `simulate_ar` with a
persistence-aware burn-in, pinned by equality tests
(`tests/test_simulators.py::TestDelegationPins`). Two other modules still
carry local AR(1) recursions for their own purposes
(`gates.gate_synthetic_ar1`, `benchmarks.create_synthetic_dataset`);
consolidating those is future work, not a current claim.
