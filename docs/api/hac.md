# HAC

Heteroskedasticity and Autocorrelation Consistent (Newey-West) covariance
estimation: kernel weights, automatic bandwidth, a matrix-accepting long-run
covariance core, and mean / regression-sandwich standard errors with
optional AR(1) prewhitening.

## Overview

Ported and modernized from `dml_ts/dml/hac.py` (v2.0): functions plus a
frozen `HACResult` — no stateful estimator class. Golden-parity with dml_ts
is pinned for every upstream path that was correct; the deliberate
fail-loud deviations are documented in the module docstring.

**Knowledge Tier**: [T1] — Newey & West (1987, 1994); Andrews (1991);
Andrews & Monahan (1992).

## Semantics (read this first)

`HACResult.se` is the standard error **of the mean / coefficient** — final
and directly usable. `HACResult.variance` is `se**2`;
`HACResult.long_run_variance` is `Omega = variance * n` (mean-mode only).
**Never divide `se` or `variance` by n again** — conflating `Omega` with
`Omega/n` understates standard errors by `sqrt(n)` (exactly the bug this
explicit split exists to prevent).

## Functions

### `newey_west_se`

```python
from temporalcv import newey_west_se

# SE of the mean of an influence-score series (psi):
result = newey_west_se(psi, bandwidth="auto", kernel="bartlett")
result.se          # final HAC standard error of mean(psi)
result.bandwidth   # bandwidth actually used

# AR(1) prewhitening (Andrews & Monahan 1992, scalar form):
result = newey_west_se(psi, bandwidth=3, prewhiten=True)
result.ar_coef     # fitted AR(1) coefficient
```

### `newey_west_covariance`

```python
from temporalcv import newey_west_covariance

result = newey_west_covariance(residuals, X, bandwidth="auto")
result.covariance  # (k, k) sandwich covariance
result.se          # sqrt of the leading diagonal element
```

Fails loud on rank-deficient designs (no silent pseudo-inverse) and on a
negative variance on the diagonal, which every kernel here gives only through
rounding.

### `long_run_covariance`

The matrix-accepting, panel-ready core:

```python
from temporalcv import long_run_covariance

omega = long_run_covariance(scores, bandwidth=6)   # (n, k) -> (k, k)
```

Returns `Omega` (NOT divided by n). Always 2-D, including `(1, 1)` for a
single series. Every kernel gives a positive semi-definite `Omega` in exact
arithmetic, so up to floating-point round-off. Bartlett and Parzen weigh the
lags up to the bandwidth; at a bandwidth above 0, QS weighs every lag `j` of
the sample with `QS(j / (bandwidth + 1))`, as R's
`sandwich::kernHAC(bw = bandwidth + 1)` does up to its last weight above
`1e-7` (R leaves out the weights after it). At bandwidth 0 every kernel weighs
no lag, and `Omega` is `Γ_0`. Through 2.5.0 the QS sum stopped at the
bandwidth, which is not of positive type, and its estimate could be negative.

### `optimal_bandwidth`

```python
from temporalcv import optimal_bandwidth

optimal_bandwidth(residuals)                      # floor(T^(1/3)) heuristic
optimal_bandwidth(residuals, method="andrews")    # AR(1) plug-in, Andrews 1991
```

`floor(T^(1/3))` is a common heuristic at the Bartlett-optimal growth rate
(ported from dml_ts). Newey and West (1994, eq. 2.2) use `4·(T/100)^(2/9)`
as the pilot lag of their data-driven bandwidth, not as a bandwidth;
`compute_hac_variance` uses it directly as its lag count. The Andrews
plug-in uses the kernel-correct constants (`alpha(1)` for Bartlett —
dml_ts applied `alpha(2)` to all kernels, so Andrews+Bartlett bandwidths
deliberately differ from dml_ts).

### Kernels

`bartlett_kernel`, `parzen_kernel`, `quadratic_spectral_kernel` —
`(lag, bandwidth) -> float` weights.

## Relationship to `compute_hac_variance`

`temporalcv.compute_hac_variance` is deprecated since 2.5.0 and will be removed in
3.0.0; calling it raises a `FutureWarning`. Its replacement is
`long_run_covariance(d, bandwidth=m)[0, 0] / len(d)`.

`dm_test` has its own variance since 2.6.0: the autocovariances up to lag `h − 1`, each
with weight one and divisor `n`, as in R's `forecast::dm.test`. When that sum is not
positive, `dm_test` warns and uses Bartlett weights `1 − k/h` for that call.
`compute_dm_influence` divides its scores by the same variance, and since 2.6.0 so does
`cw_test` by default ([#175](https://github.com/brandon-behring/temporalcv/issues/175)). Its
`variance_method="clark_west"` is Newey and West with the bandwidth `1.5h` of Clark and West
(2007) read as a whole number of lags, `L = min(⌊1.5h⌋, n − 1)`, weighted `1 − j/(L + 1)`:
`long_run_covariance(d, bandwidth=L)[0, 0] / n` at `h > 1`. [The comparison
table](statistical_tests.md) gives the difference between `compute_hac_variance` and
`long_run_covariance` on one series.
