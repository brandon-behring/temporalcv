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
Andrews & Monahan (1992); Kiefer & Vogelsang (2005); Lazarus, Lewis, Stock &
Watson (2018); Müller (2004).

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
result = newey_west_se(residuals=psi, bandwidth="auto", kernel="bartlett")
result.se          # final HAC standard error of mean(psi)
result.bandwidth   # bandwidth actually used

# AR(1) prewhitening (Andrews & Monahan 1992, scalar form):
result = newey_west_se(residuals=psi, bandwidth=3, prewhiten=True)
result.ar_coef     # fitted AR(1) coefficient
```

### `newey_west_covariance`

```python
from temporalcv.hac import newey_west_covariance

result = newey_west_covariance(residuals=residuals, X=X, bandwidth="auto")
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
from temporalcv.hac import optimal_bandwidth

optimal_bandwidth(residuals)                      # floor(T^(1/3)) heuristic
optimal_bandwidth(residuals, method="andrews")    # AR(1) plug-in, Andrews 1991
optimal_bandwidth(residuals, method="llsw")       # ceil(1.3 T^(1/2)) - 1, for fixed-b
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

## Tests on persistent data (since 2.6.0)

With the automatic bandwidth and normal critical values, a test on persistent data rejects
too often: at a nominal 5%, a test of the mean of an AR(1) series with coefficient 0.6
rejects in 14.7% of samples with 100 rows and 9.5% with 500. Lazarus, Lewis, Stock and Watson
(2018) recommend one of two tests, offered here as options
([#56](https://github.com/brandon-behring/temporalcv/issues/56)); the defaults are unchanged.

### Newey-West with fixed-b critical values

```python
import numpy as np
from temporalcv import newey_west_se

rng = np.random.default_rng(0)
y = rng.standard_normal(200)

result = newey_west_se(residuals=y, bandwidth="llsw")   # ceil(1.3 * sqrt(200)) - 1 = 18 lags
statistic = y.mean() / result.se
critical = result.fixed_b_critical_value()    # 2.221 at b = 19/200; 1.960 would over-reject
reject = abs(statistic) > critical
```

`HACResult.fixed_b_critical_value(alpha=0.05, alternative="two-sided")` reads Table I of
Kiefer and Vogelsang (2005) at `b = (bandwidth + 1) / n_samples`, interpolating linearly
between its points `b = 0.02, 0.04, ..., 1.0` and from the normal value at `b = 0`. The table
is for the Bartlett kernel on the series itself, so other kernels and prewhitened results
raise. `alpha` is one of the table's levels: 0.20, 0.10, 0.05 or 0.02 two-sided, 0.10, 0.05,
0.025 or 0.01 one-sided. `temporalcv.hac.fixed_b_critical_value(b, alpha=, alternative=)`
takes `b` directly. For the same reason `bandwidth="llsw"` raises with another kernel or with
`prewhiten=True`.

### The equal-weighted cosine (EWC) standard error

```python
from temporalcv.hac import ewc_se

result = ewc_se(y)                            # nu = floor(0.4 * 200 ** (2/3)) = 13 cosines
statistic = y.mean() / result.se
p_value = result.p_value(statistic)           # Student's t with 13 degrees of freedom
critical = result.critical_value(alpha=0.05)        # 2.160
```

`ewc_se(residuals, X=None, *, nu="llsw")` averages the squared projections of the scores on
the first `nu` cosines `cos(pi j (t - 1/2) / n)`; with `X` the scores are `residuals * X` and
the result holds the sandwich covariance, as `newey_west_covariance` does. Its t-statistic has
Student's t distribution with `nu` degrees of freedom, exactly for an i.i.d. Gaussian series.
`EWCResult` holds `se`, `variance`, `long_run_variance` (mean mode) or `covariance`
(regression mode), `nu` and `n_samples`. The covariance has rank at most `nu`: for a joint
Wald statistic `W` of `q` restrictions, `W * (nu - q + 1) / (nu * q)` has the F(q, nu - q + 1)
distribution in the limit (Hotelling's T-squared), which needs `nu >= q`.

Both limits assume stationary scores and, in a regression, regressors whose sample moments
settle; a deterministic trend among the regressors changes them.

### How much they help

A test at a nominal 5% of the mean of an AR(1) series, 10,000 series per cell
(`docs/audits/evidence_2.6.0/har/har_size.py`):

| AR(1) coefficient | Rows | Default, normal | `"llsw"`, fixed-b | EWC, t(ν) |
|---|---|---|---|---|
| 0.6 | 100 | 0.1473 | 0.0811 | 0.0605 |
| 0.6 | 500 | 0.0951 | 0.0599 | 0.0546 |
| 0.6 | 1,000 | 0.0788 | 0.0543 | 0.0513 |
| 0.9 | 500 | 0.2712 | 0.1043 | 0.1131 |
| 0.9 | 1,000 | 0.2247 | 0.0881 | 0.0970 |

The rules were designed for persistence up to an AR(1) coefficient of 0.7; beyond it both
tests still over-reject, by less. On the regression design of the paper's Table 1 (T = 200),
both reproduce the published rejection rates within 1.64 standard errors.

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
