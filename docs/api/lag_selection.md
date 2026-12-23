# Lag Selection

Lag order selection for AR models, and a cross-validation gap derived from it.

## Overview

| Function | What it does |
|----------|--------------|
| `select_lag_pacf(series, max_lag=None, alpha=0.05)` | The last lag of the run of significant partial autocorrelations that starts at lag 1; 0 if lag 1 is not significant |
| `select_lag_aic(series, max_lag=None)` | Fits AR(p) for p = 0, 1, ..., `max_lag` and keeps the lowest finite AIC |
| `select_lag_bic(series, max_lag=None)` | The same with BIC, which penalises extra lags more |
| `auto_select_lag(series, method="bic", max_lag=None, alpha=0.05)` | Returns only the selected lag |
| `suggest_cv_gap(series, horizon=1, method="bic")` | `max(horizon, selected lag)` |

The first three return a `LagSelectionResult` with the fields `optimal_lag` (int), `criterion_values`
(a dict from lag to score), `method` and `all_lags_tested`. All three raise `ValueError` on a series
that is constant to numerical precision, and AIC and BIC also raise when no candidate lag has a finite
score or `max_lag` is negative.

Every method can return 0. For AIC and BIC, lag 0 is the intercept-only model, fitted on the same
`n - max_lag` rows as the other candidates, so its score is comparable with theirs. On Gaussian white
noise BIC returns 0 for about 95% of series of 100 observations and 98% of series of 300; AIC, which
penalises a lag less, for about 70%. `auto_select_lag` and `suggest_cv_gap` raise `ValueError` for a
`method` other than `"aic"`, `"bic"` or `"pacf"`.

When `max_lag` is `None`, it is `min(10·log10(n), n/4)`.

```{versionchanged} 2.5.0
AIC and BIC search from lag 0. Before, they searched from lag 1, so white noise was given a lag of at
least 1 and `suggest_cv_gap` could exceed the horizon on a series with no memory.
```

## Usage

```python
import numpy as np
from temporalcv.lag_selection import select_lag_aic, select_lag_bic, select_lag_pacf

rng = np.random.default_rng(42)
series = np.zeros(300)
for t in range(2, 300):
    series[t] = 0.5 * series[t - 1] + 0.3 * series[t - 2] + rng.standard_normal()

result = select_lag_aic(series, max_lag=20)
print(f"AIC lag: {result.optimal_lag}")

result = select_lag_pacf(series, alpha=0.05)
print(f"PACF lag: {result.optimal_lag}")

result = select_lag_bic(series, max_lag=20)
print(f"BIC lag: {result.optimal_lag}")
```

## Method Comparison

| Method | Pros | Cons |
|--------|------|------|
| **PACF** | Fast, no model fitting | Requires a significance level |
| **AIC** | Balances fit and complexity | Can overfit |
| **BIC** | More parsimonious | May underfit |

## Complete Example: AIC vs BIC Comparison

```python
import numpy as np
from temporalcv.lag_selection import select_lag_aic, select_lag_bic

# An AR(3) process
rng = np.random.default_rng(42)
n = 500
y = np.zeros(n)
for t in range(3, n):
    y[t] = 0.5 * y[t - 1] + 0.2 * y[t - 2] + 0.1 * y[t - 3] + rng.standard_normal()

aic_result = select_lag_aic(y, max_lag=10)
bic_result = select_lag_bic(y, max_lag=10)

print("True lag order: 3")
print(f"AIC selected: {aic_result.optimal_lag}")
print(f"BIC selected: {bic_result.optimal_lag}")

print("\nCriterion values by lag:")
print("Lag | AIC      | BIC")
print("----|----------|----------")
for lag in range(0, 6):
    aic_val = aic_result.criterion_values.get(lag, float("nan"))
    bic_val = bic_result.criterion_values.get(lag, float("nan"))
    marker = " *" if lag == aic_result.optimal_lag else ""
    print(f"{lag:3d} | {aic_val:8.2f} | {bic_val:8.2f}{marker}")
```

## Using the Lag for the CV Gap

`WalkForwardCV` leaves `horizon + extra_gap` rows between training and test. `suggest_cv_gap`
returns the gap to aim for, so the forecast horizon goes in `horizon` and the rest in `extra_gap`.
A series that is given lag 0 gets `gap = horizon`, and `extra_gap` is then 0:

```python
import numpy as np
from temporalcv import WalkForwardCV
from temporalcv.lag_selection import suggest_cv_gap

rng = np.random.default_rng(42)
y = np.zeros(300)
for t in range(2, 300):
    y[t] = 0.5 * y[t - 1] + 0.3 * y[t - 2] + rng.standard_normal()

horizon = 1
gap = suggest_cv_gap(y, horizon=horizon, method="bic")

cv = WalkForwardCV(n_splits=5, horizon=horizon, extra_gap=gap - horizon, test_size=20)
print(f"Suggested gap {gap}: horizon={horizon}, extra_gap={gap - horizon}")
```

## Applications

1. **AR order selection**: the lag order for forecasting.
2. **Gap parameter**: the gap in walk-forward CV.
3. **Memory analysis**: how persistent the series is.

## See Also

- [Walk-Forward CV](cv.md): the gap in practice
- [Stationarity Tests](stationarity.md): test before selecting a lag

## References

- Box, Jenkins & Reinsel (2015). Time Series Analysis, 5th ed.
- Schwarz (1978). "Estimating the Dimension of a Model." Annals of Statistics.
