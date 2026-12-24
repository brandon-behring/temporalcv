# API Reference: Validation Gates

Checks that return HALT, WARN, PASS or SKIP, and a report that combines them.

---

## When to Use

| Question | Gate |
|----------|------|
| Does the model carry signal at all? | `predictive_signal_test`: `has_signal`, and `to_gate()` for a report |
| Is the result too good to be true? | `gate_suspicious_improvement`, against persistence |
| Is the gap long enough for the horizon? | `gate_temporal_boundary` |
| Does the model beat a bound that no model can beat? | `gate_synthetic_ar1` |

### Common Mistakes

- **Using `n_shuffles=10`** for permutation testing
  - The smallest p-value is 1/11 ≈ 0.09, so the gate can never HALT at `alpha=0.05`; it warns
  - Use at least 20 at `alpha=0.05` and at least 100 at `alpha=0.01`

- **Stopping a pipeline on signal**
  - A model that works has signal: `predictive_signal_test(...).to_gate(on_signal="halt")`, like
    the deprecated `gate_signal_verification`, HALTs on every model that works
  - Use the finding to ask where the signal comes from; stop on the other gates
  - To put the signal test in a report, use `predictive_signal_test(...).to_gate()`: there, signal
    is PASS

- **Reading PASS as clearance to deploy**
  - A PASS says that one check found nothing

- **Passing NaN or infinite values**
  - Every gate raises `ValueError` and names the input

**See Also**: [Guardrails Tutorial](../tutorials/guardrails.md), [Example 16-20](../tutorials/examples_index.md#failure-cases)

---

## Enums

### `GateStatus`

Validation gate status enumeration.

| Value | Meaning |
|-------|---------|
| `HALT` | Needs an explanation before going on |
| `WARN` | Caution - continue but verify |
| `PASS` | The check found nothing. Not clearance to deploy |
| `SKIP` | Insufficient data to run gate |

Each member equals its name, so `result.status == "HALT"` and `result.status == GateStatus.HALT` are
the same test.

---

## Data Classes

### `GateResult`

Result from a validation gate.

```python
@dataclass
class GateResult:
    name: str                          # Gate identifier
    status: GateStatus                 # HALT, WARN, PASS, or SKIP
    message: str                       # Human-readable description
    metric_value: Optional[float]      # Primary metric for this gate
    threshold: Optional[float]         # Threshold used for decision
    details: dict[str, Any]            # Additional metrics and diagnostics
    recommendation: str                # What to do if not PASS
```

**String representation**: `[STATUS] name: message`

---

### `ValidationReport`

Complete validation report across all gates.

```python
@dataclass
class ValidationReport:
    gates: List[GateResult]
```

**Properties**:

| Property | Type | Description |
|----------|------|-------------|
| `status` | `str` | "HALT" if any gate HALTed, else "WARN" if any WARNed, else "PASS" if any PASSed, else "SKIP": every gate was skipped, or there was none |
| `failures` | `List[GateResult]` | Gates that HALTed |
| `warnings` | `List[GateResult]` | Gates that WARNed |

**Methods**:

- `summary() -> str`: Human-readable report summary

---

## Gate Functions

### `predictive_signal_test`

**Does the model have signal?** The test compares the model's walk-forward MAE with the MAE it gets
when the target is shuffled, and returns a `SignalTestResult`: `has_signal` is the finding, and
`to_gate()` turns it into a gate for a report, under which signal is a pass. Added in 2.5.0.

- **Signal**: expected of a model that works, and *not* evidence of leakage by itself. Check that
  the result is plausible with `gate_suspicious_improvement` against persistence.
- **No signal**: check the features and the horizon.

Every fit is made on a fresh copy of `model` (`sklearn.base.clone`, or `copy.deepcopy` for an object
without `get_params`): the object you pass is not fitted. Through 2.4.1 a model that `clone` refused
was fitted in place, 33 times for 10 shuffles.

```python
def predictive_signal_test(
    model: SupportsFitPredict,
    X: ArrayLike,
    y: ArrayLike,
    *,
    n_shuffles: Optional[int] = None,
    threshold: float = 0.05,
    n_cv_splits: int = 3,
    permutation: Literal["iid", "block"] = "block",
    block_length: Union[int, Literal["auto"]] = "auto",
    rng: np.random.Generator | int | None = None,
    method: Literal["effect_size", "permutation"] = "permutation",
    alpha: float = 0.05,
    strict: bool = False,
    bootstrap_ci: bool = False,
    n_bootstrap: int = 100,
    bootstrap_alpha: float = 0.05,
    bootstrap_block_length: Union[int, Literal["auto"]] = "auto",
) -> SignalTestResult
```

**Parameters** (everything after `y` is keyword-only):

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `SupportsFitPredict` | required | Model with `fit(X, y)` and `predict(X)` methods |
| `X` | `ArrayLike` | required | Feature matrix (n_samples, n_features) |
| `y` | `ArrayLike` | required | Target vector (n_samples,) |
| `n_shuffles` | `int` | `None` | Number of shuffles. Defaults to 100 for permutation mode, 5 for effect_size mode |
| `threshold` | `float` | `0.05` | Improvement ratio above which the model has signal (effect_size mode only) |
| `n_cv_splits` | `int` | `3` | Number of CV splits for evaluation |
| `permutation` | `str` | `"block"` | Shuffle type: "iid" (random) or "block" (preserves autocorrelation) |
| `block_length` | `int\|"auto"` | `"auto"` | Length of the blocks of the block permutation; `block_size` before 2.6.0 |
| `rng` | `int`, `numpy.random.Generator` or `None` | `None` | Seed of the shuffles and, with `bootstrap_ci`, of the bootstrap: an int seeds each afresh, a Generator is drawn from by both in turn; `random_state` before 2.6.0 |
| `method` | `str` | `"permutation"` | Decision method: "permutation" (p-value) or "effect_size" (improvement ratio) |
| `alpha` | `float` | `0.05` | Significance level for permutation mode (signal if p < alpha) |
| `strict` | `bool` | `False` | In permutation mode, use at least 199 shuffles (smallest p-value 0.005) |
| `bootstrap_ci` | `bool` | `False` | Enable block bootstrap confidence intervals |
| `n_bootstrap` | `int` | `100` | Number of bootstrap replications |
| `bootstrap_alpha` | `float` | `0.05` | Significance level for CI (0.05 = 95% CI) |
| `bootstrap_block_length` | `int\|"auto"\|"politis_white"` | `"auto"` | Block length for MBB; "auto" is floor(n^(1/3)), "politis_white" estimates it from the errors |

**Methods**:

| Method | Statistic | Signal when |
|--------|-----------|-------------|
| `"permutation"` | p-value | `pvalue < alpha` |
| `"effect_size"` | improvement ratio | `improvement_ratio > threshold` |

**Important**: For permutation mode, keep `n_shuffles >= 100`, the default. The smallest achievable
p-value is 1/(n_shuffles+1), so below 20 shuffles at `alpha=0.05` the test can never find signal,
and it warns.

**`SignalTestResult`**:

| Field | Meaning |
|-------|---------|
| `has_signal` | `pvalue < alpha` in permutation mode, `improvement_ratio > threshold` in effect-size mode |
| `pvalue` | `(1 + k) / (1 + n_shuffles)`, with `k` the shuffles on which the model did at least as well |
| `improvement_ratio` | `1 - mae_model / mae_shuffled` |
| `mae_model`, `mae_shuffled` | Walk-forward MAE on the target, and its mean over the shuffled targets |
| `method`, `alpha`, `threshold`, `n_shuffles` | The rule and its settings; `n_shuffles` is the number run |
| `details` | Every other quantity, listed below |
| `interpretation` | Property: what the finding means and what to check next |

**`details`**:
- `mae_real`: MAE on real target
- `mae_shuffled_avg`: Mean MAE on shuffled targets
- `mae_shuffled_all`: List of all shuffled MAEs
- `n_shuffles`: Number of shuffles performed
- `improvement_ratio`: 1 - mae_real/mae_shuffled_avg
- `pvalue`: permutation p-value, `(1 + k) / (1 + n_shuffles)`; computed in both modes
- `signal_detected`: `has_signal`
- `interpretation`: what the finding means and what to check next

**Additional fields when `bootstrap_ci=True`**:
- `ci_lower`: Lower bound of confidence interval for MAE
- `ci_upper`: Upper bound of confidence interval for MAE
- `ci_alpha`: Significance level used (e.g., 0.05)
- `bootstrap_std`: Bootstrap standard error
- `n_bootstrap`: Number of bootstrap samples
- `bootstrap_block_length`: Block length used

**`to_gate(on_signal="pass")`**:

| `on_signal` | Gate name | Model has signal | No signal |
|-------------|-----------|------------------|-----------|
| `"pass"` (default) | `predictive_signal` | PASS | WARN |
| `"halt"` | `signal_verification` | HALT | PASS |

`metric_value` and `threshold` of the gate are the p-value and `alpha` in permutation mode, the
improvement ratio and `threshold` in effect-size mode. Under `"pass"`, no signal is WARN and not
HALT: a test with few shuffles or little data can miss signal that is there, and a model without
signal is of no use but leaks nothing. `"halt"` gives exactly what the deprecated
`gate_signal_verification` returns.

The test cannot tell a model that works from a model that sees the future: both have signal. The
second gate below does that.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from temporalcv import gate_suspicious_improvement, predictive_signal_test, run_gates

rng = np.random.default_rng(3)
series = np.zeros(203)
for t in range(1, 203):
    series[t] = 0.95 * series[t - 1] + rng.standard_normal()

y = series[2:-1]
lags = np.column_stack([series[1:-2], series[:-3]])            # y[t-1], y[t-2]
centred_mean = (series[1:-2] + series[2:-1] + series[3:]) / 3  # holds y[t] itself: a leak
starts = (50, 100, 150)                                        # the three test folds, 50 rows each


def walk_forward_mae(X):
    errors = []
    for start in starts:
        model = LinearRegression().fit(X[:start], y[:start])
        errors.extend(np.abs(y[start : start + 50] - model.predict(X[start : start + 50])))
    return float(np.mean(errors))


persistence_mae = float(np.mean([np.abs(y[s : s + 50] - y[s - 1 : s + 49]).mean() for s in starts]))

for name, X in (("clean", lags), ("leaking", np.column_stack([lags, centred_mean]))):
    signal = predictive_signal_test(LinearRegression(), X, y, n_shuffles=99, rng=0)
    improvement = gate_suspicious_improvement(model_metric=walk_forward_mae(X), baseline_metric=persistence_mae, actuals=y)
    report = run_gates([signal.to_gate(), improvement])
    print(f"{name:8s} has_signal={signal.has_signal}  p={signal.pvalue:.2f}  report={report.status}")
```

```text
clean    has_signal=True  p=0.01  report=PASS
leaking  has_signal=True  p=0.01  report=HALT
```

With `to_gate(on_signal="halt")` in the report, as with the deprecated
`gate_signal_verification`, both reports are HALT.

---

### `gate_signal_verification` (deprecated)

Deprecated since 2.6.0, and removed in 3.0.0 (ADR 0003, decision 6). It warns with
`FutureWarning`; its results do not change.

`predictive_signal_test(model, X, y, ...).to_gate(on_signal="halt")` returns the same gate: HALT
when the model has signal, PASS when it has none, never WARN or SKIP. Pass the arguments after `y`
by keyword. `.to_gate()` returns a gate that passes when the model has signal. A HALT from this gate
is expected of a model that works, which is why it is deprecated: a report that contains it is HALT
for every model that works.

```python
def gate_signal_verification(
    model: SupportsFitPredict,
    X: ArrayLike,
    y: ArrayLike,
    n_shuffles: Optional[int] = None,
    threshold: float = 0.05,
    n_cv_splits: int = 3,
    permutation: Literal["iid", "block"] = "block",
    block_size: Union[int, Literal["auto"]] = "auto",
    random_state: Optional[int] = None,
    *,
    method: Literal["effect_size", "permutation"] = "permutation",
    alpha: float = 0.05,
    strict: bool = False,
    # Bootstrap CI parameters
    bootstrap_ci: bool = False,
    n_bootstrap: int = 100,
    bootstrap_alpha: float = 0.05,
    bootstrap_block_length: Union[int, Literal["auto"]] = "auto",
) -> GateResult
```

---

### `gate_synthetic_ar1`

Test model on synthetic AR(1) where theoretical optimum is known.

```python
def gate_synthetic_ar1(
    model: SupportsFitPredict,
    phi: float = 0.95,
    sigma: float = 1.0,
    n_samples: int = 500,
    n_lags: int = 5,
    tolerance: float = 1.5,
    n_cv_splits: int = 3,
    rng: np.random.Generator | int | None = None,
    *,
    # Bootstrap CI parameters (keyword-only)
    bootstrap_ci: bool = False,
    n_bootstrap: int = 100,
    bootstrap_alpha: float = 0.05,
    bootstrap_block_length: Union[int, Literal["auto"]] = "auto",
) -> GateResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | `SupportsFitPredict` | required | Model to test |
| `phi` | `float` | `0.95` | AR(1) coefficient |
| `sigma` | `float` | `1.0` | Innovation standard deviation |
| `n_samples` | `int` | `500` | Samples to generate |
| `n_lags` | `int` | `5` | Lag features to create |
| `tolerance` | `float` | `1.5` | How much better model can be than theoretical |
| `n_cv_splits` | `int` | `3` | Walk-forward splits for the out-of-sample MAE |
| `rng` | `int`, `numpy.random.Generator` or `None` | `None` | Seed of the series and, with `bootstrap_ci`, of the bootstrap: an int seeds each afresh, a Generator is drawn from by both in turn; `random_state` before 2.6.0 |
| `bootstrap_ci` | `bool` | `False` | Enable block bootstrap confidence intervals |
| `n_bootstrap` | `int` | `100` | Number of bootstrap replications |
| `bootstrap_alpha` | `float` | `0.05` | Significance level for CI (0.05 = 95% CI) |
| `bootstrap_block_length` | `int\|"auto"\|"politis_white"` | `"auto"` | Block length for MBB; "auto" is floor(n^(1/3)), "politis_white" estimates it from the errors |

**Returns**: `GateResult` with status HALT if model beats theoretical by too much

**Details dict when `bootstrap_ci=True`**:
- `ci_lower`: Lower bound of CI for model MAE
- `ci_upper`: Upper bound of CI for model MAE
- `ci_alpha`: Significance level used
- `bootstrap_std`: Bootstrap standard error
- `n_bootstrap`: Number of bootstrap samples
- `bootstrap_block_length`: Block length used

**Theoretical bound**: MAE_optimal = σ × √(2/π) ≈ 0.798 × σ

---

### `gate_suspicious_improvement`

Flag an improvement over persistence that is larger than the series allows.

```python
def gate_suspicious_improvement(
    model_metric: float,
    baseline_metric: float,
    threshold: float = 0.20,
    warn_threshold: float = 0.10,
    metric_name: str = "MAE",
    *,
    actuals: ArrayLike | None = None,
    horizon: int = 1,
    max_lag: int = 10,
) -> GateResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_metric` | `float` | required | Model's error metric (lower = better) |
| `baseline_metric` | `float` | required | Error metric of the persistence forecast `y[t - horizon]` on the same rows |
| `threshold` | `float` | `0.20` | HALT above this (see the two rules below) |
| `warn_threshold` | `float` | `0.10` | WARN above this |
| `metric_name` | `str` | `"MAE"` | Metric name for messages. With `actuals`: `"MAE"`, `"RMSE"` or `"MSE"` |
| `actuals` | `ArrayLike` | `None` | The observed series, consecutive in time, at least `31 * horizon` values. **Pass it**: a call without it gives a `FutureWarning`, and it will be required in 3.0.0 |
| `horizon` | `int` | `1` | Forecast horizon of the persistence baseline; used with `actuals` |
| `max_lag` | `int` | `10` | Largest autoregressive order tried; used with `actuals`. Set it to the season or more for a seasonal series |

**Returns**: `GateResult`; `metric_value` is the improvement `1 - model_metric / baseline_metric`.

**How much improvement is suspicious depends on the series.** On a random walk, persistence is the
best forecast from the series' own past, and a model 20% better deserves a look. On a series with
little persistence a correct model beats persistence by a wide margin. One step ahead, the
conditional mean of a Gaussian AR(1) with coefficient φ improves on persistence by
`1 - sqrt((1 + φ) / 2)` in MAE and RMSE:

| φ | 0.0 | 0.3 | 0.5 | 0.9 | 0.99 |
|---|-----|-----|-----|-----|------|
| Improvement of the best forecast | 29.3% | 19.4% | 13.4% | 2.5% | 0.3% |

**Without `actuals`** the gate compares the improvement with the thresholds directly: HALT above
20%, WARN above 10%. That rule was calibrated on one series with a lag-1 autocorrelation above
0.99. It HALTs the best forecast there is whenever the autocorrelation is below about 0.28, and from
2.6.0 it comes with a `FutureWarning`.

**With `actuals`** the gate fits an autoregression to the series (order by AIC, up to `max_lag`
lags) and takes `expected_improvement`, `E`: one minus the ratio of the metric of its residuals to
the metric of the persistence errors. The model is then measured against that forecast from the
series' own past, and HALTed when its error is more than `threshold` below that forecast's:

```
model_metric < baseline_metric * (1 - E) * (1 - threshold)
```

`details` holds `expected_improvement`, `reference_ratio`, `halt_above` and `warn_above` (the two
levels, as improvements over the baseline), `improvement_beyond_expected`, `ar_order`, `max_lag`,
`lag_autocorrelation`, `autoregression_adequate`, `adequacy_pvalue` and `adequacy_lags`. With
`E = 0` the rule is the one without `actuals`. The result does not depend on the units or the level
of the series.

```python
import warnings

import numpy as np
from temporalcv.gates import gate_suspicious_improvement

y = np.random.default_rng(0).standard_normal(500)   # no persistence at all
predictions = np.zeros(499)                         # the mean: the best forecast there is
model_mae = float(np.mean(np.abs(y[1:] - predictions)))
persistence_mae = float(np.mean(np.abs(y[1:] - y[:-1])))

with warnings.catch_warnings():                     # the call of 2.5.0 warns from 2.6.0
    warnings.simplefilter("ignore", FutureWarning)
    print(gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae).message)
# Model 29.8% better than baseline (max: 20%)
print(gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y).message)
# Improvement 29.8% is reasonable (a forecast from the series' own past is expected to be
# 29.9% better than persistence)
```

**Measured** (4,000 series per case; scripts and outputs in `docs/audits/evidence_2.6.0/gates/`):

| Series and forecast | Without `actuals` (2.5.0) | With `actuals` |
|---|---|---|
| Best forecast of an AR(1), 500 rows, φ = 0, 0.3, 0.5, 0.9 | HALT 100.0%, 37.4%, 0.0%, 0.0% | HALT 0.0% |
| Forecast 0 of independent zeros and ones (10% ones), 500 rows | HALT 100.0% | HALT 0.0% |
| Persistence on a random walk, 5 or 12 steps ahead, 31 rows per step | HALT 0.0% | HALT 0.0% |
| Best forecast of a season of 12 (coefficient 0.8), 400 rows, default `max_lag` | HALT 100.0% | HALT 0.0%, WARN 100.0% |
| The same with `max_lag=12` | HALT 100.0% | HALT 0.0%, WARN 0.0% |
| Best forecast of a weekly series (coefficient 0.8) of 62 rows | HALT 100.0% | HALT 4.8%, WARN 78.8% |
| A forecast with half its weight on the outcome, AR(1) and random walk | HALT 100.0% | HALT 99.7% to 99.9% |
| The same on the season of 12 with `max_lag=12` | HALT 100.0% | HALT 99.3% |

**What the gate checks about its own estimate.**

- *A season longer than `max_lag`.* The autoregression misses the dependence and `E` is too low. The
  gate tests the one-step autoregression for the lags it leaves out (an F test that the lags up to
  `max_lag + 10` add nothing, at the 1% level). When that test rejects, the gate gives WARN where it
  would give HALT, for the best forecast and for a leak alike: it cannot tell them apart until
  `max_lag` reaches the season. A series too short for its season is not always seen, as the weekly
  row of the table shows. For a seasonal series persistence is a weak baseline in any case: consider
  the seasonal naive forecast.
- *MAE.* Least squares estimates the conditional mean, and the forecast with the smallest absolute
  error is the conditional median. For MAE the reference is the better of two forecasts: the fitted
  values plus the median of their residuals, and the median of the series.
- *Long horizons.* Forecast errors `horizon` steps ahead overlap, so `n` rows hold about
  `n / horizon` separate forecast origins. The gate refuses a series shorter than `31 * horizon`.

```{versionadded} 2.6.0
`actuals`, `horizon` and `max_lag`. A call without `actuals` gives the results of 2.5.0 and a
`FutureWarning`.
```

---

### `gate_temporal_boundary`

Verify proper gap between training and test for h-step forecasts.

```python
def gate_temporal_boundary(
    train_end_idx: int,
    test_start_idx: int,
    horizon: int,
    extra_gap: int = 0,
) -> GateResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `train_end_idx` | `int` | required | Last training index (inclusive) |
| `test_start_idx` | `int` | required | First test index |
| `horizon` | `int` | required | Forecast horizon (h) |
| `extra_gap` | `int` | `0` | Additional gap beyond horizon |

**Returns**: `GateResult` with status HALT if boundary violated

**Requirement**: `test_start_idx - train_end_idx - 1 >= horizon + extra_gap`

**Raises**: `ValueError` if one of the four values is not an integer, if `horizon < 1`, or if
`extra_gap < 0`. A test block that starts at or before `train_end_idx` is a HALT.

---

### `gate_theoretical_bounds`

Check whether a model's MAE is below what the series' own past allows.

```python
def gate_theoretical_bounds(
    model_mae: float,
    y_train: ArrayLike,
    tolerance: float | None = None,
    *,
    n_test: int | None = None,
    alpha: float = 0.05,
    max_lag: int = 10,
) -> GateResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model_mae` | `float` | required | Out-of-sample MAE of the model's one-step forecasts. Not negative |
| `y_train` | `ArrayLike` | required | Training series, consecutive in time; at least 30 rows |
| `tolerance` | `float` | `None`, read as `1.1` | A ratio of at least 1: the gate can HALT only below `bound / tolerance`. `float("inf")` switches the HALT off |
| `n_test` | `int` | `None` | Number of forecasts behind `model_mae`. Without it the gate warns, and HALTs too often when the test period is short. Below 30 the gate gives WARN where it would give HALT |
| `alpha` | `float` | `0.05` | One-sided level of the sampling margin. A nominal level |
| `max_lag` | `int` | `10` | The largest autoregressive order tried, capped at one lag per ten rows. Set it to the length of the season or more when the series is seasonal |

**Rule**: HALT when `model_mae < bound / tolerance - z * s * sqrt(1 / (m * tolerance**2) + 1 / n_test)`.

- `bound` is the mean absolute error, on `y_train`, of a forecast from the series' own past: an
  autoregression with its order chosen by AIC. It estimates the expected absolute error of the
  best one-step forecast from the series' own past, whatever the shape of the innovations.
- The forecast with the smallest absolute error is the conditional median, and least squares
  estimates the mean. The bound uses the better of two forecasts: the fitted values plus the
  median of their residuals, and the median of the series.
- `s` is the standard deviation of the absolute errors, `m` their number, and `z` the normal
  quantile of `1 - alpha`. The first term is the sampling error of `bound / tolerance`, and
  `1 / n_test` that of `model_mae`.
- The series is centred and scaled before the fit: the result does not depend on its units or
  its level.

**Returns**:

| Status | When |
|--------|------|
| PASS | `model_mae` is not below the threshold |
| HALT | `model_mae` is below the threshold |
| WARN | `model_mae` is below the threshold, and one of the three checks below fails |
| SKIP | Fewer than 30 rows; or `model_mae` is below `bound / tolerance` while the sampling margin is at least that large, so that no MAE could HALT and the gate cannot tell |

`details` holds `theoretical_mae` (the bound), `threshold`, `margin`, `standard_error`, `ar_order`,
`ar_coefficients`, `max_lag`, the inputs, and the checks: `ar1_assumption_warning`,
`adequacy_pvalue`, `adequacy_lags`, `margin_assumption_warning`, `margin_pvalue` and
`few_forecasts_warning`.

```python
import numpy as np
from temporalcv.gates import gate_theoretical_bounds

rng = np.random.default_rng(0)
y = np.zeros(400)
for t in range(1, 400):
    y[t] = 0.7 * y[t - 1] + rng.standard_normal()
y_train, y_test = y[:300], y[300:]

predictions = 0.7 * y[299:399]                 # the best one-step forecast
model_mae = float(np.mean(np.abs(y_test - predictions)))
result = gate_theoretical_bounds(model_mae=model_mae, y_train=y_train, n_test=len(y_test))
print(result.status.name)                      # PASS
```

**What the bound does not cover.** It is a bound for a one-step forecast from the series' own
past. A correct model that uses another regressor can fall below it and will be HALTed (in 98.6%
of series when the regressor carries most of the variance): do not run this gate on such a model.
Read a HALT as a reason to look, not as proof of leakage.

**Three checks.** When one fails, the gate gives WARN where it would give HALT, and says which.

| Check | How | What fails it |
|-------|-----|---------------|
| The lags describe the series | F test that lags `p + 1` to `min(max_lag + 10, m // 4)` add nothing to the autoregression of order `p`, at the 1% level | A season longer than `max_lag` |
| The absolute errors are independent | Ljung–Box test of the absolute residuals at the same number of lags, at the 1% level | Volatility that clusters: the margin is then too small |
| There are at least 30 forecasts | `n_test >= 30` | A short test period: the margin is a normal approximation |

**Measured rates** (20,000 series per case; "the leak" is a forecast with half its weight on the
outcome; `docs/audits/evidence_2.6.0/gates/theoretical_bounds_oracle.py`):

| Series, training + test rows | Forecast | 2.5.0 HALT | HALT | WARN |
|---|---|---|---|---|
| Gaussian AR(1), 100 + 100 | best | 13.3% to 14.2% | 0.2% to 0.3% | 0.0% |
| Laplace AR(1), 100 + 100 | best | 50.3% to 50.7% | 0.4% to 0.6% | 0.0% |
| Student t(3) AR(1), 2,000 + 2,000 | best | 93.5% to 93.7% | 0.0% | 0.0% |
| AR(2) with coefficients 1.2 and −0.5, 500 + 500 | best | 76.2% | 0.0% | 0.0% |
| Gaussian AR(1), 1,000 + 50 | best | 17.1% | 0.4% | 0.0% |
| AR(1) with exponential innovations, 500 + 500 | best | 65.2% | 0.1% | 0.0% |
| Zeros and ones (37.5% ones), 500 + 500 | best | 10.2% | 0.2% | 0.0% |
| AR(2) with coefficients 1.2 and −0.5, 100 + 100 | leak | 100.0% | 97.4% | 2.4% |
| Season of 12, 150 + 100, default `max_lag` | best | 99.7% | 0.0% | 67.7% |
| Season of 12, 150 + 100, default `max_lag` | leak | 100.0% | 0.0% | 100.0% |
| Season of 12, 150 + 100, `max_lag=12` | best | 99.7% | 0.1% | 0.0% |
| Season of 12, 150 + 100, `max_lag=12` | leak | 100.0% | 97.3% | 2.7% |
| Weekly season, 60 + 60 (6 lags fit) | best | 95.1% | 1.6% | 27.7% |
| Switching standard deviation, 500 + 500 | best | 49.5% | 0.5% | 16.6% |
| Switching standard deviation, 500 + 500 | leak | 99.9% | 0.6% | 97.4% |
| AR(1) with GARCH(1,1) innovations, 500 + 500 | best | 33.1% | 0.1% | 10.5% |
| AR(1) with a level shift in training, 500 + 500 | best | 46.7% | 0.1% | 0.0% |
| AR(1) with a level shift in training, 500 + 500 | leak | 100.0% | 83.0% | 17.0% |

What the table says about the limits:

- **A season longer than `max_lag`** is seen by the first check, and the gate then cannot tell the
  best forecast from a leak: both are WARN. Pass `max_lag`. A series too short for its season (the
  weekly row) is not always seen.
- **Volatility that clusters** is seen by the second check in most series, and a leak is then WARN
  and seldom HALT. The margin has no correction for it.
- **The level `alpha` is nominal.** With `tolerance=1`, so that only the margin separates the best
  forecast from the bound, the gate was not PASS in 2.2% to 4.6% of the Gaussian, Laplace and
  Student t(3) series, against a level of 5%, and in 17.1% of the series with a level shift.
- **A short test period.** Below 30 forecasts a MAE below the threshold is WARN, and with very
  few forecasts the margin is wider than the bound and the gate gives SKIP: with one forecast
  from 1,000 training rows, 53.4% of Gaussian series. With innovations of −1, 0 and 1
  (probabilities 0.45, 0.10 and 0.45) one forecast has an error of exactly 0 in a tenth of the
  series: the best forecast is WARN in 10.2% (2.5.0: HALT in 10.3%), and with 5 forecasts WARN in
  4.3% (2.5.0: HALT in 8.4%) (`theoretical_bounds_short_test.py`).
- **A call without `n_test`** has no margin for the sampling error of `model_mae`. With 1,000
  training rows of Gaussian white noise the best forecast is then HALT in 17.7% of series with 30
  test rows and in 37.3% with 5 (2.5.0: 23.8% and 41.3%); with the innovations of −1, 0 and 1 in
  5.7% and 29.7%, which is more than in 2.5.0 (0.0% and 8.4%), whose Gaussian formula put the
  bound of that series too low. Pass `n_test`.

```{versionchanged} 2.6.0
The threshold has a sampling margin, the bound comes from an autoregression with its order by
AIC and is taken about a median, `max_lag` is new, `tolerance` is a ratio (it was a fraction,
default `0.10`), and a failed check gives WARN where there was HALT. Through 2.5.0 the threshold
was `0.90 * sigma * sqrt(2 / pi)` from an AR(1), whatever the sample sizes: see the 2.5.0 column
above. A negative `model_mae` and a complex `y_train` raise `ValueError`.

A `tolerance` below 1 is still read as the old fraction, with a `FutureWarning` that names the
equal ratio. A `tolerance` of 1 or more could not HALT through 2.5.0 and can now: when one is
passed and the result is HALT or WARN, a `FutureWarning` says so.
```

---

### `gate_residual_diagnostics`

Three tests on a model's residuals: autocorrelation (Ljung–Box), normality (Jarque–Bera) and a
zero mean.

```python
def gate_residual_diagnostics(
    residuals: ArrayLike,
    max_lag: int = 10,
    alpha: float = 0.05,
    halt_on_autocorr: bool = False,
    halt_on_normality: bool = False,
    *,
    halt_on_bias: bool = True,
) -> GateResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `residuals` | `ArrayLike` | required | Actuals minus predictions, consecutive in time |
| `max_lag` | `int` | `10` | Lags of the Ljung–Box test (at least 1); also the largest autoregressive order tried in the test of the mean, capped there at `n // 10`. `0` gives the one-sample t test. Set it to the season or more for seasonal residuals |
| `alpha` | `float` | `0.05` | Level of each of the three tests; `significance` before 2.6.0 |
| `halt_on_autocorr` | `bool` | `False` | HALT on autocorrelation; otherwise WARN |
| `halt_on_normality` | `bool` | `False` | HALT on non-normality; otherwise WARN |
| `halt_on_bias` | `bool` | `True` | HALT on a mean that differs from zero; otherwise WARN |

**Returns**: PASS when no test rejects; HALT when a test rejects whose flag is set; WARN when
only tests without a flag reject, or when the test of the mean is inconclusive; SKIP below 30 rows.
`details["failing_tests"]` names the tests that rejected, `details["inconclusive_tests"]` those that
could not conclude, and `details["tests"]` holds each statistic and p-value (`"pvalue"`; through
2.7.0 also `"p_value"`). The result does not
depend on the units of the residuals.

**The test of the mean allows autocorrelated residuals.** The residuals are regressed on a
constant and their own lags, with the order chosen by AIC, and the test is the t test of the
intercept: the mean of an autoregression is zero exactly when its intercept is. When AIC chooses
no lag, it is the one-sample t test.

**The test of the mean can be inconclusive, and then it cannot HALT.** Two things are checked
first, and the gate gives WARN and says which failed:

- *A unit root is not rejected* (Dickey–Fuller statistic of the fitted autoregression against its
  5% critical value). Residuals that trend or wander have no fixed mean: `np.arange(50.0) - 24.5`
  has a sample mean of exactly zero and an intercept of exactly 1.
- *The fit leaves lags out* (an F test that the lags up to `max_lag + 10` add nothing, at the 1%
  level). This is how a season longer than `max_lag` shows.

**Measured**, at the 5% level, 20,000 series per case, HALT rate on residuals whose mean is zero
(scripts and outputs in `docs/audits/evidence_2.6.0/gates/`):

| Residuals | 2.5.0 | 2.6.0 | Inconclusive in 2.6.0 |
|---|---|---|---|
| AR(1), 200 rows, coefficient 0, 0.3, 0.6, 0.9 | 4.9%, 14.7%, 32.5%, 65.7% | 5.5%, 5.5%, 5.9%, 7.1% | 0.2%, 0.2%, 0.3%, 16.6% |
| AR(1), 50 rows, the same coefficients | 5.0%, 15.0%, 32.8%, 68.4% | 6.6%, 8.8%, 7.7%, 7.5% | 2.1%, 4.6%, 16.2%, 83.9% |
| Random walk, 200 rows | 94.5% | 4.8% | 94.3% |
| Season of 12 (coefficient 0.8), 240 rows | 46.3% | 0.0% | 100.0% |
| The same with `max_lag=12` | 47.0% | 4.9% | 90.9% |
| The same with `max_lag=12`, 480 rows | 49.3% | 6.8% | 76.4% |
| Weekly season (coefficient 0.9), 50 rows | 44.4% | 3.9% | 95.0% |
| Errors of a three-step forecast, 200 rows | 25.7% | 3.2% | 32.9% |

- **In short samples the test rejects too often**: 6.6% to 8.8% with 50 rows, against a level of 5%.
- **The price is power where residuals are persistent and few.** A mean three standard errors from
  zero was found in 84%, 81% and 66% of series of 200 rows at coefficients 0, 0.6 and 0.9, and in
  81%, 65% and 16% of series of 50 rows.
- With a season of 12 and `max_lag=12` the test is still inconclusive in most series of 240 rows:
  twenty seasons are too few to reject a unit root. With 480 rows it rejects too often: 6.8%.

**The three tests are not corrected for one another.** Each runs at `alpha`. On Gaussian
white noise the gate is WARN or HALT in 14.5% of series of 200 rows and in 17.2% of series of 50
rows.

```{versionchanged} 2.6.0
Through 2.5.0 the mean was tested with the one-sample t test, which assumes independent
residuals; the rates are in the table. Complex residuals and a negative `max_lag` raise
`ValueError`.
```

---

## Runner

### `run_gates`

Aggregate gate results into a validation report.

```python
def run_gates(gates: List[GateResult]) -> ValidationReport
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `gates` | `List[GateResult]` | Pre-computed gate results |

**Returns**: `ValidationReport` with overall status and summary

**Example**:

```python
from temporalcv.gates import (
    run_gates,
    gate_suspicious_improvement,
    gate_temporal_boundary,
)

# Gates whose HALT means that something is wrong
results = [
    gate_suspicious_improvement(model_metric=model_mae, baseline_metric=persistence_mae, actuals=y),
    gate_temporal_boundary(train_end_idx=train[-1], test_start_idx=test[0], horizon=1),
]

report = run_gates(results)

if report.status == "HALT":
    print(report.summary())
    for failure in report.failures:
        print(f"  - {failure.name}: {failure.recommendation}")
```

---

### `run_gates_stratified`

The overall report, and one comparison with persistence per regime.

```python
def run_gates_stratified(
    overall_gates: list[GateResult],
    actuals: ArrayLike,
    predictions: ArrayLike,
    regimes: np.ndarray | Literal["auto"] | None = None,
    min_n_per_regime: int = 10,
    volatility_window: int = 13,
    improvement_threshold: float = 0.20,
    warning_threshold: float = 0.10,
    *,
    max_lag: int = 10,
) -> StratifiedValidationReport
```

For each regime the function applies the rule of `gate_suspicious_improvement` to two mean absolute
errors over the rows of that regime: the model's, and that of the persistence forecast
`actuals[t - 1]`. `actuals` must therefore be consecutive in time, and row 0 enters no regime.

**What a regime is judged against.** An autoregression is fitted once to the whole of `actuals`,
and each regime's improvement is compared with what that forecast from the series' own past gains
over persistence **on the rows of that regime**. One expectation for the whole series would be
wrong in both directions: a correct forecast gains more in one regime than in another, and a leak
confined to a regime where little can be gained would pass. `details["expectation_from"]` says
where the expectation came from: `"regime"`, `"series"` (persistence has no error on the regime's
scored rows) or `"thresholds"` (a series of 31 rows or fewer is judged against the two thresholds
directly), and `details["expectation_rows"]` how many rows it rests on.

A regime with fewer than `min_n_per_regime` rows is listed in `masked_regimes` and not judged. The
report's `status` is the worst of the overall report and the regimes. The reference forecast tries
orders up to `min(max_lag, len(actuals) // 10)`, with a default of 10. For a longer season, set
`max_lag` to the length of the season or more to avoid a WARN due to an inadequate autoregression.
`max_lag` must be a non-negative integer.

| `regimes` | Labels |
|-----------|--------|
| `None` | No stratification: the overall report only |
| `"auto"` | The volatility regime (`"LOW"`, `"MED"`, `"HIGH"`) of each row, from the `volatility_window` changes that end one row earlier |
| an array | One label per row. Labels chosen with a row's own outcome make the comparison conditional on that outcome |

**Example**:

```python
import numpy as np
from temporalcv.gates import run_gates_stratified

rng = np.random.default_rng(0)
y = np.zeros(601)
for t in range(1, 601):
    y[t] = 0.5 * y[t - 1] + rng.normal()
actuals, predictions = y[1:], 0.5 * y[:-1]  # the conditional mean: the best forecast there is

report = run_gates_stratified(overall_gates=[], actuals=actuals, predictions=predictions, regimes="auto")
print(report.status)  # PASS
for regime, regime_report in report.by_regime.items():
    gate = regime_report.gates[0]
    print(regime, gate.status.value, round(gate.details["improvement_ratio"], 3))
# HIGH PASS 0.185
# LOW PASS 0.132
# MED PASS 0.094
print(round(gate.details["expected_improvement"], 3), gate.details["expectation_from"])
# 0.095 regime
```

Each regime is compared with its own expectation: 18.8%, 13.5% and 9.5% here, against the model's
18.5%, 13.2% and 9.4%. Over 4,000 series per case
(`docs/audits/evidence_2.6.0/gates/suspicious_improvement_oracle.py`):

| Series | Forecast | 2.5.0 HALT | HALT | WARN |
|---|---|---|---|---|
| AR(1), coefficient 0, 0.3, 0.5; 200 and 500 rows | best | 100.0%, 85.2% to 86.6%, 2.9% to 19.0% | 0.0% | 0.0% |
| AR(1), any of those | leak | 100.0% | 99.7% to 99.9% | the rest |
| AR(1) with a level shift, 500 rows | best | 5.1% | 0.0% | 1.6% |
| Zeros and ones (10% ones), 500 rows | forecast 0 | 100.0% | 2 of 4,000 series | 1 of 4,000 series |
| Weekly season, 62 rows (6 lags fit) | best | 100.0% | 15.1% | 81.4% |
| White noise, 5,000 rows, regimes by the size of the previous value | forecast 0 | 100.0% | 0.0% | 0.0% |
| The same, a leak in one regime only | leak | 100.0% | 99.7% | 0.3% |

"Leak" is a forecast with half its weight on the outcome. The weekly row is a series too short for
its season: do not stratify one.

```{versionchanged} 2.6.0
Each regime is judged against what the series' own past predicts on its rows, and the per-regime
`details` gain `expectation_from` and `expectation_rows`. In 2.5.0 each regime's improvement was
compared with 20% directly: the example above was WARN, and the report was HALT for the
conditional mean in 100.0% of series at coefficient 0 and in 85.2% to 86.6% at coefficient 0.3.
```

```{versionchanged} 2.5.0
Three corrections. The persistence error of a regime is `|actuals[t] - actuals[t - 1]|` over its
rows; it was the mean absolute difference between consecutive rows *of the regime*, which can be
many periods apart. With `regimes="auto"` a row's regime comes from the changes before it; the
window used to include the row's own change, so each regime was selected on the persistence error
it was compared with. `gate_theoretical_bounds` is no longer run per regime: it fitted an AR(1) to
the scattered rows of a regime. Through 2.4.1 the report was HALT for the conditional mean in 32 of
those 50 series of 600 rows. A string other than `"auto"` raises `ValueError`.
```

---

## Bootstrap Confidence Intervals

Gates that support `bootstrap_ci=True` provide uncertainty quantification for their metrics using Moving Block Bootstrap (Kunsch 1989). This preserves temporal dependence while computing confidence intervals.

### Usage Example

```python
from temporalcv.gates import predictive_signal_test

found = predictive_signal_test(
    my_model,
    X_train,
    y_train,
    bootstrap_ci=True,
    n_bootstrap=200,
    bootstrap_alpha=0.05,  # 95% CI
    rng=42,
)

# Access CI from details
print(f"MAE: {found.mae_model:.3f}")
print(f"95% CI: [{found.details['ci_lower']:.3f}, {found.details['ci_upper']:.3f}]")
print(f"SE: {found.details['bootstrap_std']:.3f}")
```

### When to Use

- **Reporting results**: Provides uncertainty bounds for publication
- **Comparing models**: Check if CIs overlap before declaring winner
- **Small samples**: When asymptotic inference is unreliable

### Block Length Selection

The `"auto"` setting is `floor(n^(1/3))`. The order n^(1/3) is that of the block length that
minimizes the mean squared error of a bootstrap variance [T1]; the constant 1 is a convention
[T3]. The optimal constant grows with the persistence of the errors, so the default is too short
for persistent errors: for 200 errors that follow an AR(1) at φ = 0.9, the 95% interval for the
MAE covers 74%, and 82% with `"politis_white"` (1,000 series;
`docs/audits/evidence_2.6.0/block_length/`).
`"politis_white"` estimates the length from the absolute errors (Politis & White 2004, as Patton,
Politis & White 2009 correct it). Override when:
- Persistent errors: `"politis_white"`, or a longer block
- Multi-step forecasting: `block_length = max(horizon, n^(1/3))`
- Known autocorrelation structure: Match to decorrelation time

---

## References

**[T1] Permutation Testing**:

- Phipson, B. & Smyth, G.K. (2010). "Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn." *Statistical Applications in Genetics and Molecular Biology*, 9(1), Article 39. [DOI: 10.2202/1544-6115.1585](https://doi.org/10.2202/1544-6115.1585)

**[T1] Block Bootstrap for Time Series**:

- Künsch, H.R. (1989). "The Jackknife and the Bootstrap for General Stationary Observations." *The Annals of Statistics*, 17(3), 1217-1241. [DOI: 10.1214/aos/1176347265](https://doi.org/10.1214/aos/1176347265)

**[T1] Block Length Selection**:

- Hall, P., Horowitz, J.L. & Jing, B.-Y. (1995). "On Blocking Rules for the Bootstrap with Dependent Data." *Biometrika*, 82(3), 561-574. [DOI: 10.1093/biomet/82.3.561](https://doi.org/10.1093/biomet/82.3.561)
- Politis, D.N. & White, H. (2004). "Automatic Block-Length Selection for the Dependent Bootstrap." *Econometric Reviews*, 23(1), 53-70. [DOI: 10.1081/ETC-120028836](https://doi.org/10.1081/ETC-120028836)
- Patton, A., Politis, D.N. & White, H. (2009). "Correction to 'Automatic Block-Length Selection for the Dependent Bootstrap'." *Econometric Reviews*, 28(4), 372-375. [DOI: 10.1080/07474930802459016](https://doi.org/10.1080/07474930802459016)

**[T1] Theoretical AR(1) Bounds**:

- MAE of N(0, σ) = σ√(2/π) ≈ 0.798σ: Standard result from order statistics. For AR(1) with innovation variance σ², the 1-step forecast error is σ·ε_t, hence MAE = E[|σ·ε|] = σ·√(2/π) when ε ~ N(0,1).
