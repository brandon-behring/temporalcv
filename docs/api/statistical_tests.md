# API Reference: Statistical Tests

Statistical tests for forecast evaluation with proper corrections.

---

## When to Use

```{mermaid}
graph TD
    A[Compare forecasts] --> B{Model relationship?}

    B -->|Non-nested| C[dm_test]
    B -->|Nested| D[cw_test]
    B -->|Unknown| E[Use cw_test - conservative]

    C --> F{Question type?}
    D --> F

    F -->|Which is better overall?| G[DM or CW test]
    F -->|Can I predict which wins?| H[gw_test]
    F -->|Is direction accuracy real?| I[pt_test]

    G --> J{Multi-horizon?}
    J -->|Yes| K[compare_horizons]
    J -->|No| L[Single dm_test/cw_test]
```

### Test Selection Guide

| Situation | Test | Reason |
|-----------|------|--------|
| RF vs XGBoost | `dm_test` | Non-nested models |
| AR(2) vs AR(1) | `cw_test` | Nested models |
| Full model vs subset | `cw_test` | Nested models |
| Model switching strategy | `gw_test` | Conditional predictive ability |
| Direction forecasting | `pt_test` | Tests sign/direction accuracy |

### Common Mistakes

- **Using DM test for nested models**
  - DM is biased when one model nests another
  - Example 18 shows Monte Carlo evidence of bias

- **Ignoring the horizon in multi-step forecasts**
  - `dm_test(errors_1=e1, errors_2=e2, horizon=5)` for 5-step forecasts
  - The variance uses the autocovariances up to lag `horizon − 1`: without `horizon` it leaves
    them out

- **Comparing horizons with the errors of one horizon**
  - The errors of an h-step forecast are a different series for each h: compute them for each
    horizon and pass them by horizon, `compare_horizons(errors_1={1: e1_h1, 4: e1_h4}, errors_2={1: e2_h1, 4: e2_h4})`,
    which runs `dm_test(errors_1=errors_1[h], errors_2=errors_2[h], horizon=h)` at each
  - Since 2.6.0 one pair of arrays with several horizons raises; release 2.5.0 tested that one
    pair at every `h` (see its section below)

**See Also**: [Example 03](../tutorials/examples_index.md#03-statistical-tests), [Example 13](../tutorials/examples_index.md#13-macro-gdp), [Example 18](../tutorials/examples_index.md#18-nested-dm-test-failure)

---

## Data Classes

### `DMTestResult`

Result from Diebold-Mariano test.

```python
@dataclass
class DMTestResult:
    statistic: float       # DM test statistic
    pvalue: float          # P-value for the test
    horizon: int           # Forecast horizon used
    n: int                 # Number of observations
    loss: str              # Loss function ("squared" or "absolute")
    alternative: str       # Alternative hypothesis
    harvey_adjusted: bool  # Whether small-sample adjustment applied
    mean_loss_diff: float  # Mean loss differential
    variance_method: str   # Variance method ("hac" or "self_normalized")
```

**Note**: For `variance_method="hac"`, the statistic is asymptotically N(0,1). For `variance_method="self_normalized"`, the statistic is `sqrt(n) * mean(d) / sqrt(V)` and has a non-standard limit: its two-sided critical values are 5.321, 6.738 and 9.988 at 10%, 5% and 1% (Lobato 2001). The p-value is interpolated between tabulated points of the tail: it is exact at the critical values, an upper bound elsewhere, and never reported below 0.001 (0.0005 for a one-sided test).

**Properties**:

| Property | Type | Description |
|----------|------|-------------|
| `significant_at_05` | `bool` | Is p-value < 0.05? |
| `significant_at_01` | `bool` | Is p-value < 0.01? |

**String representation**: `DM(horizon): statistic (p=pvalue)` with significance stars

---

### `PTTestResult`

Result from Pesaran-Timmermann test.

```python
@dataclass
class PTTestResult:
    statistic: float    # PT test statistic (z-score)
    pvalue: float       # P-value (one-sided)
    accuracy: float     # Observed directional accuracy
    expected: float     # Expected accuracy under null
    n: int              # Number of observations (with 2 classes, the periods kept)
    n_classes: int      # Number of direction classes (2 or 3)
    variance_method: str = "independence"  # Variance method ("independence" or "observed")
```

`SCHEMA_VERSION` is 2 since 2.6.0, when `variance_method` was added as the last field.

**Properties**:

| Property | Type | Description |
|----------|------|-------------|
| `significant_at_05` | `bool` | Is p-value < 0.05? |
| `skill` | `float` | accuracy - expected |

**String representation**: `PT: accuracy vs expected (z=statistic, p=pvalue)`

---

### `GWTestResult`

Result from Giacomini-White test for conditional predictive ability.

```python
@dataclass
class GWTestResult:
    statistic: float       # GW test statistic (n × R² at horizon 1)
    pvalue: float          # P-value from χ²(q)
    r_squared: float       # R² from auxiliary regression
    n: int                 # Observations that have all their instruments
    n_lags: int            # Number of lags (τ)
    q: int                 # Degrees of freedom: 1 + n_lags, less collinear products
    loss: str              # Loss function ("squared" or "absolute")
    alternative: str       # Alternative hypothesis
    mean_loss_diff: float  # Mean loss differential of the n periods tested
    horizon: int = 1       # Forecast horizon of the errors (new in 2.6.0)
```

`SCHEMA_VERSION` is 2 since 2.6.0, when `horizon` was added as the last field.

**Properties**:

| Property | Type | Description |
|----------|------|-------------|
| `significant_at_05` | `bool` | Is p-value < 0.05? |
| `significant_at_01` | `bool` | Is p-value < 0.01? |
| `conditional_predictability` | `bool` | Alias for `significant_at_05` |

**String representation**: `GW(τ): statistic (p=pvalue, R²=value)` with significance stars;
`GW(τ, h=horizon)` at a horizon above 1

**Key Distinction from DM Test**:

| Test | Tests | Question |
|------|-------|----------|
| DM | Unconditional predictive ability | "Which model is better *on average*?" |
| GW | Conditional predictive ability | "Can we *predict* which model will win given recent performance?" |

---

### `CWTestResult`

Result from Clark-West test for nested model comparison.

The CW test adjusts the DM test for the bias caused by estimating extra parameters in the unrestricted model that have true value zero. This bias makes the unrestricted model appear worse than it truly is.

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `statistic` | `float` | CW test statistic (asymptotically N(0,1)) |
| `pvalue` | `float` | P-value for the test |
| `horizon` | `int` | Forecast horizon used; `h` before 2.6.0 |
| `n` | `int` | Number of observations |
| `loss` | `str` | Loss function ("squared", the only one supported) |
| `alternative` | `str` | Alternative hypothesis |
| `harvey_adjusted` | `bool` | Whether Harvey correction was applied |
| `mean_loss_diff` | `float` | Mean unadjusted loss differential E[d_t] |
| `mean_loss_diff_adjusted` | `float` | Mean adjusted loss differential E[d*_t] |
| `adjustment_magnitude` | `float` | Mean of (ŷ_r - ŷ_u)² — noise removed |
| `variance_method` | `str` | "hac", "self_normalized" or "clark_west" |

**Properties:**

| Property | Returns | Description |
|----------|---------|-------------|
| `significant_at_05` | `bool` | P-value < 0.05 |
| `significant_at_01` | `bool` | P-value < 0.01 |
| `adjustment_ratio` | `float` | Ratio of adjustment to unadjusted loss diff |

**Example:**

```python
>>> result = cw_test(ar2_errors, ar1_errors, ar2_preds, ar1_preds)
>>> print(f"CW: {result.statistic:.3f} (p={result.pvalue:.4f})")
>>> print(f"Adjustment magnitude: {result.adjustment_magnitude:.4f}")
>>> print(f"Adjustment ratio: {result.adjustment_ratio:.2%}")
```

**When to use CW vs DM:**

| Situation | Test |
|-----------|------|
| Non-nested models (ARIMA vs Random Forest) | `dm_test()` |
| Nested models (AR(2) vs AR(1), Full vs Reduced) | `cw_test()` |

---

## Functions

`dm_test`, `gw_test`, `cw_test`, `pt_test` and `forecast_encompassing_test` take one-dimensional
arrays, one value per observation, and `compare_horizons` one such array for each horizon. An array
of another shape raises `ValueError`: two columns are not two tests, and a column against a flat
array would broadcast.

### `dm_test`

Diebold-Mariano test for equal predictive accuracy.

```python
def dm_test(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    horizon: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    harvey_correction: bool = True,
    variance_method: Literal["hac", "self_normalized"] = "hac",
) -> DMTestResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `errors_1` | `np.ndarray` | required | Errors from model 1 (`actual - prediction`) |
| `errors_2` | `np.ndarray` | required | Errors from model 2 (baseline) |
| `horizon` | `int` | `1` | Forecast horizon, below the number of observations; `h` before 2.6.0 |
| `loss` | `str` | `"squared"` | Loss function: `"squared"` or `"absolute"` |
| `alternative` | `str` | `"two-sided"` | `"two-sided"`, `"less"`, or `"greater"` |
| `harvey_correction` | `bool` | `True` | Apply small-sample adjustment (HAC only) |
| `variance_method` | `str` | `"hac"` | `"hac"` or `"self_normalized"` |

**Returns**: `DMTestResult`

**Raises**: `ValueError` if fewer than 30 samples, if `horizon` is not a whole number from 1 to
below their number, or if a loss is not finite (the square of an error above about 1e154)

**Alternative hypotheses**:
- `"two-sided"`: Models have different accuracy
- `"less"`: Model 1 more accurate (lower loss)
- `"greater"`: Model 2 more accurate

**Variance methods**:

| Method | Pros | Cons | When to Use |
|--------|------|------|-------------|
| `"hac"` | Higher power | Too liberal with few observations for each step of the horizon; at h > 1 the estimate can be non-positive | Default |
| `"self_normalized"` | No bandwidth, always positive | Lower power; p-value approximate, with a floor of 0.01; at h > 1 its measured size is close to that of `"hac"`, not better (below) | When a variance that cannot be negative is wanted |

**The variance at h > 1**:

- The errors of an `h`-step forecast are correlated up to lag `h − 1`. The variance of the mean
  loss differential is `(γ₀ + 2(γ₁ + … + γₕ₋₁)) / n`, where `γₖ` is the lag-`k` autocovariance
  with divisor `n`. Each autocovariance has weight one.
- This is the default of R's `forecast::dm.test` (`varestimator = "acf"`). On twelve shared data
  sets, at h = 1, 2, 4 and 8, with both losses and the three alternatives, `dm_test` equals R
  to 1e-10 in the statistic and 1e-15 in the p-value wherever R's variance estimate is
  positive: 270 of 288 rows (`tests/cross_validation/`).
- Until 2.5.0 the weights were Bartlett's, `1 − k/h`. With them the test rejected a true
  hypothesis in 7 to 14% of samples at the 5% level, and still in 7 to 11% of samples of 1,000
  observations.
- With unit weights the sum can be zero or negative. `dm_test` then warns and uses Bartlett
  weights for that call. R repeats its test at h = 1 instead. A sum that a change of one
  unit in the last place of every error could carry to zero counts as zero, so the same
  data in another unit, or in reversed time, get the same weights. Errors that differ only
  in their last digits give no statistic and a p-value of 1, with a warning.

Rejection rates at the 5% level when the hypothesis holds (Harvey adjustment on; the loss
differential is a moving average of order `h − 1`; 20,000 samples per cell; three designs, two
of them at n = 1,000):

| h | n = 50 | n = 100 | n = 200 | n = 1,000 |
|---|---|---|---|---|
| 2 | 0.053 to 0.057 | 0.048 to 0.054 | 0.050 to 0.051 | 0.050 |
| 4 | 0.070 to 0.075 | 0.057 to 0.065 | 0.053 to 0.055 | 0.049 to 0.050 |
| 8 | 0.105 to 0.121 | 0.079 to 0.081 | 0.060 to 0.063 | 0.053 |

The test is too liberal when there are few observations for each step of the horizon, and
`variance_method="self_normalized"` does not repair that. In the same designs (10,000 samples
per cell; `docs/audits/evidence_2.6.0/dm_multistep/sn_size.out`):

| h | n | Observations per step | `"hac"` | `"self_normalized"` |
|---|---|---|---|---|
| 4 | 50 | 12.5 | 0.068 to 0.075 | 0.058 to 0.076 |
| 8 | 100 | 12.5 | 0.075 to 0.081 | 0.058 to 0.070 |
| 8 | 50 | 6.2 | 0.110 to 0.123 | 0.066 to 0.101 |
| 12 | 60 | 5 | 0.1429 | 0.1152 |
| 29 | 30 | 1 | 0.1573 | 0.3855 |

Below about 25 observations for each step, a rejection is weak evidence under either method.
Multiplying every error by a power of two changes no bit of the statistic, unless errors are below
`2**-1022` (about 2.2e-308) before or after: such floats are known only to `2**-1074`, so a
variation can be resolved in one unit and not in the other.

**Example**:

```python
from temporalcv import dm_test

# Compute errors: actual - predicted
model_errors = actuals - model_preds
persistence_errors = actuals - 0  # Persistence predicts 0

result = dm_test(
    errors_1=model_errors,
    errors_2=persistence_errors,
    horizon=2,
    loss="absolute",
    alternative="less"  # Test if model 1 is better
)

print(f"DM statistic: {result.statistic:.3f}")
print(f"p-value: {result.pvalue:.4f}")
print(f"Significant: {result.significant_at_05}")

# Using self-normalized variance for robustness
result_sn = dm_test(
    errors_1=model_errors,
    errors_2=persistence_errors,
    variance_method="self_normalized"
)
print(f"Self-normalized: {result_sn.pvalue:.4f}")
```

---

### `pt_test`

Pesaran-Timmermann test for directional accuracy.

```python
def pt_test(
    actuals: np.ndarray,
    predictions: np.ndarray,
    move_threshold: Optional[float] = None,
    variance_method: Literal["independence", "observed"] = "independence",
) -> PTTestResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `actuals` | `np.ndarray` | required | Actual values (changes); `actual` before 2.6.0 |
| `predictions` | `np.ndarray` | required | Predicted values (changes); `predicted` before 2.6.0 |
| `move_threshold` | `float` | `None` | Three classes (up, flat, down) when given: a real number, finite and at least 0; values within it, the endpoints included, are flat |
| `variance_method` | `str` | `"independence"` | The variance of the three-class statistic: under independence, or `"observed"`, at the observed shares as in the paper's Table 2 |

**Returns**: `PTTestResult`

**Statistic** (2 classes): `(p_hat - p_star) / sqrt(V(p_hat) - V(p_star))`, as in Pesaran and
Timmermann (1992), section 1, with both variances taken under independence. A period whose
actual or predicted value is zero has no direction: section 1 assumes neither series is zero,
so the function leaves such periods out and warns, and `n` counts the periods kept. A value
that is near zero only through rounding still counts by its sign; `move_threshold` makes small
moves a class of their own. Until 2.6.0 a zero prediction was kept, counted as wrong in `p_hat`
but as "not up" in `p_star`, and with 10% zero predictions the test rejected in 0.1% of samples
at a nominal 5%. If the predicted or the actual direction never changes, the variance is zero:
the function warns and returns `nan` with a p-value of 1. The signs are those of the values
after their conversion to `float64`: a nonzero value of a wider type, such as `np.longdouble`,
that underflows to zero there is a zero.

**Statistic** (3 classes): section 2 of the same paper, `s_n = sqrt(n) S_n / sqrt(V)`, with
`S_n = sum_i (P_ii - P_i. P_.i)` over the 3-by-3 table of actual against predicted classes and
`V` its delta-method variance. By default `V` is taken under independence, as the 2-class
variances are. `V/(n - 1)` is then exactly the variance of `S_n` over the permutations of the
predicted classes with the counts of each class held fixed, so with `D` the number of correct
forecasts, `s_n = sqrt(n/(n - 1)) (D - E D) / sd(D)`: a normal approximation to the exact
conditional test (Fisher's, with two classes), larger than the standardized `D` by the factor
`sqrt(n/(n - 1))`. That test is exact where, given the counts, every order of the predicted classes is equally likely, as under independence with class probabilities that do not change over time; where both series trend, neither its p-value nor the normal one holds. On a table without flat values the statistic is
the 2-class one times `sqrt((n - 1)/n)`, since section 1's variance of `p_hat - p_star` is
`(n - 1)/n²` times `V` where this one's is `V/n`. `variance_method="observed"` takes `V` at the
observed shares, as the paper did: on its Table 1 that gives `s_n² = 284.68` against the printed 285.6 (the default gives
336.90), and Pearson's chi-square of the printed table misses its printed value by the same
0.3%. Until 2.6.0 the three-class variance was ad hoc, and the test rejected in at most 0.03%
of samples at a nominal 5%.

**Zero variance** (3 classes): with `g_ij` the derivative of `S_n` with respect to the share of
cell `(i, j)`, the variance is zero where `g_ij` takes one value on every cell of positive share:
under independence the products of the row and column shares, at the observed shares the
table's. The statistic is then undefined, and the function warns. By default that happens only
where a class never changes, and the p-value is 1. At the observed shares it happens also on
tables where both series change class, which can hold strong evidence either way: the p-value
is then `nan` too, and the warning gives the default's statistic and p-value. Near such tables
that variance is small, the statistic large, and nothing warns (rows actual, columns predicted;
up, flat, down):

| Table | Default: statistic, p | `"observed"`: statistic, p | Exact p |
|---|---|---|---|
| `[[10, 0, 0], [0, 10, 0], [0, 0, 10]]` | 7.746, 4.7e-15 | nan, nan | 1.8e-13 |
| `[[10, 0, 0], [0, 10, 0], [0, 1, 9]]` | 7.371, 8.5e-14 | 19.785, 2e-87 | 2.0e-12 |
| `[[20, 0, 0], [0, 0, 5], [0, 5, 0]]` | 2.449, 0.0072 | nan, nan | 0.020 |
| `[[19, 1, 0], [0, 0, 5], [0, 5, 0]]` | 2.146, 0.016 | 9.102, 4.4e-20 | 0.036 |

The exact p-value is the probability, over the permutations of the predicted classes with the
counts of each class held fixed, of at least as many correct forecasts. Use the default on or
near such tables.

**Coarse tables**: where one class dominates either series, the number of correct forecasts
takes few values over the permutations, and the normal p-value can be far from the exact one in
either direction:

| Table | Default p | `"observed"` p | Exact p |
|---|---|---|---|
| `[[24, 3, 1], [1, 0, 0], [0, 0, 1]]` | 0.033 | 0.187 | 0.167 |
| `[[5, 0, 0], [88, 5, 1], [1, 0, 0]]` | 0.277 | 0.038 | 0.691 |

That number moves in steps of 2 where the two series use two classes between them, as with two
classes always, and of 1 otherwise. Where its standard deviation over the permutations is above
0 and below one step, the function warns, with two classes or three and with either variance,
and names an exact conditional test of that number: with two classes
`scipy.stats.fisher_exact(table, alternative="greater")`, `table` being the 2-by-2 table with
rows actual (up, down) and columns predicted (up, down), so that the correct forecasts lie on
its main diagonal; with three, the share of permutations with at least as many correct
forecasts. The threshold is a heuristic, and a table above it can still be far from normal:
`[[1, 0, 0], [0, 1, 0], [9, 9, 10]]` (standard deviation 1.14) gives 0.038 by default against
an exact 0.115, without a warning (#200). In the simulations below, the default rejected in 0
to 9.8% of the draws so warned, where those were at least 1% of a cell, and in 0 to 7.2% of the
others; `"observed"` in up to 28.8% of the draws so warned.

**Size** at 5% under independence (`docs/audits/evidence_2.6.0/pt_three_class/`, 20,000 draws a
cell):

| Shares of up, flat and down, actual against predicted (n = 30 to 1,000) | Default | `"observed"` |
|---|---|---|
| The same in both: 1/3 each; 20/60/20; 60/30/10 | 0.048 to 0.057 | 0.041 to 0.049 |
| The same in both, very skewed: 85/10/5 | 0.076 at n = 30, 0.056 at 1,000 | 0.008 to 0.036 |
| 1/3 each against 20/60/20 | 0.052 to 0.056 | 0.047 to 0.052 |
| 70/20/10 against 10/20/70 | 0.049 to 0.053 | 0.052 to 0.066 |
| 80/0/20 against 20/0/80 (no flat values) | 0.020 to 0.049 | 0.205 at n = 30, 0.081 at 100, 0.058 at 1,000 |
| 80/0/20 in both (no flat values) | 0.053 to 0.064 | 0.023 to 0.044 |
| 90/0/10 in both (no flat values) | 0.055 to 0.088 (0.088 at n = 50) | 0.002 to 0.029 |

On the designs without flat values the 2-class test rejects at similar rates: 0.020 to 0.049,
0.053 to 0.066 and 0.055 to 0.089 at n = 30 to 1,000. Its statistic is larger by
`sqrt(n/(n - 1))`, so near the level the two can decide differently: `[[11, 31], [0, 8]]` gives
p = 0.0489 with two classes and 0.0506 with three. Both assume serially independent periods.
With balanced signs, n = 200 and zero predictions drawn independently in up to 30% of periods,
the 2-class test rejects in 0.047 to 0.053 of samples.

**Warns** (`UserWarning`): where the variance is zero; where the table is coarse; with 2
classes, where periods with a zero value are left out.

**Raises**: `ValueError` if the inputs are not one-dimensional, differ in length or hold NaN;
if there are fewer than 30 observations, or, with 2 classes, fewer than 30 periods whose actual
and predicted values are both non-zero; if `move_threshold` is negative, NaN, infinite or
beyond the largest float; if `variance_method` is not one of the two, or is `"observed"` without
`move_threshold`. `TypeError` if `move_threshold` is not a real number (a boolean or a
`numpy.timedelta64` included).

A forecast that never changes class gives the test no evidence. A persistence forecast of no
change predicts zero in every period: with 2 classes its zeros leave no periods, and the
function raises; with 3 it is flat throughout, and the function warns and returns `nan` with a
p-value of 1. A forecast that never changes sign, without zeros, warns and returns `nan` with a
p-value of 1 with 2 classes too. To compare such a forecast with a model, compare their losses
(`dm_test`).

**Modes**:

| Mode | Condition | Classes | Statistic |
|------|-----------|---------|-----------|
| 2-class | `move_threshold=None` | Positive/Negative sign; periods with a zero actual or predicted value left out | Section 1 |
| 3-class | `move_threshold` provided | UP/DOWN/FLAT; every observation | Section 2 |

**Example**:

```python
from temporalcv import pt_test
from temporalcv.persistence import compute_move_threshold

# Compute threshold from training data
threshold = compute_move_threshold(train_actuals, percentile=70)

# Test directional accuracy with 3-class
result = pt_test(
    actuals=test_actuals,
    predictions=test_preds,
    move_threshold=threshold
)

print(f"Direction accuracy: {result.accuracy:.1%}")
print(f"Expected (random): {result.expected:.1%}")
print(f"Skill: {result.skill:.1%}")
print(f"Significant: {result.significant_at_05}")
```

**Warning**: For h>1 step forecasts, p-values may be optimistic (no HAC correction). Use DM test for rigorous multi-step testing.

---

### `gw_test`

Giacomini-White test for conditional predictive ability.

```python
def gw_test(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    n_lags: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    *,
    horizon: int = 1,
) -> GWTestResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `errors_1` | `np.ndarray` | required | Errors from model 1 (`actual - prediction`) |
| `errors_2` | `np.ndarray` | required | Errors from model 2 (baseline) |
| `n_lags` | `int` | `1` | Lags in conditioning set (1-10) |
| `loss` | `str` | `"squared"` | Loss function: `"squared"` or `"absolute"` |
| `alternative` | `str` | `"two-sided"` | `"two-sided"`, `"less"`, or `"greater"` |
| `horizon` | `int` | `1` | Forecast horizon of the errors. Keyword-only. New in 2.6.0 |

**Returns**: `GWTestResult`

**Raises**: `ValueError` if fewer than 50 observations have all their instruments (the first
`horizon + n_lags − 1` periods have none), if `n − (horizon − 1)` is below `10 · (n_lags + 1)`,
if `horizon` is not below the number of observations that have all their instruments, if
`n_lags` or `horizon` is not a whole number in its range, or if a loss is not finite;
`TypeError` if `n_lags` or `horizon` is not a number; `numpy.linalg.LinAlgError` if a
decomposition of the products fails (2.5.0 returned a p-value of 1.0 with a warning)

**Alternative hypotheses**:
- `"two-sided"`: Conditional predictive ability differs
- `"less"`: Model 1 conditionally better (lower loss given past)
- `"greater"`: Model 2 conditionally better

**Interpretation Table**:

| DM Result | GW Result | Interpretation |
|-----------|-----------|----------------|
| Not sig | Not sig | No difference in predictive ability |
| Sig | Sig | The models differ on average, and possibly conditionally |
| Sig | Not sig | Weak evidence: GW spends power on the lag instruments |
| Not sig | **Sig** | **Equal average, but performance is predictable!** |

The constant is one of the instruments, so a difference in average loss alone also rejects.
The statistic is a Wald test and has no direction: `"less"` and `"greater"` halve the p-value
when the mean loss differential of the periods tested has the stated sign, as a heuristic.

**Degrees of freedom.** A product of instruments and loss differential that is a combination
of the others in the sample (instruments that are collinear, or a lagged differential that is
zero in every period where the differential is not) is left out, with a warning: the
statistic has one degree of freedom for each product that varies, and `q` says how many.

**Precision.** Each error is taken as known to one unit in its last place, as in `dm_test`. A
period whose loss differential is within that precision of zero counts as zero, as a response,
as an instrument and in the mean; where every period tested is such a period, the result is
that of identical errors (statistic 0, p-value 1.0, `q` 0) with a warning.

**Errors of multi-step forecasts.** For forecasts made `h` periods ahead, pass `horizon=h`.
Two things then change, as in section 3.3 of Giacomini and White's working paper (April 2003):

- The instruments are the loss differentials known when the forecast was made,
  `d_{t−h}, …, d_{t−h−n_lags+1}`, and not `d_{t−1}`, which is not known then.
- The products of instruments and loss differential are correlated up to lag `h − 1` when the
  hypothesis holds. The statistic is `n · Z̄′ Ω⁻¹ Z̄`, where `Ω` adds the autocovariances of the
  products up to that lag, each with weight one (the paper's equation (8)). With unit weights
  `Ω` need not be positive definite on the products that vary: the function then warns and
  uses Bartlett weights `1 − j/h` for that call.

The test needs ten periods for each coefficient among the `n − (horizon − 1)` periods that the
horizon leaves, and a horizon below the number of periods tested.

At `horizon=1` this is `n · R²`, and the statistic and the two-sided p-value of 2.5.0 do not
change, except where products are collinear in the sample, where the losses differ only in
their last digits, and where 2.5.0 lost products in the unit of the errors: below the cutoff
of its least-squares routine, below the smallest float, or beyond the largest. For one data
set the statistic was 12.757033 in the unit of the errors and 12.121949 with the errors
multiplied by 1e-8; it is now 12.757033 in both. `mean_loss_diff` no longer includes the
first `n_lags` periods, and the one-sided p-values follow the sign of the mean, also where
it is below the smallest float, unless the mean is within its precision of zero: then both
are 1.0.

Rejection rates at the 5% level when the hypothesis holds (`n_lags=1`, squared loss, errors
that are moving averages of order `h − 1`; 10,000 samples per cell;
`docs/audits/evidence_2.6.0/gw_multistep`):

| h | n = 100 | n = 250 | n = 500 | n = 2,000 | The same errors without `horizon` |
|---|---|---|---|---|---|
| 1 | 0.040 | 0.045 | 0.051 | not run | the same call |
| 2 | 0.033 | 0.039 | 0.044 | 0.047 | 0.296 to 1.000 |
| 4 | 0.020 | 0.032 | 0.043 | 0.049 | 0.933 to 1.000 |
| 8 | 0.012 | 0.026 | 0.035 | 0.042 | 0.996 to 1.000 |
| 12 | 0.015 | 0.015 | 0.025 | 0.042 | 0.999 to 1.000 |

With few observations for each step of the horizon the test rejects less often than its
level, and it has less power than at one step. In a design in which the loss differential is
predictable (the variance of one model's errors changes in regimes of mean length 50) it
rejected in 23% of samples of 500 observations at h = 4, and in 55% at h = 1. Only
`n_lags=1` was simulated.

**Example**:

```python
from temporalcv import dm_test, gw_test

# Run both tests for comprehensive comparison
dm_result = dm_test(errors_1=model_errors, errors_2=baseline_errors)
gw_result = gw_test(errors_1=model_errors, errors_2=baseline_errors, n_lags=1)

# Key insight: check if conditional predictability exists
if gw_result.conditional_predictability:
    print(f"Past performance predicts future superiority!")
    print(f"R-squared: {gw_result.r_squared:.3f}")

    # Models may have equal average accuracy but...
    if not dm_result.significant_at_05:
        print("Equal average accuracy, but switching could help!")

# Using multiple lags
gw_result_3lag = gw_test(errors_1=model_errors, errors_2=baseline_errors, n_lags=3)
print(f"3-lag R²: {gw_result_3lag.r_squared:.3f}")

# Errors of four-step forecasts: name the horizon
gw_result_h4 = gw_test(errors_1=model_errors, errors_2=baseline_errors, horizon=4)
```

**When to Use GW vs DM**:

| Use Case | Recommended Test |
|----------|------------------|
| Which model is better overall? | DM test |
| Should I switch between models? | GW test |
| Comprehensive comparison | Both |
| Model selection for production | DM test |
| Dynamic model switching strategy | GW test |

---

### `cw_test`

Clark-West test for nested model comparison.

The CW test adjusts the DM test for the bias caused by estimating extra parameters with true value zero. Use this when comparing nested models (e.g., AR(2) vs AR(1), Full vs Reduced).

```python
def cw_test(
    errors_unrestricted: np.ndarray,
    errors_restricted: np.ndarray,
    predictions_unrestricted: np.ndarray,
    predictions_restricted: np.ndarray,
    horizon: int = 1,
    loss: Literal["squared"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    harvey_correction: bool = True,
    variance_method: Literal["hac", "self_normalized", "clark_west"] = "hac",
) -> CWTestResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `errors_unrestricted` | `np.ndarray` | required | Errors from unrestricted model (more params) |
| `errors_restricted` | `np.ndarray` | required | Errors from restricted model (nested) |
| `predictions_unrestricted` | `np.ndarray` | required | Forecasts from unrestricted model |
| `predictions_restricted` | `np.ndarray` | required | Forecasts from restricted model |
| `horizon` | `int` | `1` | Forecast horizon (`h` before 2.6.0), a whole number from 1 to `n − 1`, checked under every variance method. It sets the lags of the `"hac"` and `"clark_west"` variances and, under `"hac"`, the small-sample factor |
| `loss` | `str` | `"squared"` | Loss function. Only `"squared"` is supported: the Clark–West adjustment is derived for squared error, and `"absolute"` raises `ValueError` |
| `alternative` | `str` | `"two-sided"` | Alternative hypothesis |
| `harvey_correction` | `bool` | `True` | The factor of Harvey, Leybourne and Newbold (1997) at `h > 1`, with `variance_method="hac"` only |
| `variance_method` | `str` | `"hac"` | `"hac"`: the variance of `dm_test`. `"self_normalized"`: bandwidth-free, with the critical values of the self-normalized statistic, as in `dm_test` (two-sided from Lobato 2001, one-sided and in the far tail from recorded simulations, the p-value interpolated). `"clark_west"`: the estimator of Clark and West (2007), for replicating their results (below) |

**Returns**: `CWTestResult`

**The CW Adjustment**:

```
d*_t = d_t - (ŷ_restricted - ŷ_unrestricted)²
```

The term `(ŷ_r - ŷ_u)²` captures the noise cost of estimating extra parameters with true value zero.

**The variance of the mean adjusted differential** (`c` its centred values):

| `variance_method` | `h = 1` | `h > 1` | Small-sample factor | Critical values |
|---|---|---|---|---|
| `"hac"` (default) | `Σc² / n²` | autocovariances up to lag `h − 1`, weight one, divisor `n`, as in `dm_test`, their sum over `n`; Bartlett weights `1 − k/h`, with a warning, if that sum is not positive | at `h > 1`, unless `harvey_correction=False` | normal |
| `"clark_west"` | `Σc² / (n(n − 1))`: the t-statistic of a regression on a constant (Clark and West 2007, section 2) | Newey and West (1987) with `L = ⌊1.5h⌋` lags (at most `n − 1`), lag `j` weighted `1 − j/(L + 1)` (section 5): `long_run_covariance(d, bandwidth=L)[0, 0] / n` | none | normal |
| `"self_normalized"` | self-normalizer | self-normalizer | none | that of the self-normalized statistic, as in `dm_test` |

Rejection rates when the hypothesis holds, one-sided at 5%, on the design of [#175](https://github.com/brandon-behring/temporalcv/issues/175) (2,000 samples; script and outputs in `docs/audits/evidence_2.6.0/cw_test/`):

| `h` | forecasts | 2.5.0 | `"hac"` | `"clark_west"` |
|---:|---:|---:|---:|---:|
| 4 | 100 | 0.080 | 0.049 | 0.075 |
| 4 | 400 | 0.073 | 0.042 | 0.059 |
| 8 | 100 | 0.068 | 0.049 | 0.078 |
| 8 | 400 | 0.065 | 0.036 | 0.059 |

On the DGP 2 of Clark and West (80 observations in each regression, `h = 4`, 10,000 samples),
`"clark_west"` rejects at nominal 0.10 in 0.150, 0.110, 0.103 and 0.096 of samples with P = 40, 80,
120 and 160 (37, 77, 117 and 157 forecasts), where their Table 6 reports 0.156, 0.118, 0.106 and
0.105. Their bandwidth `1.5h` is read as Newey and West's number of lags, a whole number: at the
even horizons of their tables `L = 1.5h`, and at an odd horizon the integer part keeps the
estimate from going negative. Reading it as weights `1 − j/(1.5h)` instead changes no rate by
more than 0.006. With few forecasts the default rejects too often as well: on DGP 2 with P = 40,
in 0.072 of samples at 5% and 0.123 at 10%.

**Changed in 2.6.0** ([#175](https://github.com/brandon-behring/temporalcv/issues/175), [#179](https://github.com/brandon-behring/temporalcv/issues/179)): the default variance at `h > 1` is that of `dm_test`;
2.5.0 weighted the autocovariances `1 − k/h` with divisors `n − k`. The errors and forecasts are
divided by a power of two before any square, the mean is removed in two passes, and an adjusted
differential that does not vary beyond the precision of its inputs has zero variance, as in
`dm_test`: a constant differential of −0.18 gave −3.55e16 with p = 0, and now warns and returns
`nan` with p = 1. Infinite inputs raise `ValueError`, and `horizon` must be a whole number below `n`.

**Example: Comparing AR(2) vs AR(1)**:

```python
from temporalcv import cw_test, dm_test
import numpy as np

# AR(2) is unrestricted, AR(1) is restricted (nested)
result = cw_test(
    errors_unrestricted=ar2_errors,
    errors_restricted=ar1_errors,
    predictions_unrestricted=ar2_preds,
    predictions_restricted=ar1_preds,
    alternative="less",  # Test if AR(2) is better
)

print(f"CW statistic: {result.statistic:.3f}")
print(f"P-value: {result.pvalue:.4f}")
print(f"Adjustment: {result.adjustment_magnitude:.4f}")

# Compare with DM test to see bias
dm_result = dm_test(errors_1=ar2_errors, errors_2=ar1_errors, alternative="less")
print(f"DM p-value: {dm_result.pvalue:.4f} (may be biased for nested models)")
print(f"CW p-value: {result.pvalue:.4f} (corrected)")
```

**Key Insight**: With equal forecasts the adjustment is zero, and under `"hac"` the statistic is that of `dm_test`: of `dm_test(..., harvey_correction=False)` at `h = 1`, and with the factor at `h > 1`. The p-values of `cw_test` come from the normal distribution under `"hac"` and `"clark_west"` and from Lobato's (2001) under `"self_normalized"`; those of `dm_test` come from Student's t when `harvey_correction` is true. For nested models with extra parameters, CW removes the bias that makes the unrestricted model appear worse.

**Reference**: Clark, T.E. & West, K.D. (2007). *Approximately normal tests for equal predictive accuracy in nested models*. Journal of Econometrics 138(1), 291-311.

---

### `compute_hac_variance` (deprecated)

```{deprecated} 2.5.0
`compute_hac_variance` warns with `FutureWarning` and will be removed in 3.0.0. Use
[`long_run_covariance`](hac.md), which returns the long-run variance; divide it by `n`
for the variance of the mean.
```

```python
import numpy as np
from temporalcv import long_run_covariance

rng = np.random.default_rng(0)
noise = rng.standard_normal(201)
d = noise[1:] + 0.6 * noise[:-1]          # an MA(1) loss differential, 200 rows

omega = long_run_covariance(d, bandwidth=3)[0, 0]
variance_of_mean = omega / len(d)
print(f"{variance_of_mean:.6f}")           # 0.012187
```

The two are not equal:

| | `compute_hac_variance(d, bandwidth=m)` | `long_run_covariance(d, bandwidth=m)[0, 0] / n` |
|---|---|---|
| Lag-`j` autocovariance | sum divided by `n − j` | sum divided by `n` |
| Can be negative | yes: 621 of 24,000 white-noise series of 8 to 40 rows, 2 to 6 lags | no |
| Value on the series above, `m = 3` | 0.012220 | 0.012187 |
| Default number of lags | `floor(4 · (n/100)^(2/9))`, at least 1 | the `"newey_west"` rule of `optimal_bandwidth` |

`dm_test`, `cw_test` and `compute_dm_influence` used the first estimator through 2.5.0; since
2.6.0 they use the variance described under [`dm_test`](#dm_test), which is neither. `cw_test`
also offers the estimator of Clark and West (2007) as `variance_method="clark_west"`.
`reality_check_test` and `spa_test` used it through 2.5.0; they are delegated to arch now and
use neither.

---

### `compute_self_normalized_variance`

Compute self-normalized variance using partial sums [T1].

```python
def compute_self_normalized_variance(d: np.ndarray) -> float
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `d` | `np.ndarray` | required | Series (typically loss differential) |

**Returns**: The self-normalizer `V` (always >= 0)

**Notes**:
- Uses partial sums: `S_k = cumsum(d - mean(d))`
- Formula: `V_n = (1/n²) * sum(S_k²)`
- The mean is removed in two passes, after `d` is divided by a power of two near its largest
  value, in double precision at least: a wider type, such as `np.longdouble`, keeps its digits.
  A result beyond the range of floats overflows or underflows as `np.errstate` says; values
  that vanish on the way are ignored
- `V_n` is of the order of the long-run variance, not of the variance of the mean. The test
  statistic is `sqrt(n) * mean(d) / sqrt(V_n)`, compared with the critical values 5.321, 6.738
  and 9.988 (two-sided, at 10%, 5% and 1%)
- Cannot be negative (unlike HAC)
- No bandwidth selection required

**Compared with HAC**:
- ✓ No bandwidth selection required
- ✓ Cannot be negative
- ✓ Less size distortion under strong autocorrelation
- ✗ Lower power than a well-chosen HAC bandwidth

---

## Many Models Against One Benchmark

`reality_check_test` (White 2000) and `spa_test` (Hansen 2005) test whether any of several
models beats a benchmark, with a p-value that accounts for the search over models. Both need
arch: `pip install "temporalcv[arch]"`. Without it they raise `ImportError` naming the extra.

| | `reality_check_test` | `spa_test` |
|---|---|---|
| Statistic | `max_k √n · mean(d_k)`, in the units of the loss | `max_k √n · mean(d_k) / ω_k`, studentized |
| Bootstrap | every model recentred at zero | a model that is clearly worse keeps its negative mean, so it seldom sets the maximum |
| Weakness | one poor or noisy model can hide a better one | none of that kind |
| Computed by | `arch.bootstrap.SPA(studentize=False)`, upper p-value | `arch.bootstrap.SPA` |

`d_k` is the benchmark's loss minus the loss of model `k`, and `ω_k²` is the long-run variance
that the stationary bootstrap implies for it.

### `spa_test` and `SPATestResult`

```python
import numpy as np
from temporalcv.statistical_tests import spa_test

rng = np.random.default_rng(0)
benchmark_errors = rng.normal(0.0, 1.0, 300)
model_errors = {
    "better": rng.normal(0.0, 0.8, 300),
    "equal": rng.normal(0.0, 1.0, 300),
    "poor": rng.normal(0.0, 1.5, 300),
}

result = spa_test(benchmark_errors=benchmark_errors, model_errors_dict=model_errors, n_bootstrap=2000, rng=0)
print(result.best_model)            # better
print(result.pvalue < 0.05)         # True
print(result.pvalue_lower <= result.pvalue <= result.pvalue_upper)  # True
```

| Field | Meaning |
|---|---|
| `pvalue` | The consistent p-value, the one Hansen recommends. Equal to `pvalue_consistent` |
| `pvalue_lower` | Every model that is worse than the benchmark in sample keeps its negative mean in the bootstrap. Liberal |
| `pvalue_upper` | Every model is recentred at zero. Conservative |
| `statistic`, `individual_statistics` | The largest studentized mean loss differential, and each model's |
| `best_model` | The model with the lowest mean loss |
| `mean_losses` | Mean loss of each model, and of the benchmark under the key `"benchmark"` |
| `block_length`, `n_bootstrap`, `n` | What was used (`block_length` was `block_size` before 2.6.0) |

**Options.**
- `loss`: `"squared"` or `"absolute"`.
- `block_length`: the mean block length of the stationary bootstrap (`block_size` before 2.6.0).
  The default is `max(floor(√n), horizon)`. A block shorter than `horizon` raises `ValueError`: the loss differential of an
  `h`-step forecast is autocorrelated up to lag `h − 1`.
- `rng`: an integer seed or a `numpy.random.Generator` (`random_state` before 2.6.0).

**Refused with `ValueError`:** fewer than 30 observations; a model whose loss differential is
constant up to the rounding error of the losses (for example a copy of the benchmark); a model
named `"benchmark"`; errors that are missing or infinite; a model whose loss differential varies
by less than 1e-100 of the largest loss in the data.

**Two conventions are arch's and differ from Hansen's paper.** arch estimates the standard error
again in each bootstrap draw, and it does not floor the statistic at zero.

**Units.** Multiplying every error by a power of two changes no p-value and not the studentized
statistic; another constant changes them only by its rounding. The largest absolute error must be
at most 1e150, and at least 1e-140 with squared loss or 1e-280 with absolute loss; outside that
range the functions raise `ValueError` and ask for another unit.

**Losses with few distinct values.** With 0/1 losses, or any loss differential that takes fewer
than 20 distinct values or is one value in at least 90% of the periods, a bootstrap draw can equal
the observed statistic exactly. arch counts such a tie as not exceeding it, so the p-value leaves
the ties out, and the functions warn. The two conditions are a heuristic. The effect is
largest when few observations differ: with a differential of −1, 0 or 1 whose mean is 0,
multiplying the errors by 0.1 (which breaks the ties by rounding) moves the p-value by 0.14 when
10 of 500 observations are not zero, and by 0.03 when 250 are.

**arch 9.0 or later** is required at the call; an older arch raises `ImportError`.

### `reality_check_test` and `RealityCheckResult`

The same arguments and checks as `spa_test`. The result has one `pvalue`; `statistic` and
`individual_statistics` are `√n` times the mean loss differentials, not studentized.

```python
import numpy as np
from temporalcv.statistical_tests import reality_check_test

rng = np.random.default_rng(0)
benchmark_errors = rng.normal(0.0, 1.0, 300)
model_errors = {"better": rng.normal(0.0, 0.8, 300), "equal": rng.normal(0.0, 1.0, 300)}

result = reality_check_test(benchmark_errors=benchmark_errors, model_errors_dict=model_errors, n_bootstrap=2000, rng=0)
print(result.best_model, result.pvalue < 0.05)   # better True
```

### What changed in 2.6.0

Through 2.5.0 both functions were computed in-house and were wrong (the numbers are in the
changelog): the main p-value of `spa_test` could not reject, both statistics were `√n` too
large, and `reality_check_test` was studentized. Results for a given seed differ from 2.5.0.

---

## Multi-Horizon Comparison

### `MultiHorizonResult`

Result from comparing two models across multiple forecast horizons.

```python
@dataclass(frozen=True)
class MultiHorizonResult:
    horizons: Tuple[int, ...]              # Forecast horizons tested
    dm_results: Dict[int, DMTestResult]    # h -> DM test result
    model_1_name: str                      # Name of model 1
    model_2_name: str                      # Name of model 2
    n_per_horizon: Dict[int, int]          # Sample size per horizon
    loss: str                              # Loss function used
    alternative: str                       # Alternative hypothesis
    alpha: float                           # Significance level
```

**Properties**:

| Property | Type | Description |
|----------|------|-------------|
| `significant_horizons` | `List[int]` | Horizons where p < alpha |
| `first_insignificant_horizon` | `Optional[int]` | First h, in increasing order, where p ≥ alpha |
| `best_horizon` | `int` | Horizon with smallest p-value |
| `degradation_pattern` | `str` | "consistent" \| "degrading" \| "none" \| "irregular" |

The tests of the horizons are separate tests, not adjusted for their number, and these properties
describe their p-values. A horizon where the test does not reject is not evidence that model 1 has
lost its advantage there: a small advantage, or few errors, also gives a large p-value.

**Methods**:

| Method | Returns | Description |
|--------|---------|-------------|
| `get_pvalues()` | `Dict[int, float]` | P-values for each horizon |
| `get_statistics()` | `Dict[int, float]` | DM statistics for each horizon |
| `summary()` | `str` | Human-readable summary |
| `to_markdown()` | `str` | Markdown table format |

---

### `compare_horizons`

Run the DM test at each horizon, on the errors of that horizon: `errors_1[h]` and `errors_2[h]`
are the errors of the two models' forecasts made `h` periods ahead, and the result at `h` is
`dm_test(errors_1=errors_1[h], errors_2=errors_2[h], horizon=h)`.

```{versionchanged} 2.6.0
`errors_1` and `errors_2` map each horizon to its errors, and `horizons` defaults to their
horizons ([#118](https://github.com/brandon-behring/temporalcv/issues/118)). Release 2.5.0 took one
pair of error series and tested that same pair at every `h`, changing only the bandwidth and the
small-sample factor, so that a "degrading" pattern or a first insignificant horizon could come from
one series alone. One pair of arrays now raises unless `horizons` names one horizon.
```

```python
def compare_horizons(
    errors_1: Mapping[int, ArrayLike] | ArrayLike,
    errors_2: Mapping[int, ArrayLike] | ArrayLike,
    horizons: Sequence[int] | None = None,
    *,
    loss: Literal["squared", "absolute"] = "squared",
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float = 0.05,
    harvey_correction: bool = True,
    variance_method: Literal["hac", "self_normalized"] = "hac",
    model_1_name: str = "Model",
    model_2_name: str = "Baseline",
) -> MultiHorizonResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `errors_1` | `Mapping[int, ArrayLike]` | required | Errors of model 1 (candidate) at each horizon; one array is the errors of the one horizon `horizons` names |
| `errors_2` | `Mapping[int, ArrayLike]` | required | Errors of model 2 (baseline), at the same horizons |
| `horizons` | `Sequence[int] \| None` | `None` | Horizons to test, in the order of the result; by default those of the mappings, in increasing order |
| `loss` | `str` | `"squared"` | Loss function for DM test |
| `alternative` | `str` | `"two-sided"` | Alternative hypothesis |
| `alpha` | `float` | `0.05` | Significance level |
| `harvey_correction` | `bool` | `True` | Apply small-sample adjustment |
| `variance_method` | `str` | `"hac"` | Variance estimation method |
| `model_1_name` | `str` | `"Model"` | Name for model 1 |
| `model_2_name` | `str` | `"Baseline"` | Name for model 2 |

**Returns**: `MultiHorizonResult`

**Raises**: `ValueError` if one array each is given with several horizons or none, the mappings
hold different horizons, `horizons` is empty, names a horizon twice or one the mappings do not
hold, or a horizon is below 1; `TypeError` if one argument is a mapping and the other is not, or a
horizon is not a whole number.

**Example**:

```python
import numpy as np
from temporalcv.statistical_tests import compare_horizons

rng = np.random.default_rng(0)
horizons = (1, 2, 4, 8, 12)
# The errors of each horizon: the model's grow with h, the baseline's do not
model_errors = {h: rng.normal(0.0, 0.6 + 0.08 * h, 200) for h in horizons}
baseline_errors = {h: rng.normal(0.0, 1.0, 200) for h in horizons}

result = compare_horizons(
    errors_1=model_errors, errors_2=baseline_errors,
    alternative="less",  # Test if model is better
)

print(result.significant_horizons)         # [1, 2]
print(result.first_insignificant_horizon)  # 4
print(result.degradation_pattern)          # degrading

# Print results table
print(result.to_markdown())
```

**Degradation Patterns**:

| Pattern | Definition |
|---------|------------|
| `consistent` | All horizons significant |
| `degrading` | p-values increase with the horizon, with one decrease allowed |
| `none` | No significant horizons |
| `irregular` | More than one decrease |

---

### `MultiModelHorizonResult`

Result from comparing multiple models across multiple horizons.

```python
@dataclass(frozen=True)
class MultiModelHorizonResult:
    horizons: Tuple[int, ...]                           # Horizons tested
    model_names: Tuple[str, ...]                        # Model names
    pairwise_by_horizon: Dict[int, MultiModelComparisonResult]  # h -> comparison
    alpha: float                                        # Significance level
```

**Properties**:

| Property | Type | Description |
|----------|------|-------------|
| `best_model_by_horizon` | `Dict[int, str]` | Best model at each horizon |
| `consistent_best` | `Optional[str]` | Model winning all horizons, or None |

---

### `compare_models_horizons`

Compare several models at each horizon, on the errors of that horizon: at `h`, the result is
`compare_multiple_models` on the errors of every model at `h`, pairwise DM tests with Holm's
correction. Changed in 2.6.0, as `compare_horizons`.

```python
def compare_models_horizons(
    errors_dict: Mapping[str, Mapping[int, ArrayLike] | ArrayLike],
    horizons: Sequence[int] | None = None,
    *,
    loss: Literal["squared", "absolute"] = "squared",
    alpha: float = 0.05,
    harvey_correction: bool = True,
) -> MultiModelHorizonResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `errors_dict` | `Mapping[str, Mapping[int, ArrayLike]]` | required | Model name → its errors at each horizon; arrays are the errors of the one horizon `horizons` names |
| `horizons` | `Sequence[int] \| None` | `None` | Horizons to test; by default those of the mappings, in increasing order |
| `loss` | `str` | `"squared"` | Loss function |
| `alpha` | `float` | `0.05` | Family-wise level of the comparisons at each horizon |
| `harvey_correction` | `bool` | `True` | Apply small-sample adjustment |

**Returns**: `MultiModelHorizonResult`

**Example**:

```python
import numpy as np
from temporalcv.statistical_tests import compare_models_horizons

rng = np.random.default_rng(1)
horizons = (1, 4, 12)
errors = {
    "ARIMA": {h: rng.normal(0.0, 0.7 + 0.03 * h, 200) for h in horizons},
    "RF": {h: rng.normal(0.0, 0.6 + 0.06 * h, 200) for h in horizons},
    "Naive": {h: rng.normal(0.0, 1.0, 200) for h in horizons},
}

result = compare_models_horizons(errors)

# Check if one model consistently wins
if result.consistent_best:
    print(f"Consistent winner: {result.consistent_best}")
else:
    print("Best model varies by horizon:")  # here: ARIMA at 1 and 4, Naive at 12
    for h, model in result.best_model_by_horizon.items():
        print(f"  h={h}: {model}")
```

---

## References

**[T1] Core Statistical Methods**:

- Diebold, F.X. & Mariano, R.S. (1995). "Comparing Predictive Accuracy." *Journal of Business & Economic Statistics*, 13(3), 253-263. [DOI: 10.1080/07350015.1995.10524599](https://doi.org/10.1080/07350015.1995.10524599)

- Harvey, D., Leybourne, S., & Newbold, P. (1997). "Testing the Equality of Prediction Mean Squared Errors." *International Journal of Forecasting*, 13(2), 281-291. [DOI: 10.1016/S0169-2070(96)00719-4](https://doi.org/10.1016/S0169-2070(96)00719-4)

- Pesaran, M.H. & Timmermann, A. (1992). "A Simple Nonparametric Test of Predictive Performance." *Journal of Business & Economic Statistics*, 10(4), 461-465. [DOI: 10.1080/07350015.1992.10509922](https://doi.org/10.1080/07350015.1992.10509922)

- Newey, W.K. & West, K.D. (1987). "A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix." *Econometrica*, 55(3), 703-708. [DOI: 10.2307/1913610](https://doi.org/10.2307/1913610)

- Shao, X. (2010). "A Self-Normalized Approach to Confidence Interval Construction in Time Series." *Journal of the Royal Statistical Society: Series B*, 72(3), 343-366. [DOI: 10.1111/j.1467-9868.2009.00737.x](https://doi.org/10.1111/j.1467-9868.2009.00737.x)

- Lobato, I.N. (2001). "Testing That a Dependent Process Is Uncorrelated." *Journal of the American Statistical Association*, 96(455), 1066-1076. [DOI: 10.1198/016214501753208726](https://doi.org/10.1198/016214501753208726)

- Giacomini, R. & White, H. (2006). "Tests of Conditional Predictive Ability." *Econometrica*, 74(6), 1545-1578. [DOI: 10.1111/j.1468-0262.2006.00718.x](https://doi.org/10.1111/j.1468-0262.2006.00718.x)

- Giacomini, R. & White, H. (2003). "Tests of Conditional Predictive Ability." Working paper, University of California, San Diego, April 2003. Sections 3.2 to 3.4 and Table 1 were read for the multi-step `gw_test`; its section and equation numbers are those cited on this page.
