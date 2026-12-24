# SPECIFICATION.md - temporalcv

**Version**: 2.5.0 | **Last Updated**: 2026-12-21
**Status**: AUTHORITATIVE (changes require Amendment Process)

This document freezes all parameters, thresholds, and mathematical definitions. Changes must follow the [Amendment Process](#amendment-process) below.

---

## 1. Gate Thresholds

### 1.1 Suspicious Improvement Gate [T3]

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `threshold` | 0.20 (20%) | >20% improvement over baseline = "too good to be true" |
| `warn_threshold` | 0.10 (10%) | 10-20% improvement = proceed with caution |

**Source**: Empirical heuristic from myga-forecasting-v2 postmortem.

**Formula**:
```
improvement = (baseline_error - model_error) / baseline_error
HALT if: improvement > 0.20
WARN if: 0.10 < improvement <= 0.20
PASS if: improvement <= 0.10
```

### 1.2 Signal Test (Shuffled Target) [T1/T3]

`predictive_signal_test` asks whether the model has signal, and returns the finding as `has_signal`.
`to_gate()` turns it into a gate that is PASS with signal (expected of a model that works) and WARN
without. `to_gate(on_signal="halt")` gives HALT with signal and PASS without, the gate of
`gate_signal_verification`, which is deprecated since 2.6.0 and removed in 3.0.0. The test supports
two statistical methods:

#### Method: `"permutation"` (default, recommended) [T1]

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `method` | "permutation" | True permutation test with p-value [Phipson & Smyth 2010] |
| `alpha` | 0.05 | Standard significance level |
| `n_shuffles` | 100 (default) | Min p-value of 0.0099, sufficient for α=0.05 |
| `strict` | False | If True, uses n_shuffles=199 for p-value resolution of 0.005 |

**Interpretation**: If model beats shuffled targets at p < α, the model has detected signal. Signal may be a legitimate temporal pattern OR data leakage — signal means investigate, not "leakage confirmed".

**Formula** (per Phipson & Smyth 2010):
```
p-value = (1 + count(shuffled_mae <= model_mae)) / (1 + n_shuffles)
signal if: p-value < alpha
```

The smallest p-value is 1 / (1 + n_shuffles), so signal at α=0.05 needs n_shuffles ≥ 20. With fewer, the test warns.

#### Method: `"effect_size"` (fast, heuristic) [T3]

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `method` | "effect_size" | Compare improvement ratio to threshold |
| `threshold` | 0.05 (5%) | Improvement over shuffled above which the model has signal |
| `n_shuffles` | 5 (default) | Balance between accuracy and runtime |

**Interpretation**: If model improves by more than threshold over shuffled, the model has signal — investigate whether legitimate or leakage.

**Formula**:
```
improvement_ratio = 1 - (model_mae / mean_shuffled_mae)
signal if: improvement_ratio > threshold
```

**Method Selection Guide**:
- Use `"permutation"` (default) for rigorous statistical testing and publication
- Use `"effect_size"` for quick sanity checks during development

### 1.3 Synthetic AR(1) Gate [T1]

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `phi` | 0.95 | High persistence coefficient (typical of financial data) |
| `n_samples` | 500 | Sufficient for reliable AR(1) estimation |
| `tolerance` | 1.5 | Allow 1.5x margin for finite-sample variation |

**Theoretical Bound** (for AR(1) process):
```
Optimal MAE = sigma * sqrt(2/pi) ≈ 0.798 * sigma

HALT if: model_MAE < theoretical_MAE / tolerance
       = model_MAE < 0.798 * sigma / 1.5
       ≈ model_MAE < 0.532 * sigma
```

### 1.4 Temporal Boundary Gate [T2]

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `required_gap` | horizon + extra_gap | Total separation must equal or exceed forecast horizon |

**Semantics** (v1.0.0+):
```
total_separation = horizon + extra_gap

Where:
- horizon: Minimum required separation for h-step forecasting
- extra_gap: Additional safety margin (default: 0)

Examples:
- horizon=5, extra_gap=0  → total_separation=5 (minimum safe)
- horizon=5, extra_gap=2  → total_separation=7 (with safety margin)
```

**Formula**:
```
HALT if: actual_gap < (horizon + extra_gap)
PASS if: actual_gap >= (horizon + extra_gap)

For all splits: train_idx[-1] + (horizon + extra_gap) < test_idx[0]
```

---

## 2. Move Threshold Parameters [T2]

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `percentile` | 70.0 | 70th percentile of |actuals| defines "significant" move |

**Move Classification**:
```
UP:   actual > threshold
DOWN: actual < -threshold
FLAT: |actual| <= threshold
```

**Source**: myga-forecasting-v2 Phase 11 analysis. Provides ~30% moves, ~70% flat periods.

**Critical**: Threshold MUST be computed from training data only to prevent regime threshold leakage.

---

## 3. Statistical Test Parameters

### 3.1 Diebold-Mariano Test [T1]

| Parameter | Default | Reference |
|-----------|---------|-----------|
| `alpha` | 0.05 | Standard significance level |
| `alternative` | "two-sided" | Test for any difference |
| `loss_type` | "squared" | Squared loss (MSE comparison) |

**Bandwidth Selection** (Andrews 1991):
```
bandwidth = floor(4 * (n/100)^(2/9))
```

For h-step forecasts: `bandwidth = h - 1` (MA(h-1) structure).

**Reference**: Diebold & Mariano (1995). *Comparing predictive accuracy*. JBES 13(3).

### 3.2 Harvey Adjustment [T1]

For small samples, apply Harvey et al. (1997) correction:
```
DM_adj = DM * sqrt((n + 1 - 2h + h(h-1)/n) / n)
```

**Reference**: Harvey, Leybourne & Newbold (1997). *Testing equality of prediction MSE*. IJF 13(2).

### 3.3 HAC Variance Estimation [T1]

**Bartlett Kernel**:
```
w(j) = 1 - |j| / (bandwidth + 1)    if |j| <= bandwidth
w(j) = 0                             otherwise
```

**HAC Variance Formula**:
```
V_hat(d_bar) = (1/n) * [gamma_0 + 2 * sum_{j=1}^{bandwidth} w(j) * gamma_j]
```

**Reference**: Newey & West (1987). *HAC covariance matrix*. Econometrica 55(3).

### 3.4 Self-Normalized Statistic [T1]

Alternative to HAC that eliminates bandwidth selection and cannot produce a negative normalizer.

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `variance_method` | "hac" | Backward compatible default |

**Formula** (partial sums approach):
```
d_demeaned = d_t - d_bar
S_k = sum_{t=1}^{k} d_demeaned_t    (partial sums, k = 1,...,n)
V_n^SN = (1/n²) * sum_{k=1}^{n} S_k²
t_SN   = sqrt(n) * d_bar / sqrt(V_n^SN)
```

`V_n^SN` is of the order of the long-run variance, not of the variance of the mean, so the
statistic carries the factor `sqrt(n)`.

**Critical Values** [T1] (non-standard limiting distribution):
| α | Two-sided | One-sided |
|---|-----------|-----------|
| 0.01 | 9.988 | 8.572 |
| 0.05 | 6.738 | 5.331 |
| 0.10 | 5.321 | 3.876 |

**Note**: Critical values are NOT from N(0,1). The limit of `t_SN` is W(1) / sqrt(∫₀¹ B(r)² dr),
with W a Brownian motion and B its bridge. The two-sided values are the square roots of
Lobato's (2001, Table 1) 28.31, 45.40 and 99.76. The one-sided values come from a recorded
simulation of 400,000 paths of 2,000 steps
(`docs/audits/2026-12-08/evidence/resolve/r3_sn_critical_values.py`).

**P-values**: interpolated linearly between points of the tail. Each alternative uses its own
column above, the other column at the matching level (a one-sided value at α is a two-sided point
at 2α), and three further two-sided points from a simulation of 4,000,000 paths of 2,000 steps:
11.42, 13.25 and 14.62 at 0.005, 0.002 and 0.001. The p-value is exact at the tabulated values
and an upper bound elsewhere, since the tail is convex. A two-sided p-value is never reported
below 0.001, nor a one-sided one below 0.0005.

**Trade-offs vs HAC**:
- ✓ No bandwidth selection required
- ✓ Cannot produce a negative normalizer
- ✓ Less size distortion under strong autocorrelation
- ✗ Lower power than a well-chosen HAC bandwidth (Shao 2010)

**When to Use**:
- Uncertain about bandwidth selection
- Long forecast horizons where HAC may be unreliable

**Reference**: Shao (2010). *Self-normalized CI construction*. JRSSB 72(3). Lobato (2001). JASA 96(455), 1066-1076.

### 3.5 Pesaran-Timmermann Test [T1]

**2-Class Mode** (academically validated):
```
p_star    = p_y * p_x + (1 - p_y) * (1 - p_x)
V(p_hat)  = p_star * (1 - p_star) / n
V(p_star) = (2 p_y - 1)² p_x (1 - p_x) / n + (2 p_x - 1)² p_y (1 - p_y) / n
            + 4 p_y p_x (1 - p_y)(1 - p_x) / n²
PT = (p_hat - p_star) / sqrt(V(p_hat) - V(p_star))
```

`V(p_star)` is subtracted, because `p_star` is estimated from the same sample. If the
predicted or the actual direction never changes the difference is zero: the test warns and
returns `nan` with a p-value of 1. A period whose actual or predicted value is zero has no
direction and is left out, with a warning (section 1 assumes neither series is zero); at least
30 periods must remain. With balanced signs, n = 200 and zero predictions drawn independently in
up to 30% of periods, the size at 5% is 0.047 to 0.053. Where the number of correct forecasts
takes few values, the test warns: see *Coarse tables* below.

**3-Class Mode** [T1] (`move_threshold` given; Pesaran & Timmermann 1992, section 2):
```
P_ij = share of periods with actual class i and predicted class j   (classes up, flat, down)
S_n  = sum_i (P_ii - P_i. P_.i)
g_ij = [i = j] - P_.i - P_j.                       (the derivative of S_n with respect to P_ij)
V    = sum_ij p_ij g_ij² - (sum_ij p_ij g_ij)²     (delta method)
       p_ij = P_i. P_.j   under independence        (variance_method="independence", the default)
       p_ij = P_ij        at the observed shares    (variance_method="observed", the paper's Table 2)
s_n  = sqrt(n) S_n / sqrt(V)
```

Every observation counts: a value within the threshold, the endpoints included, is flat. The
default takes the variance under independence, as the 2-class mode does. On a 2-by-2 table
section 1's variance of `p_hat - p_star` is `V (n - 1)/n²`, against `V/n` for `S_n` here, so on a
table without flat values the 3-class statistic is the 2-class one times `sqrt((n - 1)/n)` (5.41
against 5.44 on the paper's CBI counts). Under independence `V/(n - 1)` is exactly the variance of
`S_n` over the permutations of the predicted classes with the counts of each class held fixed,
so `s_n = sqrt(n/(n - 1)) (D - E D) / sd(D)`, with `D` the number of correct forecasts: a
normal approximation to the exact conditional test (Fisher's, with two classes), larger than the
standardized `D` by the factor `sqrt(n/(n - 1))`. That test is exact where, given the counts, every order of the predicted classes is equally likely, as under independence with class probabilities that do not change over time; where both series trend, neither its p-value nor the normal one holds. The paper took
the variance at the observed shares: on its Table 1 (the INSEE survey, n = 1628) that
gives s_n² = 284.68 against the 285.6 printed in Table 2 (the default gives 336.90); Pearson's
chi-square of the printed table misses its printed 410.7 by the same 0.3%.

`V` is computed from the counts in integers, so a zero variance is decided exactly. It is zero
where `g_ij` takes one value on every cell with `p_ij > 0`, and the statistic is then undefined:
the test warns and returns `nan`. Under independence that happens only where a class never
changes, and the p-value is 1. At the observed shares it happens also on tables where both
series change class, which can hold strong evidence either way: every forecast right with the
classes equally frequent, every forecast wrong in a cycle with the classes equally frequent, or
`[[20, 0, 0], [0, 0, 5], [0, 5, 0]]` (rows actual; exact conditional p-value 0.020; by default
s_n = 2.449, p = 0.0072). The p-value is then `nan` too, and the warning gives the default's
statistic and p-value. Near such tables that variance is small and the statistic large, and
nothing warns: `[[19, 1, 0], [0, 0, 5], [0, 5, 0]]` gives p = 4.4e-20 at the observed shares,
0.016 by default and 0.036 exactly.

**Coarse tables** (2 and 3 classes, either variance). Where one class dominates either series,
`D` takes few values over the permutations and the normal p-value can be far from the exact one
in either direction: `[[24, 3, 1], [1, 0, 0], [0, 0, 1]]` gives 0.033 by default and 0.187 at the
observed shares, against an exact 0.167. Where the two series use two classes between them, as
in the 2-class mode always, `D = 2 T_00 + n - r_0 - c_0` moves in steps of 2; otherwise in steps
of 1. Where `sd(D)` is above 0 and below one step and the statistic is finite, the test warns and
names an exact conditional test of `D`; after a zero variance at the observed shares it warns too
where the default's p-value, quoted in that warning, is coarse. The threshold is a heuristic:
`[[1, 0, 0], [0, 1, 0], [9, 9, 10]]` has `sd(D) = 1.14` and no warning, yet gives 0.038 by
default against an exact 0.115 (#200). In the size simulations the default rejected in 0 to
0.098 of the draws so warned (where they were at least 1% of a cell) and in 0 to 0.072 of the
others; `"observed"` in up to 0.288 of the draws so warned.

Size at 5% under independence (`docs/audits/evidence_2.6.0/pt_three_class/`, 20,000 draws a
cell, n = 30 to 1,000; shares of up, flat and down): with the same moderate shares in both series
(1/3 each; 20/60/20; 60/30/10), 0.048 to 0.057 by default and 0.041 to 0.049 with `"observed"`;
with very skewed shares in both (85/10/5), 0.076 at n = 30 falling to 0.056 by default, and 0.008
to 0.036 with `"observed"`; with different shares (1/3 each against 20/60/20; 70/20/10 against
10/20/70), 0.049 to 0.056 by default and 0.047 to 0.066 with `"observed"`; with opposed shares and
no flat values (80/0/20 against 20/0/80), 0.020 to 0.049 by default, and with `"observed"` 0.205
at n = 30, 0.145 at 50 and 0.081 at 100; with 80/0/20 and 90/0/10 in both, 0.053 to 0.064 and
0.055 to 0.088 by default, 0.023 to 0.044 and 0.002 to 0.029 with `"observed"`. The 2-class test
on the same draws rejects at similar rates (0.020 to 0.049; 0.053 to 0.066; 0.055 to 0.089). Its
statistic is larger by `sqrt(n/(n - 1))`, so near the level the two can decide differently:
`[[11, 31], [0, 8]]` gives p = 0.0489 with two classes and 0.0506 with three.

The normal approximation assumes serially independent periods.

**Reference**: Pesaran & Timmermann (1992). *Simple nonparametric test*. JBES 10(4).

### 3.6 Giacomini-White Test [T1]

Tests *conditional* predictive ability: can past loss differentials predict which model will be better in the future?

| Parameter | Default | Reference |
|-----------|---------|-----------|
| `n_lags` | 1 | Number of lags in conditioning set (τ) |
| `min_n` | 50 | Minimum effective sample size (after lag adjustment) |
| `loss` | "squared" | Loss function for comparison |
| `alternative` | "two-sided" | Hypothesis direction |

**Algorithm** (Giacomini & White 2006, Theorem 1):
```
1. Compute loss differential: d_t = L(e1_t) - L(e2_t)
2. Construct instrument matrix: X = [1, d_{t-1}, ..., d_{t-τ}]
3. Form Z_t = X_t × d_t (the loss differential is not demeaned)
4. Regress 1 on Z via OLS
5. Compute GW = T × R², with the uncentered R²
6. P-value from χ²(q) where q = 1 + τ
```

The constant in X carries the unconditional moment E[d_t] = 0, so a difference in average
loss alone also rejects. The statistic is a Wald test and has no direction; the one-sided
alternatives are a heuristic that halves the p-value when the mean loss differential has
the stated sign. The test is valid for one-step forecasts only.

**Interpretation Table**:
| DM Result | GW Result | Interpretation |
|-----------|-----------|----------------|
| Not sig   | Not sig   | No difference in predictive ability |
| Sig       | Sig       | Model unconditionally and conditionally better |
| Sig       | Not sig   | Better on average, but not predictably |
| Not sig   | **Sig**   | **Equal average, but performance is predictable!** |

**Key Insight**: R² measures predictability of the loss differential. High R² means forecasters could improve by switching between models based on recent relative performance.

**n_lags Selection**:
- Default τ=1 is canonical (Giacomini & White 2006)
- Support τ ∈ {1,...,10} to avoid overfitting
- Guard: n_lags < n // 10 to prevent degrees-of-freedom exhaustion

**Reference**: Giacomini, R. & White, H. (2006). *Tests of Conditional Predictive Ability*. Econometrica 74(6), 1545-1578.

### 3.7 Multi-Horizon Comparison [T1]

Compare models at several forecast horizons, each on its own errors: the errors of every model map each horizon to the errors of its forecasts made that many periods ahead, and the result at `h` is the DM test (or the comparison of several models) on the errors of `h`. The tests of the horizons are separate and not adjusted for their number; the first horizon where the test does not reject describes the p-values, not a horizon beyond which a model's advantage disappears.

| Parameter | Default | Reference |
|-----------|---------|-----------|
| `horizons` | None | The horizons of the errors, which map each horizon to its errors |
| `alpha` | 0.05 | Significance level |
| `harvey_correction` | True | Small-sample adjustment |
| `variance_method` | "hac" | HAC or self-normalized |

**Functions**:
- `compare_horizons()`: Two-model comparison across horizons
- `compare_models_horizons()`: Multi-model comparison across horizons

**Degradation Patterns** (from `MultiHorizonResult.degradation_pattern`):
| Pattern | Definition |
|---------|------------|
| `consistent` | All horizons significant |
| `degrading` | p-values increase with the horizon, with one decrease allowed |
| `none` | No significant horizons |
| `irregular` | More than one decrease |

**Key Metrics**:
- `significant_horizons`: List of h where p < alpha
- `first_insignificant_horizon`: First h where significance is lost
- `best_horizon`: h with smallest p-value
- `best_model_by_horizon`: (multi-model) Best model at each horizon

**Reference**: Extends Diebold, F.X. & Mariano, R.S. (1995). *Comparing Predictive Accuracy*. JBES 13(3), 253-263.

---

### 3.8 Clark-West Test [T1]

Test for comparing **nested** forecasting models. The standard DM test is biased when comparing nested models because estimating extra parameters with true value zero adds noise that makes the unrestricted model appear worse.

| Parameter | Default | Reference |
|-----------|---------|-----------|
| `horizon` | 1 | Forecast horizon |
| `loss` | "squared" | "squared" or "absolute" |
| `alternative` | "two-sided" | "two-sided", "less", "greater" |
| `harvey_correction` | True | Harvey et al. (1997) |
| `variance_method` | "hac" | "hac" or "self_normalized" |
| Minimum n | 30 | Asymptotic normality requirement |

**The CW Adjustment**:
```
d*_t = d_t - (ŷ_restricted - ŷ_unrestricted)²
```

Where:
- `d_t = L(e_unrestricted) - L(e_restricted)` is the unadjusted loss differential
- `(ŷ_r - ŷ_u)²` removes the noise cost of estimating unnecessary parameters

**CWTestResult Properties**:
- `mean_loss_diff`: Unadjusted mean loss differential
- `mean_loss_diff_adjusted`: Adjusted mean (after CW correction)
- `adjustment_magnitude`: Mean of (ŷ_r - ŷ_u)² — the noise removed
- `adjustment_ratio`: Ratio of adjustment to unadjusted loss differential

**When to Use CW vs DM**:
| Situation | Test |
|-----------|------|
| Non-nested models (ARIMA vs Random Forest) | `dm_test()` |
| Nested models (AR(2) vs AR(1), Full vs Reduced) | `cw_test()` |

**Reference**: Clark, T.E. & West, K.D. (2007). *Approximately normal tests for equal predictive accuracy in nested models*. Journal of Econometrics 138(1), 291-311.

---

## 4. Conformal Prediction Parameters [T1]

### 4.1 Split Conformal

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `alpha` | 0.05 | Target 95% coverage |
| `calibration_fraction` | 0.3 | Fraction of data for calibration |

**Cutoff** (`quantile_`), from the n calibration scores `s_i = |y_i - yhat_i|`:
```
k = ceil((n + 1) * (1 - alpha))

quantile_ = k-th smallest score    if k <= n
quantile_ = inf                    if k > n   (interval (-inf, inf), with a UserWarning)
```

With exchangeable scores and no ties, a new point is covered with probability `k / (n + 1)`
when `k <= n`: at least `1 - alpha`, and less than `1 - alpha + 1 / (n + 1)`. A finite interval
needs `n >= ceil((1 - alpha) / alpha)`: 19 at alpha = 0.05, 9 at alpha = 0.10.

The first cutoff of `BellmanConformalPredictor` is not this rule. It takes
`np.quantile(scores, min(k / n, 1), method="higher")`, which is the (k + 1)-th smallest score
when k < n and the largest score otherwise (issue #76). `AdaptiveConformalPredictor` (4.2) takes
the split-conformal rule above at every step from 2.6.0.

**Reference**: Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018). *Distribution-free predictive inference for regression*. JASA 113(523), Algorithm 2 and Theorem 2.2.

### 4.2 Adaptive Conformal [T1]

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `gamma` | 0.005 | Step of alpha_t; the step of the paper's experiments |
| `window` | None | The calibration size: the latest that many absolute errors, as in the paper's experiments and in MAPIE; `"all"` keeps every error, as conformalForecast does by default |

**Update Rule** (their equation 2 for the level; the rank is split conformal's, 4.1), with
`alpha_1 = alpha` and the n absolute errors `s_i` of the window:
```
k_t   = ceil((n + 1) * (1 - alpha_t))
q_t   = k_t-th smallest s_i            if 0 < alpha_t < 1 and k_t <= n
q_t   = inf                            if alpha_t <= 0 or k_t > n   (unbounded; cannot miss)
q_t   = -inf, an empty interval        if alpha_t >= 1             (counted as a miss)

interval    = (yhat_t - q_t, yhat_t + q_t), each bound rounded to float64
err_t       = 0 if yhat_t - q_t <= y_t <= yhat_t + q_t; else 1
alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
window      = the window with |y_t - yhat_t| added; then, for an int window or None (the
              calibration size), the oldest error taken out while it holds more than that
```

`alpha_t` stays within `[-gamma, 1 + gamma]` (Lemma 4.1), and over T steps
`|mean(err_t) - alpha| <= (max(alpha, 1 - alpha) + gamma) / (gamma * T)` for any sequence
(Proposition 4.1). `alpha_t` has no units, so the intervals scale with y: exactly for units that
differ by a power of two, and otherwise except where a value on a bound in one unit falls
outside it in another. The paper's equation 1 takes the rank `ceil(n * (1 - alpha_t))`, at most
one lower; the guarantees hold for both. On the eight runs of
`tests/cross_validation/test_aci_vs_r_conformalforecast.py`, none near a tie in the rank, the
paths agree bit for bit with R's `conformalForecast::acp(symmetric = TRUE)` 0.2.1, except that
`acp` gives the smallest error's interval where `alpha_t >= 1`, a miss in both. At a tie R's
rounding can take the next rank, and the paths can part.

Before 2.6.0 the step moved the cutoff itself, `q_{t+1} = q_t + gamma * (err_t - alpha)`, in the
units of y (issue #55).

**Reference**: Gibbs & Candès (2021). *Adaptive conformal inference under distribution shift*.
NeurIPS 34. arXiv:2106.00170.

---

## 5. Cross-Validation Parameters [T2]

### 5.1 Walk-Forward CV

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `window_type` | "expanding" | Every earlier observation is used; "sliding" fixes the window at `window_size` |
| `extra_gap` | 0 | Additional separation beyond horizon (total = horizon + extra_gap) |
| `test_size` | 1 | Single observation per fold |

**Gap Enforcement** (CRITICAL):
```
train_end = train_idx[-1]
test_start = test_idx[0]

REQUIRED: train_end + (horizon + extra_gap) < test_start
```

**Fold count and size** (since 2.5.0):
```
Test folds are tiled back from the last row, so fold 0 trains on the fewest rows:

first_train_rows = n - (horizon + extra_gap) - n_splits * test_size

REQUIRED: first_train_rows >= window_size     (sliding, or expanding with a window_size)
REQUIRED: first_train_rows >= 1               (expanding without a window_size)
```
`split` yields exactly `n_splits` folds or raises `ValueError`. A sliding fold holds exactly
`window_size` rows; an expanding fold starts at row 0. `test_size=None` is
`n_samples // (n_splits + 1)`; left unset, `test_size` is 1 and warns, and from 3.0.0 the
default is `None` (ADR 0003, decision 5). `TimeSeriesCrossValidator`, deprecated since 2.6.0,
follows the same rule with `gap + purge_length` as the separation and `min_train_size` as the
minimum; with `expanding=False` every fold holds the same number of rows and the start moves by
`test_size`.

**Purge and embargo** (`PurgedKFold`, `CombinatorialPurgedCV`; since 2.5.0):
```
n_embargo = ceil(embargo_pct * n)        exact, embargo_pct read as the decimal written

For each maximal run [a, b] of test rows, the training set excludes
  rows a - purge_gap .. a - 1                          (purge before)
  rows b + 1 .. b + purge_gap                          (purge after)
  rows b + purge_gap + 1 .. b + purge_gap + n_embargo  (embargo, after the purge)
```
The embargo follows the purged observations: López de Prado, "The 10 Reasons Most Machine Learning
Funds Fail", Solution #8, applies it "by setting Y_j = f[[t_j0, t_j1 + h]] before purging" (2026-12-08
audit, source P4; the audit read the paper, not chapter 7 of the book).

### 5.2 Minimum Observations

| Context | Enforced Min | Recommended Min | Justification |
|---------|--------------|-----------------|---------------|
| DM test | 30 | 50 | CLT requirement for asymptotic normality + Harvey adjustment |
| PT test | 30 (2 classes: 30 periods whose actual and predicted values are not zero) | 30 | Normal approximation; at n = 30 the 3-class size at 5% is 0.054 to 0.057 with the same moderate class shares in both series and 0.076 with very skewed ones, and the 2-class test and the 3-class default reach 0.089 and 0.088 at n = 50 with 90/10 shares of up and down (0.002 to 0.029 with `variance_method="observed"`); a warning where the number of correct forecasts takes few values, a heuristic (§3.5; #125, #200) |
| Conformal | 10 | 30-50 | Quantile estimation; below 10 `calibrate` raises. A finite interval also needs ceil((1 - alpha) / alpha) samples (19 at alpha = 0.05, see 4.1); 50 for reliable inference |

### 5.3 Nested Cross-Validation [T1]

Nested CV for unbiased hyperparameter selection per Bergmeir & Benítez (2012), Varma & Simon (2006).

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `n_outer_splits` | 3 | Outer folds for unbiased performance estimation |
| `n_inner_splits` | 5 | Inner folds for hyperparameter selection |
| `horizon` | 1 | Forecast horizon (minimum required separation) |
| `extra_gap` | 0 | Additional separation (total = horizon + extra_gap) |
| `window_type` | "expanding" | Outer training window type; the inner folds always expand inside the outer training fold, from the left edge of a sliding window (2.6.0, #171) |
| `refit` | True | Refit best model on all data after CV |
| Min samples/inner fold | 30 | Bergmeir (2012) recommendation |

**Temporal Safety**:
```
Outer loop: Unbiased performance estimation
  └─ Inner loop: Hyperparameter selection on OUTER TRAINING DATA ONLY
      └─ Both loops: total_separation = horizon + extra_gap (WalkForwardCV in both)

Key invariant: Inner validation NEVER sees outer test data
```

**Best Params Selection**:
- Uses voting across outer folds
- Most frequently selected parameters win
- `params_stability` measures consistency (1.0 = all folds agree)

**When to Use**:
- Use nested CV when: Hyperparameters significantly affect predictions
- Skip nested CV when: Hyperparameters are fixed or have little effect

---

## 6. Bagging Parameters [T2]

### 6.1 Block Bootstrap

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `block_length` | `None` | `floor(n^(1/3))`: the order of the optimal length for a bootstrap variance (Kunsch 1989; Hall, Horowitz & Jing 1995), with the constant 1, a convention |

### 6.2 Stationary Bootstrap

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `expected_block_length` | `None` | `n^(1/3)`: the same order, with the constant 1, a convention |

### 6.3 Feature Bagging

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `max_features` | 0.7 | Sample 70% of features per estimator |

---

## 7. Regime Classification [T2]

### 7.1 Volatility Regime

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `window` | 13 | ~13 weeks for quarterly volatility |
| `low_percentile` | 33.0 | Bottom third = LOW volatility |
| `high_percentile` | 67.0 | Top third = HIGH volatility |

**Classification**:
```
LOW:    rolling_vol <= percentile_33
MEDIUM: percentile_33 < rolling_vol < percentile_67
HIGH:   rolling_vol >= percentile_67
```

### 7.2 Direction Regime

Uses move threshold (Section 2):
```
UP:   value > threshold
DOWN: value < -threshold
FLAT: |value| <= threshold
```

---

## 8. (Removed)

This section listed exit codes for a command-line interface. temporalcv has no command-line
interface and defines no such constants, so the section was removed on 2026-12-21. The later
sections keep their numbers.

---

## 9. Block Bootstrap CI Parameters [T1]

Confidence intervals for gate metrics using Moving Block Bootstrap (MBB). Preserves temporal dependence while providing uncertainty quantification.

### 9.1 Default Parameters

| Parameter | Default | Justification |
|-----------|---------|---------------|
| `bootstrap_ci` | `False` | Off by default for backward compatibility |
| `n_bootstrap` | `100` | Sufficient for 95% CI estimation |
| `bootstrap_alpha` | `0.05` | Standard 95% confidence level |
| `bootstrap_block_length` | `"auto"` | `floor(n^(1/3))` (9.2); `"politis_white"` estimates the length from the data |

### 9.2 Block Length Selection

**Formula** of `"auto"`. The order n^(1/3) minimizes the mean squared error of a block bootstrap
variance (Kunsch 1989; Hall, Horowitz & Jing 1995) [T1]; for a one-sided distribution function,
such as each end of a percentile interval, the order is n^(1/4), and for a symmetric two-sided one,
P(|T| <= t), n^(1/5).
The constant that minimizes it depends on the dependence of the data; the constant 1 is a
convention [T3], and too short for persistent data:
```
block_length = max(1, floor(n^(1/3)))
```

**`"politis_white"`** estimates the length that minimizes that error for the mean of the absolute
errors: Politis & White (2004), as Patton, Politis & White (2009) correct it, with c = 2 and
K_N = max(5, ceil(sqrt(log10 n))), rounded to the nearest whole number, at least 1 and at most
ceil(min(3 sqrt(n), n/3)). It needs at least 9 errors, all finite. The evidence is in `docs/audits/evidence_2.6.0/block_length/`.

**Examples**:
| n | Block Length |
|---|--------------|
| 30 | 3 |
| 100 | 4 |
| 500 | 7 |
| 1000 | 10 |

**When to override**:
- Persistent errors: `"politis_white"`, or a longer block
- Multi-step forecasting: Use `block_length = max(horizon, n^(1/3))`
- Known autocorrelation lag: Match block length to decorrelation time
- Very short series (n < 30): Consider `block_length = 2`

### 9.3 Supported Gates

| Gate | CI Support | Rationale |
|------|------------|-----------|
| `predictive_signal_test`, and the deprecated `gate_signal_verification` | ✓ | Resamples (X, y) blocks, refits model |
| `gate_synthetic_ar1` | ✓ | Resamples synthetic series |
| `gate_suspicious_improvement` | ✗ | Takes pre-computed metrics only |
| `gate_temporal_boundary` | ✗ | Structural check, no metric |

### 9.4 Output Format

When `bootstrap_ci=True`, the `details` dict gains these fields:

```python
details = {
    # ... existing fields ...
    "ci_lower": float,              # Lower bound of CI
    "ci_upper": float,              # Upper bound of CI
    "ci_alpha": float,              # Significance level used
    "bootstrap_std": float,         # Bootstrap standard error
    "n_bootstrap": int,             # Number of bootstrap samples
    "bootstrap_block_length": int,  # Block length used
}
```

### 9.5 Mathematical Foundation [T1]

**Moving Block Bootstrap Algorithm** (Kunsch 1989):

1. Given series of length n, choose block length l = floor(n^(1/3))
2. Create overlapping blocks: B_i = (X_i, ..., X_{i+l-1}) for i = 1, ..., n-l+1
3. Sample k = ceil(n/l) blocks with replacement
4. Concatenate to form bootstrap sample of length ≈ n
5. Compute statistic on bootstrap sample
6. Repeat B times to get bootstrap distribution

**Percentile CI**:
```
ci_lower = percentile(bootstrap_metrics, alpha/2 * 100)
ci_upper = percentile(bootstrap_metrics, (1 - alpha/2) * 100)
```

**Reference**: Kunsch (1989), Politis & Romano (1994). See Section 10 References.

---

## Amendment Process

A change to a default threshold, to the logic of a gate or to a statistical method requires:

1. **Documented justification**: why the change is needed
2. **Backward compatibility note**: the effect on existing users
3. **CHANGELOG entry**: the version and a description
4. **Test coverage**: tests that validate the new behavior
5. **Tier tag update**: if a tag moves, for example from [T3] to [T2], the validation is documented

Each change adds a row to the Amendment History below.

---

## Amendment History

| Date | Section | Change | Justification |
|------|---------|--------|---------------|
| 2025-12-23 | All | Initial specification | v1.0 preparation |
| 2025-12-23 | 1.2, 5.2, 6 | Sync spec to match code: n_shuffles=5, DM min=30, block_len=n^(1/3) | Codex audit resolution - spec drift |
| 2025-12-31 | 9 | Add Block Bootstrap CI Parameters section | ROADMAP v1.1.0 feature |
| 2026-12-21 | 8 | Remove the CLI exit codes | No CLI exists (2026-12-08 audit) |
| 2026-12-21 | 3.4 | Self-normalized statistic: factor sqrt(n); critical values from Lobato (2001) | The test rejected 0% under the null (2026-12-08 audit, STAT-01; #78) |
| 2026-12-21 | 3.5 | Two-class PT: V(p_star) is subtracted and its third term carries n⁻² | Size was about 1% at a nominal 5% (STAT-02; #79) |
| 2026-12-21 | 3.6 | GW: the loss differential is not demeaned | The unconditional moment was removed from the test (STAT-03; #80) |
| 2026-12-21 | 4.1 | Split conformal cutoff is the ceil((n+1)(1-alpha))-th smallest score, unbounded when that rank exceeds n; reference is Lei et al. (2018) | The level ceil((n+1)(1-alpha))/n named no order statistic; the code took one rank more and never returned an unbounded interval (issue #76, 2026-12-08 audit) |
| 2026-12-21 | 5.1 | `window_type` default is "expanding"; fold count and size rule; purge and embargo rule | The table named a default the code never had. Folds were dropped or shortened without an error, and the embargo lay inside the purge band (2026-12-08 audit, E15; #62) |
| 2026-12-21 | 5.2 | Conformal row: a finite interval needs ceil((1-alpha)/alpha) calibration samples | Follows from 4.1: 10 samples at alpha = 0.05 give an unbounded interval |
| 2026-12-21 | Header, Amendment Process | The amendment process is stated in this document | The header pointed at `AI_CONTEXT.md`, a file removed from the repository; its five requirements are restored here unchanged |
| 2026-12-22 | 6.1, 6.2, 9.1, 9.2 | n^(1/3) is the optimal order, its constant 1 a convention [T3]; `"politis_white"` added; 6.1 and 6.2 name the parameters the code has | The rule was tagged [T1] optimal and credited to Politis & Romano (1994); its interval covered 62% at φ = 0.9 in the 2026-12-08 audit (STAT-21, LIT-06), and 57% in the check of #135 |
| 2026-12-23 | 3.5, 5.2 | 3-class PT: the statistic of Pesaran & Timmermann (1992, section 2) replaces the ad hoc variance, [T3] to [T1], with its variance under independence by default and at the observed shares (the paper's Table 2) as `variance_method="observed"`. A zero variance gives a `nan` statistic, with a p-value of 1 where a class never changes and of `nan` where both series change class (only at the observed shares). With 2 classes or 3, and either variance, the test warns where the number of correct forecasts has a permutation standard deviation below one of its steps (2 periods where the series use two classes between them, else 1). The 2-class mode leaves out zero predictions as it leaves out zero actuals, with a warning, and its minimum of 30 counts the periods that remain; the table's enforced minimum is 30, as the code has it | The ad hoc variance gave s_n² = 59.0 where Table 2 prints 285.6, and rejected in at most 0.03% of samples at a nominal 5%; five non-zero actual values passed a minimum of 30 (2026-12-08 audit, STAT-02, STAT-24; #125). A zero prediction counted as wrong in p_hat but as "not up" in p_star, and with 10% zero predictions the 2-class size at 5% was 0.001 (#196). At the observed shares the 3-class size reached 0.205 at n = 30 with opposed class shares, and informative tables had no finite statistic. The default is `sqrt(n/(n - 1))` times the number of correct forecasts standardized by its exact permutation mean and variance, a normal approximation to the exact conditional test, which is coarse where one class dominates: p = 0.033 against an exact 0.167 on a 30-period table. With two classes that number moves in steps of 2, so a threshold of one period missed `[[2, 0], [11, 17]]` (p = 0.044 against Fisher's 0.179) |
| 2026-12-23 | 1.2, 9.3 | The signal test is `predictive_signal_test`: it returns `has_signal`, and `to_gate()` a gate that is PASS with signal and WARN without. `gate_signal_verification` warns from 2.6.0 and is removed in 3.0.0; `to_gate(on_signal="halt")` returns its gate. Numbers, defaults and rules are unchanged | A gate that HALTs on every model that works is a trap for `if report.status == "HALT": raise` (2026-12-08 audit, 09 CLAR-02; ADR 0003, decision 6; #166). The gate's results do not change until it is removed, and the tests run its replacement beside it on every case of the gate's own tests |

---

## References

1. Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
2. Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.
3. Newey, W.K. & West, K.D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703-708.
4. Pesaran, M.H. & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, 10(4), 461-465.
5. Andrews, D.W.K. (1991). Heteroskedasticity and autocorrelation consistent covariance matrix estimation. *Econometrica*, 59(3), 817-858.
6. Romano, Y., Patterson, E. & Candès, E.J. (2019). Conformalized quantile regression. *NeurIPS*.
7. Gibbs, I. & Candès, E.J. (2021). Adaptive conformal inference under distribution shift. *NeurIPS*.
8. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
9. Kunsch, H.R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3), 1217-1241.
10. Politis, D.N. & Romano, J.P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303-1313.
11. Lahiri, S.N. (2003). *Resampling Methods for Dependent Data*. Springer.
12. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R.J. & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094-1111.
13. Hall, P., Horowitz, J.L. & Jing, B.-Y. (1995). On blocking rules for the bootstrap with dependent data. *Biometrika*, 82(3), 561-574.
14. Politis, D.N. & White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric Reviews*, 23(1), 53-70.
15. Patton, A., Politis, D.N. & White, H. (2009). Correction to "Automatic block-length selection for the dependent bootstrap". *Econometric Reviews*, 28(4), 372-375.
