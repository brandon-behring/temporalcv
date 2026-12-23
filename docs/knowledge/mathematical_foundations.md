# Mathematical Foundations

This document provides the mathematical derivations underlying temporalcv's statistical tests and metrics. Each section is tagged with its knowledge tier.

---

## 1. Diebold-Mariano Test [T1]

**Purpose**: Compare predictive accuracy of two forecasting models.

**Reference**: Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.

### 1.1 Loss Differential

Given two forecast error series e₁,ₜ and e₂,ₜ, define the loss differential:

```
d_t = L(e₁,ₜ) - L(e₂,ₜ)
```

Where L(·) is a loss function:
- **Squared loss**: L(e) = e²
- **Absolute loss**: L(e) = |e|

### 1.2 Null Hypothesis

```
H₀: E[d_t] = 0  (equal predictive accuracy)
H₁: E[d_t] ≠ 0  (different predictive accuracy)
```

### 1.3 Test Statistic

```
DM = d̄ / √(V̂(d̄))
```

Where:
- d̄ = (1/n) Σ d_t is the sample mean of loss differentials
- V̂(d̄) is the HAC variance estimator (see Section 2)

Under H₀, DM → N(0,1) asymptotically.

### 1.4 Harvey Adjustment [T1]

For small samples, Harvey et al. (1997) proposed:

```
DM_adj = DM × √((n + 1 - 2h + h(h-1)/n) / n)
```

This corrects for small-sample bias in the variance estimate.

**Reference**: Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.

---

## 2. HAC Variance Estimation [T1]

**Purpose**: Correct for serial correlation in forecast errors for h > 1.

**Reference**: Newey, W.K. & West, K.D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703-708.

### 2.1 Problem

For h-step forecasts, forecast errors follow an MA(h-1) process, inducing autocorrelation. Standard variance estimators are biased.

### 2.2 Bartlett Kernel

The Bartlett kernel weight for lag j:

```
w(j) = 1 - |j| / (bandwidth + 1)    if |j| ≤ bandwidth
w(j) = 0                             otherwise
```

### 2.3 HAC Variance Formula

```
V̂(d̄) = (1/n) × [γ₀ + 2 Σⱼ₌₁^bandwidth w(j) × γⱼ]
```

Where γⱼ is the sample autocovariance at lag j:

```
γⱼ = (1/n) Σₜ (d_t - d̄)(d_{t-j} - d̄)
```

### 2.4 Automatic Lag Count [T2]

Newey and West's (1994, eq. 2.2) pilot lag, used directly as the number of lags:

```
bandwidth = floor(4 × (n/100)^(2/9))
```

In Newey and West (1994) this formula sets the lag used to estimate the pilot quantities
ŝ⁽⁰⁾ and ŝ⁽¹⁾; the bandwidth they then choose is m = [γ̂T^(1/3)]. Using the pilot lag as
the bandwidth, as statsmodels also does, is a fixed rule rather than their data-driven one,
hence the [T2] tag.

For h-step forecasts, setting bandwidth = h - 1 is theoretically motivated (MA(h-1) structure).

**Reference**: Andrews, D.W.K. (1991). Heteroskedasticity and autocorrelation consistent covariance matrix estimation. *Econometrica*, 59(3), 817-858.

---

## 3. Pesaran-Timmermann Test [T1]

**Purpose**: Test whether directional forecasts are better than random.

**Reference**: Pesaran, M.H. & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, 10(4), 461-465.

### 3.1 Observed Accuracy

```
p̂ = (number of correct directions) / n
```

### 3.2 Expected Accuracy Under Independence

Under the null hypothesis that predictions are independent of actuals:

```
p* = p_y × p_x + (1 - p_y) × (1 - p_x)
```

Where:
- p_y = P(actual > 0) = fraction of positive actuals
- p_x = P(prediction > 0) = fraction of positive predictions

### 3.3 Variance Components

```
V(p̂) = p* × (1 - p*) / n

V(p*) = [(2p_y - 1)² × p_x(1-p_x) + (2p_x - 1)² × p_y(1-p_y)
         + 4 × p_y × p_x × (1-p_y) × (1-p_x) / n] / n
```

### 3.4 Test Statistic

```
PT = (p̂ - p*) / √(V(p̂) - V(p*))
```

V(p*) is subtracted, because p* is estimated from the same sample (Pesaran and Timmermann
1992). Under H₀, PT → N(0,1) asymptotically. One-sided test: reject if PT > z_α.

### 3.5 Three-Class Extension [T1]

Section 2 of Pesaran and Timmermann (1992) generalizes the test to an m × m table. With P_ij the
share of periods whose actual class is i and predicted class j (classes UP, FLAT, DOWN):

```
S_n  = Σᵢ (P_ii − P_i· P_·i)
g_ij = [i = j] − P_·i − P_j·
V_n  = Σᵢⱼ P_ij g_ij² − (Σᵢⱼ P_ij g_ij)²
s_n  = √n S_n / √V_n
```

g_ij is the derivative of S_n with respect to P_ij, so V_n is the delta-method variance, taken
at the observed shares. Under H₀, s_n → N(0,1). On the paper's Table 1 (the INSEE survey,
n = 1628) the formula gives s_n² = 284.68 against the 285.6 printed in Table 2; Pearson's χ² of
the same printed table is 409.5 against the printed 410.7, so the printed counts are not exactly
those the figures came from.

The two-class statistic of 3.4 takes its variances under independence instead: the two agree
under H₀ and differ away from it (5.91 against 5.44 on the paper's CBI counts, read as a table
without flat values).

---

## 4. Conformal Prediction [T1]

**Purpose**: Distribution-free prediction intervals with coverage guarantee.

**Reference**: Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R.J. & Wasserman, L. (2018). Distribution-free predictive inference for regression. *JASA* 113(523), 1094–1111. temporalcv implements split conformal with absolute residuals, not conformalized quantile regression (Romano, Patterson & Candès 2019).

### 4.1 Finite-Sample Coverage Guarantee

For calibration set of size n and miscoverage rate α:

```
P(Y_{n+1} ∈ Ĉ(X_{n+1})) ≥ 1 - α
```

This holds for any distribution (no parametric assumptions needed).

### 4.2 Cutoff

Sort the n calibration scores, s_(1) ≤ ... ≤ s_(n). The cutoff q̂ is the k-th smallest:

```
k = ceil((n + 1) × (1 - α))

q̂ = s_(k)    if k ≤ n
q̂ = +∞       if k > n
```

**Why n + 1, and why the ceiling?**

If the n calibration scores and the score of the new point are exchangeable, the new score is equally likely to take each of the n + 1 ranks among them. It is at most s_(k) with probability at least k / (n + 1), and exactly that when ties have probability zero. k is the smallest rank with k / (n + 1) ≥ 1 - α, so coverage is at least 1 - α and less than 1 - α + 1 / (n + 1) (Lei et al. 2018, Theorem 2.2).

**Why +∞?**

k exceeds n when n < (1 - α) / α. The largest of n scores is then exceeded with probability 1 / (n + 1), which is more than α, so no finite cutoff taken from the scores reaches 1 - α. The interval is the whole line, and `SplitConformalPredictor.calibrate` warns. A finite interval needs n ≥ ceil((1 - α) / α): 19 at α = 0.05, 9 at α = 0.10.

**Before 2.5.0** the cutoff was `np.quantile(scores, min(k / n, 1), method="higher")`: the (k + 1)-th smallest score when k < n, and the largest score otherwise. With n = 19 and α = 0.1 that was the 19th score, not the 18th; with n = 10 and α = 0.05 it was the 10th score, which covers 10/11 = 90.9% against a 95% target. `AdaptiveConformalPredictor` and `BellmanConformalPredictor` still take that cutoff as their first one (issue #76).

### 4.3 Nonconformity Score

For regression with residual-based scores:

```
s_i = |y_i - ŷ_i|
```

The prediction interval is:

```
Ĉ(x) = [ŷ(x) - q̂, ŷ(x) + q̂]
```

Where q̂ is the cutoff of 4.2. When q̂ = +∞ the interval is (-∞, +∞).

### 4.4 Adaptive Conformal Inference [T1]

For distribution shift, Gibbs & Candès (2021) proposed:

```
q_{t+1} = q_t - γα        if y_t ∈ Ĉ_t(x_t)  (covered)
q_{t+1} = q_t + γ(1-α)    if y_t ∉ Ĉ_t(x_t)  (not covered)
```

This adapts the quantile online to maintain target coverage.

**Reference**: Gibbs, I. & Candès, E.J. (2021). Adaptive conformal inference under distribution shift. *NeurIPS*.

---

## 5. Move-Conditional Skill Score [T2]

**Purpose**: Measure forecasting skill on significant moves, excluding flat periods.

### 5.1 Motivation

For high-persistence series (ACF(1) > 0.9), the persistence baseline (predict no change) achieves trivially low overall MAE because most periods are "flat."

Conditioning on moves isolates genuine forecasting skill.

### 5.2 Move Classification

Given threshold τ (typically 70th percentile of |actuals| from training):

```
UP:   actual > τ
DOWN: actual < -τ
FLAT: |actual| ≤ τ
```

### 5.3 MC-SS Formula

```
MC-SS = 1 - (model_MAE_moves / persistence_MAE_moves)
```

Where:
- model_MAE_moves = MAE of model predictions on UP and DOWN periods only
- persistence_MAE_moves = mean(|actual|) on moves (since persistence predicts 0)

### 5.4 Interpretation

| MC-SS | Meaning |
|-------|---------|
| > 0 | Model beats persistence on moves |
| = 0 | Model equals persistence on moves |
| < 0 | Model worse than persistence on moves |

MC-SS is not a proper score. The periods it scores are chosen by the outcome (|actual| > τ), and
on them the actual is larger in size than a forecast could expect beforehand. A forecast scaled
up beyond its best fit therefore has a higher MC-SS and a worse MAE over all periods. In the
[2026-12-08 audit](https://github.com/brandon-behring/temporalcv/blob/main/docs/audits/2026-12-08/16_cross_audit_synthesis.md)
(E8), MC-SS was largest for an inflated forecast in all seven simulated designs, and the MAE
smallest for the fitted one. Report MC-SS beside MAE or MASE, never in their place
([a run](../api/persistence.md#mc-ss-is-not-a-proper-score)).

### 5.5 Threshold Selection [T2]

The 70th percentile was chosen empirically:
- ~30% of periods are "moves" (UP or DOWN)
- ~70% are "flat"

This provides meaningful signal while maintaining sufficient sample size.

**Source**: myga-forecasting-v2 Phase 11 analysis.

---

## 6. AR(1) Theoretical Bounds [T1]

**Purpose**: Establish optimal forecast error for AR(1) process.

### 6.1 AR(1) Process

```
y_t = φ × y_{t-1} + σ × ε_t
```

Where:
- φ = persistence coefficient (typically 0.9 < φ < 1 for financial data)
- σ = innovation standard deviation
- ε_t ~ N(0, 1) i.i.d.

### 6.2 Optimal 1-Step Predictor

```
ŷ_t|t-1 = φ × y_{t-1}
```

The forecast error is:

```
e_t = y_t - ŷ_t|t-1 = σ × ε_t
```

### 6.3 Optimal MAE

Since ε_t ~ N(0, 1), the expected absolute error is:

```
E[|ε|] = √(2/π) ≈ 0.798
```

Therefore:

```
Optimal MAE = σ × √(2/π) ≈ 0.798 × σ
```

### 6.4 Validation Gate Application [T2]

If a model achieves MAE significantly below σ × √(2/π) on synthetic AR(1) data, it indicates lookahead bias (the model is "seeing" future ε values).

The tolerance factor of 1.5 allows for finite-sample variation:

```
HALT if: model_MAE < (1/1.5) × theoretical_MAE
```

---

## Notation Reference

| Symbol | Meaning |
|--------|---------|
| h | Forecast horizon (steps ahead) |
| n | Sample size |
| α | Significance level or miscoverage rate |
| φ | AR(1) persistence coefficient |
| σ | Innovation standard deviation |
| d_t | Loss differential at time t |
| L(·) | Loss function |
| γⱼ | Autocovariance at lag j |
| p̂ | Observed accuracy |
| p* | Expected accuracy under null |

---

## Knowledge Tier Summary

| Section | Tier | Confidence |
|---------|------|------------|
| DM Test | T1 | Academically validated |
| HAC Variance | T1 | Academically validated |
| PT Test (2-class) | T1 | Academically validated |
| PT Test (3-class) | T1 | Pesaran & Timmermann (1992), section 2 |
| Conformal | T1 | Academically validated |
| MC-SS | T2 | Empirical (v2) |
| AR(1) Bounds | T1 | Standard statistics |
