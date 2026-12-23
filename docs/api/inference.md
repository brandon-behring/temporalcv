# Inference

Statistical inference tools for cross-validation results.

## Overview

Provides inference for test statistics computed across CV folds,
particularly useful when standard asymptotic inference is unreliable due to few folds.
`wild_cluster_bootstrap` gives a wild bootstrap p-value and the Student t standard
error and confidence interval over folds.

**Knowledge Tier**: [T2] - Wild bootstrap is established, but CV fold independence
assumption requires domain-specific validation.

## Data Classes

### `WildBootstrapResult`

```python
@dataclass(frozen=True)
class WildBootstrapResult:
    estimate: float            # Mean of the fold statistics
    se: float                  # s / sqrt(G): sd of the fold statistics over sqrt(folds)
    ci_lower: float            # estimate - t * se (Student t, G - 1 degrees of freedom)
    ci_upper: float            # estimate + t * se
    p_value: float             # Two-sided wild bootstrap p-value for H0: mean = 0
    n_bootstrap: int           # Number of bootstrap draws
    n_clusters: int            # Number of folds G
    weight_type: str           # "rademacher" or "webb"
    bootstrap_distribution: np.ndarray  # Draws mean(w * d): the null distribution
```

`bootstrap_distribution` is centred at 0 whatever the estimate is. It is the null
distribution of the p-value; the standard error and the interval are not computed
from it.

## Functions

### `wild_cluster_bootstrap`

Wild cluster bootstrap for a statistic computed on each CV fold:

```python
def wild_cluster_bootstrap(
    fold_statistics: ArrayLike,
    n_bootstrap: int = 999,
    weight_type: Literal["auto", "rademacher", "webb"] = "auto",
    alpha: float = 0.05,
    random_state: int | None = None,
) -> WildBootstrapResult
```

```python
from temporalcv.inference import wild_cluster_bootstrap

# Inference on the difference in fold MAE between two models
result = wild_cluster_bootstrap(
    fold_statistics=fold_mae_differences,
    n_bootstrap=999,
    alpha=0.05,
    random_state=0,
)

print(f"Estimate: {result.estimate:.4f} (SE {result.se:.4f})")
print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
print(f"p-value: {result.p_value:.4f}")
```

**What is computed**:

- **p-value**: each draw multiplies every fold statistic by a random weight with
  mean 0 and variance 1 and takes the mean. The p-value is the share of draws at
  least as far from their mean as the estimate is from 0. It is two-sided; halving
  it gives a one-sided p-value only when the sign of the estimate agrees with the
  alternative.
- **Weights**: `"rademacher"` is ±1 with probability 1/2. `"webb"` is the six-point
  distribution ±√(3/2), ±1, ±√(1/2), each with probability 1/6 (Webb 2014, eq. 4).
  `"auto"` uses Webb below 13 folds.
- **Standard error and interval**: `se = s / sqrt(G)` and
  `estimate ± t(1 − alpha/2, G − 1) × se`, the Student t interval over the G folds.
  They do not depend on the bootstrap draws.

**Changed in 2.5.0**: the Webb points were ±1.5, ±1, ±0.5 (variance 7/6), and the
interval was a percentile interval of the draws, which is centred at 0 and not at
the estimate. For the folds `[0.3, 0.32, 0.29, 0.31, 0.33, 0.3, 0.28]` (mean 0.304)
with `random_state=0`, the old interval was [−0.241, 0.221] with `se` 0.118; it is
now [0.288, 0.320] with `se` 0.0065.

**Calibration** (simulation, 10,000 samples per cell, nominal 5%):

| Clusters | 5 | 8 | 12 |
|---|---|---|---|
| Size of the p-value, equal normal clusters | 0.044 | 0.047 | 0.052 |
| Interval coverage, equal normal clusters | 0.948 | 0.952 | 0.948 |
| Size of the p-value, unequal skewed clusters | 0.060 | 0.091 | 0.088 |
| Interval coverage, unequal skewed clusters | 0.949 | 0.918 | 0.916 |

**Few, unequal, skewed clusters over-reject.** In the second design (cluster sizes
from 5 to 200, a 44-fold range of cluster variances, skewed cluster effects) every
procedure tried rejected a true null too often at 8 to 20 clusters, with either
weight distribution. Read a borderline result from such folds as weaker than its
nominal level.

**Folds are assumed independent.** Folds whose training windows overlap (expanding
windows) are not independent clusters, and no design above models that dependence.

## Usage Example

```python
from temporalcv import WalkForwardCV
from temporalcv.inference import wild_cluster_bootstrap
import numpy as np

# Collect fold statistics
cv = WalkForwardCV(n_splits=10, test_size=20)
fold_maes = []

for train_idx, test_idx in cv.split(X):
    model.fit(X[train_idx], y[train_idx])
    preds = model.predict(X[test_idx])
    fold_maes.append(np.mean(np.abs(y[test_idx] - preds)))

fold_maes = np.array(fold_maes)

# Student t interval for the mean fold MAE
result = wild_cluster_bootstrap(fold_maes, n_bootstrap=999)

print(f"Mean MAE: {result.estimate:.4f}")
print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
```

The p-value tests a mean of 0, which is not a useful null for an error metric such
as the MAE itself; use it on a difference between two models, as below.

## Block Bootstrap Confidence Intervals

For time series data, use block bootstrap to preserve temporal dependence:

```python
from temporalcv.inference import moving_block_bootstrap
import numpy as np

# Time series data with autocorrelation
np.random.seed(42)
n = 200
errors = np.zeros(n)
for t in range(1, n):
    errors[t] = 0.7 * errors[t-1] + np.random.randn()

# Compute block bootstrap CI for the mean
result = moving_block_bootstrap(
    data=errors,
    statistic_fn=np.mean,
    n_bootstrap=1000,
    block_length='auto',  # floor(n ** (1/3)), 5 here
    alpha=0.05,           # A 95% interval
    random_state=0,
)

print(f"Point estimate: {result.estimate:.4f}")
print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
print(f"Block length used: {result.block_length}")
```

`block_length='auto'` is `floor(n ** (1/3))`. That order is the one that minimizes the error of
a bootstrap variance, but its constant 1 is a convention, and too short for persistent data: on
an AR(1) series with coefficient 0.9 and 200 rows the 95% interval for the mean covers 61%.
`block_length='politis_white'` estimates the length from the data (Politis & White 2004, as
Patton, Politis & White 2009 correct it), and covers 79% there (1,000 series;
`docs/audits/evidence_2.6.0/block_length/`).

The function is `moving_block_bootstrap`; `block_bootstrap_ci` is the module that holds it.
`bootstrap_ci_mean(data, ...)` and `bootstrap_ci_mae(errors, ...)` are the same call with the
statistic fixed.

## Comparing Two Models with Bootstrap

```python
from temporalcv.inference import wild_cluster_bootstrap
import numpy as np

# MAE from two models across 10 CV folds
model_a_maes = np.array([0.45, 0.52, 0.48, 0.51, 0.47, 0.49, 0.53, 0.46, 0.50, 0.48])
model_b_maes = np.array([0.42, 0.48, 0.44, 0.46, 0.43, 0.45, 0.49, 0.42, 0.46, 0.44])

# Test if Model B is significantly better
differences = model_a_maes - model_b_maes  # Positive = B is better

result = wild_cluster_bootstrap(differences, n_bootstrap=999, random_state=0)

print(f"Mean improvement: {result.estimate:.4f}")
print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
print(f"p-value (two-sided): {result.p_value:.4f}")

if result.ci_lower > 0:
    print("Model B is significantly better (CI excludes zero)")
```

## When to Use

- **Few CV folds** (< 20): Asymptotic inference unreliable
- **Dependent folds**: Standard errors underestimate uncertainty
- **Confidence intervals**: When point estimates alone are insufficient

## See Also

- [Statistical Tests](statistical_tests.md) - DM test for model comparison
- [Wild Cluster Bootstrap](#wild_cluster_bootstrap) - Cluster-robust inference

## References

- Cameron, Gelbach & Miller (2008). "Bootstrap-Based Improvements for
  Inference with Clustered Errors." Review of Economics and Statistics.
- MacKinnon & Webb (2017). "Wild Bootstrap Inference for Wildly
  Different Cluster Sizes." Journal of Applied Econometrics.
- Webb (2014). "Reworking Wild Bootstrap Based Inference for Clustered Errors."
  Queen's Economics Department Working Paper 1315 (published 2023, Canadian
  Journal of Economics).
