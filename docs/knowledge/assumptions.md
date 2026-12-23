# Assumptions by Module

This document explicitly lists the assumptions required by each temporalcv module, what happens when they're violated, and how to validate them.

---

## Global Assumptions

These assumptions apply across all modules:

| Assumption | Description | Validation |
|------------|-------------|------------|
| **Temporal ordering** | Data is sorted by time, oldest first | `assert np.all(np.diff(timestamps) > 0)` |
| **No missing values** | Arrays contain no NaN/None | `assert not np.any(np.isnan(data))` |
| **Consistent dtype** | Arrays are float64 for precision | `data.astype(np.float64)` |

---

## statistical_tests.py

### dm_test()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| n ≥ 30 | Asymptotic normality | Unreliable p-values | Raises `ValueError` |
| h ≥ 1 | Valid horizon | Invalid bandwidth | Raises `ValueError` |
| Same-length errors | Paired comparison | Cannot compute | Raises `ValueError` |
| Stationary errors | Asymptotic theory | Biased variance | Check ADF test |

**Critical**: For h > 1, errors are MA(h-1). HAC variance handles this, but stationarity is still assumed.

### pt_test()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| n ≥ 30; with two classes, 30 periods whose actual and predicted values are both non-zero | Asymptotic normality | Unreliable p-values | Raises `ValueError` |
| No zero values with two classes (section 1) | A direction in every period | Periods with a zero are left out | Warns (`UserWarning`) when any is left out and at least 30 periods remain; with fewer, raises `ValueError` first |
| Independence under H₀ | Valid null distribution | p-values too optimistic | Check residual ACF |
| Each series changes class | A finite statistic | No evidence: `nan`, p-value 1 | Warns (`UserWarning`) |
| With `variance_method="observed"`, a derivative g_ij of the statistic with respect to the cell shares that differs between occupied cells | A finite statistic | Undefined even on tables where both series change class, which can hold strong evidence: `nan`, p-value `nan` | Warns (`UserWarning`), naming the default's statistic and p-value |
| No class dominating either series | A normal p-value close to the exact one | Too small or too large | Warns (`UserWarning`) where the number of correct forecasts has a permutation standard deviation above 0 and below one step (2 periods where the series use two classes between them, else 1); a heuristic, which can miss a coarse table |
| Class probabilities that do not change over time | Every order of the predicted classes equally likely, given the counts | Neither the exact nor the normal p-value holds | None: check for trends in either series |
| Same-length arrays | Paired comparison | Cannot compute | Raises `ValueError` |

**Warning**: For h > 1, HAC correction is NOT applied to PT test. P-values may be overly optimistic. Use DM test for rigorous multi-step comparison.

### long_run_covariance() (and the deprecated compute_hac_variance())

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| Weak stationarity | Consistent estimation | Biased variance | KPSS test |
| Sufficient bandwidth | Capture autocorrelation | Underestimated variance | bandwidth ≥ h - 1 |

### ewc_se() and newey_west_se(bandwidth="llsw") with fixed-b critical values

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| Weak stationarity | The fixed-b limit | The critical values do not apply | KPSS test |
| Persistence up to that of an AR(1) with coefficient 0.7, the range Lazarus et al. (2018) designed for | Size near nominal | Over-rejection: 10.4% (fixed-b) and 11.3% (EWC) at a nominal 5% with coefficient 0.9 and 500 rows | Estimate the lag-1 autocorrelation of the scores |
| The Bartlett kernel on the series itself, for fixed-b | Kiefer and Vogelsang's table | Raises: other kernels and prewhitened results have other limits | — |
| No deterministic trend among the regressors (regression mode) | The fixed-b and t(ν) limits | The critical values do not apply | Regress each regressor on time |

---

## conformal.py

### SplitConformalPredictor

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| **Exchangeability** | Coverage guarantee | Coverage < (1-α) | Shuffle test |
| Calibration ≥ 10 (enforced) | Valid quantile | Raises ValueError | n_calibration check |
| Calibration ≥ ⌈(1−α)/α⌉ (19 at α = 0.05) | Finite interval | Interval is (−∞, ∞), with a UserWarning | Warning from `calibrate` |
| Calibration ≥ 30-50 (recommended) | Stable quantile | High variance | Sample size check |
| i.i.d. residuals | Valid quantile | Systematic under/over-coverage | Residual diagnostics |

**Critical**: Time series data is NOT exchangeable. Split conformal provides approximate, not exact, coverage for temporal data.

**Mitigation**: Use `AdaptiveConformalPredictor` for distribution shift, or accept approximate coverage.

### AdaptiveConformalPredictor

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| None, for the long-run miss rate | Within (max(α, 1−α) + γ)/(γT) of α over T steps | — (it holds for any sequence) | `alpha_history` |
| Gradual shift | Coverage soon after a change | Coverage lags the change: 0.774 in the 100 steps after a ninefold rise in variance at γ = 0.005, and 0.889 at γ = 0.05, where 26.7% of those intervals are unbounded | Monitor coverage rate |
| γ suited to the pace of change | Stable and responsive intervals | Too small: slow to follow; too large: intervals that vary and are often unbounded | Compare γ on past data |
| Window ≥ ⌈(1−α)/α⌉ errors | A finite first interval | Interval is (−∞, ∞), with a UserWarning | Warning from `initialize` |

---

## cv.py

### WalkForwardCV

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| gap ≥ horizon | Prevent lookahead | Information leakage | Asserted in split |
| Sufficient data | `n_splits` folds | `split` raises `ValueError` | n ≥ window_size + horizon + extra_gap + n_splits × test_size |
| Temporal ordering | Valid train/test split | Training on future | Check timestamps |

**Critical**: If computing CHANGE targets (y[t+h] - y[t]), ensure target is computed BEFORE train/test split to avoid leakage through target construction.

---

## persistence.py

### compute_move_threshold()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| Training data only | Prevent regime leakage | Optimistic threshold | Strict data partitioning |
| n ≥ 30 | Stable percentile | High variance | Sample size check |

**Critical [BUG-003]**: Computing threshold from full data (train + test) leaks future regime information. Always use training data only.

### compute_move_conditional_metrics()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| n_up ≥ 10, n_down ≥ 10 | Reliable estimates | High variance | Check `is_reliable` property |
| Threshold from training | No leakage | Optimistic MC-SS | Pass explicit threshold; without one, a `FutureWarning` since 2.6.0, and required from 3.0.0 |
| Same-length arrays | Paired comparison | Cannot compute | Raises `ValueError` |

---

## regimes.py

### classify_volatility_regime()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| basis='changes' | Correct methodology | Mislabeled regimes | Use default |
| window < n | Valid rolling | All MED labels | Check data length |
| Sufficient variance | Meaningful thresholds | Degenerate classification | Check std > 1e-8 |

**Critical [BUG-005]**: Using `basis='levels'` mislabels steady drifts as "high volatility". Always use `basis='changes'` (default).

### classify_direction_regime()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| Threshold from training | No leakage | Biased regime labels | Strict partitioning |
| threshold ≥ 0 | Valid classification | Raises ValueError | Asserted |

---

## gates.py

### predictive_signal_test() and the deprecated gate_signal_verification()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| Features relate to the target | Shuffling breaks the relation | No signal to find | Not applicable |
| Model is fit per call | Fresh fit on shuffled | Stale model state | Provided model |
| n_shuffles ≥ 20 | p < 0.05 is reachable | Can never find signal | Warns; default is 100 |

**Interpretation**: If the model beats the shuffled target, it has signal. The signal can be honest or leaked; this gate cannot tell which.

### gate_synthetic_ar1()

| Assumption | Required For | Violation Consequence | Validation |
|------------|--------------|----------------------|------------|
| phi < 1 | Stationarity | Explosive process | Validated range |
| n_samples ≥ 200 | Stable estimates | High variance | Default is 500 |

---

## Validation Checklist

Before using temporalcv, verify:

### Data Quality
- [ ] Data is sorted by time (oldest first)
- [ ] No missing values
- [ ] Sufficient sample size (n ≥ 50 for most applications)

### Train/Test Split
- [ ] Gap ≥ forecast horizon
- [ ] Thresholds computed from training only
- [ ] No feature engineering on full data

### Statistical Tests
- [ ] n ≥ 30 for DM test
- [ ] n ≥ 20 for PT test
- [ ] Residuals approximately stationary

### Conformal Prediction
- [ ] Understand that coverage is approximate for time series
- [ ] Calibration set is large enough (≥ 30)
- [ ] Consider adaptive conformal for distribution shift

### Regime Classification
- [ ] Using basis='changes' for volatility (not levels)
- [ ] Thresholds from training data only
- [ ] Check sample counts per regime

---

## When Assumptions Fail

| Assumption | Fallback |
|------------|----------|
| n too small | Use bootstrap or qualitative comparison |
| Non-stationarity | Apply differencing or detrending first |
| Exchangeability violated | Accept approximate conformal coverage |
| Too few samples per regime | Mask low-n regimes or aggregate |
| Temporal order unknown | Cannot use temporal validation — stop |

---

## Knowledge Tiers for Assumptions

| Assumption | Tier | Justification |
|------------|------|---------------|
| n ≥ 30 for DM | T2 | Standard practice, some debate |
| Gap ≥ horizon | T1 | Theoretically required |
| Training-only thresholds | T2 | BUG-003 fix in v2 |
| basis='changes' | T2 | BUG-005 fix in v2 |
| n_up, n_down ≥ 10 | T3 | Rule of thumb |
| Exchangeability | T1 | Required for exact conformal |
