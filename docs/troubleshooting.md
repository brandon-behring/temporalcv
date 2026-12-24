# Troubleshooting & FAQ

Common issues and their solutions for temporalcv.

## Installation Issues

### "ModuleNotFoundError: No module named 'temporalcv'"

**Problem**: Package not installed or wrong Python environment.

**Solution**:
```bash
pip install temporalcv
```

Verify installation:
```python
import temporalcv
print(temporalcv.__version__)
```

### Python version requirements

temporalcv requires Python 3.10 or higher. Check your version:
```bash
python --version  # Must be >= 3.10
```

### Optional dependencies

Some features require additional packages:

| Feature | Install Command |
|---------|-----------------|
| FRED data | `pip install temporalcv[fred]` |
| Changepoint detection | `pip install temporalcv[changepoint]` |
| SPA, Reality Check, Phillips–Perron, GARCH volatility | `pip install temporalcv[arch]` |
| Model comparison | `pip install temporalcv[compare]` |
| All extras | `pip install temporalcv[all]` |

---

## Validation Gates

### "Why does gate_suspicious_improvement HALT?"

**Problem**: Improvement >20% over baseline triggers a halt.

**Common causes**:
1. **Leakage in feature engineering** — Features inadvertently include future information
2. **Overfitting to test period** — Model memorized test patterns during development
3. **Weak baseline** — Wrong persistence lag or inappropriate baseline model
4. **A series with little persistence** — The 20% threshold assumes a series close to a random
   walk. A correct model of a series without persistence beats the persistence forecast by 29%,
   and by more than 20% whenever the lag-1 autocorrelation is below about 0.28

**Solution**: Pass the series, `gate_suspicious_improvement(model_metric=model_mae, baseline_metric=baseline_mae, actuals=y)`: the
gate then measures the model against a forecast from the series' own past and not against 20%
(see the [API page](api/gates.md)).
Check that the baseline is the real persistence forecast, `y[t-h]`, on the same test rows.
Then leave the features out one at a time: the
[leakage tutorial](tutorials/leakage_detection.md#finding-the-leaky-feature) shows the code.
`predictive_signal_test()` does not answer this question, because honest signal is signal too.

### "A gate gives WARN and says the series depends on values further back"

**Problem**: `gate_suspicious_improvement` or `gate_theoretical_bounds` gives WARN where you expected
HALT or PASS, or `gate_residual_diagnostics` says that the test of the mean is inconclusive.

**Explanation**: The three gates fit an autoregression of at most `max_lag` lags (default 10) to
learn what the series' own past predicts. A season longer than that, 12 months for example, is not
in the fit, and what the gate concludes from the fit would be wrong: so it tests the fit for the lags
it leaves out, and does not HALT when the test rejects.

**Solution**: Pass `max_lag` equal to the length of the season or more. The fit uses at most one
lag per ten rows, so a season of 12 needs at least 120 rows. `gate_residual_diagnostics` can also be
inconclusive because the residuals trend or wander (a unit root is not rejected): look at a plot of
them before reading any test of their mean.

### "Why does gate_signal_verification HALT?"

**Not a problem**: the model has signal, which is expected of a model that works. The gate compares the
model with itself on shuffled targets; it cannot tell honest signal from leakage. Do not stop a pipeline
on it. The gate is deprecated since 2.6.0 for this reason, and is removed in 3.0.0:
`predictive_signal_test(model, X, y).to_gate()` gives a gate that passes when the model has signal,
and `.to_gate(on_signal="halt")` the gate of today.

### "predictive_signal_test can never find signal"

**Problem**: Too few shuffles. The test warns when this is so.

**Explanation**:
- Minimum p-value is `1/(n_shuffles+1)`, and signal needs a p-value below `alpha`
- For `alpha=0.05`, use `n_shuffles >= 20`
- For `alpha=0.01`, use `n_shuffles >= 100`

**Solution**: Use more shuffles:
```python
# Default is 100, which allows p-values down to ~0.01
result = predictive_signal_test(model, X, y, n_shuffles=100)
```

### "A gate raises ValueError: X contains NaN values"

**Problem**: An input is NaN or infinite. NaN makes every comparison false, so a gate that went on would
return PASS.

**Solution**: Drop or fill the rows before calling the gate. Lag features leave NaN in the first rows.

### "The report says SKIP"

**Problem**: Every gate was skipped, or the report holds no gate. Nothing was checked.

### "gate_temporal_boundary returns HALT"

**Problem**: Gap between train and test is smaller than forecast horizon.

**Solution**: Ensure `gap >= horizon`:
```python
from temporalcv import WalkForwardCV

# For 12-step ahead forecasting
cv = WalkForwardCV(n_splits=5, horizon=12, extra_gap=0, test_size=12)
```

---

## Cross-Validation

### "Not enough samples (...) for N splits"

**Problem**: `WalkForwardCV.split` raises because the data do not hold `n_splits` folds. Through
2.4.1 it yielded the folds that fitted, with a warning since 2.4.0.

**Causes**:
1. The gap (`horizon + extra_gap`) takes rows from the earliest fold
2. `n_splits * test_size` plus the training window exceeds the data

**Solution**: The message gives the number of samples needed. The folds fit when
`n_samples >= w + horizon + extra_gap + n_splits * test_size`, where `w` is `window_size`, or 1
for an expanding window without one. Reduce `n_splits`, `test_size`, `window_size` or the gap:
```python
cv = WalkForwardCV(n_splits=10, horizon=5, extra_gap=0, test_size=20)  # needs 206 samples
cv = WalkForwardCV(n_splits=5, horizon=5, extra_gap=0, test_size=20)   # needs 106 samples
```

### "get_n_splits raises ValueError"

**Problem**: Strict mode (new in v1.0.0) raises errors when splits can't be computed.

**Solution**: Either increase data size or use non-strict mode:
```python
# Option 1: Non-strict mode returns 0 instead of error
n = cv.get_n_splits(X, strict=False)

# Option 2: Reduce n_splits or test_size
cv = WalkForwardCV(n_splits=3, test_size=10)
```

### "CrossFitCV yields fewer splits than n_splits"

**Problem**: CrossFitCV yields `n_splits - 1` pairs by design.

**Explanation**: Fold 0 has no training data (all samples are in test), so it's skipped.

```python
cv = CrossFitCV(n_splits=5)
splits = list(cv.split(X))
assert len(splits) == 4  # Not 5!
```

It yields exactly `n_splits - 1` pairs, or `split` raises `ValueError`: when `n_splits` folds of
`test_size` rows need more rows than the data has, and when `extra_gap` is at least as long as a
fold, so that fold 1 would have no training row. The message gives the number of rows needed.

---

## Statistical Tests

### "DM test p-value is 1.0"

**Problem**: Models have identical performance (no loss differential).

**Causes**:
- Predictions are identical
- All loss differentials are zero

**Solution**: Verify predictions differ:
```python
import numpy as np

loss_diff = errors1**2 - errors2**2
print(f"Mean difference: {np.mean(loss_diff):.6f}")
print(f"All zero: {np.allclose(loss_diff, 0)}")
```

### "HAC variance is zero"

**Problem**: All loss differentials are identical.

**Causes**:
- Models make identical predictions
- Actuals have no variation

**Solution**: Check data variability and model predictions.

### "DM test gives unexpected sign"

**Problem**: Positive statistic means model 1 is *worse*.

**Explanation**: DM tests `E[loss1 - loss2] = 0`. Positive values mean model 1 has higher loss.

```python
result = dm_test(errors1, errors2)
if result.statistic > 0:
    print("Model 1 is worse than Model 2")
else:
    print("Model 1 is better than Model 2")
```

---

## Metrics

### "ValueError: naive_mae must be positive"

**Problem**: `compute_mase` was given `naive_mae=0`. The scale is the mean absolute error of the
naive forecast on the training data, and it is zero when that series is constant, so MASE is
undefined there.

**Solution**: Compute the scale on the training series, and check that the series varies:
```python
naive_errors = np.diff(train_actuals)  # lag-1 differences of the training series
if np.allclose(naive_errors, 0):
    print("Series is constant, MASE undefined")
else:
    naive_mae = np.mean(np.abs(naive_errors))
    mase = compute_mase(predictions=predictions, actuals=actuals, naive_mae=naive_mae)
```

### "Move-conditional MAE returns NaN"

**Problem**: No moves above threshold in data.

**Solution**: Lower threshold or use more data:
```python
from temporalcv.persistence import compute_move_threshold

# Use lower percentile for threshold
threshold = compute_move_threshold(actuals, percentile=50)  # vs default 70
```

### "The move-conditional skill score (MC-SS) is negative"

**Problem**: `compute_move_conditional_metrics(...).skill_score` is below zero.

**Explanation**: MC-SS = 1 - (model_mae / persistence_mae), both computed on the rows with a move
(UP or DOWN). If the model's error there exceeds that of persistence, MC-SS < 0.

**Interpretation**: A value below 0 means the model is worse than persistence on the moves. MC-SS is
not a proper score: report it beside MAE or MASE, not in their place.

---

## FRED API

### "fredapi authentication failed"

**Problem**: Missing or invalid FRED API key.

**Solution**:
1. Get free API key: https://fred.stlouisfed.org/docs/api/api_key.html
2. Set environment variable:
```bash
export FRED_API_KEY=your_key_here
```

Or pass directly:
```python
from temporalcv.benchmarks import load_fred_rates

rates = load_fred_rates(api_key='your_key_here')
```

### "Examples work without FRED API"

The examples that read FRED catch the error themselves and switch to synthetic data, so they
run without a key. `load_fred_rates()` has no fallback of its own. Without a key (the `api_key`
argument or `FRED_API_KEY`) it raises `DatasetNotFoundError`, a `FileNotFoundError` whose
message says how to get one; without the `fred` extra it raises `ImportError`. To fall back in
your own code, catch both:

```python
from temporalcv.benchmarks import (
    DatasetNotFoundError,
    create_synthetic_dataset,
    load_fred_rates,
)

try:
    rates = load_fred_rates(series="DGS10", start="2010-01-01", end="2023-12-31")
except (DatasetNotFoundError, ImportError) as error:
    print(f"FRED data unavailable ({type(error).__name__}); using synthetic data")
    rates = create_synthetic_dataset()
```

---

## High-Persistence Time Series

### "Model MAE is higher than persistence"

**Problem**: This is common for high-persistence series (ACF(1) > 0.9).

**Explanation**: For near-random-walk series:
- Persistence MAE ≈ σ_ε (innovation standard deviation)
- This is a very strong baseline
- MASE > 1 is expected for most models

**Solution**: Use appropriate metrics:
```python
from temporalcv.persistence import compute_move_conditional_metrics

# MC-SS focuses on significant moves
result = compute_move_conditional_metrics(predictions=predictions, actuals=actuals, threshold=threshold)
mc_ss = result.skill_score  # MC-SS (Move-Conditional Skill Score)
```

### "Validation gates pass but model underperforms"

**Problem**: Gates check for leakage/methodology issues, not predictive skill.

**Explanation**:
- Gates ensure you haven't cheated
- A model can be methodologically sound but still underperform

**Solution**: Use statistical tests to compare models:
```python
from temporalcv.statistical_tests import dm_test

result = dm_test(errors_1=model_errors, errors_2=persistence_errors)
print(f"DM statistic: {result.statistic:.3f} (p={result.pvalue:.3f})")
```

---

## Performance

### "predictive_signal_test is slow"

**Problem**: Permutation test requires fitting model many times.

**Solution**: Use effect_size method for development, permutation for production:
```python
# Fast development check (heuristic)
result = predictive_signal_test(model, X, y, method="effect_size")

# Rigorous production check (statistical p-value)
result = predictive_signal_test(model, X, y, method="permutation", n_shuffles=100)
```

### "Conformal prediction is slow"

**Problem**: Walk-forward calibration refits at each step.

**Solution**: Use adaptive conformal, which calibrates once and then updates in one step per
new observation, without a refit:
```python
from temporalcv.conformal import AdaptiveConformalPredictor

predictor = AdaptiveConformalPredictor(
    alpha=0.10,  # 90% intervals
    gamma=0.005,  # the default, the paper's step; a larger one follows changes faster
    window=500,  # the latest 500 absolute errors; each step inserts one into them, sorted
)

# Initialize with calibration set
predictor.initialize(initial_predictions=cal_preds, initial_actuals=cal_actuals)
```

---

## Still stuck?

1. **Check examples**: `examples/` directory has working scripts for each feature
2. **Read API docs**: Each function has detailed docstrings with usage examples
3. **File an issue**: https://github.com/brandon-behring/temporalcv/issues
