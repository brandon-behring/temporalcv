# Diagnostics

Tools for understanding what drives validation results and how sensitive they are to parameter choices.

## Overview

The diagnostics module provides two key capabilities:

1. **Influence diagnostics** - Identify which observations disproportionately affect test statistics
2. **Sensitivity analysis** - Assess how results change with different parameter choices

## Influence Diagnostics

When a DM test shows significant difference between models, you should ask: "Is this driven by a few outliers or consistent across the sample?"

```python
from temporalcv.diagnostics import compute_dm_influence

# Get influence scores for each observation
influence = compute_dm_influence(errors_1=errors1, errors_2=errors2, horizon=1)

# Check for high-influence observations
print(f"High-influence observations: {influence.n_high_influence_obs}")
print(f"High-influence blocks: {influence.n_high_influence_blocks}")

# Investigate specific observations
high_obs = np.where(influence.observation_high_mask)[0]
print(f"Indices of high-influence observations: {high_obs}")
```

### Interpreting Influence Results

The `InfluenceDiagnostic` provides two views:

- **`observation_influence`**: HAC-adjusted per-observation scores (for exploration)
- **`block_influence`**: Block jackknife scores (recommended for decisions)

Use block influence for decisions because:
- It respects temporal dependence structure
- It's theoretically justified for serially correlated data
- Observation-level influence can be misleading with autocorrelation

The blocks have `horizon` rows each and cover every row: where `horizon` does not divide the number of rows, the
last block holds the remainder. `block_indices` lists them as `(start, end)` pairs. A block is
flagged when the size of its influence exceeds `influence_threshold` times the standard deviation of
the block influences, so with very few blocks (four, say) no block can be flagged.

```{versionchanged} 2.5.0
Through 2.4.1 there were `n // h` blocks and the last `n mod h` rows were in none. An outlier among
those rows moved every block's influence by the same amount: a spike in row 49 of 50, with `horizon=4`,
flagged all 12 blocks. It now flags the block of rows 48 and 49.
```

## Gap Sensitivity Analysis

How robust are your results to the gap parameter choice?

```python
from temporalcv.diagnostics import gap_sensitivity_analysis

result = gap_sensitivity_analysis(
    model=my_model,
    X=X,
    y=y,
    gap_range=range(0, 15),
    metric="mae",
    degradation_threshold=0.10,
)

print(f"Break-even gap: {result.break_even_gap}")
print(f"Sensitivity score: {result.sensitivity_score:.3f}")

# Plot sensitivity curve
import matplotlib.pyplot as plt
plt.plot(result.gap_values, result.metrics)
plt.axhline(result.baseline_metric * 1.1, color='r', linestyle='--', label='10% degradation')
plt.xlabel("Gap")
plt.ylabel("MAE")
plt.title("Gap Sensitivity Analysis")
plt.legend()
```

Each fold is fitted on a fresh copy of `model` (`sklearn.base.clone`, or `copy.deepcopy` for an
object without `get_params`), so the object you pass is never fitted and the result does not depend
on the order of `gap_range`. A model that can be neither cloned nor copied raises `TypeError`. A gap
too large for the data to hold `n_splits` folds gets `NaN`; an error raised by the model itself is
raised to you.

```{versionchanged} 2.5.0
Through 2.4.1 a model that `clone` refused was fitted in place, fold after fold and gap after gap:
a model that predicts its own number of fits scored 2 and 5 for the gaps `[0, 2]`, and 2 and 5 again
for `[2, 0]`. A `ValueError` raised by the model was reported as `NaN` for that gap. The same copy
rule now holds in `walk_forward_evaluate`, `NestedWalkForwardCV` and the gates that fit a model.
```

### Interpreting Sensitivity Results

- **`break_even_gap`**: First gap where performance degrades beyond threshold
- **`sensitivity_score`**: Coefficient of variation (higher = more sensitive)

A model with `break_even_gap=1` is concerning—performance drops immediately with any gap, suggesting possible lookahead bias.

## Best Practices

1. **Always run influence diagnostics** when publishing results
   - High-influence observations should be investigated
   - Consider leave-one-out robustness checks

2. **Gap sensitivity is a leakage detector**
   - Sharp degradation at extra_gap=1 suggests temporal leakage
   - Gradual degradation is expected as forecasting horizon increases

3. **Combine with validation gates**
   - Check plausibility first: `gate_suspicious_improvement()` against persistence
   - Use diagnostics for deeper investigation

## API Reference

See the function signatures below for complete documentation.
