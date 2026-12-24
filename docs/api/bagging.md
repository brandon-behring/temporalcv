# API Reference: Time Series Bagging

Model-agnostic bagging with time-series-aware bootstrap strategies.

---

## Classes

### `TimeSeriesBagger`

Generic time series bagger.

```python
class TimeSeriesBagger:
    def __init__(
        self,
        base_model: SupportsFitPredict,
        strategy: BootstrapStrategy,
        n_estimators: int = 20,
        aggregation: Literal["mean", "median"] = "mean",
        rng: np.random.Generator | int | None = None,
    )
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_model` | `SupportsFitPredict` | required | Model to bag |
| `strategy` | `BootstrapStrategy` | required | Bootstrap strategy |
| `n_estimators` | `int` | `20` | Number of bootstrap estimators |
| `aggregation` | `str` | `"mean"` | How to combine predictions |
| `rng` | `int`, `numpy.random.Generator` or `None` | `None` | Seed; `None` is not reproducible. `random_state` before 2.6.0 |

**Attributes** (after `fit`):

- `estimators_`: the fitted estimators
- `strategy_`: this bagger's own copy of `strategy`, taken when it was fitted;
  `predict` reads the copy

**Seeds**: `rng` spawns one child seed for the bootstrap samples and one
for each estimator. An estimator's child seed sets every `random_state` parameter
of the cloned base model that is `None` (scikit-learn parameter protocol, nested
parameters included), so two fits with the same integer `rng` give identical
predictions for a stochastic base model such as a random forest. A `random_state`
set on the base model is kept, and all estimators then share it. A base model that
draws random numbers without a `random_state` parameter is not made reproducible.
Before 2.5.0 the per-estimator seeds were drawn and not used.

**Sharing a strategy**: one strategy object can be passed to several baggers.
Before 2.5.0, `predict` read the feature subsets of `FeatureBagging` from the
shared object, so fitting a second bagger changed the first one's predictions.

#### Methods

##### `fit(X, y)`

Fit all estimators on bootstrap samples.

##### `predict(X)`

Return aggregated predictions.

##### `predict_with_uncertainty(X)`

Return predictions with uncertainty estimates.

```python
def predict_with_uncertainty(
    self,
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]
```

**Returns**: `(mean_prediction, std_prediction)`

##### `predict_interval(X, alpha=0.05)`

Return prediction intervals.

```python
def predict_interval(
    self,
    X: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]
```

**Returns**: `(mean, lower, upper)`

---

## Bootstrap Strategies

### `MovingBlockBootstrap`

Block bootstrap preserving local autocorrelation (Kunsch 1989).

```python
class MovingBlockBootstrap(BootstrapStrategy):
    def __init__(
        self,
        block_length: Optional[int] = None,
    )
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `block_length` | `int` | `None` | Block length. If None, auto-compute as n^(1/3) |

---

### `StationaryBootstrap`

Geometric block lengths for stationarity (Politis & Romano 1994).

```python
class StationaryBootstrap(BootstrapStrategy):
    def __init__(
        self,
        expected_block_length: Optional[float] = None,
    )
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `expected_block_length` | `float` | `None` | Expected block length. If None, auto-compute. |

---

### `FeatureBagging`

Random subspace method (Ho 1998).

```python
class FeatureBagging(BootstrapStrategy):
    def __init__(
        self,
        max_features: float = 0.7,
    )
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_features` | `float` | `0.7` | Fraction of features per estimator |

**Attributes**: `feature_indices_`, the feature subset of each estimator from the
most recent call to `generate_samples`. A `TimeSeriesBagger` predicts with the
subsets of its own copy (`strategy_`), so the object can be shared between baggers.

---

## Factory Functions

### `create_block_bagger`

Create bagger with Moving Block Bootstrap.

```python
def create_block_bagger(
    base_model: SupportsFitPredict,
    n_estimators: int = 20,
    block_length: Optional[int] = None,
    aggregation: str = "mean",
    rng: np.random.Generator | int | None = None,
) -> TimeSeriesBagger
```

**Example**:

```python
from sklearn.linear_model import Ridge
from temporalcv.bagging import create_block_bagger

bagger = create_block_bagger(
    Ridge(alpha=1.0),
    n_estimators=50,
    block_length=10,
    rng=42
)

bagger.fit(X_train, y_train)
mean, lower, upper = bagger.predict_interval(X_test, alpha=0.10)
```

---

### `create_stationary_bagger`

Create bagger with Stationary Bootstrap.

```python
def create_stationary_bagger(
    base_model: SupportsFitPredict,
    n_estimators: int = 20,
    expected_block_length: Optional[float] = None,
    aggregation: str = "mean",
    rng: np.random.Generator | int | None = None,
) -> TimeSeriesBagger
```

---

### `create_feature_bagger`

Create bagger with Feature Bagging (Random Subspace).

```python
def create_feature_bagger(
    base_model: SupportsFitPredict,
    n_estimators: int = 20,
    max_features: float = 0.7,
    aggregation: str = "mean",
    rng: np.random.Generator | int | None = None,
) -> TimeSeriesBagger
```

---

## Strategy Selection

| Strategy | Use When |
|----------|----------|
| `MovingBlockBootstrap` | Standard time series with known autocorrelation |
| `StationaryBootstrap` | Varying block lengths needed, uncertain structure |
| `FeatureBagging` | High-dimensional features, reduce overfitting |

---

## Complete Example

```python
import numpy as np
from sklearn.linear_model import Ridge
from temporalcv.bagging import create_block_bagger

# Generate data
np.random.seed(42)
n = 300
y = np.zeros(n)
for t in range(1, n):
    y[t] = 0.9 * y[t-1] + np.random.randn() * 0.1

X = np.column_stack([np.roll(y, i) for i in range(1, 6)])[5:]
y = y[5:]

# Split
train_end = 200

# Create and fit bagger
bagger = create_block_bagger(
    Ridge(alpha=1.0),
    n_estimators=50,
    block_length=15,
    rng=42
)
bagger.fit(X[:train_end], y[:train_end])

# Get predictions with uncertainty
mean, std = bagger.predict_with_uncertainty(X[train_end:])
print(f"Mean std: {std.mean():.4f}")

# Get intervals
mean, lower, upper = bagger.predict_interval(X[train_end:], alpha=0.10)
coverage = np.mean((y[train_end:] >= lower) & (y[train_end:] <= upper))
print(f"Coverage: {coverage:.1%}")
print(f"Mean width: {np.mean(upper - lower):.4f}")
```
