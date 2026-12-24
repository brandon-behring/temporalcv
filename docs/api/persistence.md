# API Reference: High-Persistence Metrics

Specialized tools for evaluating forecasts on high-persistence time series.

---

## When to Use

```{mermaid}
graph TD
    A[Evaluate forecasts] --> B{Check ACF at lag 1}

    B -->|ACF < 0.5| C[Standard metrics OK]
    B -->|0.5 ≤ ACF < 0.8| D[Consider MC-SS beside MAE]
    B -->|ACF ≥ 0.8| E[Report MC-SS beside MAE or MASE]

    E --> F{Persistence beats model?}
    F -->|Yes| G[Model has no skill]
    F -->|No| H[Compute MC-SS]

    H --> I{MC-SS interpretation}
    I -->|< 0| J[Worse than persistence]
    I -->|0-0.1| K[Marginal skill]
    I -->|> 0.1| L[Meaningful skill]
```

### Common Mistakes

- **Using MAE on near-unit-root data**
  - Persistence (predict no change) gets low MAE on sticky series
  - Model must beat persistence, not just have "good" MAE

- **Computing threshold on full dataset**
  - `compute_move_threshold()` must use training data only
  - Using test data leaks information about future volatility

- **Ignoring `is_reliable` flag**
  - MC-SS needs n_up ≥ 10 and n_down ≥ 10
  - Small sample sizes produce unreliable estimates

- **Reporting MC-SS alone, or selecting a model on it**
  - MC-SS is not a proper score: an inflated forecast scores higher on it
  - Report it beside MAE or MASE ([why](#mc-ss-is-not-a-proper-score))

**See Also**: [High Persistence Tutorial](../tutorials/high_persistence.md), [Example 04](../tutorials/examples_index.md#04-high-persistence)

---

## Enums

### `MoveDirection`

Direction of value change.

| Value | Description |
|-------|-------------|
| `UP` | Value > threshold |
| `DOWN` | Value < -threshold |
| `FLAT` | \|Value\| ≤ threshold |

---

## Data Classes

### `MoveConditionalResult`

Move-conditional evaluation results.

```python
@dataclass
class MoveConditionalResult:
    mae_up: float           # MAE for upward moves
    mae_down: float         # MAE for downward moves
    mae_flat: float         # MAE for flat periods
    n_up: int               # Count of upward moves
    n_down: int             # Count of downward moves
    n_flat: int             # Count of flat periods
    skill_score: float      # MC-SS
    move_threshold: float   # Threshold used
```

**Properties**:

| Property | Type | Description |
|----------|------|-------------|
| `n_total` | `int` | Total sample count |
| `n_moves` | `int` | UP + DOWN count |
| `is_reliable` | `bool` | True if n_up ≥ 10 and n_down ≥ 10 |
| `move_fraction` | `float` | Fraction that are moves |

**Methods**:
- `to_dict() -> dict`: Convert to dictionary

---

## Functions

### `compute_move_threshold`

Compute move threshold from historical changes.

```python
def compute_move_threshold(
    actuals: np.ndarray,
    percentile: float = 70.0,
    target_mode: Literal["change", "level"] = "change",
) -> float
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `actuals` | `np.ndarray` | required | Historical changes (from training) |
| `percentile` | `float` | `70.0` | Percentile of \|actuals\| for threshold |
| `target_mode` | `str` | `"change"` | What the data are. `"level"` raises: difference the levels first |

**Returns**: Move threshold

**Raises**: `ValueError` if `actuals` is not one-dimensional, is empty or contains NaN, if
`percentile` is outside (0, 100], or if `target_mode` is `"level"` or unknown.

**CRITICAL**: Compute from training data only to prevent leakage.

**Example**:

```python
from temporalcv.persistence import compute_move_threshold

# Training data only!
threshold = compute_move_threshold(train_actuals, percentile=70)
print(f"Move threshold: {threshold:.4f}")
```

---

### `classify_moves`

Classify values into UP, DOWN, FLAT.

```python
def classify_moves(
    values: np.ndarray,
    threshold: float,
) -> np.ndarray
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `values` | `np.ndarray` | Values to classify |
| `threshold` | `float` | Move threshold |

**Returns**: Array of `MoveDirection` enums, one per value (empty for an empty input)

**Raises**: `ValueError` if `values` is not one-dimensional or contains NaN. A NaN is neither
above nor below the threshold and would be labelled FLAT. The threshold must be a real number, finite and at least 0: otherwise `TypeError` (a boolean or a
non-number) or `ValueError`. (Until 2.6.0 a NaN threshold labelled every value FLAT without an error.)

---

### `compute_move_conditional_metrics`

Compute move-conditional evaluation metrics.

```python
def compute_move_conditional_metrics(
    predictions: np.ndarray,
    actuals: np.ndarray,
    threshold: Optional[float] = None,
    threshold_percentile: float = ...,  # deprecated; 70 when not given
    target_mode: Literal["change", "level"] = "change",
) -> MoveConditionalResult
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `predictions` | `np.ndarray` | required | Predicted changes |
| `actuals` | `np.ndarray` | required | Actual changes |
| `threshold` | `float` | `None` | Move threshold computed on the training data with `compute_move_threshold`. `None` computes it from the `actuals` being scored, with a `FutureWarning` since 2.6.0: which rows count as moves then depends on the outcomes evaluated. Required from 3.0.0 |
| `threshold_percentile` | `float` | not given | Deprecated in 2.6.0: the percentile of `|actuals|` taken when `threshold` is `None`, 70 when not given. Passing it issues a `FutureWarning`, also beside a `threshold`, where it has no effect. Removed in 3.0.0 |
| `target_mode` | `str` | `"change"` | What the data are. `"level"` raises: difference the levels first |

**Returns**: `MoveConditionalResult`

**Raises**: `ValueError` if an array is not one-dimensional, is empty or contains NaN, if the
two differ in length, or if `target_mode` is `"level"` or unknown. (Until 2.4.1 an empty input
returned a result whose fields were NaN.) A given threshold is checked as in `classify_moves`.

**Warns**: `FutureWarning` if `threshold` is `None` or `threshold_percentile` is given
([#153](https://github.com/brandon-behring/temporalcv/issues/153)). `mc_skill_score` in
`temporalcv.metrics` warns in the same cases.

**MC-SS Formula**:
```
MC-SS = 1 - (model_MAE_on_moves / persistence_MAE_on_moves)
```

**Example**:

```python
from temporalcv.persistence import compute_move_threshold, compute_move_conditional_metrics

# Compute threshold from training
threshold = compute_move_threshold(train_actuals)

# Evaluate on test
mc = compute_move_conditional_metrics(
    predictions=test_preds,
    actuals=test_actuals,
    threshold=threshold
)

print(f"MC-SS: {mc.skill_score:.3f}")
print(f"MAE on UP: {mc.mae_up:.4f} (n={mc.n_up})")
print(f"MAE on DOWN: {mc.mae_down:.4f} (n={mc.n_down})")
print(f"Reliable: {mc.is_reliable}")
```

---

### `compute_direction_accuracy`

Compute directional accuracy.

```python
def compute_direction_accuracy(
    predictions: np.ndarray,
    actuals: np.ndarray,
    move_threshold: Optional[float] = None,
) -> float
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `predictions` | `np.ndarray` | required | Model predictions |
| `actuals` | `np.ndarray` | required | Actual values |
| `move_threshold` | `float` | `None` | Threshold for 3-class mode |

**Returns**: Direction accuracy (0-1)

**Raises**: `ValueError` if an array is not one-dimensional, is empty or contains NaN, or if the
two differ in length. (Until 2.4.1 an empty input returned 0.0.) A given `move_threshold` is
checked as in `classify_moves`.

**Modes**:

| Mode | Behavior |
|------|----------|
| 2-class (`threshold=None`) | Sign comparison, zeros excluded |
| 3-class (`threshold` provided) | UP/DOWN/FLAT, persistence gets credit for FLAT |

---

### `compute_move_only_mae`

Compute MAE only on moves (excluding FLAT).

```python
def compute_move_only_mae(
    predictions: np.ndarray,
    actuals: np.ndarray,
    threshold: float,
) -> Tuple[float, int]
```

**Parameters**:

| Parameter | Type | Description |
|-----------|------|-------------|
| `predictions` | `np.ndarray` | Model predictions |
| `actuals` | `np.ndarray` | Actual values |
| `threshold` | `float` | Move threshold |

**Returns**: `(mae, n_moves)` tuple; `(nan, 0)` when no actual exceeds the threshold

**Raises**: `ValueError` if an array is not one-dimensional, is empty or contains NaN, or if the
two differ in length. The threshold is checked as in `classify_moves`.

---

### `compute_persistence_mae`

Compute MAE of persistence baseline (predicts 0).

```python
def compute_persistence_mae(
    actuals: np.ndarray,
    threshold: Optional[float] = None,
) -> float
```

**Parameters**:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `actuals` | `np.ndarray` | required | Actual values |
| `threshold` | `float` | `None` | If provided, MAE on moves only |

**Returns**: Persistence MAE (= mean(\|actual\|)); NaN when a threshold is given and no actual
exceeds it

**Raises**: `ValueError` if `actuals` is not one-dimensional, is empty or contains NaN. (Until
2.4.1 an empty input returned NaN.) A given threshold is checked as in `classify_moves`; until
2.6.0 a negative one counted every value as a move.

---

## MC-SS Interpretation

| MC-SS Value | Meaning |
|-------------|---------|
| < 0 | Worse than persistence on moves |
| 0 | Same as persistence (no skill) |
| 0.1 - 0.2 | Modest skill on moves |
| > 0.2 | Strong skill on moves, or an inflated forecast: check the MAE, and verify no leakage |

## MC-SS Is Not a Proper Score

MC-SS scores only the rows where the actual moved, and those rows are chosen by the outcome.
On them the actual is larger in size than a forecast could expect beforehand. A forecast that
is scaled up beyond its best fit therefore gets a higher MC-SS, while its MAE over all rows gets
worse. MC-SS can rank a worse forecast above a better one, so:

- report MC-SS beside MAE or MASE, never in their place;
- do not select, tune or stop a model on MC-SS.

In this example the changes are `0.5 * signal + noise`, so the best forecast of a change is
`0.5 * signal`. Scaling that forecast up makes the MAE worse and the MC-SS better:

```python
import numpy as np
from temporalcv.metrics import compute_mae
from temporalcv.persistence import compute_move_threshold
from temporalcv.metrics import mc_skill_score

rng = np.random.default_rng(0)
signal = rng.standard_normal(20_000)
changes = 0.5 * signal + rng.standard_normal(20_000)

train, test = slice(0, 10_000), slice(10_000, None)
threshold = compute_move_threshold(changes[train])  # from the training half

print(f"persistence: MAE {np.mean(np.abs(changes[test])):.3f}")
for scale in (1.0, 1.5, 2.0, 3.0):
    forecast = scale * 0.5 * signal[test]
    mae = compute_mae(predictions=forecast, actuals=changes[test])
    mc_ss = mc_skill_score(actuals=changes[test], predictions=forecast, threshold=threshold)
    print(f"scale {scale}: MAE {mae:.3f}, MC-SS {mc_ss:.3f}")
```

```text
persistence: MAE 0.901
scale 1.0: MAE 0.809, MC-SS 0.191
scale 1.5: MAE 0.832, MC-SS 0.273
scale 2.0: MAE 0.900, MC-SS 0.319
scale 3.0: MAE 1.136, MC-SS 0.289
```

The doubled forecast is no better than predicting no change (MAE 0.900 against 0.901), and the
tripled one is worse, yet both have a higher MC-SS than the best forecast. The
[2026-12-08 audit](https://github.com/brandon-behring/temporalcv/blob/main/docs/audits/2026-12-08/16_cross_audit_synthesis.md)
(E8) found the same in seven simulated designs: MC-SS was largest for an inflated forecast in
all of them, and the MAE smallest for the fitted one.
