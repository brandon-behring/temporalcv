# Changepoint Detection

Structural break detection in time series.

## Overview

A changepoint is a row at which the level of a series shifts. The module finds them, labels the
segments between them, and builds indicator features from them.

## Algorithms

| Function | Method | Dependencies |
|----------|--------|--------------|
| `detect_changepoints_variance` | The difference between the means of two adjacent windows, against a multiple of the noise standard deviation | None |
| `detect_changepoints_pelt` | PELT (Killick, Fearnhead & Eckley 2012): the segmentation that minimizes a cost plus a penalty per changepoint | `ruptures` (`pip install temporalcv[changepoint]`) |
| `detect_changepoints` | Calls one of the two: `method="variance"`, `"pelt"`, or `"auto"` (PELT where `ruptures` is installed) | — |

## Data Classes

```python
@dataclass(frozen=True)
class Changepoint:
    index: int                       # the first row of the new segment
    cost_reduction: float            # a local measure of the size of the change
    regime_before: str | None = None
    regime_after: str | None = None


@dataclass(frozen=True)
class ChangepointResult:
    changepoints: tuple[Changepoint, ...]
    n_segments: int                  # len(changepoints) + 1
    method: str                      # "variance" or "pelt"
    penalty: float                   # the penalty that was applied
```

## Usage

### Variance-Based Detection

```python
import numpy as np
from temporalcv.changepoint import detect_changepoints_variance

rng = np.random.default_rng(42)
series = np.concatenate([np.ones(30), 5 * np.ones(30)]) + rng.normal(0, 0.1, 60)

result = detect_changepoints_variance(series, penalty=3.0, min_segment_length=4, window=8)
print([cp.index for cp in result.changepoints])  # [30]
```

A row is a changepoint where the means of the `window` rows before it and after it differ by more
than `penalty` times the standard deviation of the first differences of the series (a robust
estimate, from their median absolute deviation), and that difference is a local peak.

### PELT (requires ruptures)

```python
import numpy as np
from temporalcv.changepoint import detect_changepoints_pelt

rng = np.random.default_rng(42)
series = np.concatenate([rng.normal(0, 1, 50), rng.normal(3, 1, 50), rng.normal(1, 1, 50)])

result = detect_changepoints_pelt(series, penalty="bic", cost_model="l2")
print([cp.index for cp in result.changepoints])  # [50, 100]
```

**The penalty.** A number is used as given, in the units of the cost. The keywords charge `log(n)`
(`"bic"`) or `2` (`"aic"`) per parameter:

| `cost_model` | Cost of a segment | `"bic"` | `"aic"` |
|--------------|-------------------|---------|---------|
| `"l2"` (default) | Sum of squared deviations from the segment mean | `2 · log(n) · σ̂²` | `4 · σ̂²` |
| `"l1"` | Sum of absolute deviations from the segment median | `2 · log(n) · σ̂` | `4 · σ̂` |
| `"rbf"` | A kernel cost, bounded per row and free of the units of the series | `log(n)` | `2` |

For `"l2"` and `"l1"` a changepoint counts as two parameters, its position and the level of the
segment it opens. `σ̂` is the noise standard deviation, estimated from the first differences of
the series (their median absolute deviation, divided by 0.6745 and by √2), so a shift in level
does not inflate it and the result does not depend on the units of the series.

Measured on 200 simulated series of 200 rows (`jump=1`, `min_size=2`):

| `cost_model`, penalty | Changepoints found in white noise, per series | A shift of one standard deviation at row 100, found within 10 rows |
|-----------------------|-----------------------------------------------|--------------------------------------------------------------------|
| `"l2"`, `"bic"` | 0.11 | 93% |
| `"l1"`, `"bic"` | 0.00 | 86% |
| `"rbf"`, `"bic"` | 0.00 | 89% |
| `"l2"`, `"aic"` | 6.12 | not measured |

`"aic"` does not grow with `n` and reports changepoints in pure noise. The squared-error cost is
not robust: on noise from a t distribution with 3 degrees of freedom, `"l2"` with `"bic"` reports
3.0 changepoints per series, and `"l1"` and `"rbf"` report none.

**`jump`.** The spacing of the rows at which a changepoint may be placed. The default, 1, allows
every row, and the search is then exact. `ruptures` itself defaults to 5.

```{versionchanged} 2.5.0
Through 2.4.1 `"bic"` and `"aic"` were `log(n)` and `2` for every cost, on a cost in the squared
units of the series: white noise of standard deviation 100 gave 38 changepoints out of a possible 39
in 200 rows, and a shift of three standard deviations at a scale of 0.01 gave none. The search used
`ruptures`' default `jump=5`, so a changepoint could only be found at a multiple of 5. A misspelled
`penalty` or `cost_model` now raises `ValueError`.
```

### The dispatcher

```python
import numpy as np
from temporalcv.changepoint import detect_changepoints

rng = np.random.default_rng(42)
series = np.concatenate([np.ones(30), 5 * np.ones(30)]) + rng.normal(0, 0.1, 60)

result = detect_changepoints(series, method="variance", penalty=3.0, window=8)
print(result.method, [cp.index for cp in result.changepoints])  # variance [30]
```

`min_segment_length` is the minimum segment length of either method (`min_size` for PELT). Other
keyword arguments, such as `window` or `jump`, are passed to the method. The variance method has no
information criterion: with `penalty="bic"` or `"aic"` it uses its own default, 3.0.

## Regimes From Changepoints

`classify_regimes_from_changepoints` gives each segment a class, `"LOW"`, `"MEDIUM"` or `"HIGH"`,
by the standard deviation of its first differences (`method="volatility"`), its mean (`"level"`)
or its slope (`"trend"`).
With three or more segments the thresholds are the 33rd and 67th percentiles of the segment values.
With fewer, they are the mean of the segment values minus and plus half its absolute value, so one
segment alone is `"MEDIUM"`. Pass `thresholds=(low, high)` to set them, for example from training
data.

`create_regime_indicators` builds features from the changepoints.

```python
import numpy as np
from temporalcv.changepoint import create_regime_indicators, detect_changepoints_variance

rng = np.random.default_rng(42)
series = np.concatenate([np.ones(30), 5 * np.ones(30)]) + rng.normal(0, 0.1, 60)
found = detect_changepoints_variance(series)

indicators = create_regime_indicators(series, changepoints=found, recent_window=4)
print(sorted(indicators))
# ['is_regime_change', 'periods_since_change', 'regime_HIGH', 'regime_LOW', 'regime_MEDIUM',
#  'regime_labels']
print(np.flatnonzero(indicators["is_regime_change"]).tolist())  # [31, 32, 33, 34]
```

`is_regime_change` is 1 for the `recent_window` rows that follow a changepoint. A series without a
changepoint has no such row. `periods_since_change` counts from the last changepoint; before the
first one it counts from the start of the series.

```{versionchanged} 2.5.0
Through 2.4.1 the first `recent_window` rows after the start of the series were flagged as a recent
regime change, also in a series with no changepoint. For a negative mean the two default thresholds
were in the wrong order: one segment at −10 was `"LOW"` where one at +10 was `"MEDIUM"`.
```

### Features from the training rows

Both detectors are offline: they find a changepoint with the rows after it, and the threshold of
the variance detector and the penalty of PELT use every row. The labels come from statistics of
whole segments, against thresholds taken across segments. Built from the changepoints of a whole
series, the indicators of a row therefore use later rows. Changepoints detected on the training
rows are not enough either: the last training segment runs on into the later rows, whose values
then set its label and, through the thresholds, the labels of every segment.

As features, detect on the training rows of each fold and pass `train_size`. The labels then come
from the training rows alone, and every later row carries the last training label:

```python
import numpy as np
from temporalcv.changepoint import (
    classify_regimes_from_changepoints,
    create_regime_indicators,
    detect_changepoints_variance,
)

rng = np.random.default_rng(0)
series = np.concatenate([np.zeros(60), np.full(60, 3.0)]) + rng.normal(0, 0.5, 120)

found = detect_changepoints_variance(series[:70])  # the 70 training rows only
print([c.index for c in found.changepoints])  # [60]

features = create_regime_indicators(series, changepoints=found, train_size=70)
print(features["periods_since_change"][[69, 70, 119]].tolist())  # [9, 10, 59]

later = series.copy()
later[70:] = -5.0  # other values after the training rows
for values in (series, later):
    labels = classify_regimes_from_changepoints(values, changepoints=found, method="level", train_size=70)
    print(labels[[0, 69, 70, 119]].tolist())  # ['LOW', 'HIGH', 'HIGH', 'HIGH'] both times

labels = classify_regimes_from_changepoints(later, changepoints=found, method="level")  # every row
print(labels[[0, 69, 70, 119]].tolist())  # ['HIGH', 'LOW', 'LOW', 'LOW']
```

A changepoint at or after `train_size` raises `ValueError`. On 200 series of 120 rows with a level
shift at row 60, replacing the rows after the first 70 changed the labels of 68.6 of the 70
training rows on average without `train_size`, and of none with it
(`docs/audits/evidence_2.6.0/regime_indicators/`).

```{versionadded} 2.6.0
`train_size` in `create_regime_indicators` and `classify_regimes_from_changepoints`.
```

## See Also

- [Regimes API](regimes.md) - Volatility and direction regime classification
- [Walk-Forward CV](cv.md) - Temporal cross-validation with gap enforcement

## References

- Killick, R., Fearnhead, P. & Eckley, I. A. (2012). Optimal detection of changepoints with a linear
  computational cost. *Journal of the American Statistical Association* 107(500), 1590–1598.
- Truong, C., Oudre, L. & Vayatis, N. (2020). Selective review of offline change point detection
  methods. *Signal Processing* 167, 107299.
