# Model Comparison

Adapters for comparing sklearn models against statistical forecasting baselines.

## Overview

The compare module provides adapters for integrating external forecasting libraries
with temporalcv's evaluation framework:

- **NaiveAdapter/SeasonalNaiveAdapter**: Built-in baseline adapters
- **StatsforecastAdapter**: Wrap statsforecast models (optional dependency)
- **run_comparison**: Run systematic comparisons across multiple models

## Installation

```bash
pip install temporalcv[compare]  # For statsforecast adapters
```

## Core Classes

### `ModelResult`

Result from a single model run:

```python
@dataclass(frozen=True)
class ModelResult:
    model_name: str
    package: str                # "temporalcv", "statsforecast", ...
    metrics: dict[str, float]   # "mae", "rmse", "mape", "direction_accuracy"
    predictions: np.ndarray
    runtime_seconds: float
    model_params: Optional[dict[str, Any]] = None
```

A metric is read with `result.get_metric("mae")` or `result.metrics["mae"]`; the metrics are
not attributes. `get_metric` raises `KeyError` naming the metrics that are present.

### `ComparisonResult`

Result from comparing models on a single dataset:

```python
@dataclass(frozen=True)
class ComparisonResult:
    dataset_name: str
    models: List[ModelResult]
    primary_metric: str  # the metric that ranks the models ("mae" by default)
    best_model: str      # computed: the best model by the primary metric
    statistical_tests: Optional[dict[str, Any]] = None  # DM tests against the best model
```

`best_model`, `get_ranking()` and `compare_to_baseline` read `direction_accuracy` as
higher-is-better and every other metric (`mae`, `rmse`, `mape`, or a metric of your own) as an
error, where lower is better. `get_ranking()` lists the best model first. In
`compare_to_baseline`, `improvement_pct` is positive exactly when `model_is_better` is true.
A model whose predictions cannot be scored (wrong shape or length, empty, or NaN) makes
`run_comparison` raise `ValueError` naming the model.

### `ForecastAdapter`

Abstract base class for model adapters:

```python
class ForecastAdapter(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def package_name(self) -> str: ...

    @abstractmethod
    def fit_predict(
        self,
        train_values: np.ndarray,
        test_size: int,
        horizon: int,
    ) -> np.ndarray: ...
```

An adapter has one method, `fit_predict`: it fits on `train_values` and returns `test_size`
predictions. There is no separate `fit` or `predict`.

## Usage

### Basic Comparison

```python
from temporalcv.compare import run_comparison, NaiveAdapter
from temporalcv.benchmarks import create_synthetic_dataset

# Create dataset
dataset = create_synthetic_dataset(n_obs=200)

# Run comparison against naive baseline
result = run_comparison(dataset, [NaiveAdapter()])

print(f"Best model: {result.best_model}")
print(f"MAE: {result.models[0].get_metric('mae'):.4f}")
```

### Multiple Model Comparison

```python
from temporalcv.compare import (
    run_comparison,
    NaiveAdapter,
    SeasonalNaiveAdapter,
)

# Compare multiple baselines
adapters = [
    NaiveAdapter(),
    SeasonalNaiveAdapter(season_length=12),
]

result = run_comparison(dataset, adapters)

for model in result.models:
    print(f"{model.model_name}: MAE={model.get_metric('mae'):.4f}")
```

### With Statsforecast (optional)

```python
from temporalcv.compare import StatsforecastAdapter

# Wrap statsforecast models
adapters = [
    StatsforecastAdapter("Naive"),
    StatsforecastAdapter("AutoETS"),
    StatsforecastAdapter("AutoTheta"),
]

result = run_comparison(dataset, adapters)
```

The model is one of `"AutoARIMA"`, `"AutoETS"`, `"Naive"`, `"SeasonalNaive"`,
`"HistoricAverage"`, `"WindowAverage"`, `"AutoTheta"`, `"CrostonClassic"`, `"ADIDA"` and
`"IMAPA"`, spelled as statsforecast spells it. Any other name raises `ValueError`.

### Benchmark Suite

```python
from temporalcv.compare import run_benchmark_suite

# Run across multiple datasets
datasets = [
    create_synthetic_dataset(n_obs=200, rng=42),
    create_synthetic_dataset(n_obs=300, rng=1),
]

report = run_benchmark_suite(
    datasets=datasets,
    adapters=[NaiveAdapter(), SeasonalNaiveAdapter(season_length=12)],
)

print(report.summary["wins_by_model"])  # {'Naive': 1, 'SeasonalNaive_12': 1}
print(report.to_markdown())
```

`summary` is a dictionary (`n_datasets`, `wins_by_model`, `mean_metrics_by_model`), not a
method. Any list of datasets works, for example `[load_m3("monthly"), load_m3("quarterly")]`
with the `monash` extra installed.

### Compare to Baseline

```python
from temporalcv.compare import compare_to_baseline

# One model against a baseline (NaiveAdapter unless baseline_adapter is given)
result = compare_to_baseline(dataset, SeasonalNaiveAdapter(season_length=12))

print(f"{result['model_name']} MAE: {result['model_mae']:.4f}")
print(f"{result['baseline_name']} MAE: {result['baseline_mae']:.4f}")
print(f"Improvement: {result['improvement_pct']:.1f}%")
print(f"Better than the baseline: {result['model_is_better']}")
```

`compare_to_baseline` takes a dataset and an adapter, not arrays of predictions, and returns
a dictionary: `model_name`, `baseline_name`, `model_<metric>`, `baseline_<metric>`,
`improvement_pct`, `model_is_better` and `statistical_tests` (the DM test against the better
of the two, or `None`). To test two arrays of forecast errors directly, use
[`dm_test`](statistical_tests.md).

## Built-in Adapters

### NaiveAdapter

Random walk (persistence) baseline: ŷ[t+1] = y[t]

```python
import numpy as np
from temporalcv.compare import NaiveAdapter

train_values = np.arange(40.0)

naive = NaiveAdapter()
preds = naive.fit_predict(train_values, test_size=12, horizon=1)  # twelve times 39.0
```

### SeasonalNaiveAdapter

Seasonal naive baseline: ŷ[t+s] = y[t]

```python
from temporalcv.compare import SeasonalNaiveAdapter

snaive = SeasonalNaiveAdapter(season_length=12)
preds = snaive.fit_predict(train_values, test_size=12, horizon=1)  # 28.0, 29.0, ..., 39.0
```

## Best Practices

1. **Always include persistence baseline** - Compare against the simplest baseline
2. **Use appropriate horizon** - Set gap >= forecast horizon in CV
3. **Check sample sizes** - DM test needs n >= 30 for reliability
4. **Report direction accuracy** - Especially for high-persistence data

## Exported Symbols

```python
from temporalcv.compare import (
    # Data classes
    ModelResult,
    ComparisonResult,
    ComparisonReport,

    # Adapters
    ForecastAdapter,
    NaiveAdapter,
    SeasonalNaiveAdapter,
    StatsforecastAdapter,  # Optional

    # Functions
    run_comparison,
    run_benchmark_suite,
    compare_to_baseline,
    compute_comparison_metrics,
)
```
