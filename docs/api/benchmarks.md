# Benchmarks

Dataset loaders for standard forecasting benchmarks.

## Overview

The benchmarks module provides loaders for well-known forecasting datasets:

- **FRED**: Federal Reserve Economic Data (macroeconomic indicators)
- **M5**: Walmart sales forecasting competition data
- **M3/M4**: Makridakis forecasting competitions
- **GluonTS**: Amazon's GluonTS benchmark datasets (electricity, traffic)

Each loader returns a `TimeSeriesDataset` object compatible with temporalcv evaluation.

## Installation

Each benchmark has optional dependencies:

```bash
pip install temporalcv[fred]       # FRED economic data
pip install temporalcv[monash]     # M3/M4 datasets
pip install temporalcv[gluonts]    # GluonTS datasets
pip install temporalcv[benchmarks] # All benchmark loaders
```

## Core Classes

### `TimeSeriesDataset`

Standard dataset interface for temporalcv:

```python
import numpy as np
from temporalcv.benchmarks import TimeSeriesDataset, DatasetMetadata

values = np.arange(100, dtype=float)
dataset = TimeSeriesDataset(
    values=values,
    metadata=DatasetMetadata(
        name="my_series",
        frequency="D",
        horizon=1,
        n_series=1,
        total_observations=len(values),
        train_end_idx=80,
    ),
)

# Get train/test split: the first 80 values and the last 20
train, test = dataset.get_train_test_split()
```

`n_series` and `total_observations` are required. Without `train_end_idx`,
`get_train_test_split()` raises `ValueError`.

### `create_synthetic_dataset`

Create synthetic AR(1) data for testing:

```python
from temporalcv.benchmarks import create_synthetic_dataset

# Create synthetic dataset with known properties
dataset = create_synthetic_dataset(
    n_obs=200,
    ar_coef=0.95,  # High persistence
    rng=42
)
```

## Usage

### FRED Economic Data

```python
from temporalcv.benchmarks import load_fred_rates

# Load interest rate data (requires FRED API key)
rates = load_fred_rates(series="DGS10")  # 10-Year Treasury
print(f"Shape: {len(rates.values)}")

# Several series: one row per series, one column per date
curve = load_fred_rates(series=["DGS10", "DGS2"], start="2010-01-01", end="2023-12-31")
print(curve.values.shape)  # (2, n_obs)
print(curve.timestamps[0], curve.timestamps[-1])
```

`values` has shape `(n_obs,)` for one series and `(n_series, n_obs)` for several, in the order the
series were named, and `timestamps` holds the date of each observation. `frequency` is `"D"` (the
observations as FRED returns them), `"W"` (the last observation of each week ending Friday, the
default) or `"M"` (the last of each calendar month); any other value raises `ValueError`.

Several series are stacked date by date. After resampling they must have the same dates, or the
loader raises `ValueError` naming the two series, their date ranges and the number of dates that
differ. Two daily Treasury series share a calendar. A daily and a monthly series do at `"M"`, with
an `end` that both cover, and do not at `"W"`. A date on which any series has no value (a holiday,
for example) is dropped from all of them.

```{versionchanged} 2.5.0
Several series are returned as `(n_series, n_obs)`. Before, the array was `(n_obs, n_series)`: the
loader raised "leaves only ... test observations", or, with more series than dates, split along the
series. `timestamps` was `None`.
```

### M5 Competition Data

```python
from temporalcv.benchmarks import load_m5

# Load M5 data (user must download from Kaggle first)
dataset = load_m5(path="/path/to/m5/data")
```

### M3/M4 Competitions

```python
from temporalcv.benchmarks import load_m3, load_m4

# Load M3 monthly series
m3_monthly = load_m3(subset="monthly")

# Load M4 weekly series
m4_weekly = load_m4(subset="weekly")
```

`load_m3` takes `subset` in `"yearly"`, `"quarterly"`, `"monthly"`, `"other"`; `load_m4` also takes
`"weekly"`, `"daily"` and `"hourly"`, and not `"other"`. Any other value raises `ValueError`. Until
2.5.0 every `load_m3` call raised `Unknown group`, because the subset reached datasetsforecast in
lower case.

### GluonTS Datasets

```python
from temporalcv.benchmarks import load_electricity, load_traffic

# Load electricity demand data
elec = load_electricity()

# Load traffic speed data
traffic = load_traffic()
```

## Best Practices

1. **Use for benchmarking only** - These datasets help compare methods, not replace domain data
2. **Check data quality** - Some series may have missing values or anomalies
3. **Document settings** - Record which datasets and subsets you used
4. **Verify official splits** - Some loaders truncate data; check `metadata.official_split`

## Exported Symbols

```python
from temporalcv.benchmarks import (
    # Core classes
    Dataset,
    DatasetMetadata,
    TimeSeriesDataset,
    DatasetNotFoundError,

    # Functions
    create_synthetic_dataset,
    validate_dataset,

    # Optional (if dependencies installed)
    load_fred_rates,
    load_m3,
    load_m4,
    load_m5,
    load_electricity,
    load_traffic,
)
```
