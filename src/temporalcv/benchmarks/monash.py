"""
Monash Forecasting Repository Loaders.

Provides loaders for M3, M4 datasets with documented train/test splits.

Requires: datasetsforecast (optional dependency)

Example
-------
>>> from temporalcv.benchmarks import load_m3, load_m4
>>> # SKIP reason: needs network + the datasetsforecast package (downloads M3/M4)
>>> m3 = load_m3(subset="monthly")  # doctest: +SKIP
>>> m4 = load_m4(subset="weekly", sample_size=100)  # doctest: +SKIP
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._validation import check_option
from temporalcv.benchmarks.base import (
    DatasetMetadata,
    TimeSeriesDataset,
    validate_dataset,
)

MONASH_URL = "https://forecastingdata.org/"


def _default_cache_dir() -> str:
    """Return a sane cache directory for datasetsforecast downloads.

    Resolves to ``$XDG_CACHE_HOME/datasetsforecast`` if set, else
    ``~/.cache/datasetsforecast``. Avoids the upstream-library bug where
    ``directory=None`` is stringified into a literal ``"None"`` directory.
    """
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    cache = Path(base) / "datasetsforecast"
    cache.mkdir(parents=True, exist_ok=True)
    return str(cache)


M3_HORIZONS: dict[str, int] = {
    "yearly": 6,
    "quarterly": 8,
    "monthly": 18,
    "other": 8,
}

M4_HORIZONS: dict[str, int] = {
    "yearly": 6,
    "quarterly": 8,
    "monthly": 18,
    "weekly": 13,
    "daily": 14,
    "hourly": 48,
}

# Frequency codes for metadata
M3_FREQUENCY: dict[str, str] = {
    "yearly": "Y",
    "quarterly": "Q",
    "monthly": "M",
    "other": "D",
}

M4_FREQUENCY: dict[str, str] = {
    "yearly": "Y",
    "quarterly": "Q",
    "monthly": "M",
    "weekly": "W",
    "daily": "D",
    "hourly": "H",
}


_M3_SUBSETS = ("yearly", "quarterly", "monthly", "other")
_M4_SUBSETS = ("yearly", "quarterly", "monthly", "weekly", "daily", "hourly")


def _check_datasetsforecast() -> None:
    """Check datasetsforecast is installed."""
    try:
        from datasetsforecast.m3 import M3  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "datasetsforecast required for M3/M4 loading.\n"
            "Install with: pip install temporalcv[monash]\n"
            "Or: pip install datasetsforecast"
        ) from e


@keyword_only_after(1)
def load_m3(
    subset: Literal["yearly", "quarterly", "monthly", "other"] = "monthly",
    sample_size: int | None = None,
) -> TimeSeriesDataset:
    """
    Load M3 Competition dataset from Monash repository.

    Parameters
    ----------
    subset : {'yearly', 'quarterly', 'monthly', 'other'}, default='monthly'
        Frequency subset to load
    sample_size : int, optional
        Number of series to sample (for testing)

    Returns
    -------
    TimeSeriesDataset
        M3 dataset with competition split

    Raises
    ------
    ValueError
        If ``subset`` is not one of the four names
    ImportError
        If datasetsforecast not installed

    Notes
    -----
    M3 Competition (2000):
    - 3003 time series total
    - Monthly: 1428, Quarterly: 756, Yearly: 645, Other: 174
    - Standard horizons per frequency

    .. versionchanged:: 2.5.0
       The subset is passed to datasetsforecast under the capitalised name it
       expects (``'Monthly'``). Before, every subset raised ``Unknown group``.
    """
    check_option("subset", subset, _M3_SUBSETS)
    _check_datasetsforecast()

    from datasetsforecast.m3 import M3

    # datasetsforecast names its groups 'Yearly', 'Quarterly', 'Monthly', 'Other', and
    # its lookup is case-sensitive.
    df, _, _ = M3.load(directory=_default_cache_dir(), group=subset.title())

    # Convert to array format
    unique_ids = df["unique_id"].unique()
    if sample_size is not None and sample_size < len(unique_ids):
        rng = np.random.default_rng(42)
        unique_ids = rng.choice(unique_ids, size=sample_size, replace=False)

    series_list = []
    original_lengths: list[int] = []
    for uid in unique_ids:
        vals = df[df["unique_id"] == uid]["y"].values.astype(np.float64)
        series_list.append(vals)
        original_lengths.append(len(vals))

    # Truncate to common length (required for array format)
    min_len_int = min(original_lengths)
    max_len_int = max(original_lengths)
    was_truncated = min_len_int != max_len_int
    values = np.array([s[:min_len_int] for s in series_list], dtype=np.float64)

    # M3 Competition protocol: test = last `horizon` observations
    horizon = M3_HORIZONS[subset]
    train_end_idx = min_len_int - horizon

    metadata = DatasetMetadata(
        name=f"m3_{subset}",
        frequency=M3_FREQUENCY[subset],
        horizon=horizon,
        n_series=len(values),
        total_observations=values.size,
        train_end_idx=train_end_idx,
        characteristics={
            "competition": "M3",
            "documented_splits": True,
        },
        license="open_access",
        source_url=MONASH_URL,
        official_split=not was_truncated,  # Only true if data unchanged from competition
        truncated=was_truncated,
        original_series_lengths=original_lengths if was_truncated else None,
        split_source="M3 Competition (Makridakis & Hibon, 2000)",
    )

    dataset = TimeSeriesDataset(
        metadata=metadata,
        values=values,
    )

    validate_dataset(dataset)
    return dataset


@keyword_only_after(1)
def load_m4(
    subset: Literal["yearly", "quarterly", "monthly", "weekly", "daily", "hourly"] = "monthly",
    sample_size: int | None = 100,
) -> TimeSeriesDataset:
    """
    Load M4 Competition dataset from Monash repository.

    Parameters
    ----------
    subset : {'yearly', 'quarterly', 'monthly', 'weekly', 'daily', 'hourly'}
        Frequency subset to load
    sample_size : int, default=100
        Number of series to sample (M4 is very large)

    Returns
    -------
    TimeSeriesDataset
        M4 dataset with competition split

    Raises
    ------
    ValueError
        If ``subset`` is not one of the six names
    ImportError
        If datasetsforecast not installed

    Notes
    -----
    M4 Competition (2018):
    - 100,000 time series total
    - Diverse domains and frequencies
    """
    check_option("subset", subset, _M4_SUBSETS)
    _check_datasetsforecast()

    from datasetsforecast.m4 import M4

    # datasetsforecast expects capitalized group names: 'Monthly' not 'monthly'
    df, _, _ = M4.load(directory=_default_cache_dir(), group=subset.title())

    unique_ids = df["unique_id"].unique()
    if sample_size is not None and sample_size < len(unique_ids):
        rng = np.random.default_rng(42)
        unique_ids = rng.choice(unique_ids, size=sample_size, replace=False)

    series_list = []
    original_lengths: list[int] = []
    for uid in unique_ids:
        vals = df[df["unique_id"] == uid]["y"].values.astype(np.float64)
        series_list.append(vals)
        original_lengths.append(len(vals))

    # Truncate to common length (required for array format)
    min_len_int = min(original_lengths)
    max_len_int = max(original_lengths)
    was_truncated = min_len_int != max_len_int
    values = np.array([s[:min_len_int] for s in series_list], dtype=np.float64)

    # M4 Competition protocol: test = last `horizon` observations
    horizon = M4_HORIZONS[subset]
    train_end_idx = min_len_int - horizon

    metadata = DatasetMetadata(
        name=f"m4_{subset}",
        frequency=M4_FREQUENCY[subset],
        horizon=horizon,
        n_series=len(values),
        total_observations=values.size,
        train_end_idx=train_end_idx,
        characteristics={
            "competition": "M4",
            "documented_splits": True,
        },
        license="open_access",
        source_url=MONASH_URL,
        official_split=not was_truncated,  # Only true if data unchanged from competition
        truncated=was_truncated,
        original_series_lengths=original_lengths if was_truncated else None,
        split_source="M4 Competition (Makridakis et al., 2018)",
    )

    dataset = TimeSeriesDataset(
        metadata=metadata,
        values=values,
    )

    validate_dataset(dataset)
    return dataset


# =============================================================================
# Public API
# =============================================================================

__all__ = ["load_m3", "load_m4", "MONASH_URL", "M3_HORIZONS", "M4_HORIZONS"]
