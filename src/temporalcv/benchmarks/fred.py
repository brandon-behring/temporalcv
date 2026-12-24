"""
FRED Economic Data Loader.

Loads interest rate and yield curve data from FRED (public domain).

Requires: fredapi (optional dependency)

Example
-------
>>> from temporalcv.benchmarks import load_fred_rates
>>> # SKIP reason: needs network + a FRED API key (live download)
>>> dataset = load_fred_rates(series="DGS10", start="2010-01-01")  # doctest: +SKIP
>>> train, test = dataset.get_train_test_split()  # doctest: +SKIP

Notes
-----
FRED data is public domain (US government data).
Get API key from: https://fred.stlouisfed.org/docs/api/api_key.html
"""

from __future__ import annotations

import os
from typing import Any, Literal

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._validation import check_option
from temporalcv.benchmarks.base import (
    DatasetMetadata,
    DatasetNotFoundError,
    TimeSeriesDataset,
    validate_dataset,
)

# Standard FRED series for rate forecasting
FRED_RATE_SERIES: dict[str, str] = {
    "DGS10": "10-Year Treasury Constant Maturity Rate",
    "DGS2": "2-Year Treasury Constant Maturity Rate",
    "DGS5": "5-Year Treasury Constant Maturity Rate",
    "DGS30": "30-Year Treasury Constant Maturity Rate",
    "FEDFUNDS": "Federal Funds Effective Rate",
    "AAA": "Moody's Seasoned Aaa Corporate Bond Yield",
    "BAA": "Moody's Seasoned Baa Corporate Bond Yield",
}


_FREQUENCIES = ("D", "W", "M")


def _check_fredapi() -> None:
    """Check fredapi is installed."""
    try:
        import fredapi  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "fredapi required for FRED data loading.\n"
            "Install with: pip install temporalcv[fred]\n"
            "Or: pip install fredapi"
        ) from e


def _resample(observations: Any, frequency: str) -> Any:
    """Keep the last observation of each week ending Friday, or of each calendar month.

    The bins are given as offset objects, not as the aliases ``"W-FRI"`` and ``"ME"``:
    pandas older than 2.2 does not know ``"ME"``, and pandas 3 no longer knows ``"M"``.
    """
    import pandas as pd

    if frequency == "W":
        return observations.resample(pd.offsets.Week(weekday=4)).last()
    if frequency == "M":
        return observations.resample(pd.offsets.MonthEnd()).last()
    return observations


def _date_span(index: Any) -> str:
    """``first to last`` of a date index, for an error message."""
    if len(index) == 0:
        return "no dates"
    return f"{index.min():%Y-%m-%d} to {index.max():%Y-%m-%d}"


def _require_shared_dates(series_ids: list[str], loaded: list[Any], frequency: str) -> None:
    """Raise ``ValueError`` unless every series has an entry for the same dates.

    The series are stacked date by date, so a date that one of them lacks would pair
    observations of different days.
    """
    first_id, first = series_ids[0], loaded[0].index
    for series_id, observations in zip(series_ids[1:], loaded[1:]):
        dates = observations.index
        if dates.equals(first):
            continue
        raise ValueError(
            f"FRED series {first_id!r} and {series_id!r} do not cover the same dates at "
            f"frequency {frequency!r}: {first_id!r} has {len(first)} dates "
            f"({_date_span(first)}), {series_id!r} has {len(dates)} ({_date_span(dates)}); "
            f"{len(first.difference(dates))} dates are missing from {series_id!r} and "
            f"{len(dates.difference(first))} are in it alone. Several series are stacked "
            "date by date, so they must share their dates: choose series published on one "
            "calendar, a frequency that puts them on one, and a start and end that all of "
            "them cover."
        )


@keyword_only_after(1)
def load_fred_rates(
    series: str | list[str] = "DGS10",
    start: str = "2000-01-01",
    end: str | None = None,
    api_key: str | None = None,
    frequency: Literal["D", "W", "M"] = "W",
    train_fraction: float = 0.8,
) -> TimeSeriesDataset:
    """
    Load interest rate data from FRED.

    Parameters
    ----------
    series : str or list[str], default="DGS10"
        FRED series ID(s) to load. Common choices:
        - DGS10: 10-Year Treasury
        - DGS2: 2-Year Treasury
        - FEDFUNDS: Fed Funds Rate
    start : str, default="2000-01-01"
        Start date (YYYY-MM-DD)
    end : str, optional
        End date (YYYY-MM-DD). Default: today.
        **IMPORTANT**: For reproducible results, always set an explicit end date.
        Running with end=None on different days produces different datasets.
    api_key : str, optional
        FRED API key. If None, uses FRED_API_KEY env var.
    frequency : {'D', 'W', 'M'}, default='W'
        ``'D'`` keeps the observations as FRED returns them; ``'W'`` keeps the last
        observation of each week ending Friday; ``'M'`` the last of each calendar month.
    train_fraction : float, default=0.8
        Fraction of data for training (for standard split)

    Returns
    -------
    TimeSeriesDataset
        ``values`` has shape ``(n_obs,)`` for one series and ``(n_series, n_obs)`` for
        several, in the order given, with time on the last axis. ``timestamps`` holds
        the date of each observation. A date on which any series has no value is
        dropped from all of them. The split is at ``int(n_obs * train_fraction)``.

    Raises
    ------
    ValueError
        If ``frequency`` is not one of the three codes; if FRED returns no observation
        for a series; if several series do not have the same dates after resampling; or
        if no date has a value for every series.
    ImportError
        If fredapi not installed
    DatasetNotFoundError
        If API key not configured

    Notes
    -----
    FRED data is public domain (US government).
    Get API key from: https://fred.stlouisfed.org/docs/api/api_key.html

    **Date Pinning for Reproducibility:**
    Without an explicit `end` date, this function fetches data up to today,
    making results non-reproducible across different runs. For reproducible
    research, always specify both `start` and `end`:

        dataset = load_fred_rates("DGS10", start="2010-01-01", end="2023-12-31")

    Examples
    --------
    >>> # SKIP reason: needs network + a FRED API key (live download)
    >>> # Reproducible (date-pinned)
    >>> dataset = load_fred_rates("DGS10", start="2010-01-01", end="2023-12-31")  # doctest: +SKIP
    >>> train, test = dataset.get_train_test_split()  # doctest: +SKIP
    >>>
    >>> # Non-reproducible (changes daily)
    >>> dataset = load_fred_rates("DGS10", frequency="W")  # doctest: +SKIP
    >>>
    >>> # Two series: values.shape == (2, n_obs)
    >>> curve = load_fred_rates(["DGS10", "DGS2"], end="2023-12-31")  # doctest: +SKIP

    .. versionchanged:: 2.5.0
       Several series are returned as ``(n_series, n_obs)``; before, the array was
       ``(n_obs, n_series)`` and the loader raised or split along the series axis.
       Series whose dates differ raise instead of being paired row by row.
       ``timestamps`` is filled in.
    """
    check_option("frequency", frequency, _FREQUENCIES)
    _check_fredapi()

    from fredapi import Fred

    # Get API key
    key = api_key or os.environ.get("FRED_API_KEY")
    if key is None:
        raise DatasetNotFoundError(
            dataset_name="FRED",
            download_url="https://fred.stlouisfed.org/docs/api/api_key.html",
            instructions=(
                "1. Create free account at FRED\n"
                "2. Request API key\n"
                "3. Set FRED_API_KEY environment variable or pass api_key parameter"
            ),
        )

    fred = Fred(api_key=key)

    # Handle single series or list
    series_list = [series] if isinstance(series, str) else list(series)
    if not series_list:
        raise ValueError("series must name at least one FRED series, got an empty list")

    loaded = []
    for s in series_list:
        observations = fred.get_series(s, observation_start=start, observation_end=end)
        if len(observations) == 0:
            raise ValueError(
                f"FRED returned no observations for {s!r} between {start} and {end or 'today'}."
            )
        loaded.append(_resample(observations, frequency))
    _require_shared_dates(series_list, loaded, frequency)

    # One row per series, one column per date: time is the last axis, as
    # TimeSeriesDataset reads it.
    by_series = np.vstack([np.asarray(resampled, dtype=np.float64) for resampled in loaded])

    # Remove NaN (FRED has missing observations): a date is kept when every series has it
    complete = ~np.isnan(by_series).any(axis=0)
    if not complete.any():
        raise ValueError(
            f"No date between {start} and {end or 'today'} has a value for every one of "
            f"{series_list} at frequency {frequency!r}."
        )
    by_series = by_series[:, complete]
    timestamps = np.asarray(loaded[0].index)[complete]
    values = by_series[0] if len(series_list) == 1 else by_series

    # Compute train/test split
    n_obs = by_series.shape[1]
    train_end_idx = int(n_obs * train_fraction)

    # Standard horizon for rates: 2 weeks (per MYGA research)
    horizon = 2 if frequency == "W" else 1

    # Track date-pinning for reproducibility
    is_date_pinned = end is not None

    metadata = DatasetMetadata(
        name=f"fred_{series_list[0]}" if len(series_list) == 1 else "fred_multi",
        frequency=frequency,
        horizon=horizon,
        n_series=len(series_list),
        total_observations=values.size,
        train_end_idx=train_end_idx,
        characteristics={
            "series_ids": series_list,
            "high_persistence": True,  # Rates are highly persistent
            "acf1_typical": 0.99,
            "date_pinned": is_date_pinned,
            "start_date": start,
            "end_date": end,  # None if not pinned
        },
        license="public_domain",
        source_url="https://fred.stlouisfed.org/",
        official_split=False,  # No official split; train_fraction is invented
        truncated=False,
        original_series_lengths=None,
        split_source=f"temporalcv convenience ({train_fraction:.0%} train)",
    )

    dataset = TimeSeriesDataset(
        metadata=metadata,
        values=values,
        timestamps=timestamps,
    )

    validate_dataset(dataset)
    return dataset


def list_available_series() -> dict[str, str]:
    """
    Return dictionary of commonly-used FRED rate series.

    Returns
    -------
    dict[str, str]
        Series ID -> Description mapping
    """
    return FRED_RATE_SERIES.copy()


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    "load_fred_rates",
    "list_available_series",
    "FRED_RATE_SERIES",
]
