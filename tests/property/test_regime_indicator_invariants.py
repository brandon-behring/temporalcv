"""
Property: with ``train_size``, no regime indicator of any row depends on the rows after the
training rows (#133).
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from temporalcv.changepoint import (
    Changepoint,
    classify_regimes_from_changepoints,
    create_regime_indicators,
)


@st.composite
def a_split(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, list[Changepoint], int]:
    """A series, the same series with other rows after training, changepoints, train_size."""
    n = draw(st.integers(min_value=2, max_value=150))
    train_size = draw(st.integers(min_value=1, max_value=n))
    seed = draw(st.integers(min_value=0, max_value=2**32 - 1))
    rng = np.random.default_rng(seed)
    series = rng.standard_normal(n) * rng.uniform(0.1, 10) + rng.uniform(-50, 50)
    later = series.copy()
    later[train_size:] = rng.standard_normal(n - train_size) * 100 + rng.uniform(-1e3, 1e3)
    count = draw(st.integers(min_value=0, max_value=max(0, min(5, train_size - 1))))
    rows = sorted(rng.choice(np.arange(1, train_size), size=count, replace=False).tolist())
    return series, later, [Changepoint(index=int(i), cost_reduction=1.0) for i in rows], train_size


@given(a_split(), st.sampled_from(["volatility", "level", "trend"]), st.integers(1, 10))
@settings(max_examples=200, deadline=None)
def test_no_indicator_depends_on_later_rows(
    split: tuple[np.ndarray, np.ndarray, list[Changepoint], int], method: str, window: int
) -> None:
    """Rows after train_size replaced by other values leave every indicator of every row."""
    series, later, found, train_size = split
    for kind in (series, later):
        assert len(kind) == len(series)
    a = classify_regimes_from_changepoints(
        series, changepoints=found, method=method, train_size=train_size
    )  # type: ignore[arg-type]
    b = classify_regimes_from_changepoints(
        later, changepoints=found, method=method, train_size=train_size
    )  # type: ignore[arg-type]
    np.testing.assert_array_equal(a, b)
    first = create_regime_indicators(
        series, changepoints=found, recent_window=window, train_size=train_size
    )
    second = create_regime_indicators(
        later, changepoints=found, recent_window=window, train_size=train_size
    )
    for key in first:
        np.testing.assert_array_equal(first[key], second[key], err_msg=key)


@given(a_split(), st.sampled_from(["volatility", "level", "trend"]))
@settings(max_examples=100, deadline=None)
def test_the_training_rows_are_labelled_as_a_series_of_their_own(
    split: tuple[np.ndarray, np.ndarray, list[Changepoint], int], method: str
) -> None:
    """The labels of the training rows are those of the training rows alone."""
    series, _, found, train_size = split
    labels = classify_regimes_from_changepoints(
        series, changepoints=found, method=method, train_size=train_size
    )  # type: ignore[arg-type]
    own = classify_regimes_from_changepoints(series[:train_size], changepoints=found, method=method)  # type: ignore[arg-type]
    np.testing.assert_array_equal(labels[:train_size], own)
    assert set(labels[train_size:]) <= {own[-1]}
