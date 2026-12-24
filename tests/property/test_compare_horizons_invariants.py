"""Property-based tests for the comparisons across horizons (#118, audit 04 STAT-08).

For any horizons, lengths and errors of each horizon:

1. ``compare_horizons`` gives at each horizon the DM test of that horizon's errors, and its
   horizons are those of the mappings in increasing order.
2. The result at a horizon does not change when the errors of the other horizons change, or
   when the mappings list their horizons in another order.
3. ``compare_models_horizons`` gives at each horizon ``compare_multiple_models`` on that
   horizon's errors.
4. One pair of arrays with several horizons raises.

Release 2.5.0 ran the test of one pair of errors at every horizon, which fails 1 and 4.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from temporalcv.statistical_tests import (
    compare_horizons,
    compare_models_horizons,
    compare_multiple_models,
    dm_test,
)

Case = tuple[tuple[int, ...], dict[str, dict[int, np.ndarray]]]


@st.composite
def errors_by_horizon(draw: st.DrawFn, models: int = 2) -> Case:
    """Distinct horizons, a length for each, and the errors of each model at each."""
    horizons = tuple(
        draw(st.lists(st.integers(min_value=1, max_value=12), min_size=1, max_size=4, unique=True))
    )
    lengths = {h: draw(st.integers(min_value=30, max_value=90)) for h in horizons}
    rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=2**32 - 1)))
    errors = {}
    for model in range(models):
        scale = draw(st.floats(min_value=0.5, max_value=2.0))
        errors[f"m{model}"] = {h: rng.normal(0.0, scale, lengths[h]) for h in horizons}
    return horizons, errors


def _same(a: float, b: float) -> bool:
    """Equal, or both not a number."""
    return a == b or (math.isnan(a) and math.isnan(b))


@given(errors_by_horizon())
@settings(max_examples=100, deadline=None)
def test_each_horizon_is_the_test_of_its_errors(case: Case) -> None:
    horizons, errors = case
    result = compare_horizons(errors_1=errors["m0"], errors_2=errors["m1"])

    assert result.horizons == tuple(sorted(horizons))
    for h in horizons:
        alone = dm_test(errors_1=errors["m0"][h], errors_2=errors["m1"][h], horizon=h)
        assert _same(result.dm_results[h].statistic, alone.statistic)
        assert _same(result.dm_results[h].pvalue, alone.pvalue)
        assert result.n_per_horizon[h] == errors["m0"][h].size


@given(errors_by_horizon(), st.integers(min_value=0, max_value=2**32 - 1))
@settings(max_examples=100, deadline=None)
def test_other_horizons_and_their_order_change_nothing(case: Case, seed: int) -> None:
    horizons, errors = case
    target = horizons[0]
    rng = np.random.default_rng(seed)
    replaced = {
        name: {h: e if h == target else rng.normal(0.0, 3.0, e.size) for h, e in by_h.items()}
        for name, by_h in errors.items()
    }
    reordered = {name: dict(reversed(list(by_h.items()))) for name, by_h in replaced.items()}

    first = compare_horizons(errors_1=errors["m0"], errors_2=errors["m1"]).dm_results[target]
    second = compare_horizons(errors_1=reordered["m0"], errors_2=reordered["m1"]).dm_results[target]

    assert _same(first.statistic, second.statistic)
    assert _same(first.pvalue, second.pvalue)


@given(errors_by_horizon(models=3))
@settings(max_examples=50, deadline=None)
def test_each_horizon_of_several_models_is_their_comparison_there(case: Case) -> None:
    horizons, errors = case
    result = compare_models_horizons(errors)

    for h in horizons:
        alone = compare_multiple_models({name: by_h[h] for name, by_h in errors.items()}, horizon=h)
        got = result.pairwise_by_horizon[h]
        assert got.best_model == alone.best_model
        for pair, dm_result in alone.pairwise_results.items():
            assert _same(got.pairwise_results[pair].pvalue, dm_result.pvalue)


@given(st.lists(st.integers(min_value=1, max_value=12), min_size=2, max_size=5, unique=True))
@settings(max_examples=30, deadline=None)
def test_one_pair_for_several_horizons_raises(horizons: list[int]) -> None:
    rng = np.random.default_rng(118)
    errors_1, errors_2 = rng.normal(0.0, 1.0, 60), rng.normal(0.0, 1.2, 60)

    with pytest.raises(ValueError, match="one array each"):
        compare_horizons(errors_1=errors_1, errors_2=errors_2, horizons=horizons)
