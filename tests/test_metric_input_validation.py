"""
Every metric refuses an input it cannot score.

Until 2.4.1 each module checked its own inputs, and most checked only the length. A
column of ``n`` predictions against ``n`` flat actuals broadcast to an ``n`` by ``n``
matrix, and the mean of that matrix was returned as the metric:
``compute_mae([[0], [2]], [0, 2])`` gave 1.0 where the error is 0 (#98). An empty array
gave 0.0 or NaN, and a NaN gave a hit rate.

``CASES`` holds one valid call per public function. ``test_bad_input_raises`` applies
five bad inputs to each and requires ``ValueError``; the exceptions are the functions
that return one value per element, listed in ``DOCUMENTED`` with the value they return.
``test_every_public_function_is_probed`` fails when a public function has no case.

This is the edge probe of the audit of 2026-12-08 (03, CODE-05), kept as a test.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import temporalcv.metrics as metrics
import temporalcv.persistence as persistence
from temporalcv import statistical_tests as st
from temporalcv.compare.base import compute_comparison_metrics
from tests._keyword_calls import by_keyword

_RNG = np.random.default_rng(0)
N = 60
_Y = _RNG.standard_normal(N)
_P = _Y + 0.3 * _RNG.standard_normal(N)
_POS = np.abs(_Y) + 1.0
_PPOS = _POS + 0.1
_PROB = _RNG.uniform(0.05, 0.95, N)
_LABEL = (_RNG.uniform(size=N) < 0.4).astype(float)
_LOWER, _UPPER = _P - 1.0, _P + 1.0
_VOL = np.abs(_RNG.standard_normal(N)) + 0.5
_SAMPLES = _Y[:, None] + _RNG.standard_normal((N, 30))
_E1 = _RNG.standard_normal(N)
_E2 = _RNG.standard_normal(N)

Case = tuple[Callable[..., object], list[np.ndarray], dict[str, Any]]

# name -> (function, array arguments in order, other arguments)
CASES: dict[str, Case] = {
    "compute_mae": (metrics.compute_mae, [_P, _Y], {}),
    "compute_mse": (metrics.compute_mse, [_P, _Y], {}),
    "compute_rmse": (metrics.compute_rmse, [_P, _Y], {}),
    "compute_mape": (metrics.compute_mape, [_PPOS, _POS], {}),
    "compute_smape": (metrics.compute_smape, [_PPOS, _POS], {}),
    "compute_bias": (metrics.compute_bias, [_P, _Y], {}),
    "compute_naive_error": (metrics.compute_naive_error, [_Y], {}),
    "compute_mase": (metrics.compute_mase, [_P, _Y], {"naive_mae": 1.0}),
    "compute_mrae": (metrics.compute_mrae, [_P, _Y, _Y + 1.0], {}),
    "compute_theils_u": (metrics.compute_theils_u, [_P, _Y], {}),
    "compute_forecast_correlation": (metrics.compute_forecast_correlation, [_P, _Y], {}),
    "compute_r_squared": (metrics.compute_r_squared, [_P, _Y], {}),
    "compute_direction_brier": (metrics.compute_direction_brier, [_PROB, _LABEL], {}),
    "compute_pr_auc": (metrics.compute_pr_auc, [_PROB, _LABEL], {}),
    "compute_calibrated_direction_brier": (
        metrics.compute_calibrated_direction_brier,
        [_PROB, _LABEL],
        {},
    ),
    "convert_predictions_to_direction_probs": (
        metrics.convert_predictions_to_direction_probs,
        [_P, _VOL],
        {},
    ),
    "compute_pinball_loss": (metrics.compute_pinball_loss, [_Y, _P], {"tau": 0.5}),
    "compute_crps": (metrics.compute_crps, [_Y, _SAMPLES], {}),
    "compute_interval_score": (
        metrics.compute_interval_score,
        [_Y, _LOWER, _UPPER],
        {"alpha": 0.1},
    ),
    "compute_quantile_coverage": (metrics.compute_quantile_coverage, [_Y, _LOWER, _UPPER], {}),
    "compute_winkler_score": (metrics.compute_winkler_score, [_Y, _LOWER, _UPPER], {"alpha": 0.1}),
    "compute_sharpe_ratio": (metrics.compute_sharpe_ratio, [0.01 * _Y], {}),
    "compute_max_drawdown[returns]": (
        lambda r: metrics.compute_max_drawdown(returns=r),
        [0.01 * _Y],
        {},
    ),
    "compute_max_drawdown[cumulative_returns]": (
        lambda c: metrics.compute_max_drawdown(cumulative_returns=c),
        [np.cumprod(1 + 0.01 * _Y)],
        {},
    ),
    "compute_cumulative_return": (metrics.compute_cumulative_return, [0.01 * _Y], {}),
    "compute_information_ratio": (metrics.compute_information_ratio, [0.01 * _P, 0.01 * _Y], {}),
    "compute_hit_rate": (metrics.compute_hit_rate, [_P, _Y], {}),
    "compute_profit_factor": (metrics.compute_profit_factor, [_P, _Y], {}),
    "compute_profit_factor[returns]": (
        lambda p, r: metrics.compute_profit_factor(
            predicted_changes=p, actual_changes=_Y, returns=r
        ),
        [_P, 0.01 * _Y],
        {},
    ),
    "compute_calmar_ratio": (metrics.compute_calmar_ratio, [0.01 * _Y], {}),
    "compute_linex_loss": (metrics.compute_linex_loss, [_P, _Y], {}),
    "compute_asymmetric_mape": (metrics.compute_asymmetric_mape, [_PPOS, _POS], {}),
    "compute_directional_loss": (metrics.compute_directional_loss, [_P, _Y], {}),
    "compute_directional_loss[previous_actuals]": (
        lambda prev, p, y: metrics.compute_directional_loss(
            predictions=p, actuals=y, previous_actuals=prev
        ),
        [_Y - 1.0, _P, _Y],
        {},
    ),
    "compute_squared_log_error": (metrics.compute_squared_log_error, [_PPOS, _POS], {}),
    "compute_huber_loss": (metrics.compute_huber_loss, [_P, _Y], {}),
    "compute_local_volatility": (metrics.compute_local_volatility, [_Y], {"window": 5}),
    "RollingVolatility.estimate": (metrics.RollingVolatility(window=5).estimate, [_Y], {}),
    "EWMAVolatility.estimate": (metrics.EWMAVolatility(span=5).estimate, [_Y], {}),
    "compute_volatility_normalized_mae": (
        metrics.compute_volatility_normalized_mae,
        [_P, _Y, _VOL],
        {},
    ),
    "compute_volatility_weighted_mae": (
        metrics.compute_volatility_weighted_mae,
        [_P, _Y, _VOL],
        {},
    ),
    "compute_volatility_stratified_metrics": (
        metrics.compute_volatility_stratified_metrics,
        [_P, _Y, _VOL],
        {},
    ),
    "mc_skill_score": (metrics.mc_skill_score, [_Y, _P], {"threshold": 0.5}),
    "compute_move_threshold": (persistence.compute_move_threshold, [_Y], {}),
    "classify_moves": (persistence.classify_moves, [_Y], {"threshold": 0.5}),
    "compute_move_conditional_metrics": (
        persistence.compute_move_conditional_metrics,
        [_P, _Y],
        {"threshold": 0.5},
    ),
    "compute_direction_accuracy": (persistence.compute_direction_accuracy, [_P, _Y], {}),
    "compute_direction_accuracy[move_threshold]": (
        persistence.compute_direction_accuracy,
        [_P, _Y],
        {"move_threshold": 0.5},
    ),
    "compute_move_only_mae": (persistence.compute_move_only_mae, [_P, _Y], {"threshold": 0.5}),
    "compute_persistence_mae": (persistence.compute_persistence_mae, [_Y], {}),
    "compute_comparison_metrics": (compute_comparison_metrics, [_P, _Y], {}),
    # The paired forecast tests were in the audit's probe: dm_test returned a statistic
    # for two (n, 2) arrays, and pt_test counted 2n observations.
    "dm_test": (st.dm_test, [_E1, _E2], {}),
    "pt_test": (st.pt_test, [_Y, _P], {}),
    "cw_test": (st.cw_test, [_E1, _E2, _Y - _E1, _Y - _E2], {}),
    "gw_test": (st.gw_test, [_E1, _E2], {}),
    "forecast_encompassing_test": (st.forecast_encompassing_test, [_Y, _Y - _E1, _Y - _E2], {}),
}


def _empty(args: list[np.ndarray]) -> list[np.ndarray]:
    return [a[:0] for a in args]


def _nan_in_first(args: list[np.ndarray]) -> list[np.ndarray]:
    out = [np.array(a, dtype=float, copy=True) for a in args]
    out[0][3] = np.nan
    return out


def _two_columns(args: list[np.ndarray]) -> list[np.ndarray]:
    return [np.stack([a, a], axis=1) if a.ndim == 1 else a for a in args]


def _column_first(args: list[np.ndarray]) -> list[np.ndarray]:
    return [args[0].reshape(-1, 1), *args[1:]]


def _shorter_first(args: list[np.ndarray]) -> list[np.ndarray]:
    return [args[0][:-1], *args[1:]]


BAD: dict[str, Callable[[list[np.ndarray]], list[np.ndarray]]] = {
    "empty": _empty,
    "nan": _nan_in_first,
    "two_columns": _two_columns,
    "column_first": _column_first,
    "shorter_first": _shorter_first,
}

# Functions that return one value per element. An empty input has an empty answer, and
# convert_predictions_to_direction_probs keeps a missing prediction missing.
DOCUMENTED: dict[tuple[str, str], Callable[[Any], bool]] = {
    ("convert_predictions_to_direction_probs", "empty"): lambda out: out.shape == (0,),
    ("convert_predictions_to_direction_probs", "nan"): lambda out: (
        out.shape == (N,) and np.isnan(out[3]) and not np.isnan(np.delete(out, 3)).any()
    ),
    ("compute_local_volatility", "empty"): lambda out: out.shape == (0,),
    ("RollingVolatility.estimate", "empty"): lambda out: out.shape == (0,),
    ("EWMAVolatility.estimate", "empty"): lambda out: out.shape == (0,),
    ("classify_moves", "empty"): lambda out: out.shape == (0,),
}


def _outcome(name: str, bad: str) -> str | None:
    """Return a description of what went wrong for one case, or None when it is as required."""
    fn, args, kwargs = CASES[name]
    try:
        out = by_keyword(fn, *BAD[bad](args), **kwargs)
    except ValueError:
        if (name, bad) in DOCUMENTED:
            return f"{bad}: raised, but its documented value is listed in DOCUMENTED"
        return None
    except Exception as exc:  # noqa: BLE001 - any other error is the failure reported
        return f"{bad}: raised {type(exc).__name__} and not ValueError: {exc}"
    if (name, bad) in DOCUMENTED:
        return None if DOCUMENTED[(name, bad)](out) else f"{bad}: returned {out!r}"
    return f"{bad}: returned {out!r}"


@pytest.mark.parametrize("name", sorted(CASES))
def test_valid_input_is_accepted(name: str) -> None:
    """Each case is a call that works, so a refusal below is caused by the bad input."""
    fn, args, kwargs = CASES[name]
    by_keyword(fn, *args, **kwargs)


@pytest.mark.parametrize("name", sorted(CASES))
def test_bad_input_raises(name: str) -> None:
    """Empty, NaN, two columns, a column against a flat array, and a shorter array."""
    _, args, _ = CASES[name]
    problems = []
    for bad in BAD:
        if len(args) == 1 and bad in ("column_first", "shorter_first"):
            continue  # with one array these are the two-dimensional and the valid case
        problem = _outcome(name, bad)
        if problem:
            problems.append(problem)

    assert not problems, f"{name}: " + "; ".join(problems)


def test_every_public_function_is_probed() -> None:
    """A function added to ``metrics`` or ``persistence`` needs a case here."""
    probed = {name.split("[")[0] for name in CASES}
    public = {
        getattr(module, name).__name__
        for module in (metrics, persistence)
        for name in module.__all__
        if inspect.isfunction(getattr(module, name))
    }

    assert public <= probed, f"public functions without a case: {sorted(public - probed)}"


def test_the_issue_example() -> None:
    """``compute_mae([[0], [2]], [0, 2])`` returned 1.0 for a forecast with no error (#98)."""
    with pytest.raises(ValueError, match="predictions must be one-dimensional"):
        metrics.compute_mae(predictions=[[0], [2]], actuals=[0, 2])  # type: ignore[list-item]

    assert metrics.compute_mae(predictions=[0, 2], actuals=[0, 2]) == 0.0


@pytest.mark.parametrize(
    "name",
    [
        "compute_hit_rate",  # 2.4.1: the share of all n * n pairs with equal signs
        "compute_pinball_loss",  # the pinball loss over all n * n pairs
        "compute_volatility_weighted_mae",  # n times a weighted error over all pairs
        "compute_move_only_mae",  # an error over rows selected by a broadcast mask
        "mc_skill_score",  # a skill score from a broadcast error
    ],
)
def test_a_column_is_named_in_the_error(name: str) -> None:
    """A column against a flat array raised nothing in 2.4.1; the message now says why."""
    fn, args, kwargs = CASES[name]

    with pytest.raises(ValueError, match="must be one-dimensional, got shape \\(60, 1\\)"):
        by_keyword(fn, *_column_first(args), **kwargs)


def test_garch_estimator_refuses_two_columns() -> None:
    """The GARCH estimator shares the check; it needs the optional ``arch`` package."""
    pytest.importorskip("arch")

    with pytest.raises(ValueError, match="values must be one-dimensional"):
        metrics.volatility_weighted.GARCHVolatility().estimate(np.stack([_Y, _Y], axis=1))


def test_a_model_that_cannot_be_scored_is_named() -> None:
    """``run_comparison`` names the model whose predictions hold a NaN."""
    from temporalcv.benchmarks import DatasetMetadata, TimeSeriesDataset
    from temporalcv.compare import NaiveAdapter, run_comparison

    class Broken(NaiveAdapter):
        @property
        def model_name(self) -> str:
            return "Broken"

        def fit_predict(self, train_values: np.ndarray, test_size: int, horizon: int) -> np.ndarray:
            predictions = np.full(test_size, float(train_values[-1]))
            predictions[0] = np.nan
            return predictions

    data = TimeSeriesDataset(DatasetMetadata("up", "D", 4, 1, 20, 16), np.arange(20.0))

    with pytest.raises(ValueError, match="Broken cannot be scored: predictions contains NaN"):
        run_comparison(data, [NaiveAdapter(), Broken()], include_dm_test=False)
