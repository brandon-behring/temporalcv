"""Property-based tests for ``AdaptiveConformalPredictor`` (#55).

For any stream of predictions and actual values, any alpha and gamma in (0, 1), and any
window, with a step a miss when the actual value lies outside the interval that
``predict_interval`` returns, its bounds included:

1. ``alpha_t`` stays in ``[-gamma, 1 + gamma]`` (Gibbs & Candès 2021, Lemma 4.1).
2. ``update`` counts the same misses: ``alpha_t`` falls after each miss and rises after each
   hit.
3. The share of misses over T steps is within ``(max(alpha, 1 - alpha) + gamma) / (gamma T)``
   of alpha (their Proposition 4.1), a bound that holds whatever the data.
4. The same stream times a power of two gives the same ``alpha_t``, the same misses, and the
   half-widths times that power, bit for bit.
5. The same stream moved by a constant gives the same ``alpha_t`` and half-widths, and the
   intervals moved by that constant, where the sums are exact (whole numbers and multiples of
   2**-8 here).

Release 2.5.0 moved the cutoff itself by ``gamma * (err_t - alpha)``, in the units of y, so its
path depended on the scale of the errors, against 4 (``docs/audits/evidence_2.6.0/aci``).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from temporalcv.conformal import AdaptiveConformalPredictor

# no subnormal after a scaling by 2**-20, where a power of two would round
_VALUE = st.floats(min_value=-1e6, max_value=1e6).filter(lambda x: x == 0 or abs(x) > 1e-280)
_STREAM = st.lists(
    st.tuples(
        st.one_of(st.just(0.0), _VALUE),  # the prediction
        st.one_of(
            st.sampled_from([0.0, 1.0, -1.0, 2.5]),  # ties among the errors, and with a bound
            _VALUE,
        ),  # the error, actual - prediction
    ),
    min_size=12,
    max_size=150,
)
_LEVEL = st.one_of(st.sampled_from([0.005, 0.05, 0.1, 0.5]), st.floats(0.001, 0.999))
_WINDOW = st.one_of(st.none(), st.just("all"), st.integers(1, 30))


def _path(
    stream: list[tuple[float, float]],
    alpha: float,
    gamma: float,
    window: int | str | None,
    scale: float = 1.0,
    shift: float = 0.0,
) -> tuple[AdaptiveConformalPredictor, list[bool], list[tuple[float, float]]]:
    """
    Initialize on the first 10 pairs and update on the rest, each actual value being its
    prediction plus its error; return the misses seen in the intervals, and the intervals.
    """
    acp = AdaptiveConformalPredictor(alpha=alpha, gamma=gamma, window=window)  # type: ignore[arg-type]
    predictions = scale * np.array([p for p, _ in stream]) + shift
    actuals = predictions + scale * np.array([e for _, e in stream])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a first interval that is unbounded
        acp.initialize(initial_predictions=predictions[:10], initial_actuals=actuals[:10])
    misses, intervals = [], []
    for prediction, actual in zip(predictions[10:], actuals[10:], strict=True):
        lower, upper = acp.predict_interval(float(prediction))
        intervals.append((lower, upper))
        misses.append(not (lower <= actual <= upper))
        acp.update(prediction=float(prediction), actual=float(actual))
    return acp, misses, intervals


@settings(max_examples=300, deadline=None)
@given(stream=_STREAM, alpha=_LEVEL, gamma=_LEVEL, window=_WINDOW)
def test_alpha_t_stays_within_gamma_of_the_unit_interval(
    stream: list[tuple[float, float]], alpha: float, gamma: float, window: int | str | None
) -> None:
    acp, _, _ = _path(stream, alpha, gamma, window)

    slack = 1e-12  # the sums of floats
    assert all(-gamma - slack <= a <= 1 + gamma + slack for a in acp.alpha_history)


@settings(max_examples=300, deadline=None)
@given(stream=_STREAM, alpha=_LEVEL, gamma=_LEVEL, window=_WINDOW)
def test_update_counts_the_misses_seen_in_the_intervals(
    stream: list[tuple[float, float]], alpha: float, gamma: float, window: int | str | None
) -> None:
    acp, misses, _ = _path(stream, alpha, gamma, window)

    # A hit adds gamma * alpha and a miss takes gamma * (1 - alpha), each at least 1e-6 here
    fell = [after < before for before, after in zip(acp.alpha_history, acp.alpha_history[1:])]
    assert fell == misses


@settings(max_examples=300, deadline=None)
@given(stream=_STREAM, alpha=_LEVEL, gamma=_LEVEL, window=_WINDOW)
def test_the_share_of_misses_is_within_the_papers_bound(
    stream: list[tuple[float, float]], alpha: float, gamma: float, window: int | str | None
) -> None:
    acp, misses, _ = _path(stream, alpha, gamma, window)
    steps = len(misses)

    # alpha_{T+1} = alpha + gamma * sum(alpha - err_t): the path moved by the misses seen
    moved = gamma * sum(alpha - float(missed) for missed in misses)
    assert abs(acp.alpha_history[-1] - (alpha + moved)) <= 1e-9
    bound = (max(alpha, 1 - alpha) + gamma) / (gamma * steps)
    assert abs(sum(misses) / steps - alpha) <= bound + 1e-12


@settings(max_examples=200, deadline=None)
@given(stream=_STREAM, alpha=_LEVEL, gamma=_LEVEL, window=_WINDOW, power=st.integers(-20, 20))
def test_a_power_of_two_scales_the_half_widths_and_nothing_else(
    stream: list[tuple[float, float]],
    alpha: float,
    gamma: float,
    window: int | str | None,
    power: int,
) -> None:
    scale = math.ldexp(1.0, power)
    one, misses, _ = _path(stream, alpha, gamma, window)
    scaled, scaled_misses, _ = _path(stream, alpha, gamma, window, scale)

    assert scaled_misses == misses
    assert scaled.alpha_history == one.alpha_history
    assert scaled.quantile_history == [scale * q for q in one.quantile_history]


_WHOLE = st.integers(-(2**20), 2**20).map(float)
_EIGHTHS = st.integers(-(2**28), 2**28).map(lambda k: k / 256)  # multiples of 2**-8


@settings(max_examples=200, deadline=None)
@given(
    stream=st.lists(st.tuples(_WHOLE, _EIGHTHS), min_size=12, max_size=150),
    alpha=_LEVEL,
    gamma=_LEVEL,
    window=_WINDOW,
    shift=_WHOLE,
)
def test_a_constant_added_to_the_stream_moves_the_intervals_by_it(
    stream: list[tuple[float, float]],
    alpha: float,
    gamma: float,
    window: int | str | None,
    shift: float,
) -> None:
    """Every sum here is exact: at most 2**22 in size, in steps of 2**-8."""
    one, misses, intervals = _path(stream, alpha, gamma, window)
    moved, moved_misses, moved_intervals = _path(stream, alpha, gamma, window, shift=shift)

    assert moved_misses == misses
    assert moved.alpha_history == one.alpha_history
    assert moved.quantile_history == one.quantile_history
    assert moved_intervals == [(lower + shift, upper + shift) for lower, upper in intervals]
