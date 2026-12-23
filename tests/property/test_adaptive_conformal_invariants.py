"""Property-based tests for ``AdaptiveConformalPredictor`` (#55).

For any sequence of errors, any alpha and gamma in (0, 1), and any window:

1. ``alpha_t`` stays in ``[-gamma, 1 + gamma]`` (Gibbs & Candès 2021, Lemma 4.1).
2. The share of misses over T steps is within ``(max(alpha, 1 - alpha) + gamma) / (gamma T)``
   of alpha (their Proposition 4.1), a bound that holds whatever the data.
3. The same errors times a power of two give the same ``alpha_t`` and the half-widths times
   that power, bit for bit.

Release 2.5.0 moved the cutoff itself by ``gamma * (err_t - alpha)``, in the units of y, so its
path depended on the scale of the errors, against 3 (``docs/audits/evidence_2.6.0/aci``).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from temporalcv.conformal import AdaptiveConformalPredictor

_ERRORS = st.lists(
    st.one_of(
        st.sampled_from([0.0, 1.0, -1.0, 2.5]),  # ties among the errors, and with the cutoff
        # no subnormal after a scaling by 2**-20, where a power of two would round
        st.floats(min_value=-1e6, max_value=1e6).filter(lambda x: x == 0 or abs(x) > 1e-280),
    ),
    min_size=12,
    max_size=150,
)
_LEVEL = st.floats(min_value=0.01, max_value=0.99)
_WINDOW = st.one_of(st.none(), st.just("all"), st.integers(1, 30))


def _path(
    errors: list[float], alpha: float, gamma: float, window: int | str | None, scale: float = 1.0
) -> tuple[AdaptiveConformalPredictor, list[bool]]:
    """Initialize on the first 10 errors, update on the rest; return the misses as well."""
    acp = AdaptiveConformalPredictor(alpha=alpha, gamma=gamma, window=window)  # type: ignore[arg-type]
    values = scale * np.asarray(errors)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a first interval that is unbounded
        acp.initialize(np.zeros(10), values[:10])
    misses = []
    for error in values[10:]:
        alpha_t, half_width = acp.current_alpha, acp.current_quantile
        assert alpha_t is not None and half_width is not None
        misses.append(alpha_t >= 1 or abs(float(error)) > half_width)
        acp.update(0.0, float(error))
    return acp, misses


@settings(max_examples=300, deadline=None)
@given(errors=_ERRORS, alpha=_LEVEL, gamma=_LEVEL, window=_WINDOW)
def test_alpha_t_stays_within_gamma_of_the_unit_interval(
    errors: list[float], alpha: float, gamma: float, window: int | str | None
) -> None:
    acp, _ = _path(errors, alpha, gamma, window)

    slack = 1e-12  # the sums of floats
    assert all(-gamma - slack <= a <= 1 + gamma + slack for a in acp.alpha_history)


@settings(max_examples=300, deadline=None)
@given(errors=_ERRORS, alpha=_LEVEL, gamma=_LEVEL, window=_WINDOW)
def test_the_share_of_misses_is_within_the_papers_bound(
    errors: list[float], alpha: float, gamma: float, window: int | str | None
) -> None:
    acp, misses = _path(errors, alpha, gamma, window)
    steps = len(misses)

    # alpha_{T+1} = alpha + gamma * sum(alpha - err_t): the path moved by the misses seen
    moved = gamma * sum(alpha - float(missed) for missed in misses)
    assert abs(acp.alpha_history[-1] - (alpha + moved)) <= 1e-9
    bound = (max(alpha, 1 - alpha) + gamma) / (gamma * steps)
    assert abs(sum(misses) / steps - alpha) <= bound + 1e-12


@settings(max_examples=200, deadline=None)
@given(errors=_ERRORS, alpha=_LEVEL, gamma=_LEVEL, window=_WINDOW, power=st.integers(-20, 20))
def test_a_power_of_two_scales_the_half_widths_and_nothing_else(
    errors: list[float], alpha: float, gamma: float, window: int | str | None, power: int
) -> None:
    scale = math.ldexp(1.0, power)
    one, misses = _path(errors, alpha, gamma, window)
    scaled, scaled_misses = _path(errors, alpha, gamma, window, scale)

    assert scaled_misses == misses
    assert scaled.alpha_history == one.alpha_history
    assert scaled.quantile_history == [scale * q for q in one.quantile_history]
