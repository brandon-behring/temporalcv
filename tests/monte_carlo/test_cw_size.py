"""
Rejection rate of ``cw_test`` at a horizon above 1 when the hypothesis holds (#175).

Tier 2: statistical calibration, run nightly.

The design is issue #175's: ``y`` is white noise and the target is the sum of its next ``h``
values. The restricted forecast is 0. The unrestricted forecast is a rolling regression
(120 observations) of the target on a constant and an AR(1) predictor (coefficient 0.9)
that is independent of ``y``, so the larger model's extra predictor is irrelevant. One
hundred forecasts per sample; the test is one-sided (``alternative="less"``).

Release 2.5.0 rejected in 0.080 of samples at h = 4 and in 0.068 at h = 8 at the 5% level
(``docs/audits/evidence_2.6.0/cw_test/cw_size_2.5.0.out``, 2,000 samples per cell).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.signal import lfilter

from temporalcv.statistical_tests import cw_test

N_SAMPLES = 2000
WINDOW = 120
N_FORECASTS = 100
LEVEL = 0.05
# The issue's acceptance: at most the level plus two standard errors of N_SAMPLES samples.
CEILING = LEVEL + 2 * math.sqrt(LEVEL * (1 - LEVEL) / N_SAMPLES)


def window_sums(values: np.ndarray) -> np.ndarray:
    """Sums of ``values`` over rows ``i + 1`` to ``i + WINDOW``, for each forecast ``i``."""
    prefix = np.concatenate([[0.0], np.cumsum(values)])
    starts = np.arange(1, N_FORECASTS + 1)
    return np.asarray(prefix[starts + WINDOW] - prefix[starts])


def one_sample(rng: np.random.Generator, h: int) -> tuple[np.ndarray, np.ndarray]:
    """The actuals and the unrestricted forecasts of one sample."""
    length = WINDOW + N_FORECASTS + 2 * h
    y = rng.standard_normal(length + h)
    shocks = rng.standard_normal(length)
    shocks[0] /= math.sqrt(1 - 0.81)  # start the predictor in its stationary distribution
    x = lfilter([1.0], [1.0, -0.9], shocks)
    prefix = np.concatenate([[0.0], np.cumsum(y)])
    target = prefix[np.arange(length) + h + 1] - prefix[np.arange(length) + 1]
    # The forecast made at t = WINDOW + h + i uses rows i + 1 to i + WINDOW, whose targets
    # are known at t.
    sx, sy = window_sums(x), window_sums(target)
    sxx, sxy = window_sums(x * x), window_sums(x * target)
    slope = (sxy - sx * sy / WINDOW) / (sxx - sx * sx / WINDOW)
    intercept = (sy - slope * sx) / WINDOW
    origins = WINDOW + h + np.arange(N_FORECASTS)
    return target[origins], intercept + slope * x[origins]


@pytest.fixture(scope="module")
def pvalues() -> dict[int, np.ndarray]:
    """One-sided p-values of the default test, for each horizon."""
    out = {}
    zeros = np.zeros(N_FORECASTS)
    for h in (4, 8):
        rng = np.random.default_rng([20261222, h])
        found = []
        for _ in range(N_SAMPLES):
            actual, unrestricted = one_sample(rng, h)
            result = cw_test(
                errors_unrestricted=actual - unrestricted,
                errors_restricted=actual,
                predictions_unrestricted=unrestricted,
                predictions_restricted=zeros,
                horizon=h,
                alternative="less",
            )
            # A nan compares false with the level and would pass for a non-rejection.
            assert np.isfinite(result.statistic) and np.isfinite(result.pvalue)
            found.append(result.pvalue)
        out[h] = np.array(found)
    return out


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestCWTestSizeAtLongerHorizons:
    @pytest.mark.parametrize("h", [4, 8])
    def test_the_level_is_held(self, pvalues: dict[int, np.ndarray], h: int) -> None:
        """
        At most 5% plus two standard errors (0.0597). A rate below 2% would mean that the
        test has stopped rejecting: the Clark-West statistic is below its level at h = 1
        (0.033 on this design), but not by that much.
        """
        rate = float(np.mean(pvalues[h] < LEVEL))

        assert 0.02 <= rate <= CEILING, f"rejection rate {rate:.4f}"
