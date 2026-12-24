"""
Rejection rate of ``gw_test`` on errors of four-step forecasts when the hypothesis holds.

Tier 2: statistical calibration, run nightly.

The design is the audit's (``docs/audits/2026-12-08/evidence/multistep/e3_gw_size.py``,
``H0_flat``): two independent moving averages of order 3 with unit weights, squared loss.
The expected loss differential given what was known four periods earlier is then zero.
On 10,000 samples of 250 observations ``gw_test(horizon=4)`` rejected in 3.2% at the 5%
level, and ``gw_test`` without the horizon in 99.96%
(``docs/audits/evidence_2.6.0/gw_multistep/gw_size_branch.out``).
"""

from __future__ import annotations

import numpy as np
import pytest

from temporalcv.statistical_tests import gw_test

N_SAMPLES = 2000
N_OBS = 250
HORIZON = 4


def moving_average_errors(rng: np.random.Generator) -> np.ndarray:
    """Return errors that are a moving average of order ``HORIZON - 1`` of unit shocks."""
    shocks = rng.standard_normal(N_OBS + HORIZON - 1)
    return np.asarray(np.convolve(shocks, np.ones(HORIZON), mode="valid"))


@pytest.fixture(scope="module")
def pvalues() -> tuple[np.ndarray, np.ndarray]:
    """P-values with the horizon named, and with the errors taken for one-step errors."""
    rng = np.random.default_rng(20261222)
    named, as_one_step = [], []
    for _ in range(N_SAMPLES):
        e1, e2 = moving_average_errors(rng), moving_average_errors(rng)
        result = gw_test(errors_1=e1, errors_2=e2, horizon=HORIZON)
        # A nan compares false with 0.05 and would pass for a non-rejection.
        assert np.isfinite(result.statistic) and np.isfinite(result.pvalue)
        named.append(result.pvalue)
        as_one_step.append(gw_test(errors_1=e1, errors_2=e2).pvalue)
    return np.array(named), np.array(as_one_step)


@pytest.mark.slow
@pytest.mark.monte_carlo
class TestGWTestSizeAtFourSteps:
    def test_with_the_horizon_the_level_is_held(
        self, pvalues: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """
        At most 5% plus three standard errors of 2,000 samples (0.0146): 6.5%.

        The test is conservative at this sample size (3.2% on 10,000 samples); a rate
        below 1.5% would mean that it has stopped rejecting at all.
        """
        rate = float(np.mean(pvalues[0] < 0.05))

        assert 0.015 <= rate <= 0.065, f"rejection rate {rate:.4f}"

    def test_without_the_horizon_a_true_hypothesis_is_rejected(
        self, pvalues: tuple[np.ndarray, np.ndarray]
    ) -> None:
        """What release 2.5.0 returned for such errors, and what the default still returns."""
        rate = float(np.mean(pvalues[1] < 0.05))

        assert rate > 0.95, f"rejection rate {rate:.4f}"
