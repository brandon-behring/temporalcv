"""
Monte Carlo size and power of the tests that are delegated to arch (#81, #93).

Tier 2: statistical calibration, with fixed seeds.

The bands were fixed before the rates were computed: the nominal 5% plus or minus four
binomial standard errors for a size, and half of the power the audit of 2026-12-08 measured
for arch on the same design (16 E5: 0.684) for the power.

Release 2.5.0 fails all three: the main p-value of ``spa_test`` rejected in none of 500 data
sets, null or alternative, and ``pp_test`` rejected a true unit root with AR(1) differences
in 9.1% of runs (04 STAT-20).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from temporalcv.stationarity import pp_test
from temporalcv.statistical_tests import spa_test

pytestmark = [
    pytest.mark.slow,
    pytest.mark.monte_carlo,
    pytest.mark.skipif(
        importlib.util.find_spec("arch") is None,
        reason="arch is not installed (pip install 'temporalcv[arch]')",
    ),
]

PHI, RHO = 0.4, 0.7


def correlated_ar1_errors(scales: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, dict]:
    """E5's design: AR(1) errors of coefficient 0.4, each model correlated 0.7 with the benchmark."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n + 100, 1 + scales.size))
    x = np.empty_like(v)
    x[0] = v[0] / np.sqrt(1 - PHI**2)
    for t in range(1, n + 100):
        x[t] = PHI * x[t - 1] + v[t]
    z = x[100:] * np.sqrt(1 - PHI**2)
    models = scales * (RHO * z[:, :1] + np.sqrt(1 - RHO**2) * z[:, 1:])
    return z[:, 0], {f"m{k}": models[:, k] for k in range(scales.size)}


def rejection_rate(scales: np.ndarray, n: int, data_sets: int, first_seed: int) -> float:
    """Share of data sets in which the consistent p-value of ``spa_test`` is at most 0.05."""
    rejections = 0
    for i in range(data_sets):
        benchmark, models = correlated_ar1_errors(scales, n, first_seed + i)
        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            n_bootstrap=199,
            random_state=first_seed + i,
        )
        rejections += result.pvalue <= 0.05
    return rejections / data_sets


def binomial_band(nominal: float, data_sets: int, widths: float = 4.0) -> tuple[float, float]:
    """The nominal rate plus or minus ``widths`` binomial standard errors."""
    se = np.sqrt(nominal * (1 - nominal) / data_sets)
    return nominal - widths * se, nominal + widths * se


class TestSpaSizeAndPower:
    def test_size_with_five_models_on_the_null(self) -> None:
        """Five models with the benchmark's expected loss: the least favourable null."""
        data_sets = 600
        low, high = binomial_band(0.05, data_sets)

        rate = rejection_rate(np.ones(5), n=200, data_sets=data_sets, first_seed=10_000)

        assert low <= rate <= high, f"rejection rate {rate:.3f}, band {low:.3f} to {high:.3f}"

    def test_power_with_one_better_model(self) -> None:
        """One model whose errors are 0.9 times as large, four equal ones, 500 observations."""
        rate = rejection_rate(np.r_[0.9, np.ones(4)], n=500, data_sets=200, first_seed=20_000)

        assert rate > 0.342, f"rejection rate {rate:.3f}; arch gave 0.684 in the audit's run"


class TestPhillipsPerronSize:
    def test_a_unit_root_with_ar1_differences_is_not_over_rejected(self) -> None:
        """
        The differences are AR(1) with coefficient 0.8, so the Dickey-Fuller regression
        without lags is misspecified. The correction has to bring the size back to 5% or
        below.
        """
        data_sets, n = 1000, 200
        _, high = binomial_band(0.05, data_sets)
        rejections = 0
        for seed in range(data_sets):
            rng = np.random.default_rng(30_000 + seed)
            shocks = rng.standard_normal(n + 100)
            differences = np.empty(n + 100)
            differences[0] = shocks[0]
            for t in range(1, n + 100):
                differences[t] = 0.8 * differences[t - 1] + shocks[t]
            rejections += pp_test(np.cumsum(differences[100:])).pvalue <= 0.05

        rate = rejections / data_sets

        assert rate <= high, f"rejection rate {rate:.3f}, upper bound {high:.3f}"
