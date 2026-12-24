"""
Names that warn in 2.5.0 and are removed in 3.0.0.

A deprecated name warns with ``FutureWarning``, which Python shows by default
(``DeprecationWarning`` is hidden outside ``__main__``, and this project's pytest
settings ignore it). The warning names the release that removes the name and what
to call instead, and what it says about the replacement is checked here.

No function of the library may raise the warning by itself: a user who never calls
the deprecated name never sees it.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import temporalcv
from temporalcv import PurgedKFold, compute_hac_variance, cw_test, dm_test, long_run_covariance
from temporalcv.diagnostics import compute_dm_influence
from temporalcv.statistical_tests import reality_check_test, spa_test


def _ma1(n: int, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(n + 1)
    return noise[1:] + 0.6 * noise[:-1]


def _by_hand(d: np.ndarray, bandwidth: int, divisor_is_n: bool) -> float:
    """Bartlett-weighted variance of the mean, with autocovariances over n - j or over n."""
    n = len(d)
    centred = d - d.mean()
    total = float(np.sum(centred**2)) / n
    for j in range(1, bandwidth + 1):
        gamma = float(np.sum(centred[j:] * centred[:-j])) / (n if divisor_is_n else n - j)
        total += 2 * (1 - j / (bandwidth + 1)) * gamma
    return total / n


class TestComputeHacVarianceWarns:
    def test_it_warns_and_names_the_removal_and_the_replacement(self) -> None:
        d = _ma1(200, seed=0)

        with pytest.warns(FutureWarning) as caught:
            compute_hac_variance(d, bandwidth=3)

        assert len(caught) == 1
        message = str(caught[0].message)
        assert "compute_hac_variance is deprecated" in message
        assert "removed in temporalcv 3.0.0" in message
        assert "long_run_covariance(d, bandwidth=m)[0, 0] / len(d)" in message
        assert caught[0].filename == __file__  # the caller's line, not the library's

    @pytest.mark.parametrize("bandwidth", [0, 1, 3, 8])
    def test_it_still_returns_the_value_of_2_4_1(self, bandwidth: int) -> None:
        d = _ma1(200, seed=1)

        with pytest.warns(FutureWarning):
            value = compute_hac_variance(d, bandwidth=bandwidth)

        assert value == pytest.approx(_by_hand(d, bandwidth, divisor_is_n=False), rel=1e-12)

    def test_the_default_number_of_lags_is_unchanged(self) -> None:
        d = _ma1(200, seed=2)  # floor(4 * (200 / 100) ** (2 / 9)) = 4

        with pytest.warns(FutureWarning):
            value = compute_hac_variance(d)

        assert value == pytest.approx(_by_hand(d, 4, divisor_is_n=False), rel=1e-12)

    def test_it_stays_exported_until_3_0_0(self) -> None:
        assert "compute_hac_variance" in temporalcv.__all__
        assert int(temporalcv.__version__.split(".")[0]) < 3


class TestTheReplacementTheWarningNames:
    """``long_run_covariance(d, bandwidth=m)[0, 0] / len(d)``, as the message says."""

    @pytest.mark.parametrize("bandwidth", [0, 1, 3, 8])
    def test_it_is_the_same_estimator_with_autocovariances_over_n(self, bandwidth: int) -> None:
        d = _ma1(200, seed=1)

        replacement = float(long_run_covariance(d, bandwidth=bandwidth)[0, 0]) / len(d)

        assert replacement == pytest.approx(_by_hand(d, bandwidth, divisor_is_n=True), rel=1e-12)

    def test_the_two_agree_without_lags_and_differ_slightly_with_them(self) -> None:
        d = _ma1(200, seed=0)

        with pytest.warns(FutureWarning):
            old_0 = compute_hac_variance(d, bandwidth=0)
            old_3 = compute_hac_variance(d, bandwidth=3)
        new_0 = float(long_run_covariance(d, bandwidth=0)[0, 0]) / len(d)
        new_3 = float(long_run_covariance(d, bandwidth=3)[0, 0]) / len(d)

        assert old_0 == pytest.approx(new_0, rel=1e-12)
        assert old_3 / new_3 == pytest.approx(1.003, abs=5e-4)  # the docstring's figure

    def test_the_old_estimator_can_be_negative_and_the_replacement_cannot(self) -> None:
        """The docstring's count: 621 of 24,000 short white-noise series."""
        rng = np.random.default_rng(0)
        negative_old = 0
        smallest_new = np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for n in (8, 12, 20, 40):
                for bandwidth in (2, 4, 6):
                    for _ in range(2000):
                        d = rng.normal(size=n)
                        negative_old += compute_hac_variance(d, bandwidth=bandwidth) < 0
                        new = float(long_run_covariance(d, bandwidth=bandwidth)[0, 0])
                        smallest_new = min(smallest_new, new)

        assert negative_old == 621
        assert smallest_new > 0


class TestDeprecationsAreVisible:
    """Python hides ``DeprecationWarning`` outside ``__main__``; ``FutureWarning`` is shown."""

    def test_the_shuffle_of_purged_k_fold_warns_with_future_warning(self) -> None:
        with pytest.warns(FutureWarning, match="shuffle=True") as caught:
            PurgedKFold(n_splits=4, shuffle=True)

        assert len(caught) == 1
        assert not issubclass(caught[0].category, DeprecationWarning)
        assert "removed in temporalcv 3.0" in str(caught[0].message)

    def test_it_is_shown_to_a_library_that_builds_the_splitter(self, tmp_path: Path) -> None:
        """A module that is not ``__main__`` calls it, under Python's default filters."""
        (tmp_path / "helper.py").write_text(
            "from temporalcv import PurgedKFold\n\n\n"
            "def build():\n    return PurgedKFold(n_splits=4, shuffle=True)\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", "import helper; helper.build()"],
            capture_output=True,
            text=True,
            check=False,
            cwd=tmp_path,
            env={**os.environ, "PYTHONWARNINGS": ""},
        )

        assert done.returncode == 0, done.stderr
        assert "FutureWarning: PurgedKFold(shuffle=True) is deprecated" in done.stderr


class TestTheLibraryDoesNotWarnByItself:
    """The functions that use the estimator internally raise no ``FutureWarning``."""

    def test_the_forecast_comparison_tests_and_the_influence_diagnostic(self) -> None:
        rng = np.random.default_rng(3)
        actuals = rng.standard_normal(120)
        errors_a = rng.standard_normal(120)
        errors_b = 1.2 * rng.standard_normal(120)
        benchmark = actuals + errors_b
        models = {"a": actuals + errors_a, "c": actuals + 1.1 * rng.standard_normal(120)}

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            dm_test(errors_1=errors_a, errors_2=errors_b, horizon=2)
            cw_test(
                errors_unrestricted=errors_a,
                errors_restricted=errors_b,
                predictions_unrestricted=actuals + errors_a,
                predictions_restricted=actuals + errors_b,
                horizon=2,
            )
            compute_dm_influence(errors_1=errors_a, errors_2=errors_b, horizon=2)
            # The two data-snooping tests are delegated to arch (the ``arch`` extra).
            if importlib.util.find_spec("arch") is not None:
                errors = {k: v - actuals for k, v in models.items()}
                reality_check_test(
                    benchmark_errors=benchmark - actuals,
                    model_errors_dict=errors,
                    n_bootstrap=50,
                    rng=0,
                )
                spa_test(
                    benchmark_errors=benchmark - actuals,
                    model_errors_dict=errors,
                    n_bootstrap=50,
                    rng=0,
                )

    def test_importing_the_package_raises_no_future_warning(self) -> None:
        """In a fresh interpreter, with ``FutureWarning`` turned into an error."""
        done = subprocess.run(
            [sys.executable, "-W", "error::FutureWarning", "-c", "import temporalcv"],
            capture_output=True,
            text=True,
            check=False,
        )

        assert done.returncode == 0, done.stderr
