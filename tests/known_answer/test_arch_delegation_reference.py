"""
Reference tests for the three tests that are delegated to arch (#81, #93).

``spa_test``, ``reality_check_test`` and ``pp_test`` returned wrong numbers through 2.5.0
(audit of 2026-12-08: 04 STAT-04, STAT-09, STAT-20; 16 E5). Since 2.6.0 they call
``arch.bootstrap.SPA`` and ``arch.unitroot.PhillipsPerron``. The expectations here come from
three sources that do not pass through the wrappers:

- arch itself, called directly on the same losses with the same seed;
- formulas computed by hand in the test (the statistic with blocks of one row, the Reality
  Check statistic, the variance of Politis and Romano as a double sum);
- the data design of the audit's experiment E5 (``evidence/bootstrap_spa/e5_common.py``),
  on which release 2.5.0 was measured.

Each class says what 2.5.0 returned.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import importlib.util
import sys
import types
import warnings
from typing import Any

import numpy as np
import pytest

from temporalcv._optional import import_arch
from temporalcv.stationarity import pp_test
from temporalcv.statistical_tests import (
    SPATestResult,
    _require_usable_errors,
    _stationary_bootstrap_variance,
    reality_check_test,
    spa_test,
)

HAS_ARCH = importlib.util.find_spec("arch") is not None
requires_arch = pytest.mark.skipif(
    not HAS_ARCH, reason="arch is not installed (pip install 'temporalcv[arch]')"
)
# What arch alone returns on data in very small units was measured on arch 9.0.0. A later
# arch 9 may compute it differently, and the wrappers do not depend on it.
try:
    ARCH_VERSION = importlib.metadata.version("arch") if HAS_ARCH else ""
except importlib.metadata.PackageNotFoundError:  # importable, but not an installed distribution
    ARCH_VERSION = ""
measured_on_arch_9_0_0 = pytest.mark.skipif(
    ARCH_VERSION != "9.0.0", reason="a measurement of arch 9.0.0 alone"
)

PHI, RHO = 0.4, 0.7
DESIGNS = {
    "D1": np.ones(10),  # ten models equal to the benchmark
    "D2": np.r_[0.9, np.ones(4)],  # one better model and four equal ones
    "D3": np.r_[0.95, np.full(40, 1.2)],  # one slightly better model and forty poor ones
}
SEEDS = {"D1": 101, "D2": 102, "D3": 103}


def e5_errors(design: str, n: int = 500) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Errors of the audit's design E5: AR(1) errors, each model correlated 0.7 with the benchmark.

    Under squared loss the expected loss differential of model k is ``1 - scale_k ** 2``.
    """
    scales = DESIGNS[design]
    rng = np.random.default_rng(SEEDS[design])
    v = rng.standard_normal((n + 100, 1 + scales.size))
    x = np.empty_like(v)
    x[0] = v[0] / np.sqrt(1 - PHI**2)
    for t in range(1, n + 100):
        x[t] = PHI * x[t - 1] + v[t]
    z = x[100:] * np.sqrt(1 - PHI**2)
    benchmark = z[:, 0]
    models = scales * (RHO * benchmark[:, None] + np.sqrt(1 - RHO**2) * z[:, 1:])
    return benchmark, {f"m{k}": models[:, k] for k in range(scales.size)}


def losses(benchmark: np.ndarray, models: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Squared-error losses of the benchmark (n,) and of the models (n, k)."""
    return benchmark**2, np.column_stack([errors**2 for errors in models.values()])


# ---------------------------------------------------------------------------------------
# spa_test and reality_check_test return arch's p-values
# ---------------------------------------------------------------------------------------


@requires_arch
class TestThePValuesAreThoseOfArch:
    """Same losses, block length, number of draws and seed: the same p-values, digit for digit."""

    @pytest.mark.parametrize("design", ["D1", "D2", "D3"])
    def test_spa(self, design: str) -> None:
        from arch.bootstrap import SPA

        benchmark, models = e5_errors(design)
        reference = SPA(*losses(benchmark, models), block_size=10, reps=2000, seed=5)
        reference.compute()

        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=2000,
            rng=5,
        )

        assert result.pvalue_lower == reference.pvalues["lower"]
        assert result.pvalue_consistent == reference.pvalues["consistent"]
        assert result.pvalue_upper == reference.pvalues["upper"]
        assert result.pvalue == reference.pvalues["consistent"]

    @pytest.mark.parametrize("design", ["D1", "D2", "D3"])
    def test_reality_check_is_the_unstudentized_upper_pvalue(self, design: str) -> None:
        """White's test: no studentization, and no model left out of the null distribution."""
        from arch.bootstrap import SPA

        benchmark, models = e5_errors(design)
        reference = SPA(
            *losses(benchmark, models), block_size=10, reps=2000, studentize=False, seed=5
        )
        reference.compute()

        result = reality_check_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=2000,
            rng=5,
        )

        assert result.pvalue == reference.pvalues["upper"]

    @pytest.mark.parametrize("studentize", [True, False])
    def test_a_generator_is_the_stream_arch_draws_from(self, studentize: bool) -> None:
        """
        A Generator given as rng reaches arch itself: the same p-values as arch with a twin of
        it, and the stream advanced as far, so a second call draws on from there.
        """
        from arch.bootstrap import SPA

        benchmark, models = e5_errors("D2")
        test = spa_test if studentize else reality_check_test
        stream, twin = np.random.default_rng(9), np.random.default_rng(9)
        kind = "consistent" if studentize else "upper"

        for _ in range(2):
            reference = SPA(
                *losses(benchmark, models),
                block_size=10,
                reps=500,
                studentize=studentize,
                seed=twin,
            )
            reference.compute()
            result = test(
                benchmark_errors=benchmark,
                model_errors_dict=models,
                block_length=10,
                n_bootstrap=500,
                rng=stream,
            )

            assert result.pvalue == reference.pvalues[kind]
            assert stream.bit_generator.state == twin.bit_generator.state

    def test_absolute_loss_reaches_arch_as_absolute_errors(self) -> None:
        from arch.bootstrap import SPA

        benchmark, models = e5_errors("D2")
        model_losses = np.column_stack([np.abs(errors) for errors in models.values()])
        reference = SPA(np.abs(benchmark), model_losses, block_size=10, reps=500, seed=5)
        reference.compute()

        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            loss="absolute",
            block_length=10,
            n_bootstrap=500,
            rng=5,
        )

        assert result.pvalue == reference.pvalues["consistent"]
        assert result.mean_losses["benchmark"] == pytest.approx(np.abs(benchmark).mean())


@requires_arch
class TestABetterModelIsFound:
    """
    Through 2.5.0 the main p-value of ``spa_test`` could not reject.

    It added each model's observed statistic to its bootstrap draws. On the data below
    2.5.0 returned ``pvalue`` 0.5038 and ``statistic`` 87.803, which is sqrt(500) times
    too large.
    """

    def test_the_main_pvalue_rejects_on_d2(self) -> None:
        benchmark, models = e5_errors("D2")

        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=2000,
            rng=1,
        )

        assert result.pvalue < 0.01
        assert result.best_model == "m0"
        assert result.statistic == pytest.approx(3.871, abs=5e-4)

    def test_forty_poor_models_do_not_hide_the_better_one_from_the_spa(self) -> None:
        """
        On D3 the consistent p-value drops the poor models; the Reality Check keeps them.

        2.5.0 returned 0.6923 for the SPA's main p-value here.
        """
        benchmark, models = e5_errors("D3")

        spa = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=2000,
            rng=1,
        )
        rc = reality_check_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=2000,
            rng=1,
        )

        assert spa.pvalue < 0.10
        assert spa.pvalue_upper > 0.40
        assert rc.pvalue > 0.40

    def test_no_model_is_found_among_ten_equal_ones(self) -> None:
        benchmark, models = e5_errors("D1")

        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=2000,
            rng=1,
        )

        assert result.pvalue > 0.20


# ---------------------------------------------------------------------------------------
# The statistics, by hand
# ---------------------------------------------------------------------------------------


class TestTheVarianceOfTheStationaryBootstrap:
    """R(0) + 2 sum_i w(i) R(i), with the weights of Politis and Romano (1994)."""

    def test_it_equals_the_double_sum(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((40, 3)).cumsum(axis=0) * 0.2 + rng.standard_normal((40, 3))
        n, block = 40, 6
        keep = 1 - 1 / block

        expected = np.empty(3)
        for j in range(3):
            centred = x[:, j] - x[:, j].mean()
            total = centred @ centred / n
            for lag in range(1, n):
                autocov = centred[:-lag] @ centred[lag:] / n
                weight = (1 - lag / n) * keep**lag + (lag / n) * keep ** (n - lag)
                total += 2 * weight * autocov
            expected[j] = total

        np.testing.assert_allclose(_stationary_bootstrap_variance(x, block), expected, rtol=1e-12)

    def test_blocks_of_one_row_give_the_plain_variance(self) -> None:
        x = np.random.default_rng(1).standard_normal((50, 2))

        np.testing.assert_allclose(_stationary_bootstrap_variance(x, 1), x.var(axis=0), rtol=1e-12)

    def test_blocks_as_long_as_the_series_give_zero(self) -> None:
        """With p = 1/n close to 0 a draw is nearly one rotation of the series: same mean."""
        x = np.random.default_rng(2).standard_normal((30, 1))

        assert _stationary_bootstrap_variance(x, 10**9)[0] == pytest.approx(0.0, abs=1e-6)

    @requires_arch
    def test_it_is_the_variance_arch_studentizes_with(self) -> None:
        """
        arch keeps this estimate in a private attribute. If arch renames it, this test
        fails; it is the only check that ``statistic`` and ``pvalue`` describe one test.
        """
        from arch.bootstrap import SPA

        benchmark, models = e5_errors("D3")
        benchmark_loss, model_losses = losses(benchmark, models)
        reference = SPA(benchmark_loss, model_losses, block_size=10, reps=10, seed=0)
        reference.compute()

        ours = _stationary_bootstrap_variance(benchmark_loss[:, None] - model_losses, 10)

        np.testing.assert_allclose(ours, reference._loss_diff_var, rtol=1e-10)


@requires_arch
class TestTheStatistics:
    """Through 2.5.0 both statistics were studentized and sqrt(n) too large (04 STAT-09)."""

    def test_spa_statistic_with_blocks_of_one_row(self) -> None:
        """With i.i.d. resampling the statistic is the t statistic, sqrt(n) mean / sd."""
        rng = np.random.default_rng(3)
        benchmark = rng.normal(0, 1.0, 200)
        models = {"a": rng.normal(0, 0.9, 200), "b": rng.normal(0, 1.1, 200)}

        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=1,
            n_bootstrap=50,
            rng=0,
        )

        for name, errors in models.items():
            d = benchmark**2 - errors**2
            assert result.individual_statistics[name] == pytest.approx(
                np.sqrt(200) * d.mean() / d.std(), rel=1e-12
            )
        assert result.statistic == max(result.individual_statistics.values())

    def test_spa_statistic_is_the_one_arch_compares_the_draws_with(self) -> None:
        from arch.bootstrap import SPA

        benchmark, models = e5_errors("D3")
        reference = SPA(*losses(benchmark, models), block_size=10, reps=10, seed=0)
        reference.compute()

        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=10,
            rng=0,
        )

        np.testing.assert_allclose(
            list(result.individual_statistics.values()),
            reference._studentized_mean(),
            rtol=1e-10,
        )

    def test_reality_check_statistic_is_not_studentized(self) -> None:
        """White (2000): the maximum of sqrt(n) times the mean loss differentials."""
        benchmark, models = e5_errors("D2")
        benchmark_loss, model_losses = losses(benchmark, models)
        scaled = np.sqrt(500) * (benchmark_loss[:, None] - model_losses).mean(axis=0)

        result = reality_check_test(
            benchmark_errors=benchmark,
            model_errors_dict=models,
            block_length=10,
            n_bootstrap=50,
            rng=0,
        )

        assert result.statistic == pytest.approx(scaled.max(), rel=1e-12)
        np.testing.assert_allclose(list(result.individual_statistics.values()), scaled, rtol=1e-12)

    def test_the_best_model_has_the_lowest_mean_loss(self) -> None:
        """
        Not the largest studentized statistic. Here "steady" has the larger statistic,
        because its loss differential barely varies, and "low" has the lower mean loss.
        """
        rng = np.random.default_rng(4)
        common = rng.normal(0, 1.0, 400)
        benchmark = common * 1.02
        models = {"steady": common * 1.0, "low": rng.normal(0, 0.9, 400)}

        result = spa_test(
            benchmark_errors=benchmark, model_errors_dict=models, n_bootstrap=50, rng=0
        )

        stats = result.individual_statistics
        assert stats["steady"] > stats["low"]
        assert result.mean_losses["low"] < result.mean_losses["steady"]
        assert result.best_model == "low"


# ---------------------------------------------------------------------------------------
# Inputs that are refused (through 2.5.0: a standard error of 1e-10, or a silent overwrite)
# ---------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------
# The tests do not depend on the units of the errors
# ---------------------------------------------------------------------------------------


@requires_arch
class TestTheUnitsOfTheErrors:
    """
    Multiplying every error by one constant changes no p-value and no studentized statistic.

    arch bounds each standard error from below by machine epsilon, an absolute number. With
    errors of the order of 1e-9 (squared losses of 1e-18) that bound replaces the standard
    errors, and arch's statistic and p-values change. The wrappers therefore divide the
    losses by a power of two first, which is exact.
    """

    @pytest.mark.parametrize("factor", [2.0**-40, 2.0**-30, 2.0**20, 1e-12, 1e-9, 1e-3, 1e6])
    @pytest.mark.parametrize("loss", ["squared", "absolute"])
    def test_spa_is_the_same_in_other_units(self, factor: float, loss: str) -> None:
        benchmark, models = e5_errors("D2")
        options = {"loss": loss, "block_length": 10, "n_bootstrap": 400, "rng": 3}

        unit = spa_test(benchmark_errors=benchmark, model_errors_dict=models, **options)
        other = spa_test(
            benchmark_errors=factor * benchmark,
            model_errors_dict={k: factor * v for k, v in models.items()},
            **options,
        )

        assert other.pvalue == unit.pvalue
        assert other.pvalue_lower == unit.pvalue_lower
        assert other.pvalue_upper == unit.pvalue_upper
        assert other.statistic == pytest.approx(unit.statistic, rel=1e-9)
        assert other.best_model == unit.best_model

    @pytest.mark.parametrize("factor", [2.0**-30, 1e-9, 1e6])
    def test_reality_check_statistic_is_in_the_units_of_the_loss(self, factor: float) -> None:
        benchmark, models = e5_errors("D2")
        options = {"block_length": 10, "n_bootstrap": 400, "rng": 3}

        unit = reality_check_test(benchmark_errors=benchmark, model_errors_dict=models, **options)
        other = reality_check_test(
            benchmark_errors=factor * benchmark,
            model_errors_dict={k: factor * v for k, v in models.items()},
            **options,
        )

        assert other.pvalue == unit.pvalue
        # abs=0: the default absolute tolerance of 1e-12 would pass any value near 1e-18.
        assert other.statistic == pytest.approx(factor**2 * unit.statistic, rel=1e-9, abs=0.0)
        assert other.mean_losses["m0"] == pytest.approx(
            factor**2 * unit.mean_losses["m0"], rel=1e-9, abs=0.0
        )

    @measured_on_arch_9_0_0
    def test_the_wrapper_differs_from_arch_where_arch_depends_on_the_units(self) -> None:
        """The case that motivates the rescaling: arch alone, on losses of the order of 1e-18."""
        from arch.bootstrap import SPA

        rng = np.random.default_rng(5)
        benchmark = rng.standard_normal(200)
        models = {"a": 0.8 * rng.standard_normal(200), "c": rng.standard_normal(200)}
        factor = 2.0**-30
        small = {k: factor * v for k, v in models.items()}
        options = {"block_size": 10, "reps": 300, "seed": 1}

        on_unit_scale = SPA(*losses(benchmark, models), **options)
        on_unit_scale.compute()
        on_small_scale = SPA(*losses(factor * benchmark, small), **options)
        on_small_scale.compute()
        ours = spa_test(
            benchmark_errors=factor * benchmark,
            model_errors_dict=small,
            block_length=10,
            n_bootstrap=300,
            rng=1,
        )

        # arch alone: the statistic it compares the draws with falls from 3.159 to 0.0013.
        assert on_unit_scale._studentized_mean().max() == pytest.approx(3.159, abs=1e-3)
        assert on_small_scale._studentized_mean().max() < 0.01
        assert on_small_scale.pvalues["consistent"] != on_unit_scale.pvalues["consistent"]
        # The wrapper returns what arch returns on the unit scale.
        assert ours.statistic == pytest.approx(3.159, abs=1e-3)
        assert ours.pvalue == on_unit_scale.pvalues["consistent"]
        assert ours.pvalue_lower == on_unit_scale.pvalues["lower"]
        assert ours.pvalue_upper == on_unit_scale.pvalues["upper"]

    def test_a_model_with_enormous_errors_leaves_the_other_statistics_alone(self) -> None:
        """Each studentized statistic depends on its own loss differential only."""
        benchmark, models = e5_errors("D2")
        rng = np.random.default_rng(9)
        with_outlier = dict(models, enormous=1e9 * rng.standard_normal(benchmark.size))
        options = {"block_length": 10, "n_bootstrap": 200, "rng": 3}

        alone = spa_test(
            benchmark_errors=benchmark, model_errors_dict=models, **options
        ).individual_statistics
        together = spa_test(
            benchmark_errors=benchmark, model_errors_dict=with_outlier, **options
        ).individual_statistics

        for name, statistic in alone.items():
            assert together[name] == pytest.approx(statistic, rel=1e-9)

    def test_a_loss_shared_by_the_benchmark_and_the_model_in_one_period(self) -> None:
        """
        One period with an error of 2**80 in both series, and errors near 1 in the others.

        The shared loss cancels in the differential. Squaring the raw errors after a change
        of units by 2**-537 left the other losses without digits (p-value 0.032 against
        0.208); the errors are now divided by a power of two before the loss is taken.
        """
        benchmark = np.r_[2.0**80, np.full(17, 2.0), np.zeros(12)]
        model = np.r_[2.0**80, np.full(29, 1.25)]
        options = {"block_length": 1, "n_bootstrap": 1000, "rng": 0}

        with pytest.warns(UserWarning, match="Bootstrap draws can equal"):
            unit = spa_test(benchmark_errors=benchmark, model_errors_dict={"m": model}, **options)
            small = spa_test(
                benchmark_errors=2.0**-537 * benchmark,
                model_errors_dict={"m": 2.0**-537 * model},
                **options,
            )
            large = spa_test(
                benchmark_errors=2.0**400 * benchmark,
                model_errors_dict={"m": 2.0**400 * model},
                **options,
            )

        assert small.pvalue == large.pvalue == unit.pvalue
        assert small.statistic == large.statistic == unit.statistic

    def test_a_reality_check_statistic_at_the_edge_of_the_range(self) -> None:
        """
        A statistic of 2**-1074, the smallest positive float, whose mean differential is not one.

        One error of 2**-450 that the benchmark and the model share, and 32 errors of
        2**-538 of the benchmark alone, in 64 periods: the mean loss differential is
        2**-1077 and sqrt(64) times it is 2**-1074.
        """
        benchmark, model = np.zeros(64), np.zeros(64)
        benchmark[0] = model[0] = 2.0**-450
        benchmark[1:33] = 2.0**-538

        with pytest.warns(UserWarning, match="Bootstrap draws can equal"):
            result = reality_check_test(
                benchmark_errors=benchmark,
                model_errors_dict={"m": model},
                n_bootstrap=50,
                rng=0,
            )

        assert result.statistic == 2.0**-1074 > 0.0

    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_a_long_series_with_models_of_very_different_size(self, test: Any) -> None:
        """Spreads 4.5e98 apart over 32,768 observations: no sum of squares overflows."""
        pattern = np.tile([0.0, 1.0], 16384)
        models = {"small": 2 * pattern, "large": 9e98 * pattern[::-1]}
        options = {"loss": "absolute", "block_length": 1, "n_bootstrap": 20, "rng": 0}

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            warnings.simplefilter("ignore", UserWarning)
            result = test(
                benchmark_errors=np.zeros(pattern.size), model_errors_dict=models, **options
            )

        assert np.isfinite(list(result.individual_statistics.values())).all()
        assert result.pvalue == 1.0

    def test_tiny_errors_are_fine_under_absolute_loss(self) -> None:
        benchmark, models = e5_errors("D2")
        options = {"loss": "absolute", "block_length": 10, "n_bootstrap": 200, "rng": 3}

        unit = spa_test(benchmark_errors=benchmark, model_errors_dict=models, **options)
        tiny = spa_test(
            benchmark_errors=1e-160 * benchmark,
            model_errors_dict={k: 1e-160 * v for k, v in models.items()},
            **options,
        )

        assert tiny.pvalue == unit.pvalue
        assert tiny.statistic == pytest.approx(unit.statistic, rel=1e-9)


@pytest.mark.parametrize("test", [spa_test, reality_check_test])
class TestInputsThatAreRefused:
    """These checks run before arch is imported, so they need no arch."""

    def test_a_model_identical_to_the_benchmark(self, test: Any) -> None:
        """2.5.0 divided by a standard error of 1e-10 without a warning."""
        benchmark, models = e5_errors("D2", n=60)
        models["copy"] = benchmark.copy()

        with pytest.raises(ValueError, match=r"loss differential of \['copy'\] is constant"):
            test(benchmark_errors=benchmark, model_errors_dict=models)

    def test_a_differential_that_is_constant_up_to_rounding(self, test: Any) -> None:
        """
        The squared-loss differential of b and sqrt(b**2 - 1) is 1 in exact arithmetic.

        In floating point it is 1 plus noise of the order of 1e-13. Before the check the
        SPA statistic of this model was 1.7e14 with a p-value of 0.
        """
        benchmark = np.arange(1.0, 41.0)

        with pytest.raises(ValueError, match="constant up to the rounding error"):
            test(
                benchmark_errors=benchmark, model_errors_dict={"shifted": np.sqrt(benchmark**2 - 1)}
            )

    def test_a_differential_that_varies_by_a_few_units_in_the_last_place(self, test: Any) -> None:
        """One observation differs by 2e-15 from a differential of 1: nine units in the last place."""
        model = np.zeros(40)
        model[0] = 2e-15

        with pytest.raises(ValueError, match="constant up to the rounding error"):
            test(benchmark_errors=np.ones(40), model_errors_dict={"m": model}, loss="absolute")

    def test_a_differential_that_is_constant_where_the_losses_differ_in_size(
        self, test: Any
    ) -> None:
        """
        b against sqrt(b**2 - 1) again, with b = 1 once and b = 1000 otherwise.

        The differential is 1 exactly where b = 1 and 1 + 1.2e-10 where b = 1000, each
        within the rounding error of its own losses. A check against the median, which
        carries the rounding error of the large losses, let it pass: statistic 3.9e11.
        """
        benchmark = np.r_[1.0, np.full(39, 1000.0)]

        with pytest.raises(ValueError, match="constant up to the rounding error"):
            test(
                benchmark_errors=benchmark, model_errors_dict={"shifted": np.sqrt(benchmark**2 - 1)}
            )

    @pytest.mark.parametrize(
        ("factor", "loss", "message"),
        [
            (1e200, "squared", "above 1e\\+150"),
            (1e200, "absolute", "above 1e\\+150"),
            (1e-160, "squared", "below 1e-140"),
            (1e-300, "absolute", "below 1e-280"),
        ],
    )
    def test_errors_too_large_or_small_to_report(
        self, test: Any, factor: float, loss: str, message: str
    ) -> None:
        benchmark, models = e5_errors("D2", n=60)

        with pytest.raises(ValueError, match=message):
            test(
                benchmark_errors=factor * benchmark,
                model_errors_dict={k: factor * v for k, v in models.items()},
                loss=loss,
            )

    def test_a_model_whose_losses_dwarf_the_others(self, test: Any) -> None:
        """
        Errors 1e80 times those of the other models: squared losses 1e160 times as large.

        2.5.0 and the first version of the wrappers computed on: ``spa_test`` reported a
        long-run variance of 0 for that model, ``reality_check_test`` returned a p-value
        with numpy's overflow warning.
        """
        benchmark, models = e5_errors("D2", n=60)
        rng = np.random.default_rng(9)
        with_outlier = dict(models, enormous=1e80 * rng.standard_normal(benchmark.size))

        with pytest.raises(ValueError, match="less than 1e-100 of the largest loss.*'enormous'"):
            test(benchmark_errors=benchmark, model_errors_dict=with_outlier)

    @pytest.mark.parametrize("factor", [1.0, 1.5])
    def test_the_limit_on_the_spreads_does_not_depend_on_the_units(
        self, test: Any, factor: float
    ) -> None:
        """Spreads 8e149 apart are refused in every unit; a factor of 1.5 once decided it."""
        pattern = np.tile([0.0, 1.0], 20)
        models = {"small": factor * pattern, "large": factor * 4e149 * pattern[::-1]}

        with pytest.raises(ValueError, match=r"\['small'\] vary by less than 1e-100.*'large'"):
            test(benchmark_errors=np.zeros(40), model_errors_dict=models, loss="absolute")

    def test_one_observation_that_dwarfs_the_others(self, test: Any) -> None:
        """A shared error of 1e80 next to errors of 1e-80: the squares differ by 1e320."""
        pattern = np.tile([0.0, 1.0], 20)
        benchmark = np.r_[1e80, 1e-80 * pattern]
        model = np.r_[1e80, 1e-80 * (1 - pattern)]

        with pytest.raises(ValueError, match="largest loss in the data.*of the benchmark"):
            test(benchmark_errors=benchmark, model_errors_dict={"m": model})

    def test_a_model_named_benchmark(self, test: Any) -> None:
        """2.5.0 overwrote the benchmark's entry of ``mean_losses`` with the model's."""
        benchmark, models = e5_errors("D2", n=60)
        models["benchmark"] = models.pop("m0")

        with pytest.raises(ValueError, match='a model named "benchmark"'):
            test(benchmark_errors=benchmark, model_errors_dict=models)

    @pytest.mark.parametrize(("bad", "message"), [(np.nan, "contains NaN"), (np.inf, "infinity")])
    def test_an_error_that_is_not_finite(self, test: Any, bad: float, message: str) -> None:
        benchmark, models = e5_errors("D2", n=60)
        models["m1"][7] = bad

        with pytest.raises(ValueError, match=message):
            test(benchmark_errors=benchmark, model_errors_dict=models)

    def test_models_that_are_not_a_mapping(self, test: Any) -> None:
        """2.5.0 failed on numpy's "truth value of an array is ambiguous"."""
        benchmark, models = e5_errors("D2", n=60)

        with pytest.raises(TypeError, match="model_errors_dict must map each model's name"):
            test(benchmark_errors=benchmark, model_errors_dict=list(models.values()))

    def test_errors_in_two_columns(self, test: Any) -> None:
        benchmark, models = e5_errors("D2", n=60)

        with pytest.raises(ValueError, match="benchmark_errors must be one-dimensional"):
            test(benchmark_errors=benchmark.reshape(30, 2), model_errors_dict=models)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"block_length": 0}, "block_length must be an integer from horizon = 1"),
            ({"block_length": 61}, "block_length must be an integer from horizon = 1"),
            ({"block_length": 2.0}, "block_length must be an integer"),
            ({"block_length": 3, "horizon": 5}, "block_length must be an integer from horizon = 5"),
            ({"horizon": 0}, "horizon must be an integer from 1 to the number of observations"),
            ({"horizon": 61}, "horizon must be an integer from 1 to the number of observations"),
            ({"n_bootstrap": 0}, "n_bootstrap must be a positive integer"),
            ({"n_bootstrap": 99.5}, "n_bootstrap must be a positive integer"),
        ],
    )
    def test_an_option_out_of_range(self, test: Any, options: dict, message: str) -> None:
        benchmark, models = e5_errors("D2", n=60)

        with pytest.raises(ValueError, match=message):
            test(benchmark_errors=benchmark, model_errors_dict=models, **options)


# ---------------------------------------------------------------------------------------
# Without arch: an ImportError that names the extra, never another number
# ---------------------------------------------------------------------------------------


class TestTheLimitsOnTheSizeOfTheErrors:
    """The bounds are inclusive, and a value one float outside is named with all its digits."""

    OTHER = np.array([[1.0], [0.5]])

    @pytest.mark.parametrize(
        ("largest", "loss"), [(1e150, "squared"), (1e-140, "squared"), (1e-280, "absolute")]
    )
    def test_the_limit_itself_is_accepted(self, largest: float, loss: str) -> None:
        _require_usable_errors(np.array([largest, 0.0]), self.OTHER * largest, loss)

    def test_one_float_above_the_upper_limit(self) -> None:
        above = float(np.nextafter(1e150, np.inf))

        with pytest.raises(ValueError, match=r"is 1\.0000000000000002e\+150, above 1e\+150"):
            _require_usable_errors(np.array([above, 0.0]), self.OTHER, "squared")

    def test_one_float_below_the_lower_limit(self) -> None:
        below = float(np.nextafter(1e-140, 0.0))

        with pytest.raises(ValueError, match=rf"is {below!r}, below 1e-140"):
            _require_usable_errors(np.array([below, 0.0]), self.OTHER * below, "squared")

    def test_errors_that_are_all_zero_pass_this_check(self) -> None:
        _require_usable_errors(np.zeros(2), np.zeros((2, 1)), "squared")


@requires_arch
class TestNamesStayWithTheirErrors:
    """What a result says about a model comes from that model's errors."""

    def test_a_mapping_that_iterates_in_another_order_than_its_items(self) -> None:
        """Before the fix the names came from ``iter(mapping)`` and the columns from ``items()``."""

        class SortedKeys(dict):  # type: ignore[type-arg]
            def __iter__(self):  # type: ignore[no-untyped-def]
                return iter(sorted(self.keys()))

        rng = np.random.default_rng(2)
        benchmark = rng.standard_normal(100)
        models = SortedKeys()
        models["Z"] = 0.5 * rng.standard_normal(100)
        models["A"] = 2.0 * rng.standard_normal(100)

        result = spa_test(
            benchmark_errors=benchmark, model_errors_dict=models, n_bootstrap=50, rng=0
        )

        assert result.best_model == "Z"
        assert result.mean_losses["Z"] == pytest.approx(np.mean(models["Z"] ** 2))
        assert result.mean_losses["A"] == pytest.approx(np.mean(dict.__getitem__(models, "A") ** 2))

    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_a_loss_that_every_model_shares_does_not_change_the_best_model(self, test: Any) -> None:
        """
        One observation in which every error is 1e10: each mean squared loss rounds to 1e18.

        Ranked by those means the worse model came first. The loss differential is taken
        row by row, where the shared loss cancels.
        """
        rng = np.random.default_rng(1)
        noise = 0.3 * rng.standard_normal(100)
        benchmark, worse, better = 1.0 + noise, 2.0 + 0.5 * noise, 0.7 * noise
        for errors in (benchmark, worse, better):
            errors[0] = 1e10

        result = test(
            benchmark_errors=benchmark,
            model_errors_dict={"worse": worse, "better": better},
            n_bootstrap=100,
            rng=0,
        )

        assert result.mean_losses["worse"] == result.mean_losses["better"] == 1e18
        assert result.best_model == "better"
        assert result.individual_statistics["better"] > 0 > result.individual_statistics["worse"]


@requires_arch
class TestLargeLossesThatCarryNoInformation:
    """Large losses must not decide anything by their rounding error."""

    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_a_benchmark_with_enormous_losses_does_not_change_the_best_model(
        self, test: Any
    ) -> None:
        """
        Benchmark losses of 1e18 and more; model losses of 4 and of 1.

        Each loss differential rounds to the benchmark's loss, so ranking the models by
        their mean loss differential named the first one. They are ranked by their own
        losses.
        """
        models = {"worse": np.full(40, 2.0), "better": np.ones(40)}

        result = test(
            benchmark_errors=1e9 * np.arange(1.0, 41.0),
            model_errors_dict=models,
            n_bootstrap=100,
            rng=0,
        )

        assert (result.mean_losses["worse"], result.mean_losses["better"]) == (4.0, 1.0)
        assert result.best_model == "better"

    @pytest.mark.parametrize("order", [("a", "b", "c"), ("c", "b", "a"), ("b", "a")])
    def test_a_third_model_does_not_change_which_of_two_is_better(self, order: tuple) -> None:
        """
        a and b share an error of 2**31 in the first period; b is better in every other.

        c has no error in the first period and errors of 2**31 afterwards. Ranked by their
        losses above the smallest of each period, a and b tied at 2**62 and the first was
        named. Each pair is compared on its own differences.
        """
        huge = 2.0**31
        errors = {
            "a": np.r_[huge, np.full(39, 2.0)],
            "b": np.r_[huge, np.ones(39)],
            "c": np.r_[0.0, np.full(39, huge)],
        }
        benchmark = np.r_[huge, np.arange(3.0, 42.0)]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # few distinct values, by construction
            result = reality_check_test(
                benchmark_errors=benchmark,
                model_errors_dict={name: errors[name] for name in order},
                n_bootstrap=50,
                rng=0,
            )

        assert result.best_model == "b"

    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_small_models_next_to_a_benchmark_with_enormous_errors(self, test: Any) -> None:
        """Mean losses of 4e-40 and 1e-40 are reported as such, and the smaller one is best."""
        models = {"larger": np.full(40, 2e-20), "smaller": np.full(40, 1e-20)}

        result = test(
            benchmark_errors=np.linspace(1e148, 1e149, 40),
            model_errors_dict=models,
            n_bootstrap=50,
            rng=0,
        )

        assert result.mean_losses["larger"] == pytest.approx(4e-40, rel=1e-12, abs=0.0)
        assert result.mean_losses["smaller"] == pytest.approx(1e-40, rel=1e-12, abs=0.0)
        assert result.best_model == "smaller"

    def test_exact_differentials_between_large_absolute_errors_are_not_constant(self) -> None:
        """
        Absolute errors of 1e15 and of 1e15 - t: the differentials are 0, 1, ..., 39 exactly.

        A tolerance in units of the losses (28 here) called them constant.
        """
        benchmark = np.full(40, 1e15)
        options = {"loss": "absolute", "n_bootstrap": 100, "rng": 0}

        result = spa_test(
            benchmark_errors=benchmark,
            model_errors_dict={"m": benchmark - np.arange(40.0)},
            **options,
        )

        # A trend from 0 to 39: its mean is 19.5 and far from 0 in standard errors.
        assert result.individual_statistics["m"] == pytest.approx(5.075, abs=1e-3)
        assert result.best_model == "m"


class TestLossesWithFewDistinctValues:
    """Bootstrap draws can tie with the observed statistic; the functions say so."""

    @requires_arch
    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_zero_one_losses_warn(self, test: Any) -> None:
        rng = np.random.default_rng(3)
        benchmark_miss = (rng.random(500) < 0.45).astype(float)
        model_miss = (rng.random(500) < 0.40).astype(float)

        with pytest.warns(UserWarning, match=r"exactly for 'm' \(3 distinct values"):
            result = test(
                benchmark_errors=benchmark_miss,
                model_errors_dict={"m": model_miss},
                n_bootstrap=200,
                rng=0,
            )

        assert 0.0 <= result.pvalue <= 1.0

    @requires_arch
    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_continuous_losses_do_not_warn(self, test: Any) -> None:
        benchmark, models = e5_errors("D2", n=60)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            test(benchmark_errors=benchmark, model_errors_dict=models, n_bootstrap=50, rng=0)

    @requires_arch
    def test_each_model_is_named_with_its_own_count(self) -> None:
        """In the order of the mapping; the names and the counts were once sorted apart."""
        rng = np.random.default_rng(0)
        benchmark = rng.integers(0, 2, 60).astype(float)
        models = {"z": 1 - benchmark, "a": rng.integers(0, 3, 60).astype(float)}

        with pytest.warns(UserWarning, match=r"'z' \(2 distinct values.*'a' \(4 distinct values"):
            spa_test(
                benchmark_errors=benchmark,
                model_errors_dict=models,
                loss="absolute",
                n_bootstrap=50,
                rng=0,
            )

    @staticmethod
    def sparse_errors() -> tuple[np.ndarray, np.ndarray]:
        """Ten pairs of observations that differ, in 500: 21 distinct loss differentials."""
        benchmark, model = np.zeros(500), np.zeros(500)
        for j in range(10):
            benchmark[2 * j : 2 * j + 2] = np.array([0.0, 4.0]) * 2.0**j
            model[2 * j : 2 * j + 2] = np.array([1.0, 3.0]) * 2.0**j
        return benchmark, model

    @requires_arch
    @pytest.mark.parametrize("factor", [1.0, 0.1])
    def test_a_differential_that_is_zero_in_most_periods_warns(self, factor: float) -> None:
        benchmark, model = self.sparse_errors()
        options = {"loss": "absolute", "n_bootstrap": 100, "rng": 0}

        with pytest.warns(UserWarning, match=r"21 distinct values.*most frequent in 96%"):
            spa_test(
                benchmark_errors=factor * benchmark,
                model_errors_dict={"m": factor * model},
                **options,
            )

    @measured_on_arch_9_0_0
    def test_what_the_ties_do_in_that_case(self) -> None:
        """
        The mean of the differential is exactly 0. Multiplying the errors by 0.1 moves the
        p-value from 0.259 to 0.664 at the default block length.
        """
        benchmark, model = self.sparse_errors()
        options = {"loss": "absolute", "n_bootstrap": 2000, "rng": 0}

        with pytest.warns(UserWarning, match="Bootstrap draws can equal"):
            unit = spa_test(benchmark_errors=benchmark, model_errors_dict={"m": model}, **options)
            tenth = spa_test(
                benchmark_errors=0.1 * benchmark, model_errors_dict={"m": 0.1 * model}, **options
            )

        assert abs(tenth.pvalue - unit.pvalue) > 0.3

    @measured_on_arch_9_0_0
    def test_the_tie_that_the_warning_is_about(self) -> None:
        """
        A differential of -1 and +1 in two of 500 observations: its mean is exactly 0.

        Multiplying the errors by 0.1 rounds the two losses differently, the mean is no
        longer exactly 0, and the draws that tied move to one side: the p-value goes from
        0.0465 to 0.899. Multiplying by 0.5 is exact and changes nothing.
        """
        benchmark, model = np.zeros(500), np.zeros(500)
        benchmark[:2], model[:2] = [0.0, 4.0], [1.0, 3.0]
        options = {"loss": "absolute", "n_bootstrap": 2000, "rng": 0}

        with pytest.warns(UserWarning, match="3 distinct values"):
            unit = spa_test(benchmark_errors=benchmark, model_errors_dict={"m": model}, **options)
            halved = spa_test(
                benchmark_errors=0.5 * benchmark, model_errors_dict={"m": 0.5 * model}, **options
            )
            tenth = spa_test(
                benchmark_errors=0.1 * benchmark, model_errors_dict={"m": 0.1 * model}, **options
            )

        assert halved.pvalue == unit.pvalue
        assert abs(tenth.pvalue - unit.pvalue) > 0.5


class TestAnArchThatIsTooOld:
    """arch below 9.0 is refused at the call; these run with and without arch installed."""

    @pytest.fixture
    def arch_8(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = types.ModuleType("arch")
        fake.__version__ = "8.0.0"  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "arch", fake)
        for submodule in ("bootstrap", "unitroot"):
            monkeypatch.setitem(sys.modules, f"arch.{submodule}", types.ModuleType(submodule))

    @pytest.mark.parametrize("version", ["9", "9.0", "9.0.0", "9.0+local", "9.0.0rc1", "10.1.dev3"])
    def test_arch_9_and_later_are_accepted(
        self, version: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, submodule = types.ModuleType("arch"), types.ModuleType("bootstrap")
        fake.__version__ = version  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "arch", fake)
        monkeypatch.setitem(sys.modules, "arch.bootstrap", submodule)

        assert import_arch("bootstrap", needed_by="spa_test") is submodule

    @pytest.mark.parametrize("version", ["8.9.9", "7.2", "", "unknown"])
    def test_older_and_unreadable_versions_are_refused(
        self, version: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = types.ModuleType("arch")
        fake.__version__ = version  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "arch", fake)
        monkeypatch.setitem(sys.modules, "arch.bootstrap", types.ModuleType("bootstrap"))

        with pytest.raises(ImportError, match="needs arch 9.0 or later, and version"):
            import_arch("bootstrap", needed_by="spa_test")

    def test_import_arch_names_the_installed_version(self, arch_8: None) -> None:
        with pytest.raises(ImportError, match="needs arch 9.0 or later, and version '8.0.0'"):
            import_arch("bootstrap", needed_by="spa_test")

    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_the_data_snooping_tests_raise(self, test: Any, arch_8: None) -> None:
        benchmark, models = e5_errors("D2", n=60)

        with pytest.raises(ImportError, match="needs arch 9.0 or later"):
            test(benchmark_errors=benchmark, model_errors_dict=models)

    def test_pp_test_raises(self, arch_8: None) -> None:
        with pytest.raises(ImportError, match="pp_test needs arch 9.0 or later"):
            pp_test(np.cumsum(np.random.default_rng(0).standard_normal(60)))


class TestTheFieldsOfTheSpaResult:
    """``pvalue_upper`` is the last field, so that the fields of 2.5.0 keep their positions."""

    FIELDS_OF_2_5_0 = (
        "statistic",
        "pvalue",
        "pvalue_consistent",
        "pvalue_lower",
        "best_model",
        "individual_statistics",
        "mean_losses",
        "n_bootstrap",
        "block_size",
        "n",
    )

    def test_the_new_field_is_appended(self) -> None:
        """2.6.0 renames block_size to block_length in its place (ADR 0003, decision 4)."""
        names = tuple(field.name for field in dataclasses.fields(SPATestResult))
        renamed = tuple("block_length" if n == "block_size" else n for n in self.FIELDS_OF_2_5_0)

        assert names == (*renamed, "pvalue_upper")

    def test_a_state_pickled_by_2_5_0_loads_into_the_right_fields(self) -> None:
        """A frozen dataclass with slots pickles its field values as a list, in order."""
        state = [
            3.2,
            0.04,
            0.04,
            0.01,
            "A",
            {"A": 3.2},
            {"A": 0.5, "benchmark": 0.8},
            1000,
            10,
            200,
        ]
        loaded = object.__new__(SPATestResult)

        loaded.__setstate__(state)  # type: ignore[attr-defined]

        assert loaded.best_model == "A"
        assert loaded.pvalue_lower == 0.01
        assert loaded.block_length == 10
        assert loaded.n == 200
        with pytest.raises(AttributeError):
            _ = loaded.pvalue_upper


class TestWithoutArch:
    """``sys.modules["arch"] = None`` makes every import of arch fail, installed or not."""

    @pytest.fixture(autouse=True)
    def no_arch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in [m for m in sys.modules if m == "arch" or m.startswith("arch.")]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.setitem(sys.modules, "arch", None)

    @pytest.mark.parametrize("test", [spa_test, reality_check_test])
    def test_the_data_snooping_tests_raise(self, test: Any) -> None:
        benchmark, models = e5_errors("D2", n=60)

        with pytest.raises(ImportError, match=r"needs the arch package .*temporalcv\[arch\]"):
            test(benchmark_errors=benchmark, model_errors_dict=models, n_bootstrap=20, rng=0)

    def test_pp_test_raises(self) -> None:
        series = np.random.default_rng(0).standard_normal(60)

        with pytest.raises(ImportError, match=r"pp_test needs the arch package"):
            pp_test(series)


# ---------------------------------------------------------------------------------------
# pp_test is arch's Phillips-Perron test
# ---------------------------------------------------------------------------------------


def unit_root_with_ar1_differences(seed: int, n: int = 200, phi: float = 0.8) -> np.ndarray:
    """A unit-root series whose differences are AR(1): the design of 04 STAT-20."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n + 100)
    differences = np.empty(n + 100)
    differences[0] = shocks[0]
    for t in range(1, n + 100):
        differences[t] = phi * differences[t - 1] + shocks[t]
    return np.cumsum(differences[100:])


@requires_arch
class TestPhillipsPerronIsThatOfArch:
    """Through 2.5.0 ``pp_test`` was ``adfuller(maxlag=0)``: no correction at all."""

    SERIES = {
        "white noise": np.random.default_rng(0).standard_normal(200),
        "random walk": np.cumsum(np.random.default_rng(1).standard_normal(200)),
        "unit root, AR(1) differences": unit_root_with_ar1_differences(2),
    }

    @pytest.mark.parametrize("name", list(SERIES))
    @pytest.mark.parametrize("regression", ["c", "ct", "n"])
    def test_statistic_pvalue_bandwidth_and_critical_values(
        self, name: str, regression: str
    ) -> None:
        from arch.unitroot import PhillipsPerron

        series = self.SERIES[name]
        reference = PhillipsPerron(series, trend=regression, test_type="tau")

        result = pp_test(series, regression=regression)  # type: ignore[arg-type]

        # pp_test divides the series by a power of two first. With a constant or a trend
        # in the regression that changes the last digits (3e-14 relative on these data).
        assert result.statistic == pytest.approx(reference.stat, rel=1e-10)
        assert result.pvalue == pytest.approx(reference.pvalue, rel=1e-8)
        assert result.lags_used == reference.lags == 15
        assert result.critical_values == pytest.approx(reference.critical_values)

    def test_an_explicit_bandwidth(self) -> None:
        from arch.unitroot import PhillipsPerron

        series = self.SERIES["unit root, AR(1) differences"]

        result = pp_test(series, bandwidth=4)

        assert result.statistic == pytest.approx(PhillipsPerron(series, lags=4).stat, rel=1e-10)
        assert result.lags_used == 4

    @pytest.mark.parametrize(
        ("series", "options", "message"),
        [
            (np.ones(60), {}, "y is constant"),
            (np.arange(60.0), {"regression": "ct"}, "exactly a linear trend"),
            (SERIES["white noise"][:60], {"bandwidth": 60}, "lags must be at most 59"),
        ],
    )
    def test_a_test_that_cannot_be_computed_raises_value_error(
        self, series: np.ndarray, options: dict, message: str
    ) -> None:
        """arch's exception for these is a ``ValueError``, and its message names the cause."""
        with pytest.raises(ValueError, match=message):
            pp_test(series, **options)

    @pytest.mark.parametrize("regression", ["n", "c", "ct"])
    @pytest.mark.parametrize("factor", [2.0**-1000, 2.0**-200, 2.0**-52, 2.0**200, 2.0**1020])
    def test_the_units_of_the_series_do_not_matter(self, regression: str, factor: float) -> None:
        series = np.cumsum(np.random.default_rng(0).standard_normal(30))

        unit = pp_test(series, regression=regression)
        other = pp_test(factor * series, regression=regression)

        assert other.statistic == unit.statistic
        assert other.pvalue == unit.pvalue
        assert other.lags_used == unit.lags_used

    def test_a_factor_that_is_not_a_power_of_two(self) -> None:
        series = np.cumsum(np.random.default_rng(0).standard_normal(30))

        assert pp_test(1e-20 * series).statistic == pytest.approx(
            pp_test(series).statistic, rel=1e-9
        )

    @measured_on_arch_9_0_0
    def test_arch_alone_depends_on_the_units(self) -> None:
        """The case that motivates the rescaling: a random walk of the order of 1e-16."""
        from arch.unitroot import PhillipsPerron

        series = np.cumsum(np.random.default_rng(0).standard_normal(30))

        assert PhillipsPerron(series).pvalue == pytest.approx(0.731056, abs=1e-6)
        assert PhillipsPerron(2.0**-52 * series).stat < -1e30
        assert pp_test(2.0**-52 * series).pvalue == pytest.approx(0.731056, abs=1e-6)

    def test_it_is_no_longer_the_dickey_fuller_test_without_lags(self) -> None:
        """
        On a unit root with AR(1) differences the uncorrected statistic is far from the
        corrected one. 2.5.0 returned the first.
        """
        series = self.SERIES["unit root, AR(1) differences"]
        # The t statistic of rho in: diff(y)_t = a + rho * y_(t-1) + e_t
        lagged = np.column_stack([np.ones(len(series) - 1), series[:-1]])
        change = np.diff(series)
        coefficients, residual_ss, *_ = np.linalg.lstsq(lagged, change, rcond=None)
        sigma2 = residual_ss[0] / (len(change) - 2)
        dickey_fuller = coefficients[1] / np.sqrt(sigma2 * np.linalg.inv(lagged.T @ lagged)[1, 1])

        result = pp_test(series)

        assert abs(result.statistic - dickey_fuller) > 0.2
        assert result.lags_used == 15
