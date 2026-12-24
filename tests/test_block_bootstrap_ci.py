"""
Tests for block bootstrap confidence intervals.

Tests the Moving Block Bootstrap implementation for time series CI.

Knowledge Tier: [T1] - MBB is established for stationary time series
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import temporalcv.inference.block_bootstrap_ci as bbci
from temporalcv.inference import (
    BlockBootstrapResult,
    bootstrap_ci_mae,
    bootstrap_ci_mean,
    compute_block_length,
    moving_block_bootstrap,
)


class TestComputeBlockLength:
    """Tests for optimal block length computation."""

    @pytest.mark.parametrize(
        ("n", "expected"),
        [(27, 3), (63, 3), (64, 4), (65, 4), (100, 4), (125, 5), (500, 7), (1000, 10)],
    )
    def test_block_length_formula(self, n: int, expected: int) -> None:
        """Block length is the floor of the cube root, including perfect cubes."""
        assert compute_block_length(n) == expected

    def test_block_length_minimum(self) -> None:
        """Block length should be at least 1."""
        assert compute_block_length(1) == 1
        assert compute_block_length(2) == 1
        assert compute_block_length(8) == 2

    def test_block_length_invalid_n(self) -> None:
        """Should raise for n < 1."""
        with pytest.raises(ValueError, match="n must be >= 1"):
            compute_block_length(0)

        with pytest.raises(ValueError, match="n must be >= 1"):
            compute_block_length(-1)


class TestMovingBlockBootstrapBasic:
    """Basic functionality tests for moving block bootstrap."""

    def test_basic_bootstrap_runs(self) -> None:
        """Basic bootstrap should run without errors."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        assert isinstance(result, BlockBootstrapResult)
        assert result.n_bootstrap == 50
        assert len(result.bootstrap_distribution) == 50

    def test_estimate_matches_statistic(self) -> None:
        """Original estimate should match statistic_fn(data)."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        expected_mean = np.mean(data)
        assert abs(result.estimate - expected_mean) < 1e-10

    def test_standard_error_positive(self) -> None:
        """Standard error should be positive."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=100, rng=42)

        assert result.std_error > 0

    def test_confidence_interval_contains_estimate(self) -> None:
        """Confidence interval should contain point estimate for most data."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=200, rng=42)

        # CI should bracket or nearly bracket the estimate
        assert result.ci_lower <= result.estimate <= result.ci_upper

    def test_ci_width_positive(self) -> None:
        """CI width should be positive."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=100, rng=42)

        assert result.ci_upper > result.ci_lower

    def test_block_length_recorded(self) -> None:
        """Block length should be recorded in result."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        # n=100 -> block_length = 4 (100^(1/3) ≈ 4.64)
        assert result.block_length == 4

    def test_alpha_recorded(self) -> None:
        """Alpha should be recorded in result."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(
            data, statistic_fn=np.mean, alpha=0.10, n_bootstrap=50, rng=42
        )

        assert result.alpha == 0.10


class TestBlockLengthSelection:
    """Tests for block length selection."""

    def test_auto_block_length(self) -> None:
        """Auto block length should use n^(1/3)."""
        data = np.random.default_rng(42).standard_normal(100)  # 100^(1/3) ≈ 4.64
        result = moving_block_bootstrap(
            data, statistic_fn=np.mean, block_length="auto", n_bootstrap=50
        )

        assert result.block_length == 4

    def test_manual_block_length(self) -> None:
        """Manual block length should be used."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, block_length=10, n_bootstrap=50)

        assert result.block_length == 10

    def test_large_block_length_warning(self) -> None:
        """Should warn if block length is > n/2."""
        data = np.random.default_rng(42).standard_normal(20)

        with pytest.warns(UserWarning, match="Block length"):
            moving_block_bootstrap(data, statistic_fn=np.mean, block_length=15, n_bootstrap=50)

    @pytest.mark.parametrize("value", [5.5, None, True, "optimal", "AUTO", np.timedelta64(4, "ns")])
    def test_invalid_block_length_type(self, value: object) -> None:
        """A value that is neither an integer nor a known keyword raises ValueError.

        Until 2.5.0 a value that was not a string raised TypeError, a string other than
        "auto" TypeError too, and True was taken for 1: the error is also a TypeError. NumPy
        counts a duration among its integers; four nanoseconds were taken for 4 rows.
        """
        data = np.random.default_rng(42).standard_normal(100)

        with pytest.raises(TypeError, match="block_length"):
            moving_block_bootstrap(
                data,
                statistic_fn=np.mean,
                block_length=value,  # type: ignore[arg-type]
                n_bootstrap=50,
            )
        with pytest.raises(ValueError, match="block_length") as excinfo:
            moving_block_bootstrap(
                data,
                statistic_fn=np.mean,
                block_length=value,  # type: ignore[arg-type]
                n_bootstrap=50,
            )
        assert "'politis_white'" in str(excinfo.value)

    def test_numpy_integer_block_length(self) -> None:
        """A NumPy integer is a block length (it raised TypeError until 2.5.0)."""
        data = np.random.default_rng(42).standard_normal(100)

        result = moving_block_bootstrap(
            data, statistic_fn=np.mean, block_length=np.int64(7), n_bootstrap=20
        )

        assert result.block_length == 7
        assert type(result.block_length) is int

    def test_invalid_block_length_value(self) -> None:
        """Should raise for block_length < 1."""
        data = np.random.default_rng(42).standard_normal(100)

        with pytest.raises(ValueError, match="block_length"):
            moving_block_bootstrap(data, statistic_fn=np.mean, block_length=0, n_bootstrap=50)


class TestReproducibility:
    """Tests for reproducibility with random_state."""

    def test_same_seed_same_result(self) -> None:
        """Same random_state should produce identical results."""
        data = np.random.default_rng(42).standard_normal(100)

        result1 = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)
        result2 = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        assert result1.std_error == result2.std_error
        assert result1.ci_lower == result2.ci_lower
        assert result1.ci_upper == result2.ci_upper
        np.testing.assert_array_equal(
            result1.bootstrap_distribution, result2.bootstrap_distribution
        )

    def test_different_seed_different_result(self) -> None:
        """Different random_state should produce different results."""
        data = np.random.default_rng(42).standard_normal(100)

        result1 = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)
        result2 = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=123)

        assert not np.allclose(result1.bootstrap_distribution, result2.bootstrap_distribution)


class TestEdgeCases:
    """Edge case tests for block bootstrap."""

    def test_minimum_data_length(self) -> None:
        """Should work with minimum 2 data points."""
        data = np.array([1.0, 2.0])
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        assert isinstance(result, BlockBootstrapResult)

    def test_one_element_raises(self) -> None:
        """Should raise error with only 1 data point."""
        data = np.array([1.0])

        with pytest.raises(ValueError, match="at least 2"):
            moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50)

    def test_empty_array_raises(self) -> None:
        """Should raise error with empty array."""
        data = np.array([])

        with pytest.raises(ValueError, match="at least 2"):
            moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50)

    def test_constant_data(self) -> None:
        """Should handle constant data (zero variance)."""
        data = np.ones(50)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        # All bootstrap samples should give same mean
        assert result.estimate == 1.0
        assert result.std_error < 1e-10
        assert result.ci_lower == result.ci_upper == 1.0

    def test_2d_data(self) -> None:
        """Should handle 2D data (samples along axis 0)."""
        rng = np.random.default_rng(42)
        data = rng.standard_normal((100, 3))

        def mean_of_first_col(x: np.ndarray) -> float:
            return float(np.mean(x[:, 0]))

        result = moving_block_bootstrap(
            data, statistic_fn=mean_of_first_col, n_bootstrap=50, rng=42
        )

        assert isinstance(result, BlockBootstrapResult)


class TestParameterValidation:
    """Tests for parameter validation."""

    def test_invalid_n_bootstrap(self) -> None:
        """Should raise error for n_bootstrap < 1."""
        data = np.random.default_rng(42).standard_normal(100)

        with pytest.raises(ValueError, match="n_bootstrap"):
            moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=0)

    def test_invalid_alpha_zero(self) -> None:
        """Should raise error for alpha = 0."""
        data = np.random.default_rng(42).standard_normal(100)

        with pytest.raises(ValueError, match="alpha"):
            moving_block_bootstrap(data, statistic_fn=np.mean, alpha=0, n_bootstrap=50)

    def test_invalid_alpha_one(self) -> None:
        """Should raise error for alpha = 1."""
        data = np.random.default_rng(42).standard_normal(100)

        with pytest.raises(ValueError, match="alpha"):
            moving_block_bootstrap(data, statistic_fn=np.mean, alpha=1, n_bootstrap=50)

    def test_failing_statistic_fn(self) -> None:
        """Should handle failing statistic_fn gracefully."""
        data = np.random.default_rng(42).standard_normal(100)

        def always_fails(x: np.ndarray) -> float:
            raise RuntimeError("Intentional failure")

        with pytest.raises(ValueError, match="statistic_fn failed"):
            moving_block_bootstrap(data, statistic_fn=always_fails, n_bootstrap=50)


class TestStatisticFunctions:
    """Tests for different statistic functions."""

    def test_mean_statistic(self) -> None:
        """Should work with mean statistic."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        assert abs(result.estimate - np.mean(data)) < 1e-10

    def test_std_statistic(self) -> None:
        """Should work with std statistic."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.std, n_bootstrap=50, rng=42)

        assert abs(result.estimate - np.std(data)) < 1e-10

    def test_median_statistic(self) -> None:
        """Should work with median statistic."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.median, n_bootstrap=50, rng=42)

        assert abs(result.estimate - np.median(data)) < 1e-10

    def test_mae_statistic(self) -> None:
        """Should work with MAE statistic."""
        errors = np.random.default_rng(42).standard_normal(100)

        def mae(x: np.ndarray) -> float:
            return float(np.mean(np.abs(x)))

        result = moving_block_bootstrap(errors, statistic_fn=mae, n_bootstrap=50, rng=42)

        assert result.estimate > 0


class TestConvenienceFunctions:
    """Tests for convenience wrapper functions."""

    def test_bootstrap_ci_mean(self) -> None:
        """bootstrap_ci_mean should work correctly."""
        data = np.random.default_rng(42).standard_normal(100)
        result = bootstrap_ci_mean(data, n_bootstrap=50, rng=42)

        assert abs(result.estimate - np.mean(data)) < 1e-10
        assert isinstance(result, BlockBootstrapResult)

    def test_bootstrap_ci_mae(self) -> None:
        """bootstrap_ci_mae should work correctly."""
        errors = np.random.default_rng(42).standard_normal(100)
        result = bootstrap_ci_mae(errors, n_bootstrap=50, rng=42)

        expected_mae = float(np.mean(np.abs(errors)))
        assert abs(result.estimate - expected_mae) < 1e-10


class TestDataclassProperties:
    """Tests for BlockBootstrapResult dataclass."""

    def test_frozen_dataclass(self) -> None:
        """BlockBootstrapResult should be frozen."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        from dataclasses import FrozenInstanceError

        with pytest.raises(FrozenInstanceError):
            result.estimate = 999.0  # type: ignore

    def test_all_fields_present(self) -> None:
        """Result should have all expected fields."""
        data = np.random.default_rng(42).standard_normal(100)
        result = moving_block_bootstrap(data, statistic_fn=np.mean, n_bootstrap=50, rng=42)

        assert hasattr(result, "estimate")
        assert hasattr(result, "ci_lower")
        assert hasattr(result, "ci_upper")
        assert hasattr(result, "alpha")
        assert hasattr(result, "std_error")
        assert hasattr(result, "n_bootstrap")
        assert hasattr(result, "block_length")
        assert hasattr(result, "bootstrap_distribution")


class TestCIAlphaLevels:
    """Tests for different alpha levels."""

    def test_90_percent_ci(self) -> None:
        """90% CI (alpha=0.10) should be narrower than 95%."""
        data = np.random.default_rng(42).standard_normal(200)

        result_90 = moving_block_bootstrap(
            data, statistic_fn=np.mean, alpha=0.10, n_bootstrap=200, rng=42
        )
        result_95 = moving_block_bootstrap(
            data, statistic_fn=np.mean, alpha=0.05, n_bootstrap=200, rng=42
        )

        width_90 = result_90.ci_upper - result_90.ci_lower
        width_95 = result_95.ci_upper - result_95.ci_lower

        assert width_90 < width_95

    def test_99_percent_ci(self) -> None:
        """99% CI (alpha=0.01) should be wider than 95%."""
        data = np.random.default_rng(42).standard_normal(200)

        result_95 = moving_block_bootstrap(
            data, statistic_fn=np.mean, alpha=0.05, n_bootstrap=200, rng=42
        )
        result_99 = moving_block_bootstrap(
            data, statistic_fn=np.mean, alpha=0.01, n_bootstrap=200, rng=42
        )

        width_95 = result_95.ci_upper - result_95.ci_lower
        width_99 = result_99.ci_upper - result_99.ci_lower

        assert width_99 > width_95


class TestAR1Coverage:
    """Monte Carlo test for CI coverage on AR(1) data."""

    @pytest.mark.slow
    def test_mean_coverage_ar1(self) -> None:
        """95% CI should have reasonable coverage for AR(1) data.

        Note: Block bootstrap can undercover for highly autocorrelated data.
        This is a known limitation. We test for reasonable coverage rather
        than exact 95% nominal rate.
        """
        rng = np.random.default_rng(42)
        true_mean = 0.0
        phi = 0.5  # Moderate autocorrelation (0.7 causes more undercoverage)
        n = 200  # Larger sample for better asymptotics
        n_simulations = 100
        n_bootstrap = 100

        covered = 0
        for _ in range(n_simulations):
            # Generate AR(1) process
            data = np.zeros(n)
            for t in range(1, n):
                data[t] = phi * data[t - 1] + rng.standard_normal()

            result = bootstrap_ci_mean(data, n_bootstrap=n_bootstrap, rng=rng.integers(1_000_000))

            if result.ci_lower <= true_mean <= result.ci_upper:
                covered += 1

        coverage = covered / n_simulations
        # Block bootstrap can undercover for dependent data
        # Accept 70%-100% as reasonable for this finite-sample test
        assert 0.70 <= coverage <= 1.0, f"Coverage {coverage:.1%} not in [70%, 100%]"


def _ar1(seed: int, phi: float, n: int) -> np.ndarray:
    """An AR(1) series after 500 periods of burn-in, as in the evidence's pw_reference.py."""
    shocks = np.random.default_rng(seed).standard_normal(n + 500)
    x = np.empty_like(shocks)
    x[0] = shocks[0]
    for t in range(1, shocks.size):
        x[t] = phi * x[t - 1] + shocks[t]
    return x[500:]


def _moving_average_3() -> np.ndarray:
    shocks = np.random.default_rng(135).standard_normal(303)
    return shocks[3:] + shocks[2:-1] + shocks[1:-2] + shocks[:-3]


#: (series, BstarCB of the authors' R code, temporalcv's block length). BstarCB is
#: ``b.star(x, c = 2)`` of ppw.R v1.47 (Parmeter and Racine, after Patton; the R version that
#: Patton, Politis and White 2009 name): at most ``ceil(min(3 sqrt(n), n / 3))``, not rounded.
#: docs/audits/evidence_2.6.0/block_length/pw_reference.py prints them beside temporalcv's.
_R_REFERENCE: dict[str, tuple[Callable[[], np.ndarray], float, int]] = {
    "ar1 0.7, 200": (lambda: _ar1(1, 0.7, 200), 11.597170411065331, 12),
    "ar1 0.7, 800": (lambda: _ar1(2, 0.7, 800), 14.531317225343930, 15),
    "ar1 0.1, 200": (lambda: _ar1(3, 0.1, 200), 2.449037658422464, 2),
    "ar1 0.1, 800": (lambda: _ar1(4, 0.1, 800), 3.281957954447129, 3),
    "ar1 -0.4, 200": (lambda: _ar1(5, -0.4, 200), 6.811021514049658, 7),
    "ar1 -0.4, 800": (lambda: _ar1(6, -0.4, 800), 12.379354466522983, 12),
    # 2 m > m_max: the bandwidth is m_max
    "ar1 0.9, 200": (lambda: _ar1(7, 0.9, 200), 20.450903456600798, 20),
    "ar1 0.95, 500": (lambda: _ar1(8, 0.95, 500), 35.974807344231706, 36),
    # no run of 5 autocorrelations inside the band: m is the last lag outside it
    "ar1 0.99, 100": (lambda: _ar1(9, 0.99, 100), 16.082544142574765, 16),
    "ar1 -0.8, 150": (lambda: _ar1(10, -0.8, 150), 8.132268704993850, 8),
    "ma3, 300": (_moving_average_3, 7.488413428081837, 7),
    "noise, 200": (lambda: np.random.default_rng(11).standard_normal(200), 0.299027097979676, 1),
    # above the bound ceil(min(3 sqrt(30), 10)) = 10
    "ar1 0.5, 30": (lambda: _ar1(12, 0.5, 30), 10.0, 10),
    # the fewest rows accepted
    "ar1 0.5, 9": (lambda: _ar1(13, 0.5, 9), 1.217744503153981, 1),
}


def _largest(n: int) -> int:
    return math.ceil(min(3 * math.sqrt(n), n / 3))


class TestPolitisWhiteBlockLength:
    """block_length="politis_white": Politis & White (2004), corrected in 2009 (#135)."""

    @pytest.mark.parametrize("name", sorted(_R_REFERENCE))
    def test_matches_the_authors_r_code(self, name: str) -> None:
        """The estimate equals R's BstarCB to 1e-12, and is rounded to the nearest integer."""
        make, r_value, expected = _R_REFERENCE[name]
        x = make()

        estimate = min(_largest(x.size), bbci._politis_white_estimate(x))

        assert estimate == pytest.approx(r_value, rel=1e-12, abs=0)
        assert bbci._politis_white_block_length(x) == expected

    @pytest.mark.parametrize(
        ("phi", "n", "optimal"),
        [
            (0.7, 200, 13.12438589121208),
            (0.7, 800, 20.83366397014666),
            (0.1, 200, 2.30481967318872),
            (0.1, 800, 3.65867317381678),
            (-0.4, 200, 6.48008772947940),
            (-0.4, 800, 10.28649807862182),
        ],
    )
    def test_optimal_length_of_an_ar1(self, phi: float, n: int, optimal: float) -> None:
        """From an AR(1)'s own autocovariances the formula gives its optimal length.

        ``(1.5 (2 phi / (1 - phi**2))**2)**(1/3) n**(1/3)``, computed to 50 digits. Table 1
        of Patton, Politis & White (2009) prints 13.12, 20.83, 2.31, 3.66, 6.48 and 10.23:
        2.31 and 10.23 do not round these values, and its stationary-bootstrap column, these
        values divided by 1.5**(1/3), prints 2.01 and 8.99, which do.
        """
        covariances = phi ** np.arange(4001) / (1 - phi**2)

        length = bbci._flat_top_block_length(covariances, n)

        assert length == pytest.approx(optimal, rel=1e-12, abs=0)

    def test_window_and_edges(self) -> None:
        """The flat-top window weighs lags up to M/2 fully; G = 0 gives 0, g = 0 gives inf."""
        # M = 4: weights 1, 1, 0.5 and 0 at lags 1 to 4
        covariances = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])
        g = 1.0 + 2 * (0.5 + 0.25 + 0.5 * 0.125)
        big_g = 2 * (0.5 + 2 * 0.25 + 3 * 0.5 * 0.125)
        expected = (1.5 * (big_g / g) ** 2) ** (1 / 3) * 50 ** (1 / 3)

        assert bbci._flat_top_block_length(covariances, 50) == pytest.approx(
            expected, rel=1e-15, abs=0
        )
        assert bbci._flat_top_block_length(np.array([1.0, 0.0, 0.0]), 50) == 0.0
        assert bbci._flat_top_block_length(np.array([1.0, -0.5, 0.0]), 50) == math.inf

    def test_an_infinite_estimate_is_the_upper_bound(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Where g is zero the length is the bound, not an error from rounding infinity."""
        monkeypatch.setattr(bbci, "_politis_white_estimate", lambda _column: math.inf)

        assert bbci._politis_white_block_length(np.arange(100.0)) == _largest(100)

    @pytest.mark.parametrize("factor", [2.0**600, 2.0**-600])
    def test_a_power_of_two_changes_nothing(self, factor: float) -> None:
        """Scaling by a power of two leaves the estimate unchanged, bit for bit."""
        x = _ar1(7, 0.9, 200)

        assert bbci._politis_white_estimate(x * factor) == bbci._politis_white_estimate(x)

    @pytest.mark.parametrize("factor", [1e200, 1e-200])
    def test_large_and_small_values(self, factor: float) -> None:
        """Values whose products overflow or underflow get the same length.

        Without the scaling, 1e200 overflowed the autocovariances, and the length was the
        upper bound.
        """
        x = _ar1(7, 0.9, 200)

        assert bbci._politis_white_estimate(x * factor) == pytest.approx(
            bbci._politis_white_estimate(x), rel=1e-12, abs=0
        )
        assert bbci._politis_white_block_length(x * factor) == 20

    def test_moving_block_bootstrap_uses_it(self) -> None:
        """The option resamples as the length it reports: the same draws as that integer."""
        x = _ar1(7, 0.9, 200)

        chosen = moving_block_bootstrap(
            x, np.mean, n_bootstrap=20, block_length="politis_white", rng=0
        )
        fixed = moving_block_bootstrap(x, np.mean, n_bootstrap=20, block_length=20, rng=0)

        assert chosen.block_length == 20
        np.testing.assert_array_equal(chosen.bootstrap_distribution, fixed.bootstrap_distribution)
        assert (chosen.ci_lower, chosen.ci_upper) == (fixed.ci_lower, fixed.ci_upper)
        assert bootstrap_ci_mean(x, n_bootstrap=20, block_length="politis_white").block_length == 20

    def test_bootstrap_ci_mae_uses_the_absolute_errors(self) -> None:
        """For the MAE the length is that of the absolute errors, whose mean is bootstrapped.

        The errors here have independent signs and persistent sizes: they are uncorrelated,
        and their absolute values are not.
        """
        rng = np.random.default_rng(135)
        size = np.exp(_ar1(14, 0.95, 400) / 4)
        errors = rng.choice([-1.0, 1.0], size=400) * size

        result = bootstrap_ci_mae(errors, n_bootstrap=20, block_length="politis_white", rng=1)
        length = bbci._politis_white_block_length(np.abs(errors))
        fixed = bootstrap_ci_mae(errors, n_bootstrap=20, block_length=length, rng=1)

        assert result.block_length == length > 3 * bbci._politis_white_block_length(errors)
        np.testing.assert_array_equal(result.bootstrap_distribution, fixed.bootstrap_distribution)
        assert result.estimate == float(np.mean(np.abs(errors)))

        # The same as release 2.5.0 computed it, from the signed errors
        signed = moving_block_bootstrap(
            errors,
            lambda x: float(np.mean(np.abs(x))),
            n_bootstrap=20,
            block_length=length,
            rng=1,
        )
        np.testing.assert_array_equal(signed.bootstrap_distribution, fixed.bootstrap_distribution)
        assert (signed.estimate, signed.ci_lower, signed.ci_upper) == (
            fixed.estimate,
            fixed.ci_lower,
            fixed.ci_upper,
        )

    @pytest.mark.parametrize("errors", [np.array(1.0), np.array([]), np.ones(1)])
    @pytest.mark.parametrize("block_length", ["auto", "politis_white"])
    def test_bootstrap_ci_mae_validates_before_choosing(
        self, errors: np.ndarray, block_length: str
    ) -> None:
        """Errors that are not a series raise the bootstrap's ValueError before any length is
        chosen: the rule would raise an IndexError for a scalar."""
        with pytest.raises(ValueError, match="data must"):
            bootstrap_ci_mae(errors, block_length=block_length)  # type: ignore[arg-type]

    @pytest.mark.parametrize("data", [np.array(1.0), np.array([]), np.empty((0, 2))])
    def test_no_rows(self, data: np.ndarray) -> None:
        """A scalar or an empty array has no observations for the rule."""
        with pytest.raises(ValueError, match="at least 9 observations, got 0"):
            bbci._politis_white_block_length(data)

    @pytest.mark.parametrize("shape", [(20, 0), (20, 2, 0)])
    def test_no_columns(self, shape: tuple[int, ...]) -> None:
        """Rows without a column hold no observation: the length was 1."""
        with pytest.raises(ValueError, match="at least one column"):
            bbci._politis_white_block_length(np.empty(shape))

    @pytest.mark.parametrize(
        "data", [np.array([1 + 2j, 3.0, 4.0] * 10), np.arange(30).astype("m8[ns]")]
    )
    def test_complex_numbers_and_durations_raise(self, data: np.ndarray) -> None:
        """A cast to float would drop the imaginary part, or read a duration as a count."""
        for call in (
            lambda: moving_block_bootstrap(data, np.mean, n_bootstrap=5, block_length=2),
            lambda: bootstrap_ci_mean(data, n_bootstrap=5, block_length=2),
            lambda: bootstrap_ci_mae(data, n_bootstrap=5, block_length=2),
        ):
            with pytest.raises(TypeError, match="must hold real numbers"):
                call()

    @pytest.mark.parametrize("offset", [2.0**52, -(2.0**40), 1e15])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_a_level_changes_nothing(self, offset: float, seed: int) -> None:
        """
        Draws of 0 and 1 about a large level, which every value holds exactly. One
        subtraction of the rounded mean leaves an offset of the size of the variation, which
        made the length 25 for ``x + 2**52`` where it is 1 for ``x``.
        """
        x = np.random.default_rng(seed).integers(0, 2, 200).astype(float)
        jitter = 1.0 + x * 2.0**-52  # the same draws, one unit in the last place apart

        assert np.array_equal((x + offset) - offset, x)
        expected = bbci._politis_white_block_length(x)
        assert bbci._politis_white_block_length(x + offset) == expected
        assert bbci._politis_white_block_length(jitter) == expected

    @pytest.mark.parametrize("offset", [2.0**52, -(2.0**40), 1e15])
    def test_a_level_changes_nothing_for_a_persistent_series(self, offset: float) -> None:
        """A step from 0 to 1 is persistent: 25 rows, at any level, to the last bits."""
        step = np.repeat([0.0, 1.0], 100)
        estimate = bbci._politis_white_estimate(step)

        assert bbci._politis_white_block_length(step) == 25
        assert bbci._politis_white_block_length(step + offset) == 25
        assert bbci._politis_white_estimate(step + offset) == pytest.approx(
            estimate, rel=1e-12, abs=0
        )

    @pytest.mark.parametrize("seed", [3, 4, 5])
    def test_sign_order_and_columns_change_nothing(self, seed: int) -> None:
        """The autocovariances are those of the negated or reversed series, and the length of
        several columns is the largest, in any order; it lies between 1 and the bound."""
        x = _ar1(seed, 0.8, 300)
        noise = np.random.default_rng(seed).standard_normal(300)
        length = bbci._politis_white_block_length(x)

        assert 1 <= length <= math.ceil(min(3 * math.sqrt(300), 100))
        assert bbci._politis_white_block_length(noise) < length  # so that the largest shows
        assert bbci._politis_white_block_length(-x) == length
        assert bbci._politis_white_block_length(x[::-1].copy()) == length
        assert bbci._politis_white_block_length(x[::-1]) == length  # a view, read backwards
        both = bbci._politis_white_block_length(np.column_stack([x, noise]))
        assert both == bbci._politis_white_block_length(np.column_stack([noise, x])) == length

    def test_a_density_near_zero_at_frequency_zero(self) -> None:
        """An alternating series has a spectral density near zero at frequency zero, and the
        estimate, which divides by it, can be large: the bound, 43, for 200 rows; 18 of a bound
        of 30 for 100."""
        assert bbci._politis_white_block_length(np.array([1.0, -1.0] * 100)) == 43
        assert bbci._politis_white_block_length(np.array([1.0, -1.0] * 50)) == 18

    def test_an_estimate_that_is_not_a_number_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``min(bound, nan)`` is the bound: a NaN would have passed for the longest length."""
        monkeypatch.setattr(bbci, "_politis_white_estimate", lambda _column: math.nan)

        with pytest.raises(RuntimeError, match="not a number"):
            bbci._politis_white_block_length(_ar1(7, 0.9, 200))

    def test_the_last_step_is_the_expression_of_the_paper(self) -> None:
        """``(1.5 (G / g)**2)**(1/3) n**(1/3)`` to the last bit, so that a length on a half
        rounds as the expression gives it. ``G`` and ``g`` are exact here: weights 1, 1, 1/2, 0."""
        rng = np.random.default_rng(135)
        for _ in range(200):
            covariances = rng.integers(-64, 65, 5) / 64.0
            covariances[0] = abs(covariances[0]) + 4.0
            g = covariances[0] + 2 * (covariances[1] + covariances[2] + covariances[3] / 2)
            big_g = 2 * (covariances[1] + 2 * covariances[2] + 1.5 * covariances[3])
            if big_g == 0.0:
                continue
            expected = (1.5 * (big_g / g) ** 2) ** (1 / 3) * 81 ** (1 / 3)
            assert bbci._flat_top_block_length(covariances, 81) == expected

    def test_the_last_step_does_not_overflow(self) -> None:
        """Where the square of ``G / g`` would overflow, the logarithms give the length; where
        the length itself would, it is infinite. No warning either way."""
        huge = np.array([1e-200, 1e100, -1e100, 0.0, 0.0])  # g = 1e-200, G = -2e100
        tiny = np.array([1e-300, 1e200, -1e200, 0.0, 0.0])  # g = 1e-300, G = -2e200
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            length = bbci._flat_top_block_length(huge, 100)
            infinite = bbci._flat_top_block_length(tiny, 100)

        expected = math.exp((math.log(150.0) + 2 * math.log(2e300)) / 3)
        assert length == pytest.approx(expected, rel=1e-12, abs=0)
        assert infinite == math.inf

    def test_the_last_step_at_its_edges(self) -> None:
        """``G = 0`` gives 0, ``g = 0`` gives infinity, a negative ``g`` its square, and a
        covariance that is not a number NaN, which the caller refuses."""
        assert bbci._flat_top_block_length(np.array([1.0, 0.0, 0.0]), 100) == 0.0
        assert bbci._flat_top_block_length(np.array([-2.0, 1.0, 0.0]), 100) == math.inf
        negative = bbci._flat_top_block_length(np.array([1.0, -1.0, 0.0]), 100)  # g = -1, G = -2
        assert negative == pytest.approx((1.5 * 4 * 100) ** (1 / 3), rel=1e-15, abs=0)
        assert math.isnan(bbci._flat_top_block_length(np.array([1.0, math.nan, 0.0]), 100))

    def test_columns(self) -> None:
        """For 2D data, the longest over the columns that vary; 1 if none varies."""
        noise = np.random.default_rng(11).standard_normal(200)
        persistent = _ar1(7, 0.9, 200)

        both = np.column_stack([noise, persistent, np.full(200, 3.0)])

        assert bbci._politis_white_block_length(both) == 20
        assert bbci._politis_white_block_length(np.full((50, 2), 0.1)) == 1
        assert (
            moving_block_bootstrap(
                both, lambda d: float(d[:, 1].mean()), n_bootstrap=20, block_length="politis_white"
            ).block_length
            == 20
        )

    def test_too_few_rows(self) -> None:
        """Fewer than 9 rows raise; the lags searched would reach the end of the series."""
        with pytest.raises(ValueError, match="at least 9 observations, got 8"):
            moving_block_bootstrap(_ar1(13, 0.5, 8), np.mean, block_length="politis_white")

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_values_that_are_not_finite(self, value: float) -> None:
        """A value that is not finite raises."""
        x = _ar1(7, 0.9, 200)
        x[50] = value

        with pytest.raises(ValueError, match="finite"):
            moving_block_bootstrap(x, np.mean, block_length="politis_white")

    def test_auto_is_unchanged(self) -> None:
        """The default is still floor(n ** (1/3)), whatever the data."""
        x = _ar1(7, 0.9, 200)

        assert moving_block_bootstrap(x, np.mean, n_bootstrap=20).block_length == 5
