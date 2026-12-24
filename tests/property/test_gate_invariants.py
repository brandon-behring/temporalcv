"""Property-based tests for validation gate invariants.

These tests verify invariants that should ALWAYS hold:
1. Gate composition priority: HALT > WARN > PASS
2. Gate status is always valid enum member
3. GateResult always has required fields
"""

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from temporalcv.gates import (
    GateResult,
    GateStatus,
    gate_residual_diagnostics,
    gate_suspicious_improvement,
    gate_theoretical_bounds,
    run_gates,
)

# These tests are about the rule without ``actuals``, which gives a FutureWarning from 2.6.0
pytestmark = pytest.mark.filterwarnings(
    "ignore:gate_suspicious_improvement was called without actuals:FutureWarning"
)

# === Strategies ===


@st.composite
def valid_gate_result(draw):
    """Generate a valid GateResult."""
    status = draw(st.sampled_from(list(GateStatus)))
    return GateResult(
        name=draw(st.text(min_size=1, max_size=50).filter(lambda x: x.strip())),
        status=status,
        message=draw(st.text(max_size=200)),
        details=draw(
            st.dictionaries(
                keys=st.text(min_size=1, max_size=20).filter(lambda x: x.strip()),
                values=st.one_of(
                    st.integers(), st.floats(allow_nan=False, allow_infinity=False), st.text()
                ),
                max_size=5,
            )
        ),
    )


@st.composite
def gate_result_list(draw, min_size=1, max_size=10):
    """Generate a list of valid GateResults."""
    return draw(st.lists(valid_gate_result(), min_size=min_size, max_size=max_size))


@st.composite
def positive_errors(draw):
    """Generate valid positive error values for suspicious improvement gate."""
    model_error = draw(st.floats(min_value=0.001, max_value=1.0))
    baseline_error = draw(st.floats(min_value=0.001, max_value=1.0))
    return model_error, baseline_error


# === Gate Composition Invariants ===


class TestGateCompositionInvariants:
    """Test that gate aggregation always respects priority order."""

    @given(gate_result_list(min_size=1))
    @settings(max_examples=100)
    def test_halt_dominates_all(self, gates):
        """If any gate is HALT, aggregate must be HALT."""
        report = run_gates(gates)

        has_halt = any(g.status == GateStatus.HALT for g in gates)
        if has_halt:
            assert report.status == "HALT"

    @given(gate_result_list(min_size=1))
    @settings(max_examples=100)
    def test_warn_dominates_pass(self, gates):
        """If no HALT and any WARN, aggregate must be WARN."""
        report = run_gates(gates)

        has_halt = any(g.status == GateStatus.HALT for g in gates)
        has_warn = any(g.status == GateStatus.WARN for g in gates)

        if not has_halt and has_warn:
            assert report.status == "WARN"

    @given(gate_result_list(min_size=1))
    @settings(max_examples=100)
    def test_pass_only_when_all_pass(self, gates):
        """PASS status only when all gates are PASS or SKIP."""
        report = run_gates(gates)

        all_pass_or_skip = all(g.status in (GateStatus.PASS, GateStatus.SKIP) for g in gates)
        has_pass = any(g.status == GateStatus.PASS for g in gates)

        if all_pass_or_skip and has_pass:
            assert report.status == "PASS"

    @given(gate_result_list(min_size=1))
    @settings(max_examples=100)
    def test_report_contains_all_gates(self, gates):
        """Aggregate report should contain all input gates."""
        report = run_gates(gates)
        assert len(report.gates) == len(gates)


# === Suspicious Improvement Gate Invariants ===


class TestSuspiciousImprovementInvariants:
    """Test that suspicious improvement gate behaves correctly."""

    @given(positive_errors())
    @settings(max_examples=100)
    def test_zero_or_negative_improvement_never_halts(self, errors):
        """If model is worse or equal, should never HALT."""
        model_metric, baseline_metric = errors
        assume(model_metric >= baseline_metric)  # No improvement

        result = gate_suspicious_improvement(
            model_metric=model_metric,
            baseline_metric=baseline_metric,
            threshold=0.20,
            warn_threshold=0.10,
        )

        assert result.status != GateStatus.HALT

    @given(st.floats(min_value=0.001, max_value=0.5))
    @settings(max_examples=50)
    def test_extreme_improvement_always_halts(self, baseline):
        """If improvement is >90%, should always HALT (threshold is 20%)."""
        model_metric = baseline * 0.05  # 95% improvement
        baseline_metric = baseline

        result = gate_suspicious_improvement(
            model_metric=model_metric,
            baseline_metric=baseline_metric,
            threshold=0.20,
        )

        assert result.status == GateStatus.HALT

    @given(
        st.floats(min_value=0.001, max_value=0.5),
        st.floats(min_value=0.05, max_value=0.50),
    )
    @settings(max_examples=50)
    def test_threshold_respected(self, baseline, threshold):
        """Gate should respect the threshold parameter."""
        # Create model with exactly threshold+1% improvement
        improvement = threshold + 0.01
        model_metric = baseline * (1 - improvement)

        result = gate_suspicious_improvement(
            model_metric=model_metric,
            baseline_metric=baseline,
            threshold=threshold,
        )

        assert result.status == GateStatus.HALT


# === GateResult Invariants ===


class TestGateResultInvariants:
    """Test that GateResult always has valid structure."""

    @given(valid_gate_result())
    @settings(max_examples=100)
    def test_status_is_valid_enum(self, gate_result):
        """Status must always be a valid GateStatus enum."""
        assert isinstance(gate_result.status, GateStatus)

    @given(valid_gate_result())
    @settings(max_examples=100)
    def test_name_is_string(self, gate_result):
        """Gate name must always be a non-empty string."""
        assert isinstance(gate_result.name, str)
        assert len(gate_result.name.strip()) > 0

    @given(valid_gate_result())
    @settings(max_examples=100)
    def test_message_is_string(self, gate_result):
        """Message must always be a string."""
        assert isinstance(gate_result.message, str)


# === Priority Order Invariants ===


class TestPriorityOrderInvariants:
    """Test that priority order is consistent."""

    def test_enum_order_is_halt_warn_pass_skip(self):
        """Verify the enum defines correct priority order."""
        # HALT should have highest priority (lowest value if ordered)
        statuses = [GateStatus.HALT, GateStatus.WARN, GateStatus.PASS, GateStatus.SKIP]

        # Create gates with each status
        gates = [
            GateResult(name=f"gate_{i}", status=s, message="test") for i, s in enumerate(statuses)
        ]

        # Verify HALT dominates when present
        assert run_gates(gates).status == "HALT"

        # Remove HALT, WARN should dominate
        assert run_gates(gates[1:]).status == "WARN"

        # Remove WARN, PASS should dominate
        assert run_gates(gates[2:]).status == "PASS"

        # Only SKIP: nothing was judged, so the report does not pass
        assert run_gates([gates[3]]).status == "SKIP"


# === Units and level ===


@st.composite
def autoregressive_series(draw):
    """An AR(2) path of 80 to 300 values, from a drawn seed and drawn coefficients."""
    rng = np.random.default_rng(draw(st.integers(min_value=0, max_value=2**32 - 1)))
    n = draw(st.integers(min_value=80, max_value=300))
    first = draw(st.floats(min_value=-0.9, max_value=0.9))
    second = draw(st.floats(min_value=-0.5, max_value=0.5)) * (1.0 - abs(first))
    shocks = rng.standard_normal(n + 50)
    path = np.zeros(n + 50)
    for t in range(2, n + 50):
        path[t] = first * path[t - 1] + second * path[t - 2] + shocks[t]
    return path[50:]


# Powers of two change the exponent of every value and none of its digits; powers of ten
# and the levels below round, so decisions within rounding error of a threshold may differ
factors = st.sampled_from([2.0**k for k in (-200, -40, -3, 5, 30, 200)])
levels = st.sampled_from([-1024.0, 3.0, 4096.0])


class TestUnitsAndLevelInvariants:
    """A series in other units, or at another level, is the same series."""

    @given(autoregressive_series(), factors, st.floats(min_value=-0.5, max_value=0.5))
    @settings(max_examples=60, deadline=None)
    def test_residual_diagnostics_does_not_depend_on_the_units(self, x, factor, mean):
        base = gate_residual_diagnostics(x + mean)
        scaled = gate_residual_diagnostics((x + mean) * factor)

        assert scaled.status == base.status
        assert scaled.details["failing_tests"] == base.details["failing_tests"]
        assert scaled.details["inconclusive_tests"] == base.details["inconclusive_tests"]

    @given(autoregressive_series(), factors, st.floats(min_value=0.05, max_value=2.0))
    @settings(max_examples=60, deadline=None)
    def test_theoretical_bounds_does_not_depend_on_the_units(self, y, factor, mae):
        base = gate_theoretical_bounds(model_mae=mae, y_train=y, n_test=100)
        scaled = gate_theoretical_bounds(model_mae=mae * factor, y_train=y * factor, n_test=100)

        assert scaled.status == base.status
        assert scaled.details["ar_order"] == base.details["ar_order"]

    @given(autoregressive_series(), levels, st.floats(min_value=0.05, max_value=2.0))
    @settings(max_examples=60, deadline=None)
    def test_theoretical_bounds_does_not_depend_on_the_level(self, y, level, mae):
        base = gate_theoretical_bounds(model_mae=mae, y_train=y, n_test=100)
        assume(abs(mae - base.threshold) > 1e-6 * base.threshold)  # not at the threshold
        shifted = gate_theoretical_bounds(model_mae=mae, y_train=y + level, n_test=100)

        assert shifted.status == base.status
        assert shifted.details["ar_order"] == base.details["ar_order"]

    @given(
        autoregressive_series(),
        factors,
        st.floats(min_value=0.05, max_value=1.5),
        st.sampled_from(["MAE", "RMSE", "MSE"]),
    )
    @settings(max_examples=60, deadline=None)
    def test_suspicious_improvement_does_not_depend_on_the_units(self, y, factor, share, metric):
        power = 2 if metric == "MSE" else 1
        base = gate_suspicious_improvement(
            model_metric=share, baseline_metric=1.0, metric_name=metric, actuals=y
        )
        scaled = gate_suspicious_improvement(
            model_metric=share * factor**power,
            baseline_metric=factor**power,
            metric_name=metric,
            actuals=y * factor,
        )

        assert scaled.status == base.status
        assert scaled.details["ar_order"] == base.details["ar_order"]

    @given(autoregressive_series(), levels, st.floats(min_value=0.05, max_value=1.5))
    @settings(max_examples=60, deadline=None)
    def test_suspicious_improvement_does_not_depend_on_the_level(self, y, level, share):
        base = gate_suspicious_improvement(model_metric=share, baseline_metric=1.0, actuals=y)
        levels_of_the_rule = (base.details["halt_above"], base.details["warn_above"])
        assume(all(abs(1.0 - share - at) > 1e-6 for at in levels_of_the_rule))
        shifted = gate_suspicious_improvement(
            model_metric=share, baseline_metric=1.0, actuals=y + level
        )

        assert shifted.status == base.status
        assert shifted.details["ar_order"] == base.details["ar_order"]
