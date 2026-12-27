"""Loss differences that vary by one last place of a single or half precision input (#195)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from temporalcv.diagnostics import compute_dm_influence
from temporalcv.statistical_tests import cw_test, dm_test


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("start", [1.0, 0.0])
@pytest.mark.parametrize("loss", ["squared", "absolute"])
def test_one_step_of_an_error_does_not_resolve_variance_or_influence(
    dtype: type[np.floating], start: float, loss: str
) -> None:
    """One step at 1 is eps, and at 0 it is the smallest subnormal of this dtype."""
    errors = np.tile([dtype(start), np.nextafter(dtype(start), dtype(2))], 16)
    zeros = np.zeros(32)
    with pytest.warns(UserWarning, match="DM test variance"):
        result = dm_test(errors_1=zeros, errors_2=errors, loss=loss)
    assert math.isnan(result.statistic) and result.pvalue == 1.0

    influence = compute_dm_influence(errors_1=zeros, errors_2=errors, loss=loss)
    np.testing.assert_array_equal(influence.observation_influence, 0.0)
    np.testing.assert_array_equal(influence.block_influence, 0.0)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("vary", ["errors", "forecasts"])
def test_clark_west_uses_the_precision_of_both_errors_and_forecasts(
    dtype: type[np.floating], vary: str
) -> None:
    """Only one input has reduced precision. The other three are doubles."""
    values = np.tile([dtype(1), np.nextafter(dtype(1), dtype(2))], 16)
    zeros = np.zeros(32)
    if vary == "errors":
        # Equal forecasts leave only the difference of the squared errors.
        errors = values
        unrestricted = restricted = -values.astype(float)
    else:
        # All actuals are zero. Only the restricted forecast is rounded.
        errors = -values.astype(float)
        unrestricted, restricted = zeros, values
    with pytest.warns(UserWarning, match="CW test variance"):
        result = cw_test(
            errors_unrestricted=zeros,
            errors_restricted=errors,
            predictions_unrestricted=unrestricted,
            predictions_restricted=restricted,
        )
    assert math.isnan(result.statistic) and result.pvalue == 1.0


def test_a_single_precision_zero_does_not_lower_the_precision_of_the_other_input() -> None:
    """A variation well below single precision at 1 is resolved in the double input."""
    errors = np.tile([1.0, 1.0 + 2.0**-35], 16)
    zeros = np.zeros(32, dtype=np.float32)
    result = dm_test(errors_1=errors, errors_2=zeros)
    assert math.isfinite(result.statistic) and result.pvalue < 1e-10
    influence = compute_dm_influence(errors_1=errors, errors_2=zeros)
    assert np.all(influence.observation_influence != 0)
    assert np.all(influence.block_influence != 0)


def test_a_half_precision_zero_can_leave_a_whole_block_unresolved() -> None:
    """In units of the tiny squared losses, summing the half precision bounds overflows."""
    errors = np.tile([2.0**-536, 2.0**-535], 16)
    zeros = np.zeros(32, dtype=np.float16)
    with np.errstate(all="raise"):
        with pytest.warns(UserWarning, match="DM test variance"):
            result = dm_test(errors_1=zeros, errors_2=errors)
        influence = compute_dm_influence(errors_1=zeros, errors_2=errors, horizon=9)
    assert math.isnan(result.statistic) and result.pvalue == 1.0
    np.testing.assert_array_equal(influence.observation_influence, 0.0)
    np.testing.assert_array_equal(influence.block_influence, 0.0)
