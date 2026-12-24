"""Tests for the HAC module (issue #9) — port of dml_ts/dml/hac.py.

Four layers:

1. **Golden parity** — reference values captured from the LIVE
   ``dml_ts/dml/hac.py`` at port time (2026-06-10) on deterministic inputs
   reproduced exactly below, across a kernel x bandwidth x mode grid
   (``prewhiten=False`` only: dml_ts's prewhitening path was broken — the
   X-mode crashed on a length mismatch and mean-mode never recolored).
2. **Correctness** — closed-form/statistical checks the port must satisfy
   independently of dml_ts (long-run variance of AR(1), prewhitening
   recoloring, matrix/scalar consistency).
3. **Semantics pins** — the dml_ts issue #7 lesson: ``se`` is the SE of the
   mean (sd/sqrt(n) scale, never sd/n).
4. **Fail-loud validation + HACResult contract.**
5. **The QS kernel against R's sandwich** (#89) — QS weighs every lag of the
   sample, as R's ``kernHAC`` does, and its estimate is positive semi-definite.
   dml_ts, and temporalcv through 2.5.0, stopped the sum at the bandwidth, so
   layer 1 keeps QS only at bandwidth 0.
6. **HAR inference** (#56) — fixed-b critical values from Table I of Kiefer and
   Vogelsang (2005), the bandwidth rule and the EWC estimator of Lazarus, Lewis,
   Stock and Watson (2018). The simulations that reproduce the table and the
   paper's rejection rates are in ``docs/audits/evidence_2.6.0/har/``.
"""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats
from scipy.signal import lfilter

import temporalcv.hac as hac
from temporalcv import HACResult, long_run_covariance, newey_west_se
from temporalcv.hac import (
    EWCResult,
    _llsw_cosines,
    _llsw_truncation,
    _quadratic_spectral_sum,
    bartlett_kernel,
    ewc_se,
    fixed_b_critical_value,
    newey_west_covariance,
    optimal_bandwidth,
    parzen_kernel,
    quadratic_spectral_kernel,
)

# ---------------------------------------------------------------------------
# Deterministic inputs shared with the golden capture (do not change)
# ---------------------------------------------------------------------------


def _reference_inputs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260610)
    raw = rng.standard_normal(120)
    e = raw.copy()
    for t in range(1, 120):
        e[t] = 0.6 * e[t - 1] + raw[t]
    x = rng.standard_normal((120, 3))
    x[:, 0] = 1.0
    return e, x


# Captured from live dml_ts.dml.hac (2026-06-10, prewhiten=False paths). QS above
# bandwidth 0 is compared with R in TestQuadraticSpectralAgainstR: dml_ts stopped its
# sum at the bandwidth (#89).
MEAN_SE = {
    ("bartlett", 0): 0.10032791004187357,
    ("bartlett", 3): 0.13660142828892133,
    ("bartlett", 8): 0.12977839788626092,
    ("bartlett", "auto"): 0.1378442009662154,
    ("parzen", 0): 0.10032791004187357,
    ("parzen", 3): 0.13225835167712013,
    ("parzen", 8): 0.1404982764734066,
    ("parzen", "auto"): 0.13750385651955688,
    ("quadratic_spectral", 0): 0.10032791004187357,
}

SANDWICH = {
    ("bartlett", 3): (0.01947759516991687, 0.010304215620899178, 0.0010993099345878432),
    ("bartlett", 8): (0.01866561767087748, 0.008974488125181397, 0.0006749068331288481),
    ("bartlett", "auto"): (0.020021395957173428, 0.009633666365067994, 0.001117480092628435),
    ("parzen", 3): (0.01810821319967461, 0.010437935525936424, 0.0010653429708289378),
    ("parzen", 8): (0.021121158880964965, 0.009157022511774679, 0.0010909094585914957),
    ("parzen", "auto"): (0.019677177388756302, 0.010260844445381405, 0.0011308363407253692),
}

# R's sandwich 3.1.3 on the same inputs (docs/audits/evidence_2.6.0/hac_qs/qs_reference.R):
# kernHAC(bw = bandwidth + 1, prewhite = FALSE, adjust = FALSE) for the sandwich and the
# standard error of the mean, lrvar(x, prewhite = FALSE, adjust = FALSE) * n for Omega.
QS_SE_R = {3: 0.1440029044152929, 4: 0.14318221073675189, 8: 0.12514389822130648}

QS_SANDWICH_R = {
    3: [
        [0.021753345617201807, 0.0067962013621424948, 0.0011371664509267757],
        [0.0067962013621424948, 0.0096365037860730828, -0.0018000282314252279],
        [0.0011371664509267757, -0.0018000282314252279, 0.009772063012771403],
    ],
    4: [
        [0.021797745020747644, 0.0065025896385567904, 0.0013667562698806647],
        [0.0065025896385567904, 0.0087939516388059434, -0.0019496441497546286],
        [0.0013667562698806647, -0.0019496441497546286, 0.0095028562956168041],
    ],
    8: [
        [0.017910495415303984, 0.0056230216040240857, -9.7843176800394696e-05],
        [0.0056230216040240857, 0.0089150256799293056, -0.0027381955665902926],
        [-9.7843176800394696e-05, -0.0027381955665902926, 0.0099579781285550565],
    ],
}

# Omega of the scores [e, e * x[:, 1]] at bandwidth 4.
QS_TWO_COLUMNS_R = [
    [2.4601374565756364, 0.8358521190859084],
    [0.8358521190859084, 1.0849744792801452],
]

# Omega at bandwidth 1 of short series; through 2.5.0 both alternating ones were negative.
QS_OMEGA_R = {
    "hand": (np.array([1.0, -2.0, 3.0, 0.5, -1.0, 2.0, -0.3, 0.7]), 0.18930873581784471),
    "alternating 12": (np.array([(-1.0) ** t for t in range(12)]), 0.051269720225478349),
    "alternating 40": (np.array([(-1.0) ** t for t in range(40)]), 0.015527825133677172),
}

BANDWIDTHS = {
    ("newey_west", "bartlett"): 4,
    ("newey_west", "parzen"): 4,
    ("newey_west", "quadratic_spectral"): 4,
    # andrews+bartlett is a DELIBERATE deviation from dml_ts (which gave 11):
    # Andrews (1991) order-1 kernels use alpha(1) = 4 rho^2/(1-rho^2)^2, not
    # the alpha(2) dml_ts applied to all kernels (module deviation #6).
    ("andrews", "bartlett"): 6,
    ("andrews", "parzen"): 10,
    ("andrews", "quadratic_spectral"): 5,
}

KERNEL_VALUES = {
    ("bartlett", 0, 10): 1.0,
    ("bartlett", 3, 10): 0.7272727272727273,
    ("bartlett", 5, 10): 0.5454545454545454,
    ("bartlett", 8, 10): 0.2727272727272727,
    ("bartlett", 12, 10): 0.0,
    ("bartlett", 2, 0): 0.0,
    ("parzen", 0, 10): 1.0,
    ("parzen", 3, 10): 0.6754320060105184,
    ("parzen", 5, 10): 0.32381667918858004,
    ("parzen", 8, 10): 0.04057099924868519,
    ("parzen", 12, 10): 0.0,
    ("parzen", 2, 0): 0.0,
    ("quadratic_spectral", 0, 10): 1.0,
    ("quadratic_spectral", 3, 10): 0.8982029895904742,
    ("quadratic_spectral", 5, 10): 0.7355336415145157,
    ("quadratic_spectral", 8, 10): 0.4242671609882777,
    ("quadratic_spectral", 12, 10): 0.06451450295420841,
    ("quadratic_spectral", 2, 0): 0.0,
}

FULL_COV_B5_BARTLETT = [
    [0.01986973265296556, 0.006031868943986624, 0.0010288830301255047],
    [0.006031868943986624, 0.009294935917413706, -0.001827449848995503],
    [0.0010288830301255047, -0.001827449848995503, 0.009775964231249736],
]

_KERNEL_FUNCS = {
    "bartlett": bartlett_kernel,
    "parzen": parzen_kernel,
    "quadratic_spectral": quadratic_spectral_kernel,
}


class TestGoldenParityVsDmlTs:
    """Value parity with the live dml_ts implementation at port time."""

    @pytest.mark.parametrize(("kernel", "bw"), sorted(MEAN_SE, key=str))
    def test_mean_mode_se(self, kernel: str, bw: int | str) -> None:
        e, _ = _reference_inputs()
        result = newey_west_se(residuals=e, bandwidth=bw, kernel=kernel)  # type: ignore[arg-type]
        assert result.se == pytest.approx(MEAN_SE[(kernel, bw)], rel=1e-10)

    @pytest.mark.parametrize(("kernel", "bw"), sorted(SANDWICH, key=str))
    def test_sandwich_covariance(self, kernel: str, bw: int | str) -> None:
        e, x = _reference_inputs()
        result = newey_west_covariance(residuals=e, X=x, bandwidth=bw, kernel=kernel)  # type: ignore[arg-type]
        cov = result.covariance
        assert cov is not None
        v00, v11, v02 = SANDWICH[(kernel, bw)]
        assert cov[0, 0] == pytest.approx(v00, rel=1e-10)
        assert cov[1, 1] == pytest.approx(v11, rel=1e-10)
        assert cov[0, 2] == pytest.approx(v02, rel=1e-10)

    def test_full_covariance_matrix(self) -> None:
        e, x = _reference_inputs()
        result = newey_west_covariance(residuals=e, X=x, bandwidth=5, kernel="bartlett")
        np.testing.assert_allclose(result.covariance, FULL_COV_B5_BARTLETT, rtol=1e-10)

    @pytest.mark.parametrize(("method", "kernel"), sorted(BANDWIDTHS))
    def test_optimal_bandwidth(self, method: str, kernel: str) -> None:
        e, _ = _reference_inputs()
        assert optimal_bandwidth(e, method=method, kernel=kernel) == BANDWIDTHS[(method, kernel)]  # type: ignore[arg-type]

    @pytest.mark.parametrize(("kernel", "lag", "bw"), sorted(KERNEL_VALUES))
    def test_kernel_weights(self, kernel: str, lag: int, bw: int) -> None:
        assert _KERNEL_FUNCS[kernel](lag=lag, bandwidth=bw) == pytest.approx(
            KERNEL_VALUES[(kernel, lag, bw)], abs=1e-15
        )


@pytest.mark.parametrize(("n", "expected"), [(63, 3), (64, 4), (65, 4), (125, 5), (1000, 10)])
def test_automatic_bandwidth_at_and_around_perfect_cubes(n: int, expected: int) -> None:
    residuals = np.random.default_rng(42).standard_normal(n)
    assert optimal_bandwidth(residuals, method="newey_west") == expected
    assert optimal_bandwidth(residuals, method="auto") == expected
    explicit = newey_west_se(residuals=residuals, bandwidth=expected)
    automatic = newey_west_se(residuals=residuals, bandwidth="auto")
    assert automatic.bandwidth == expected
    assert automatic.se == explicit.se


class TestCorrectness:
    def test_iid_long_run_variance_close_to_variance(self) -> None:
        rng = np.random.default_rng(1)
        e = rng.standard_normal(20_000)
        omega = long_run_covariance(e, bandwidth=5)[0, 0]
        assert omega == pytest.approx(1.0, rel=0.05)

    def test_ar1_long_run_variance(self) -> None:
        # AR(1): true long-run variance = sigma^2 / (1 - phi)^2.
        phi, n = 0.5, 50_000
        rng = np.random.default_rng(2)
        raw = rng.standard_normal(n)
        e = raw.copy()
        for t in range(1, n):
            e[t] = phi * e[t - 1] + raw[t]
        true_omega = 1.0 / (1 - phi) ** 2  # = 4.0
        omega = long_run_covariance(e, bandwidth=60)[0, 0]
        assert omega == pytest.approx(true_omega, rel=0.15)

    def test_matrix_diag_matches_scalar_paths(self) -> None:
        # The (k, k) core's diagonal must equal the per-series scalar
        # long-run variances at the same int bandwidth.
        rng = np.random.default_rng(3)
        u = rng.standard_normal((500, 2))
        u[:, 1] = 0.7 * u[:, 0] + u[:, 1]
        omega = long_run_covariance(u, bandwidth=6)
        assert omega.shape == (2, 2)
        for col in range(2):
            scalar = long_run_covariance(u[:, col], bandwidth=6)[0, 0]
            assert omega[col, col] == pytest.approx(scalar, rel=1e-12)
        # symmetric
        assert omega[0, 1] == pytest.approx(omega[1, 0], abs=1e-15)

    def test_long_run_covariance_always_2d(self) -> None:
        e = np.arange(10.0)
        assert long_run_covariance(e, bandwidth=2).shape == (1, 1)

    def test_mean_se_consistency_with_core(self) -> None:
        # mean-mode result: variance * n == long_run_variance == core's (1,1).
        e, _ = _reference_inputs()
        result = newey_west_se(residuals=e, bandwidth=4)
        omega_core = long_run_covariance(e, bandwidth=4)[0, 0]
        assert result.long_run_variance == pytest.approx(omega_core, rel=1e-12)
        assert result.variance * result.n_samples == pytest.approx(
            result.long_run_variance, rel=1e-12
        )
        assert result.se == pytest.approx(np.sqrt(result.variance), rel=1e-15)

    def test_positive_autocorrelation_inflates_se(self) -> None:
        e, _ = _reference_inputs()
        hac_se = newey_west_se(residuals=e, bandwidth=8).se
        naive_se = float(e.std(ddof=0) / np.sqrt(e.size))
        assert hac_se > naive_se


class TestSemanticsPins:
    """The dml_ts issue #7 lesson: se is sd/sqrt(n) scale, NEVER sd/n."""

    def test_iid_se_is_sd_over_sqrt_n(self) -> None:
        rng = np.random.default_rng(0)
        psi = rng.standard_normal(400)
        result = newey_west_se(residuals=psi, bandwidth=0)
        correct = float(psi.std(ddof=0) / np.sqrt(psi.size))
        assert result.se == pytest.approx(correct, rel=1e-10)
        # The double-division mistake would be off by a factor sqrt(n) = 20.
        assert result.se > 10 * (correct / np.sqrt(psi.size))

    def test_sandwich_se_matches_leading_covariance(self) -> None:
        e, x = _reference_inputs()
        result = newey_west_se(residuals=e, X=x, bandwidth=5)
        cov_result = newey_west_covariance(residuals=e, X=x, bandwidth=5)
        assert result.covariance is not None
        assert result.se == pytest.approx(np.sqrt(cov_result.covariance[0, 0]), rel=1e-12)
        assert result.long_run_variance is None


class TestPrewhitening:
    """Correctness-owned (dml_ts's prewhiten path was broken — no parity)."""

    def test_recoloring_recovers_ar1_long_run_variance(self) -> None:
        # Strong AR(1) with a deliberately tiny bandwidth: the plain
        # estimator badly underestimates the long-run variance; the
        # prewhitened+recolored one recovers it.
        phi, n = 0.9, 4000
        rng = np.random.default_rng(7)
        raw = rng.standard_normal(n)
        e = raw.copy()
        for t in range(1, n):
            e[t] = phi * e[t - 1] + raw[t]
        true_omega = 1.0 / (1 - phi) ** 2  # = 100

        plain = newey_west_se(residuals=e, bandwidth=2, prewhiten=False)
        white = newey_west_se(residuals=e, bandwidth=2, prewhiten=True)
        assert plain.long_run_variance is not None
        assert white.long_run_variance is not None
        # Plain underestimates by far more than the prewhitened estimate errs.
        assert plain.long_run_variance < 0.3 * true_omega
        assert white.long_run_variance == pytest.approx(true_omega, rel=0.25)
        assert white.prewhitened and white.ar_coef == pytest.approx(phi, abs=0.05)

    def test_iid_prewhitening_is_nearly_neutral(self) -> None:
        rng = np.random.default_rng(8)
        e = rng.standard_normal(5000)
        plain = newey_west_se(residuals=e, bandwidth=3, prewhiten=False)
        white = newey_west_se(residuals=e, bandwidth=3, prewhiten=True)
        assert white.se == pytest.approx(plain.se, rel=0.05)

    def test_prewhiten_with_design_matrix_works(self) -> None:
        # Regression vs dml_ts, whose prewhiten+X path ALWAYS crashed with
        # "residuals length (n-1) != X rows (n)".
        e, x = _reference_inputs()
        result = newey_west_covariance(residuals=e, X=x, bandwidth=4, prewhiten=True)
        assert result.covariance is not None
        assert result.covariance.shape == (3, 3)
        assert result.prewhitened and result.ar_coef is not None
        assert np.isfinite(result.se) and result.se > 0

    def test_prewhiten_needs_three_observations(self) -> None:
        with pytest.raises(ValueError, match="at least 3"):
            newey_west_se(residuals=[1.0, 2.0], prewhiten=True)

    def test_prewhiten_constant_series_raises(self) -> None:
        # Both the all-zero and the constant-NONZERO series must raise:
        # before demeaning was added to the phi fit, a constant-5 series
        # sailed through with a fabricated ar_coef=0.99 (review finding).
        with pytest.raises(ValueError, match="constant series"):
            newey_west_se(residuals=np.zeros(10), prewhiten=True)
        with pytest.raises(ValueError, match="constant series"):
            newey_west_se(residuals=np.full(50, 5.0), prewhiten=True)

    def test_prewhiten_neutral_on_nonzero_mean_iid_series(self) -> None:
        # Review CRITICAL finding: an un-demeaned phi fit on mean-10 iid
        # noise gave phi=0.989 and inflated the SE ~50x silently. With
        # demeaning, prewhitening must be nearly neutral — the mean is the
        # ESTIMAND for influence scores, not autocorrelation.
        rng = np.random.default_rng(11)
        e = 10.0 + rng.standard_normal(500)
        plain = newey_west_se(residuals=e, bandwidth="auto", prewhiten=False)
        white = newey_west_se(residuals=e, bandwidth="auto", prewhiten=True)
        assert white.se == pytest.approx(plain.se, rel=0.15)
        assert abs(white.ar_coef) < 0.2  # type: ignore[arg-type]

    def test_prewhiten_sandwich_recovers_ar1_variance(self) -> None:
        # Value-level pin for the prewhitened SANDWICH path (a wrong
        # recolor factor here previously survived the suite — mutation
        # finding). Intercept-only design: leading coefficient is the
        # mean, true SE = sqrt(Omega/n) with Omega = 1/(1-phi)^2.
        phi, n = 0.9, 4000
        rng = np.random.default_rng(7)
        raw = rng.standard_normal(n)
        e = raw.copy()
        for t in range(1, n):
            e[t] = phi * e[t - 1] + raw[t]
        true_se = float(np.sqrt((1.0 / (1 - phi) ** 2) / n))
        result = newey_west_covariance(
            residuals=e - e.mean(), X=np.ones((n, 1)), bandwidth=2, prewhiten=True
        )
        assert result.se == pytest.approx(true_se, rel=0.25)

    def test_prewhiten_auto_bandwidth_uses_whitened_series(self) -> None:
        # Documented deviation (Andrews-Monahan 1992): auto bandwidth is
        # selected on the WHITENED series. Selecting on the ORIGINAL
        # phi=0.9 series would give a bandwidth in the hundreds.
        phi, n = 0.9, 4000
        rng = np.random.default_rng(7)
        raw = rng.standard_normal(n)
        e = raw.copy()
        for t in range(1, n):
            e[t] = phi * e[t - 1] + raw[t]
        result = newey_west_se(residuals=e, bandwidth="andrews", prewhiten=True)
        assert result.bandwidth <= 3


class TestValidation:
    def test_series_must_be_1d(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            newey_west_se(residuals=np.ones((10, 2)))
        with pytest.raises(ValueError, match="1-D"):
            optimal_bandwidth(np.ones((10, 2)))

    def test_complex_inputs_raise(self) -> None:
        with pytest.raises(ValueError, match="complex"):
            newey_west_se(residuals=np.array([1 + 1j, 2.0]))
        with pytest.raises(ValueError, match="complex"):
            long_run_covariance(np.array([1 + 1j, 2.0]))
        e, _ = _reference_inputs()
        with pytest.raises(ValueError, match="complex"):
            newey_west_covariance(residuals=e, X=np.array([[1 + 1j]] * 120))

    def test_none_inputs_raise(self) -> None:
        with pytest.raises(ValueError, match="None"):
            newey_west_se(residuals=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="None"):
            long_run_covariance(None)  # type: ignore[arg-type]
        e, _ = _reference_inputs()
        with pytest.raises(ValueError, match="None"):
            newey_west_covariance(residuals=e, X=None)  # type: ignore[arg-type]

    def test_non_finite_raises(self) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            newey_west_se(residuals=[1.0, np.nan, 2.0])

    def test_too_few_observations_raise(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            newey_west_se(residuals=[1.0])
        with pytest.raises(ValueError, match="at least 2"):
            long_run_covariance([1.0])

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="!= X rows"):
            newey_west_covariance(residuals=[1.0, 2.0, 3.0], X=np.ones((4, 1)))

    def test_n_less_than_k_raises(self) -> None:
        with pytest.raises(ValueError, match="n >= k"):
            newey_west_covariance(residuals=[1.0, 2.0], X=np.ones((2, 3)))

    def test_singular_xtx_raises(self) -> None:
        # Duplicate columns -> rank-deficient X'X. dml_ts silently fell
        # back to a pseudo-inverse here; we refuse.
        rng = np.random.default_rng(5)
        e = rng.standard_normal(50)
        col = rng.standard_normal(50)
        x = np.column_stack([col, col])
        with pytest.raises(ValueError, match="rank-deficient"):
            newey_west_covariance(residuals=e, X=x, bandwidth=3)

    def test_unknown_kernel_raises(self) -> None:
        with pytest.raises(ValueError, match="kernel must be one of 'bartlett', 'parzen'"):
            newey_west_se(residuals=[1.0, 2.0, 3.0], kernel="gaussian")  # type: ignore[arg-type]

    def test_unknown_bandwidth_method_raises(self) -> None:
        """A bandwidth string outside the four rules is refused under the name passed."""
        expected = (
            "bandwidth must be an int >= 0 or one of 'auto', 'newey_west', 'andrews', 'llsw'; "
            "got 'plugin'."
        )
        with pytest.raises(ValueError) as excinfo:
            newey_west_se(residuals=[1.0, 2.0, 3.0], bandwidth="plugin")
        assert str(excinfo.value) == expected
        with pytest.raises(ValueError, match="bandwidth must be an int >= 0 or one of"):
            long_run_covariance([1.0, 2.0, 3.0], bandwidth="plugin")
        with pytest.raises(ValueError, match="bandwidth must be an int >= 0 or one of"):
            newey_west_covariance(residuals=[1.0, 2.0, 3.0], X=np.ones((3, 1)), bandwidth="plugin")

    def test_optimal_bandwidth_validates_method_for_every_length(self) -> None:
        """Until 2.5.0 a series of one observation returned 0 whatever the method was called."""
        with pytest.raises(ValueError, match="method must be one of 'auto', 'newey_west'"):
            optimal_bandwidth([1.0], method="plugin")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="method must be one of"):
            optimal_bandwidth([1.0, 2.0, 3.0], method="plugin")  # type: ignore[arg-type]
        assert optimal_bandwidth([1.0], method="andrews") == 0

    def test_bool_or_float_bandwidth_raises(self) -> None:
        with pytest.raises(TypeError, match="bandwidth"):
            newey_west_se(residuals=[1.0, 2.0, 3.0], bandwidth=2.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="bandwidth"):
            newey_west_se(residuals=[1.0, 2.0, 3.0], bandwidth=True)  # type: ignore[arg-type]

    def test_negative_bandwidth_raises(self) -> None:
        with pytest.raises(ValueError, match="bandwidth must be >= 0"):
            newey_west_se(residuals=[1.0, 2.0, 3.0], bandwidth=-1)

    def test_bandwidth_clamped_to_n_minus_1(self) -> None:
        # Parity with dml_ts: oversized int bandwidths clamp silently.
        result = newey_west_se(residuals=[1.0, 2.0, 3.0, 4.0], bandwidth=99)
        assert result.bandwidth == 3

    def test_andrews_on_matrix_scores_raises(self) -> None:
        with pytest.raises(ValueError, match="andrews"):
            long_run_covariance(np.ones((10, 2)) + np.eye(10, 2), bandwidth="andrews")

    def test_andrews_on_constant_series_raises(self) -> None:
        # Review finding: np.corrcoef of a zero-variance series is NaN and
        # previously crashed with a context-free numpy error.
        with pytest.raises(ValueError, match="constant series"):
            optimal_bandwidth(np.full(50, 5.0), method="andrews")

    def test_optimal_bandwidth_validates_kernel_for_every_method(self) -> None:
        # Review finding: a kernel typo silently passed for newey_west
        # (kernel only affects andrews constants, but typos must be loud).
        with pytest.raises(ValueError, match="kernel must be one of"):
            optimal_bandwidth([1.0, 2.0, 3.0], method="newey_west", kernel="barlett")  # type: ignore[arg-type]


class TestFailLoudOnNumericGarbage:
    """Review CRITICAL findings: overflow and negative estimates must raise,
    never launder into a plausible se=0.0 or a NaN matrix."""

    def test_scalar_overflow_raises(self) -> None:
        # max(0.0, nan) is 0.0 — the old dml_ts clamp silently turned
        # float64 overflow into se=0.0 (infinite t-stats downstream).
        e = np.array([1e200, -1e200] * 10)
        with pytest.raises(ValueError, match="non-finite"):
            newey_west_se(residuals=e, bandwidth=4)

    def test_long_run_covariance_overflow_raises(self) -> None:
        scores = np.array([1e200, -1e200] * 10)
        with pytest.raises(ValueError, match="non-finite"):
            long_run_covariance(scores, bandwidth=4)
        mixed = np.column_stack([np.array([1e200, -1e200] * 10), np.ones(20)])
        with pytest.raises(ValueError, match="non-finite"):
            long_run_covariance(mixed, bandwidth=4)

    def test_sandwich_overflow_raises_with_named_cause(self) -> None:
        rng = np.random.default_rng(9)
        e = np.array([1e200, -1e200] * 25)
        x = rng.standard_normal((50, 2))
        with pytest.raises(ValueError, match="overflow"):
            newey_west_covariance(residuals=e, X=x, bandwidth=3)

    @staticmethod
    def _weight_two(lag: int, *, bandwidth: int) -> float:  # noqa: ARG004 - a kernel's signature
        """A kernel that is not of positive type: weight 2 at every lag."""
        return 2.0 if lag else 1.0

    def test_negative_scalar_variance_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Every kernel here gives a nonnegative estimate in exact arithmetic (QS
        # truncated at the bandwidth did not, through 2.5.0, and dml_ts clamped its
        # negative estimate to se=0.0 silently), so one that does not stands in.
        monkeypatch.setitem(hac._KERNELS, "parzen", self._weight_two)
        e = np.array([(-1.0) ** t for t in range(12)])
        with pytest.raises(ValueError, match="negative"):
            newey_west_se(residuals=e, bandwidth=1, kernel="parzen")

    def test_negative_sandwich_diagonal_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The documented deviation #4 raise branch. dml_ts returned se=NaN with
        # only a RuntimeWarning.
        monkeypatch.setitem(hac._KERNELS, "parzen", self._weight_two)
        e = np.array([(-1.0) ** t for t in range(12)])
        with pytest.raises(ValueError, match="negative diagonal"):
            newey_west_covariance(residuals=e, X=np.ones((12, 1)), bandwidth=1, kernel="parzen")

    def test_long_run_covariance_shift_invariant(self) -> None:
        # Demeaning pin by property: Omega must be invariant to adding a
        # constant (redundant guard for the single test that catches a
        # dropped-demeaning mutation).
        rng = np.random.default_rng(12)
        e = rng.standard_normal(300)
        np.testing.assert_allclose(
            long_run_covariance(e, bandwidth=5),
            long_run_covariance(e + 100.0, bandwidth=5),
            rtol=1e-8,
        )


class TestQuadraticSpectralAgainstR:
    """QS weighs every lag of the sample, as R's sandwich does (#89)."""

    @pytest.mark.parametrize("bandwidth", [3, 4, 8, "auto"])
    def test_mean_mode_se(self, bandwidth: int | str) -> None:
        e, _ = _reference_inputs()
        result = newey_west_se(residuals=e, bandwidth=bandwidth, kernel="quadratic_spectral")  # type: ignore[arg-type]
        assert result.bandwidth == (4 if bandwidth == "auto" else bandwidth)
        assert result.se == pytest.approx(QS_SE_R[result.bandwidth], rel=1e-12, abs=0)

    @pytest.mark.parametrize("bandwidth", [3, 4, 8, "auto"])
    def test_sandwich_covariance(self, bandwidth: int | str) -> None:
        e, x = _reference_inputs()
        result = newey_west_covariance(
            residuals=e,
            X=x,
            bandwidth=bandwidth,  # type: ignore[arg-type]
            kernel="quadratic_spectral",
        )
        assert result.bandwidth == (4 if bandwidth == "auto" else bandwidth)
        assert result.covariance is not None
        np.testing.assert_allclose(
            result.covariance, QS_SANDWICH_R[result.bandwidth], rtol=1e-12, atol=0
        )

    def test_long_run_covariance_of_two_columns(self) -> None:
        e, x = _reference_inputs()
        scores = np.column_stack([e, e * x[:, 1]])
        omega = long_run_covariance(scores, bandwidth=4, kernel="quadratic_spectral")
        np.testing.assert_allclose(omega, QS_TWO_COLUMNS_R, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("name", sorted(QS_OMEGA_R))
    def test_short_series(self, name: str) -> None:
        values, expected = QS_OMEGA_R[name]
        omega = long_run_covariance(values, bandwidth=1, kernel="quadratic_spectral")
        assert omega[0, 0] == pytest.approx(expected, rel=1e-12, abs=0)
        se = newey_west_se(residuals=values, bandwidth=1, kernel="quadratic_spectral").se
        assert se == pytest.approx(np.sqrt(expected / values.size), rel=1e-12, abs=0)

    @pytest.mark.parametrize("n", [2, 7, 64, 129])
    def test_fourier_sum_is_the_sum_over_every_pair(self, n: int) -> None:
        rng = np.random.default_rng(n)
        u = rng.standard_normal((n, 2))
        weights = np.array([quadratic_spectral_kernel(lag=j, bandwidth=3) for j in range(n)])
        toeplitz = weights[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
        direct = u.T @ toeplitz @ u
        size = np.abs(u).T @ np.abs(toeplitz) @ np.abs(u)
        assert np.all(np.abs(_quadratic_spectral_sum(u, 3) - direct) <= 1e-12 * size)

    def test_positive_semi_definite(self) -> None:
        # Negatively dependent scores, where the truncated sum of 2.5.0 was negative: sizes
        # of alternating sign, an AR(1) with a negative coefficient, and columns that are
        # nearly collinear.
        rng = np.random.default_rng(89)
        for trial in range(300):
            n, k = int(rng.integers(10, 200)), int(rng.integers(1, 4))
            signs = np.where(np.arange(n) % 2, -1.0, 1.0)[:, None]
            if trial % 3 == 0:
                scores = np.abs(rng.standard_normal((n, k))) * signs
            elif trial % 3 == 1:
                shocks, phi = rng.standard_normal((n, k)), -rng.uniform(0.5, 0.95)
                scores = np.zeros((n, k))
                for t in range(n):
                    scores[t] = shocks[t] + (phi * scores[t - 1] if t else 0.0)
            else:
                base = np.abs(rng.standard_normal((n, 1))) * signs
                scores = base + 1e-6 * rng.standard_normal((n, k))
            bandwidth = int(rng.integers(1, n))
            eigenvalues = np.linalg.eigvalsh(
                long_run_covariance(scores, bandwidth=bandwidth, kernel="quadratic_spectral")
            )
            assert eigenvalues[0] >= -1e-12 * np.max(np.abs(eigenvalues))

    @staticmethod
    def _weight(j: int, bandwidth: int) -> Decimal:
        """``3 (sin x - x cos x) / x**3`` from its series, in 60 digits, an independent reference."""
        pi = Decimal("3.14159265358979323846264338327950288419716939937510582097494459")
        with localcontext() as context:
            context.prec = 60
            x = 6 * pi * j / (5 * (bandwidth + 1))
            total, k, power, factorial = Decimal(0), 0, Decimal(1), Decimal(6)
            while True:
                term = 3 * (-1) ** k * power * (2 * k + 2) / factorial
                total += term
                if k > 3 and abs(term) < Decimal(10) ** -58:
                    return +total
                k += 1
                power *= x * x
                factorial *= (2 * k + 2) * (2 * k + 3)

    @pytest.mark.parametrize("bandwidth", [1, 3, 10, 1000, 100_000, 262_143, 10**7])
    def test_weights_against_a_series_in_sixty_digits(self, bandwidth: int) -> None:
        # Below x = 1, sin(x) / x - cos(x) cancels: at bandwidth 100,000 the weight of lag 1
        # was 1.000000388, above its bound of 1.
        lags = sorted({1, 2, 3, bandwidth // 7 + 1, bandwidth // 4 + 1, bandwidth, 2 * bandwidth})
        for j in lags:
            weight, exact = (
                quadratic_spectral_kernel(lag=j, bandwidth=bandwidth),
                self._weight(j, bandwidth),
            )
            assert weight <= 1.0
            assert abs(Decimal(weight) - exact) <= Decimal("1e-15") * max(abs(exact), 1)
            if 6 * np.pi * j / (5 * (bandwidth + 1)) < 1.0:  # the series: to the last bit
                assert abs(Decimal(weight) - exact) <= Decimal(np.spacing(weight))

    def test_a_long_series_whose_variance_is_nearly_zero(self) -> None:
        # Bandwidth 262,143 and n = 262,146: the lag-1 weight, above 1, made Omega -4.47e-12.
        n, bandwidth = 262_146, 262_143
        u = np.r_[1.0, -1.0, np.zeros(n - 4), -1.0, 1.0]
        w = [self._weight(j, bandwidth) for j in (1, n - 3, n - 2, n - 1)]
        exact = (4 - 4 * w[0] + 2 * w[1] - 4 * w[2] + 2 * w[3]) / n
        omega = long_run_covariance(u, bandwidth=bandwidth, kernel="quadratic_spectral")[0, 0]
        assert omega > 0.0
        assert abs(Decimal(omega) - exact) <= Decimal("1e-3") * exact

    def test_scores_near_the_largest_float(self) -> None:
        # The sum is halved before its two triangles are added, and does not overflow.
        scores = np.array([7e153, 0.0, 0.0, -7e153])
        omega = long_run_covariance(scores, bandwidth=1, kernel="quadratic_spectral")
        direct = sum(
            quadratic_spectral_kernel(lag=abs(s - t), bandwidth=1) * scores[s] * scores[t]
            for s in range(4)
            for t in range(4)
        )
        assert omega[0, 0] == pytest.approx(direct / 4, rel=1e-12, abs=0)


class TestHACResultContract:
    def _result(self) -> HACResult:
        e, _ = _reference_inputs()
        return newey_west_se(residuals=e, bandwidth=4)

    def test_frozen(self) -> None:
        result = self._result()
        with pytest.raises(FrozenInstanceError):
            result.se = 1.0  # type: ignore[misc]

    def test_schema_version_and_to_dict_json_serializable(self) -> None:
        result = self._result()
        assert HACResult.SCHEMA_VERSION == 1
        payload = result.to_dict()
        json.dumps(payload)  # must not raise
        assert payload["schema_version"] == 1
        assert payload["se"] == result.se

    def test_eq_is_identity(self) -> None:
        a = self._result()
        b = self._result()
        assert a == a
        assert a != b  # eq=False: identity semantics (array-bearing object)
        hash(a)  # hashable

    def test_post_init_guards(self) -> None:
        kwargs: dict = {
            "se": 0.1,
            "variance": 0.01,
            "long_run_variance": 1.0,
            "covariance": None,
            "bandwidth": 4,
            "kernel": "bartlett",
            "n_samples": 100,
            "effective_dof": 96.0,
            "prewhitened": False,
            "ar_coef": None,
        }
        HACResult(**kwargs)  # valid
        with pytest.raises(ValueError, match="se must be"):
            HACResult(**{**kwargs, "se": -0.1})
        with pytest.raises(ValueError, match="bandwidth"):
            HACResult(**{**kwargs, "bandwidth": -1})
        with pytest.raises(ValueError, match="n_samples"):
            HACResult(**{**kwargs, "n_samples": 1})
        with pytest.raises(ValueError, match="ar_coef must be set iff"):
            HACResult(**{**kwargs, "prewhitened": True})
        with pytest.raises(ValueError, match="square"):
            HACResult(**{**kwargs, "covariance": np.ones((2, 3))})
        # Review finding: NaN covariance entries previously slipped through
        # (only ndim/squareness was checked) and produced RFC-invalid JSON.
        with pytest.raises(ValueError, match="non-finite"):
            HACResult(**{**kwargs, "covariance": np.array([[1.0, np.nan], [np.nan, 1.0]])})


# ---------------------------------------------------------------------------
# Layer 6: HAR inference — fixed-b critical values, the LLSW rules, EWC (#56)
# ---------------------------------------------------------------------------

# Table I of Kiefer and Vogelsang (2005), the 97.5% row, b = 0.02, ..., 1.0, read from the
# paper's text for this test.
_KV_975 = (
    2.018, 2.072, 2.125, 2.179, 2.235, 2.296, 2.355, 2.417, 2.481, 2.553,
    2.617, 2.678, 2.736, 2.805, 2.878, 2.930, 2.999, 3.067, 3.129, 3.192,
    3.253, 3.318, 3.382, 3.447, 3.514, 3.567, 3.636, 3.684, 3.740, 3.783,
    3.834, 3.880, 3.934, 3.995, 4.054, 4.101, 4.153, 4.208, 4.260, 4.312,
    4.367, 4.417, 4.470, 4.524, 4.568, 4.617, 4.664, 4.713, 4.764, 4.771,
)  # fmt: skip
# Its column b = 1, whose values are analytical (Abadir and Paruolo 2002).
_KV_AT_ONE = {0.90: 2.740, 0.95: 3.764, 0.975: 4.771, 0.99: 6.090}
# The four rows of Table I, b = 0.02, ..., 1.0: the paper's text as two extractions of the
# PDF page agree on it (pdftotext with -layout and with -raw), kept apart from hac.py's copy
# so that a change to either is caught.
_KV_TABLE = {
    0.90: (
        1.323, 1.343, 1.368, 1.390, 1.414, 1.442, 1.469, 1.498, 1.529, 1.563,
        1.587, 1.615, 1.644, 1.674, 1.709, 1.737, 1.767, 1.796, 1.830, 1.865,
        1.901, 1.931, 1.963, 1.994, 2.022, 2.053, 2.086, 2.117, 2.149, 2.183,
        2.211, 2.242, 2.272, 2.297, 2.325, 2.359, 2.389, 2.418, 2.450, 2.477,
        2.506, 2.533, 2.560, 2.591, 2.618, 2.649, 2.678, 2.706, 2.733, 2.740,
    ),
    0.95: (
        1.690, 1.731, 1.772, 1.813, 1.861, 1.902, 1.944, 1.988, 2.030, 2.081,
        2.124, 2.179, 2.222, 2.274, 2.324, 2.367, 2.412, 2.459, 2.505, 2.556,
        2.601, 2.651, 2.696, 2.739, 2.781, 2.828, 2.872, 2.913, 2.956, 3.007,
        3.048, 3.082, 3.124, 3.162, 3.198, 3.245, 3.291, 3.330, 3.367, 3.408,
        3.444, 3.494, 3.537, 3.579, 3.616, 3.654, 3.692, 3.727, 3.764, 3.764,
    ),
    0.975: (
        2.018, 2.072, 2.125, 2.179, 2.235, 2.296, 2.355, 2.417, 2.481, 2.553,
        2.617, 2.678, 2.736, 2.805, 2.878, 2.930, 2.999, 3.067, 3.129, 3.192,
        3.253, 3.318, 3.382, 3.447, 3.514, 3.567, 3.636, 3.684, 3.740, 3.783,
        3.834, 3.880, 3.934, 3.995, 4.054, 4.101, 4.153, 4.208, 4.260, 4.312,
        4.367, 4.417, 4.470, 4.524, 4.568, 4.617, 4.664, 4.713, 4.764, 4.771,
    ),
    0.99: (
        2.377, 2.459, 2.537, 2.627, 2.709, 2.792, 2.882, 2.961, 3.051, 3.140,
        3.229, 3.315, 3.385, 3.476, 3.580, 3.707, 3.791, 3.858, 3.942, 4.038,
        4.111, 4.212, 4.306, 4.399, 4.480, 4.567, 4.645, 4.711, 4.762, 4.831,
        4.912, 4.981, 5.041, 5.124, 5.190, 5.279, 5.333, 5.376, 5.445, 5.493,
        5.554, 5.609, 5.672, 5.724, 5.782, 5.868, 5.933, 5.998, 6.058, 6.090,
    ),
}  # fmt: skip


def _ar1(rng: np.random.Generator, phi: float, n: int, draws: int) -> np.ndarray:
    """(draws, n) stationary Gaussian AR(1) series with unit innovations."""
    shocks = rng.standard_normal((draws, n))
    first = shocks[:, :1] / np.sqrt(1.0 - phi**2)
    rest, _ = lfilter([1.0], [1.0, -phi], shocks[:, 1:], axis=1, zi=phi * first)
    return np.concatenate([first, rest], axis=1)


class TestFixedBCriticalValues:
    """``fixed_b_critical_value`` reads Kiefer and Vogelsang's table and interpolates."""

    def test_two_sided_five_percent_is_the_975_row(self) -> None:
        for k, value in enumerate(_KV_975, start=1):
            assert fixed_b_critical_value(0.02 * k) == pytest.approx(value, abs=1e-12)

    @pytest.mark.parametrize("point", sorted(_KV_AT_ONE))
    def test_b_one_is_the_analytical_column(self, point: float) -> None:
        value = fixed_b_critical_value(1.0, alpha=1 - point, alternative="greater")
        assert value == pytest.approx(_KV_AT_ONE[point], abs=1e-12)

    def test_levels_name_the_points(self) -> None:
        """A two-sided test at alpha uses the point 1 - alpha/2; a one-sided one 1 - alpha."""
        for two_sided, one_sided in ((0.20, 0.10), (0.10, 0.05), (0.05, 0.025), (0.02, 0.01)):
            for b in (0.02, 0.37, 1.0):
                expected = fixed_b_critical_value(b, alpha=one_sided, alternative="greater")
                assert fixed_b_critical_value(b, alpha=two_sided) == expected
                assert fixed_b_critical_value(b, alpha=one_sided, alternative="less") == expected

    def test_interpolates_linearly(self) -> None:
        assert fixed_b_critical_value(0.11) == pytest.approx((2.235 + 2.296) / 2, abs=1e-12)
        assert fixed_b_critical_value(0.37) == pytest.approx((3.067 + 3.129) / 2, abs=1e-12)

    def test_below_the_grid_it_interpolates_from_the_normal(self) -> None:
        """At b = 0 the limit is the standard normal: the segment to b = 0.02 starts there."""
        normal = float(stats.norm.ppf(0.975))
        assert fixed_b_critical_value(0.01) == pytest.approx((normal + 2.018) / 2, abs=1e-12)
        assert fixed_b_critical_value(1e-12) == pytest.approx(normal, abs=1e-9)

    def test_grows_with_b_and_with_the_point(self) -> None:
        grid = np.linspace(1e-6, 1.0, 997)
        alphas = (0.10, 0.05, 0.025, 0.01)
        curves = [
            [fixed_b_critical_value(float(b), alpha=a, alternative="greater") for b in grid]
            for a in alphas
        ]
        for curve in curves:
            assert np.all(np.diff(curve) >= 0)
        for lower, higher in zip(curves, curves[1:]):
            assert np.all(np.asarray(higher) > np.asarray(lower))

    def test_numpy_scalars_are_accepted(self) -> None:
        expected = fixed_b_critical_value(0.1, alpha=0.05)
        assert fixed_b_critical_value(np.float64(0.1), alpha=np.float64(0.05)) == expected

    @pytest.mark.parametrize("b", [0.0, -0.1, 1.0 + 1e-9, float("inf"), 10**400])
    def test_b_outside_the_unit_interval_raises(self, b: float) -> None:
        with pytest.raises(ValueError, match=r"b must be in \(0, 1\]"):
            fixed_b_critical_value(b)

    def test_b_nan_raises(self) -> None:
        with pytest.raises(ValueError, match="b must be a number, got nan"):
            fixed_b_critical_value(float("nan"))

    def test_bounds_are_compared_before_rounding(self) -> None:
        """A fraction just above 1 rounds to 1.0 and one just above 0 to 0.0: both refused."""
        with pytest.raises(ValueError, match=r"b must be in \(0, 1\]"):
            fixed_b_critical_value(Fraction(2**60 + 1, 2**60))
        with pytest.raises(ValueError, match="rounds to 0.0"):
            fixed_b_critical_value(Fraction(1, 10**400))
        assert fixed_b_critical_value(Fraction(1, 10)) == fixed_b_critical_value(0.1)

    @pytest.mark.parametrize("point", sorted(_KV_TABLE))
    def test_every_entry_of_the_table(self, point: float) -> None:
        for k, value in enumerate(_KV_TABLE[point], start=1):
            computed = fixed_b_critical_value(0.02 * k, alpha=1 - point, alternative="greater")
            assert computed == pytest.approx(value, abs=1e-12), (point, 0.02 * k)

    @pytest.mark.parametrize("width", [np.float16, np.float32, np.float64])
    def test_levels_in_narrower_floats(self, width: type) -> None:
        for two_sided, one_sided in ((0.20, 0.10), (0.10, 0.05), (0.05, 0.025), (0.02, 0.01)):
            expected = fixed_b_critical_value(0.3, alpha=one_sided, alternative="greater")
            assert fixed_b_critical_value(0.3, alpha=width(two_sided)) == expected
            assert fixed_b_critical_value(0.3, alpha=width(one_sided), alternative="less") == (
                expected
            )
        with pytest.raises(ValueError, match="has no column"):
            fixed_b_critical_value(0.3, alpha=np.float32(0.051))

    @pytest.mark.parametrize("b", [True, "0.1", None])
    def test_b_of_another_type_raises(self, b: object) -> None:
        with pytest.raises(TypeError, match="b must be a real number"):
            fixed_b_critical_value(b)  # type: ignore[arg-type]

    def test_a_level_without_a_column_raises(self) -> None:
        with pytest.raises(ValueError, match="0.20, 0.10, 0.05, 0.02"):
            fixed_b_critical_value(0.1, alpha=0.03)
        with pytest.raises(ValueError, match="0.10, 0.05, 0.025, 0.01"):
            fixed_b_critical_value(0.1, alpha=0.2, alternative="greater")
        with pytest.raises(ValueError, match="has no column"):
            fixed_b_critical_value(0.1, alpha=10**400)
        with pytest.raises(TypeError, match="alpha must be a real number"):
            fixed_b_critical_value(0.1, alpha=True)
        assert fixed_b_critical_value(0.1, alpha=Fraction(1, 20)) == fixed_b_critical_value(0.1)

    @pytest.mark.parametrize("value", [np.timedelta64(1, "ns"), np.bool_(True)])
    def test_a_duration_or_boolean_is_no_number(self, value: object) -> None:
        with pytest.raises(TypeError, match="b must be a real number"):
            fixed_b_critical_value(value)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="alpha must be a real number"):
            fixed_b_critical_value(0.1, alpha=value)  # type: ignore[arg-type]


class TestHACResultFixedB:
    """``HACResult.fixed_b_critical_value`` uses ``b = (bandwidth + 1) / n_samples``."""

    def test_mean_mode(self) -> None:
        e = np.random.default_rng(56).standard_normal(200)
        result = newey_west_se(residuals=e, bandwidth="llsw")
        assert result.bandwidth == 18
        assert result.fixed_b_critical_value() == fixed_b_critical_value(19 / 200)
        assert result.fixed_b_critical_value(
            alpha=0.01, alternative="greater"
        ) == fixed_b_critical_value(19 / 200, alpha=0.01, alternative="greater")

    def test_regression_mode(self) -> None:
        rng = np.random.default_rng(57)
        x = np.column_stack([rng.standard_normal(150), np.ones(150)])
        result = newey_west_covariance(residuals=rng.standard_normal(150), X=x, bandwidth=9)
        assert result.fixed_b_critical_value() == fixed_b_critical_value(10 / 150)

    def test_a_bandwidth_clamped_to_the_sample_gives_b_one(self) -> None:
        result = newey_west_se(
            residuals=np.random.default_rng(58).standard_normal(30), bandwidth=500
        )
        assert result.bandwidth == 29
        assert result.fixed_b_critical_value() == fixed_b_critical_value(1.0)

    @pytest.mark.parametrize("kernel", ["parzen", "quadratic_spectral"])
    def test_other_kernels_raise(self, kernel: str) -> None:
        result = newey_west_se(
            residuals=np.random.default_rng(59).standard_normal(50), kernel=kernel
        )
        with pytest.raises(ValueError, match="Bartlett kernel"):
            result.fixed_b_critical_value()

    def test_prewhitened_result_raises(self) -> None:
        e = np.random.default_rng(60).standard_normal(50)
        with pytest.raises(ValueError, match="prewhitened"):
            newey_west_se(residuals=e, prewhiten=True).fixed_b_critical_value()

    def test_a_bandwidth_beyond_the_sample_names_both(self) -> None:
        result = HACResult(
            se=0.1,
            variance=0.01,
            long_run_variance=0.5,
            covariance=None,
            bandwidth=100,
            kernel="bartlett",
            n_samples=50,
            effective_dof=-50.0,
            prewhitened=False,
            ar_coef=None,
        )
        with pytest.raises(ValueError, match="bandwidth \\+ 1 = 101 exceeds n_samples = 50"):
            result.fixed_b_critical_value()


class TestLLSWRules:
    """The rules of Lazarus, Lewis, Stock and Watson (2018), exactly in integers."""

    def test_truncation_is_the_ceiling_of_1_3_root_n(self) -> None:
        for n in range(1, 20_001):
            s = _llsw_truncation(n)
            assert Fraction(s) ** 2 >= Fraction(169, 100) * n > Fraction(s - 1) ** 2

    def test_cosines_are_the_floor_of_0_4_n_to_two_thirds(self) -> None:
        for n in range(1, 20_001):
            nu = _llsw_cosines(n)
            assert Fraction(nu) ** 3 <= Fraction(8, 125) * n**2 < Fraction(nu + 1) ** 3

    def test_the_papers_sample_size(self) -> None:
        """T = 200: S = ceil(18.38) = 19 and nu = floor(13.68) = 13."""
        assert (_llsw_truncation(200), _llsw_cosines(200)) == (19, 13)

    @pytest.mark.parametrize("n", [2, 3, 4, 10, 200, 1000])
    def test_the_bandwidth_is_the_truncation_less_one(self, n: int) -> None:
        e = np.random.default_rng(n).standard_normal(n)
        expected = min(_llsw_truncation(n) - 1, n - 1)
        assert optimal_bandwidth(e, method="llsw") == expected
        assert newey_west_se(residuals=e, bandwidth="llsw").bandwidth == expected

    def test_long_run_covariance_of_a_matrix(self) -> None:
        scores = np.random.default_rng(61).standard_normal((300, 2))
        expected = long_run_covariance(scores, bandwidth=_llsw_truncation(300) - 1)
        np.testing.assert_array_equal(long_run_covariance(scores, bandwidth="llsw"), expected)

    @pytest.mark.parametrize("kernel", ["parzen", "quadratic_spectral"])
    def test_the_rule_is_for_the_bartlett_kernel(self, kernel: str) -> None:
        e = np.random.default_rng(62).standard_normal(100)
        with pytest.raises(ValueError, match="for the Bartlett kernel"):
            optimal_bandwidth(e, method="llsw", kernel=kernel)
        with pytest.raises(ValueError, match="for the Bartlett kernel"):
            optimal_bandwidth([1.0], method="llsw", kernel=kernel)  # checked for any length
        with pytest.raises(ValueError, match="for the Bartlett kernel"):
            newey_west_se(residuals=e, bandwidth="llsw", kernel=kernel)
        with pytest.raises(ValueError, match="for the Bartlett kernel"):
            long_run_covariance(np.column_stack([e, e**2]), bandwidth="llsw", kernel=kernel)

    def test_the_rule_does_not_apply_with_prewhitening(self) -> None:
        rng = np.random.default_rng(63)
        e = rng.standard_normal(100)
        with pytest.raises(ValueError, match="prewhiten=True"):
            newey_west_se(residuals=e, bandwidth="llsw", prewhiten=True)
        with pytest.raises(ValueError, match="prewhiten=True"):
            newey_west_covariance(
                residuals=e, X=rng.standard_normal((100, 2)), bandwidth="llsw", prewhiten=True
            )


class TestEWC:
    """``ewc_se``: equation (10) of Lazarus et al. (2018), and the t distribution with nu."""

    @staticmethod
    def _cosines(n: int, nu: int) -> np.ndarray:
        t = np.arange(1, n + 1)
        return np.array(
            [np.sqrt(2.0 / n) * np.cos(np.pi * j * (t - 0.5) / n) for j in range(1, nu + 1)]
        )

    def test_mean_mode_is_equation_10(self) -> None:
        e = np.random.default_rng(62).standard_normal(37) * 3 + 5
        result = ewc_se(e, nu=5)
        projections = self._cosines(37, 5) @ (e - e.mean())
        omega = float(np.mean(projections**2))
        assert result.long_run_variance == pytest.approx(omega, rel=1e-12)
        assert result.variance == pytest.approx(omega / 37, rel=1e-12)
        assert result.se == pytest.approx(np.sqrt(omega / 37), rel=1e-12)
        assert (result.nu, result.n_samples, result.covariance) == (5, 37, None)

    def test_regression_mode_is_the_sandwich_of_equation_10(self) -> None:
        rng = np.random.default_rng(63)
        x = np.column_stack([rng.standard_normal(80), rng.standard_normal(80), np.ones(80)])
        y = x @ np.array([0.5, -1.0, 2.0]) + rng.standard_normal(80)
        residuals = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        result = ewc_se(residuals, X=x, nu=7)
        projections = self._cosines(80, 7) @ (residuals.reshape(-1, 1) * x)
        meat = 80 * projections.T @ projections / 7
        bread = np.linalg.inv(x.T @ x)
        expected = bread @ meat @ bread
        assert result.covariance is not None
        np.testing.assert_allclose(result.covariance, expected, rtol=1e-11, atol=0)
        assert result.variance == pytest.approx(expected[0, 0], rel=1e-11)
        assert result.long_run_variance is None

    def test_a_constant_design_is_the_mean_mode(self) -> None:
        y = np.random.default_rng(64).standard_normal(120) + 2.0
        by_mean = ewc_se(y)
        by_regression = ewc_se(y - y.mean(), X=np.ones(120))
        assert by_regression.se == pytest.approx(by_mean.se, rel=1e-12)

    def test_iid_gaussian_t_statistic_is_student_t_with_nu(self) -> None:
        """The cosines are orthonormal and orthogonal to the constant: t ~ t(nu) exactly."""
        rng = np.random.default_rng(65)
        samples = rng.standard_normal((20_000, 30)) * 2.0 + 1.0
        statistics = np.array([(s.mean() - 1.0) / ewc_se(s, nu=4).se for s in samples])
        assert stats.kstest(statistics, stats.t(df=4).cdf).pvalue > 0.01
        # The rate separates nu = 4 from its neighbours: t(4) passes t(5)'s two-sided 5%
        # point 2.571 with probability 0.062, and t(3)'s point 3.182 with 0.034, both
        # outside 0.05 +- 0.0062.
        rate = np.mean(np.abs(statistics) > stats.t.isf(0.025, 4))
        assert abs(rate - 0.05) < 4 * np.sqrt(0.05 * 0.95 / 20_000)

    def test_converges_to_the_ar1_long_run_variance(self) -> None:
        """AR(1) with phi = 0.5 and unit innovations: Omega = 1 / (1 - 0.5)**2 = 4."""
        series = _ar1(np.random.default_rng(66), 0.5, 20_000, 200)
        estimates = np.array([ewc_se(s).long_run_variance for s in series])
        assert ewc_se(series[0]).nu == 294
        # Each estimate has sd 4 * sqrt(2 / 294) = 0.33; the mean of 200, 0.023. The bias
        # of the lowest 294 of 20,000 frequencies is -0.006.
        assert abs(float(estimates.mean()) - 4.0) < 0.12

    def test_shift_invariant(self) -> None:
        y = np.random.default_rng(67).standard_normal(90)
        assert ewc_se(y + 1e3).se == pytest.approx(ewc_se(y).se, rel=1e-9)

    def test_quadratic_in_scale(self) -> None:
        y = np.random.default_rng(68).standard_normal(90)
        assert ewc_se(3.0 * y).variance == pytest.approx(9.0 * ewc_se(y).variance, rel=1e-12)

    def test_llsw_number_of_cosines(self) -> None:
        rng = np.random.default_rng(69)
        assert ewc_se(rng.standard_normal(200)).nu == 13
        assert ewc_se(rng.standard_normal(500)).nu == 25
        assert ewc_se(rng.standard_normal(4)).nu == 1
        assert ewc_se(rng.standard_normal(500), nu=np.int64(40)).nu == 40

    @pytest.mark.parametrize("nu", [0, -1, 50])
    def test_nu_out_of_range_raises(self, nu: int) -> None:
        with pytest.raises(ValueError, match="nu must be between 1 and n - 1 = 49"):
            ewc_se(np.random.default_rng(70).standard_normal(50), nu=nu)

    @pytest.mark.parametrize("nu", [True, 2.0, "LLSW", None])
    def test_nu_of_another_kind_raises(self, nu: object) -> None:
        with pytest.raises(ValueError, match="nu must be 'llsw' or an integer"):
            ewc_se(np.random.default_rng(71).standard_normal(50), nu=nu)  # type: ignore[arg-type]

    def test_a_nearly_collinear_design(self) -> None:
        """
        The sandwich comes from QR, not from inverting X'X (review of #56, C1 and G1).

        X1 = [1 + d z, 1] and X2 = [d z, 1] = X1 M with M = [[1, 0], [-1, 1]] span the same
        space, so V1 = M V2 M'. At cond(X1) = 3.3e7 the QR form agrees with M V2 M' to 1.2e-8
        of its norm, about cond * eps; the first commit's form through X'X agreed to 6.7e-3,
        an error that grows with cond**2. The variance of the sum of X1's coefficients, X2's
        intercept, can be no more exact than the rounding of V1's entries of order 1e12
        allows, and it is not negative.
        """
        z = np.repeat([-1.0, 1.0], 10)
        x1 = np.column_stack([1 + 6e-8 * z, np.ones(20)])
        x2 = np.column_stack([6e-8 * z, np.ones(20)])
        residuals = np.array([1.0, -1.0] * 5 + [2.0, -2.0] * 5)
        v1 = ewc_se(residuals, X=x1).covariance
        v2 = ewc_se(residuals, X=x2).covariance
        assert v1 is not None and v2 is not None
        m = np.array([[1.0, 0.0], [-1.0, 1.0]])
        target = m @ v2 @ m.T
        assert np.linalg.norm(v1 - target, 2) <= 1e-6 * np.linalg.norm(target, 2)
        contrast = np.array([1.0, 1.0]) @ v1 @ np.array([1.0, 1.0])
        assert contrast >= 0
        assert abs(contrast - v2[1, 1]) <= 1e-14 * np.abs(v1).max()
        assert np.linalg.eigvalsh(v1)[0] >= 0

    def test_reparameterization(self) -> None:
        """V(X A) = A^-1 V(X) A^-T: the sandwich follows a change of coordinates."""
        rng = np.random.default_rng(74)
        x = np.column_stack([rng.standard_normal((60, 2)), np.ones(60)])
        y = x @ np.array([1.0, -0.5, 0.2]) + rng.standard_normal(60)
        residuals = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        a = np.array([[2.0, 0.3, 0.0], [0.1, 1.0, 0.0], [1.0, -1.0, 3.0]])
        v = ewc_se(residuals, X=x, nu=9).covariance
        v_a = ewc_se(residuals, X=x @ a, nu=9).covariance
        assert v is not None and v_a is not None
        inverse = np.linalg.inv(a)
        np.testing.assert_allclose(v_a, inverse @ v @ inverse.T, rtol=1e-10, atol=1e-14)

    @pytest.mark.parametrize("scale", [1e-90, 1e90])
    def test_a_joint_rescaling_changes_nothing(self, scale: float) -> None:
        """Residuals and design in other units: the coefficient's SE is the same (C2)."""
        residuals = np.array([1.0, -1.0, 2.0, -2.0])
        expected = ewc_se(residuals, X=np.ones(4), nu=2).se
        rescaled = ewc_se(scale * residuals, X=scale * np.ones(4), nu=2).se
        assert rescaled == pytest.approx(expected, rel=1e-12)
        assert expected > 0

    def test_a_small_series_keeps_its_standard_error(self) -> None:
        """The projections are scaled before squaring: se survives where se**2 underflows."""
        y = np.random.default_rng(75).standard_normal(50)
        small = ewc_se(1e-170 * y)
        assert small.se > 0
        assert small.se == pytest.approx(1e-170 * ewc_se(y).se, rel=1e-12, abs=0)

    def test_overflow_raises_with_its_cause(self) -> None:
        with pytest.raises(ValueError, match="overflows float64"):
            ewc_se(np.array([1e200, -1e200] * 10))
        with pytest.raises(ValueError, match="overflows float64"):
            ewc_se(np.array([1e100, -1e100] * 10), X=1e-100 * np.arange(1.0, 21.0))

    @pytest.mark.parametrize("n", [5, 13, 64, 101])
    @pytest.mark.parametrize("value", [0.1, 1 / 3, 7.7])
    def test_a_constant_series_has_standard_error_zero(self, n: int, value: float) -> None:
        """Not the rounding of its mean (C4): 0.1 thirteen times gave 5.2e-34."""
        result = ewc_se(np.full(n, value), nu=1)
        assert (result.se, result.variance, result.long_run_variance) == (0.0, 0.0, 0.0)

    def test_all_cosines_give_the_sample_variance(self) -> None:
        """With nu = n - 1 the cosines span every direction but the constant."""
        y = np.random.default_rng(76).standard_normal(50) + 3.0
        omega = ewc_se(y, nu=49).long_run_variance
        assert omega == pytest.approx(float(np.var(y, ddof=1)), rel=1e-12)

    def test_fewer_cosines_than_coefficients(self) -> None:
        """The covariance has rank at most nu; the leading variance is still a variance."""
        rng = np.random.default_rng(77)
        x = np.column_stack([rng.standard_normal((40, 3)), np.ones(40)])
        result = ewc_se(rng.standard_normal(40), X=x, nu=2)
        assert result.covariance is not None
        assert np.linalg.matrix_rank(result.covariance) <= 2
        assert np.all(np.diag(result.covariance) >= 0)
        assert result.se > 0

    def test_regression_result_serializes_and_is_read_only(self) -> None:
        rng = np.random.default_rng(78)
        result = ewc_se(rng.standard_normal(30), X=rng.standard_normal((30, 2)), nu=4)
        payload = json.loads(json.dumps(result.to_dict()))
        assert payload["nu"] == 4 and len(payload["covariance"]) == 2
        assert result.covariance is not None
        with pytest.raises(ValueError, match="read-only"):
            result.covariance[0, 0] = 1.0

    def test_llsw_needs_four_observations(self) -> None:
        with pytest.raises(ValueError, match="needs n >= 4"):
            ewc_se([1.0, 2.0, 4.0])
        assert ewc_se([1.0, 2.0, 4.0], nu=1).nu == 1

    def test_invalid_inputs_raise(self) -> None:
        e = np.random.default_rng(72).standard_normal(40)
        with pytest.raises(ValueError, match="at least 2"):
            ewc_se([1.0], nu=1)
        with pytest.raises(ValueError):
            ewc_se(np.append(e, np.nan))
        with pytest.raises(ValueError, match="X rows"):
            ewc_se(e, X=np.ones((39, 1)))
        with pytest.raises(ValueError, match="rank-deficient"):
            ewc_se(e, X=np.column_stack([np.ones(40), np.ones(40)]))
        with pytest.raises(ValueError, match="complex"):
            ewc_se(e, X=np.ones(40) + 1j)
        with pytest.raises(ValueError, match="non-finite"):
            ewc_se(e, X=np.append(np.ones(39), np.inf))
        with pytest.raises(ValueError, match=r"must be \(n, k\)"):
            ewc_se(e, X=np.ones((40, 1, 1)))
        with pytest.raises(ValueError, match="n >= k"):
            ewc_se(e[:3], X=np.eye(3)[:, :3].repeat(1, axis=0)[:3] @ np.ones((3, 4)), nu=1)
        with pytest.raises(ValueError, match="at least one column"):
            ewc_se(e, X=np.empty((40, 0)))


class TestEWCResult:
    """The t critical values and p-values of an EWC test, and the result's contract."""

    def _result(self) -> EWCResult:
        return ewc_se(np.random.default_rng(73).standard_normal(200))

    def test_critical_value_is_a_quantile_of_t_with_nu(self) -> None:
        result = self._result()
        assert result.critical_value() == pytest.approx(stats.t.isf(0.025, 13), rel=1e-14)
        assert result.critical_value(alpha=0.10, alternative="greater") == pytest.approx(
            stats.t.isf(0.10, 13)
        )
        assert result.critical_value(alpha=0.10, alternative="less") == result.critical_value(
            alpha=0.10, alternative="greater"
        )

    def test_p_value_at_the_critical_value_is_alpha(self) -> None:
        result = self._result()
        assert result.p_value(result.critical_value(alpha=0.05)) == pytest.approx(0.05, rel=1e-12)
        statistic = 1.3
        greater = result.p_value(statistic, alternative="greater")
        assert greater + result.p_value(statistic, alternative="less") == pytest.approx(
            1.0, rel=1e-14
        )
        assert result.p_value(-statistic) == pytest.approx(2 * greater, rel=1e-14)
        assert result.p_value(float("inf")) == 0.0

    @pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1, 10**400])
    def test_alpha_outside_the_unit_interval_raises(self, alpha: float) -> None:
        with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
            self._result().critical_value(alpha=alpha)

    @pytest.mark.parametrize("alternative", ["greater", "less"])
    @pytest.mark.parametrize("alpha", [0.5, 0.7])
    def test_one_sided_alpha_is_below_one_half(self, alternative: str, alpha: float) -> None:
        """c > 0 as documented: at alpha >= 0.5 a one-sided quantile is not positive."""
        with pytest.raises(ValueError, match=r"alpha must be in \(0, 0.5\)"):
            self._result().critical_value(alpha=alpha, alternative=alternative)  # type: ignore[arg-type]
        assert self._result().critical_value(alpha=alpha) > 0  # two-sided: the tail is alpha / 2

    def test_an_alpha_too_small_for_a_float_quantile_raises(self) -> None:
        with pytest.raises(ValueError, match="too small"):
            self._result().critical_value(alpha=5e-324)  # its half rounds to zero
        result = ewc_se(np.arange(21.0))  # nu = 3
        try:
            critical = result.critical_value(alpha=1e-300)
        except ValueError as error:  # SciPy's quantile far in the tail may not be finite
            assert "too small" in str(error)
        else:
            assert math.isfinite(critical) and critical > 0

    def test_arguments_of_another_type_raise(self) -> None:
        result = self._result()
        with pytest.raises(TypeError, match="alpha must be a real number"):
            result.critical_value(alpha=True)
        with pytest.raises(TypeError, match="statistic must be a real number"):
            result.p_value("1.0")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="statistic must be a real number"):
            result.p_value(np.timedelta64(2, "s"))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="alpha must be a real number"):
            result.critical_value(alpha=np.timedelta64(1, "ns"))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="statistic must be a number, got nan"):
            result.p_value(float("nan"))
        with pytest.raises(ValueError, match="alpha must be a number, got nan"):
            result.critical_value(alpha=float("nan"))
        assert result.p_value(10**400) == 0.0
        assert result.p_value(Fraction(3, 2)) == result.p_value(1.5)

    def test_post_init_guards(self) -> None:
        kwargs: dict = {
            "se": 0.1,
            "variance": 0.01,
            "long_run_variance": 1.0,
            "covariance": None,
            "nu": 13,
            "n_samples": 100,
        }
        EWCResult(**kwargs)  # valid
        with pytest.raises(ValueError, match="se must be"):
            EWCResult(**{**kwargs, "se": -0.1})
        with pytest.raises(ValueError, match="nu must be between"):
            EWCResult(**{**kwargs, "nu": 100})
        with pytest.raises(ValueError, match="nu must be between"):
            EWCResult(**{**kwargs, "nu": 0})
        with pytest.raises(ValueError, match="exactly one"):
            EWCResult(**{**kwargs, "long_run_variance": None})
        with pytest.raises(ValueError, match="exactly one"):
            EWCResult(**{**kwargs, "covariance": np.eye(2)})
        with pytest.raises(ValueError, match="long_run_variance must be"):
            EWCResult(**{**kwargs, "long_run_variance": float("nan")})
        regression = {**kwargs, "long_run_variance": None}
        with pytest.raises(ValueError, match="square"):
            EWCResult(**{**regression, "covariance": np.ones((2, 3))})
        with pytest.raises(ValueError, match="non-finite"):
            EWCResult(**{**regression, "covariance": np.array([[1.0, np.nan], [np.nan, 1.0]])})
        with pytest.raises(ValueError, match="nonempty"):
            EWCResult(**{**regression, "covariance": np.empty((0, 0))})
        with pytest.raises(ValueError, match="real numbers"):
            EWCResult(**{**regression, "covariance": np.array([[0.01 + 1j]])})
        with pytest.raises(ValueError, match="negative diagonal"):
            EWCResult(**{**regression, "covariance": np.array([[0.01, 0.0], [0.0, -1.0]])})
        with pytest.raises(ValueError, match="must be covariance"):
            EWCResult(**{**regression, "covariance": np.array([[0.02]])})
        for name, value in (("nu", True), ("nu", 1.5), ("n_samples", float("inf"))):
            with pytest.raises(TypeError, match=f"{name} must be an integer"):
                EWCResult(**{**kwargs, name: value})
        result = EWCResult(**{**kwargs, "nu": np.int64(13), "n_samples": np.int32(100)})
        assert type(result.nu) is int and type(result.n_samples) is int

    def test_covariance_is_a_read_only_copy(self) -> None:
        given = np.array([[0.01, 0.0], [0.0, 0.02]])
        result = EWCResult(
            se=0.1, variance=0.01, long_run_variance=None, covariance=given, nu=13, n_samples=100
        )
        given[0, 0] = 5.0
        assert result.covariance is not None
        assert result.covariance[0, 0] == 0.01
        assert not result.covariance.flags.writeable

    def test_frozen(self) -> None:
        with pytest.raises(FrozenInstanceError):
            self._result().nu = 3  # type: ignore[misc]


class TestInputsAreRealNumbers:
    """Every array of the HAC module is checked before conversion (review of #56, C5, C6)."""

    _MASKED = np.ma.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], mask=[1, 0, 0, 0, 0, 0])

    def test_masked_arrays_are_refused(self) -> None:
        """
        The value under a mask was used: in 2.5.0, newey_west_se gave 0.7483 and 173.6087 for
        two arrays that both print as [-- 2.0 3.0 4.0 5.0].
        """
        x = np.column_stack([np.arange(6.0), np.ones(6)])
        calls = [
            lambda: newey_west_se(residuals=self._MASKED),
            lambda: long_run_covariance(self._MASKED),
            lambda: newey_west_covariance(residuals=np.arange(6.0), X=np.ma.array(x)),
            lambda: ewc_se(self._MASKED, nu=2),
            lambda: ewc_se(np.arange(6.0), X=np.ma.array(x), nu=2),
        ]
        for call in calls:
            with pytest.raises(ValueError, match="masked array"):
                call()

    @pytest.mark.parametrize(
        "values",
        [
            np.array(["NaT", "NaT", "2001-01-01", "2001-01-01"], dtype="datetime64[D]"),
            np.array([1, 2, 3, 4], dtype="timedelta64[s]"),
            np.array(["1.0", "2.0", "3.0", "4.0"]),
        ],
        ids=["datetime-with-NaT", "timedelta", "strings"],
    )
    def test_dates_durations_and_strings_are_refused(self, values: np.ndarray) -> None:
        with pytest.raises(ValueError, match="expected real numbers"):
            ewc_se([1.0, -1.0, 2.0, -2.0], X=values, nu=1)
        with pytest.raises(ValueError, match="expected real numbers"):
            newey_west_se(residuals=values)
        with pytest.raises(ValueError, match="expected real numbers"):
            newey_west_covariance(residuals=[1.0, -1.0, 2.0, -2.0], X=values)

    def test_object_arrays(self) -> None:
        reals = np.array([1.0, 2, 3.5, True, 5.0], dtype=object)
        assert newey_west_se(residuals=reals).se == newey_west_se(residuals=reals.astype(float)).se
        with pytest.raises(ValueError, match="complex"):
            ewc_se(np.array([1.0, 2.0, np.complex128(3 + 1j), 4.0], dtype=object), nu=1)
        with pytest.raises(ValueError, match="holds a NoneType"):
            newey_west_se(residuals=np.array([1.0, None, 3.0], dtype=object))

    def test_booleans_are_numbers(self) -> None:
        dummy = np.array([True, False] * 10)
        rng = np.random.default_rng(79)
        result = ewc_se(rng.standard_normal(20), X=np.column_stack([dummy, np.ones(20)]), nu=3)
        assert result.se > 0
