"""
Theoretical Bounds Validation for Time Series Forecasts.

Provides theoretical minimum error bounds for AR(p) processes.
A model that beats these bounds is likely suffering from data leakage.

Knowledge Tiers
---------------
[T1] AR(1) 1-step MSE = σ² (innovation variance is irreducible)
[T1] AR(1) h-step MSE = σ² · Σ(φ^(2i) for i=0..h-1) = σ² · (1 - φ^(2h)) / (1 - φ²)
[T1] AR(1) 1-step MAE = σ · √(2/π) ≈ 0.798σ (half-normal mean)
[T1] AR(2) theory: Hamilton (1994), stationary if roots outside unit circle
[T3] Tolerance factor 1.5 allows for finite-sample variation (empirical choice)

Theory
------
For an AR(1) process: y_t = φ·y_{t-1} + ε_t where ε_t ~ N(0, σ²)

The optimal h-step ahead forecast E[y_{t+h} | y_t, y_{t-1}, ...] = φ^h · y_t

The h-step ahead forecast error is:
  e_{t+h} = y_{t+h} - E[y_{t+h} | y_t] = Σ(φ^i · ε_{t+h-i} for i=0..h-1)

Since ε terms are independent:
  Var(e_{t+h}) = σ² · Σ(φ^(2i) for i=0..h-1) = σ² · (1 - φ^(2h)) / (1 - φ²)

For h=1: MSE = σ² (just the innovation variance)
For h→∞: MSE → σ² / (1 - φ²) = Var(y) (unconditional variance)

References
----------
[T1] Hamilton, J.D. (1994). Time Series Analysis. Princeton University Press.
     Chapter 4: Linear Stationary Time Series Models.
[T1] Box, G.E.P. & Jenkins, G.M. (1970). Time Series Analysis.
"""

from __future__ import annotations

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import renamed_keywords
from temporalcv._validation import require_finite, require_not_nan
from temporalcv.gates import GateResult, GateStatus
from temporalcv.simulators import simulate_ar


def _stationary_burn_in(max_root_modulus: float) -> int:
    """Persistence-aware burn-in for the synthetic-series helpers.

    After ``b`` zero-init steps, a stationary AR recursion with dominant
    characteristic-root modulus ``r`` has reached ``1 - r**(2b)`` of its
    stationary variance; solve ``r**(2b) <= 1e-6``. Capped at 100_000 steps
    (the cap leaves a visible deficit only for ``r > ~0.99993``, far beyond
    any realistic use of these helpers).
    """
    r = max_root_modulus
    if r <= 0.01:
        return 100
    needed = int(np.ceil(np.log(1e-6) / (2.0 * np.log(r))))
    return min(100_000, max(100, needed))


@renamed_keywords(h="horizon")
@keyword_only_after(0)
def theoretical_ar1_mse_bound(
    phi: float,
    sigma_sq: float,
    horizon: int = 1,
) -> float:
    """
    Compute theoretical minimum MSE for AR(1) process at horizon h.

    For AR(1): y_t = φ·y_{t-1} + ε_t, ε_t ~ N(0, σ²)
    The h-step ahead MSE = σ² · (1 - φ^(2h)) / (1 - φ²)

    Parameters
    ----------
    phi : float
        AR(1) coefficient. Must satisfy |φ| < 1 for stationarity.
    sigma_sq : float
        Innovation variance σ².
    horizon : int, default=1
        Forecast horizon.

    Returns
    -------
    float
        Theoretical minimum MSE for h-step ahead forecast.

    Raises
    ------
    ValueError
        If |phi| >= 1 (non-stationary) or sigma_sq <= 0 or horizon < 1.

    Knowledge Tier: [T1] Standard time series theory (Hamilton 1994).

    Examples
    --------
    >>> # White noise (phi=0): y_t = e_t, so the optimal h-step forecast is 0
    >>> # and MSE = sigma_sq for EVERY horizon (error accumulation needs phi != 0)
    >>> theoretical_ar1_mse_bound(phi=0.0, sigma_sq=1.0, horizon=1)
    1.0
    >>> theoretical_ar1_mse_bound(phi=0.0, sigma_sq=1.0, horizon=10)
    1.0

    >>> # High persistence (phi=0.9): MSE grows with horizon toward the
    >>> # unconditional variance sigma_sq / (1 - phi**2) = 5.263...
    >>> theoretical_ar1_mse_bound(phi=0.9, sigma_sq=1.0, horizon=1)
    1.0
    >>> theoretical_ar1_mse_bound(phi=0.9, sigma_sq=1.0, horizon=5)  # doctest: +ELLIPSIS
    3.428...
    """
    # Validation
    if abs(phi) >= 1.0:
        raise ValueError(f"phi must satisfy |phi| < 1 for stationarity, got {phi}")
    if sigma_sq <= 0:
        raise ValueError(f"sigma_sq must be positive, got {sigma_sq}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    # MSE = σ² · Σ(φ^(2i) for i=0..h-1) = σ² · (1 - φ^(2h)) / (1 - φ²)
    # (handles phi=0 exactly: white noise has MSE = σ² at every horizon —
    # a former phi==0 special case wrongly returned σ²·h, the RANDOM-WALK
    # formula; fixed 2026-06-09, found by independent review)
    phi_sq = phi**2
    mse = sigma_sq * (1.0 - phi_sq**horizon) / (1.0 - phi_sq)
    return float(mse)


@renamed_keywords(h="horizon")
@keyword_only_after(0)
def theoretical_ar1_mae_bound(
    sigma: float,
    phi: float = 0.0,
    horizon: int = 1,
) -> float:
    """
    Compute theoretical minimum MAE for AR(1) process at horizon h.

    For Gaussian innovations, MAE = √(2/π) · RMSE ≈ 0.798 · RMSE.

    Parameters
    ----------
    sigma : float
        Innovation standard deviation σ (not variance).
    phi : float, default=0.0
        AR(1) coefficient. Must satisfy |φ| < 1.
    horizon : int, default=1
        Forecast horizon.

    Returns
    -------
    float
        Theoretical minimum MAE for h-step ahead forecast.

    Knowledge Tier: [T1] For N(0, σ²), E[|X|] = σ·√(2/π) (half-normal mean).

    Examples
    --------
    >>> # For horizon=1, MAE = sigma * sqrt(2/pi)
    >>> import numpy as np
    >>> theoretical_ar1_mae_bound(sigma=1.0, phi=0.0, horizon=1)  # doctest: +ELLIPSIS
    0.797...
    """
    mse = theoretical_ar1_mse_bound(phi=phi, sigma_sq=sigma**2, horizon=horizon)
    rmse = np.sqrt(mse)
    # E[|X|] = σ·√(2/π) for X ~ N(0, σ²)
    mae = rmse * np.sqrt(2.0 / np.pi)
    return float(mae)


@renamed_keywords(h="horizon")
@keyword_only_after(0)
def theoretical_ar2_mse_bound(
    phi1: float,
    phi2: float,
    sigma_sq: float,
    horizon: int = 1,
) -> float:
    """
    Compute theoretical minimum MSE for AR(2) process at horizon h.

    For AR(2): y_t = φ₁·y_{t-1} + φ₂·y_{t-2} + ε_t

    Parameters
    ----------
    phi1 : float
        First AR coefficient.
    phi2 : float
        Second AR coefficient.
    sigma_sq : float
        Innovation variance σ².
    horizon : int, default=1
        Forecast horizon.

    Returns
    -------
    float
        Theoretical minimum MSE for h-step ahead forecast.

    Raises
    ------
    ValueError
        If process is non-stationary or inputs invalid.

    Notes
    -----
    Stationarity conditions for AR(2):
    - φ₁ + φ₂ < 1
    - φ₂ - φ₁ < 1
    - |φ₂| < 1

    Knowledge Tier: [T1] AR(2) MSE computation (Hamilton 1994, Ch. 4).
    """
    if sigma_sq <= 0:
        raise ValueError(f"sigma_sq must be positive, got {sigma_sq}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    # Check stationarity conditions
    if phi1 + phi2 >= 1 or phi2 - phi1 >= 1 or abs(phi2) >= 1:
        raise ValueError(
            f"AR(2) coefficients violate stationarity: "
            f"φ₁={phi1}, φ₂={phi2}. "
            f"Need: φ₁+φ₂<1, φ₂-φ₁<1, |φ₂|<1"
        )

    # Compute MSE via recursion for ψ weights
    # y_t = Σ(ψⱼ·ε_{t-j}) where ψ₀=1, ψ₁=φ₁, ψⱼ=φ₁ψⱼ₋₁+φ₂ψⱼ₋₂
    # MSE(h) = σ² · Σ(ψⱼ² for j=0..h-1)

    psi = np.zeros(horizon)
    psi[0] = 1.0
    if horizon > 1:
        psi[1] = phi1
    for j in range(2, horizon):
        psi[j] = phi1 * psi[j - 1] + phi2 * psi[j - 2]

    mse = sigma_sq * np.sum(psi**2)
    return float(mse)


@renamed_keywords(h="horizon")
@keyword_only_after(0)
def check_against_ar1_bounds(
    model_mse: float,
    phi: float,
    sigma_sq: float,
    horizon: int = 1,
    tolerance: float = 1.5,
    metric_name: str = "MSE",
    warn_tolerance: float = 1.25,
) -> GateResult:
    """
    Check if model MSE beats theoretical AR(1) minimum.

    If model_mse < theoretical_mse / tolerance, this indicates
    the model is "impossibly good" — likely due to data leakage.
    A model whose MSE equals the minimum is the best possible one and passes.

    Parameters
    ----------
    model_mse : float
        Observed model MSE.
    phi : float
        Estimated AR(1) coefficient.
    sigma_sq : float
        Estimated innovation variance.
    horizon : int, default=1
        Forecast horizon.
    tolerance : float, default=1.5
        Factor to account for finite-sample variation.
        HALT if model_mse < theoretical_mse / tolerance.
    metric_name : str, default="MSE"
        Name for the metric in messages.
    warn_tolerance : float, default=1.25
        WARN if model_mse < theoretical_mse / warn_tolerance, and not HALT.
        With the defaults: HALT below 66.7% of the minimum, WARN from there to
        80%, PASS from 80% up.

    Returns
    -------
    GateResult
        HALT if model beats bounds (leakage likely)
        WARN if model is below the bounds by less than that
        PASS if model is within expected range

    Knowledge Tier: [T3] The factors 1.5 and 1.25 are empirical heuristics.

    Notes
    -----
    The ratio of a measured MSE to the minimum varies with the number of
    forecasts it averages. For the exact one-step conditional mean and Gaussian
    noise its standard deviation is about ``sqrt(2 / n)``: 0.10 for 200
    forecasts, 0.20 for 50. The thresholds do not know ``n``. Simulated with
    the exact conditional mean of an AR(1) with coefficient 0.9 (2,000 runs):

    - 200 forecasts, true parameters: WARN in 1.7% of runs, HALT in 0.1%.
    - 200 forecasts, parameters estimated on 500 rows: WARN 3.1%, HALT 0.0%.
    - 100 forecasts, parameters estimated on 500 rows: WARN 7.6%, HALT 0.9%.
    - 50 forecasts, parameters estimated on 500 rows: WARN 12.4%, HALT 3.4%.

    So with 50 forecasts the exact conditional mean is halted in about one run
    in 30: a HALT on a short test set is weak evidence of leakage.

    .. versionchanged:: 2.5.0
       WARN means below the minimum by a margin. Through 2.4.1 it meant below
       1.2 times the minimum, so the exact conditional mean, whose ratio is
       about 1, drew a WARN in 97.0% of the runs of 200 forecasts with the true
       parameters and in 94.3% with estimated ones. ``warn_tolerance`` is new.

    Examples
    --------
    >>> # Model with MSE = 0.5 vs theoretical minimum of 1.0
    >>> result = check_against_ar1_bounds(model_mse=0.5, phi=0.9, sigma_sq=1.0)
    >>> result.status.value
    'HALT'

    >>> # Model with MSE = 1.2 vs theoretical minimum of 1.0
    >>> result = check_against_ar1_bounds(model_mse=1.2, phi=0.9, sigma_sq=1.0)
    >>> result.status.value
    'PASS'

    >>> # The best possible model: MSE equal to the minimum
    >>> check_against_ar1_bounds(model_mse=1.0, phi=0.9, sigma_sq=1.0).status.value
    'PASS'
    """
    require_finite(model_mse=model_mse, phi=phi, sigma_sq=sigma_sq)
    require_not_nan(tolerance=tolerance, warn_tolerance=warn_tolerance)
    if not warn_tolerance > 0:
        raise ValueError(f"warn_tolerance must be > 0, got {warn_tolerance}")

    try:
        theoretical_mse = theoretical_ar1_mse_bound(phi=phi, sigma_sq=sigma_sq, horizon=horizon)
    except ValueError as e:
        return GateResult(
            name="ar1_theoretical_bounds",
            status=GateStatus.SKIP,
            message=f"Cannot compute bounds: {e}",
            recommendation="Verify AR(1) coefficient and variance estimates",
        )

    ratio = model_mse / theoretical_mse
    threshold = 1.0 / tolerance  # e.g., 0.667 for tolerance=1.5
    warn_threshold = 1.0 / warn_tolerance  # e.g., 0.8 for warn_tolerance=1.25

    # HALT: Beating theoretical bounds (impossible without leakage)
    if ratio < threshold:
        return GateResult(
            name="ar1_theoretical_bounds",
            status=GateStatus.HALT,
            message=(
                f"Model {metric_name} ({model_mse:.4f}) is {ratio:.1%} of theoretical "
                f"minimum ({theoretical_mse:.4f}). This is below the {threshold:.1%} "
                f"threshold, indicating likely data leakage."
            ),
            metric_value=ratio,
            threshold=threshold,
            details={
                "model_mse": model_mse,
                "theoretical_mse": theoretical_mse,
                "phi": phi,
                "sigma_sq": sigma_sq,
                "horizon": horizon,
                "ratio": ratio,
            },
            recommendation=(
                "Investigate for lookahead bias: "
                "1) Check feature computation for future leakage "
                "2) Verify train/test split respects temporal order "
                "3) Examine threshold/parameter computations"
            ),
        )

    # WARN: below the theoretical minimum, by less than the HALT margin
    if ratio < warn_threshold:
        return GateResult(
            name="ar1_theoretical_bounds",
            status=GateStatus.WARN,
            message=(
                f"Model {metric_name} ({model_mse:.4f}) is only {ratio:.1%} of "
                f"theoretical minimum ({theoretical_mse:.4f}), below the "
                f"{warn_threshold:.1%} warning threshold. Verify no subtle leakage."
            ),
            metric_value=ratio,
            threshold=threshold,
            details={
                "model_mse": model_mse,
                "theoretical_mse": theoretical_mse,
                "phi": phi,
                "sigma_sq": sigma_sq,
                "horizon": horizon,
                "ratio": ratio,
            },
            recommendation="Verify feature engineering does not use future information",
        )

    # PASS: Model is within expected range
    return GateResult(
        name="ar1_theoretical_bounds",
        status=GateStatus.PASS,
        message=(
            f"Model {metric_name} ({model_mse:.4f}) is {ratio:.1%} of theoretical "
            f"minimum ({theoretical_mse:.4f}). Within expected range."
        ),
        metric_value=ratio,
        threshold=threshold,
        details={
            "model_mse": model_mse,
            "theoretical_mse": theoretical_mse,
            "phi": phi,
            "sigma_sq": sigma_sq,
            "horizon": horizon,
            "ratio": ratio,
        },
    )


@renamed_keywords(random_state="rng")
@keyword_only_after(0)
def generate_ar1_series(
    phi: float,
    sigma: float,
    n: int,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """
    Generate a synthetic AR(1) time series.

    y_t = φ·y_{t-1} + ε_t, where ε_t ~ N(0, σ²)

    Parameters
    ----------
    phi : float
        AR(1) coefficient. Must satisfy |φ| < 1 for stationarity.
    sigma : float
        Innovation standard deviation.
    n : int
        Number of observations to generate.
    rng : numpy.random.Generator, int or None, optional
        Seed of the innovations: an int gives the same series at every call, a Generator
        is drawn from and advances, and None draws a new series.

    Returns
    -------
    np.ndarray
        Generated AR(1) series of length n.

    Raises
    ------
    ValueError
        If |phi| >= 1 or n < 1 or sigma <= 0.

    Knowledge Tier: [T1] Standard AR(1) generation.

    Examples
    --------
    >>> series = generate_ar1_series(phi=0.9, sigma=1.0, n=100, rng=42)
    >>> len(series)
    100
    """
    if abs(phi) >= 1.0:
        raise ValueError(f"phi must satisfy |phi| < 1 for stationarity, got {phi}")
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    # Delegates to the canonical simulator (one AR implementation for these
    # synthetic-series helpers; gates.gate_synthetic_ar1 and
    # benchmarks.create_synthetic_dataset still carry local AR(1) recursions —
    # consolidating those is future work). v2.0 note: the seed-exact stream
    # changed (burn-in init replaced exact stationary init); the
    # persistence-aware burn-in below keeps the draws statistically
    # indistinguishable from stationary even as |phi| -> 1.
    burn_in = _stationary_burn_in(abs(phi))
    return np.asarray(simulate_ar([phi], n=n, sigma=sigma, burn_in=burn_in, rng=rng)[0])


@renamed_keywords(random_state="rng")
@keyword_only_after(0)
def generate_ar2_series(
    phi1: float,
    phi2: float,
    sigma: float,
    n: int,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """
    Generate a synthetic AR(2) time series.

    y_t = φ₁·y_{t-1} + φ₂·y_{t-2} + ε_t, where ε_t ~ N(0, σ²)

    Parameters
    ----------
    phi1 : float
        First AR coefficient.
    phi2 : float
        Second AR coefficient.
    sigma : float
        Innovation standard deviation.
    n : int
        Number of observations to generate.
    rng : numpy.random.Generator, int or None, optional
        Seed of the innovations: an int gives the same series at every call, a Generator
        is drawn from and advances, and None draws a new series.

    Returns
    -------
    np.ndarray
        Generated AR(2) series of length n.

    Raises
    ------
    ValueError
        If stationarity conditions violated, sigma <= 0, or n < 2.

    Knowledge Tier: [T1] Standard AR(2) generation.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    if n < 2:
        raise ValueError(f"n must be >= 2 for AR(2), got {n}")

    # Check stationarity conditions
    if phi1 + phi2 >= 1 or phi2 - phi1 >= 1 or abs(phi2) >= 1:
        raise ValueError(
            f"AR(2) coefficients violate stationarity: "
            f"φ₁={phi1}, φ₂={phi2}. "
            f"Need: φ₁+φ₂<1, φ₂-φ₁<1, |φ₂|<1"
        )

    # Delegates to the canonical simulator (see generate_ar1_series for the
    # delegation/consolidation note). The old AR(2) init used an incorrect
    # gamma_0 formula, so this delegation also FIXED the initial-condition
    # scale; persistence-aware burn-in keeps draws statistically
    # indistinguishable from stationary.
    dominant_root = float(np.max(np.abs(np.roots([1.0, -phi1, -phi2]))))
    burn_in = _stationary_burn_in(dominant_root)
    return np.asarray(simulate_ar([phi1, phi2], n=n, sigma=sigma, burn_in=burn_in, rng=rng)[0])


# Type-only export for public API
__all__ = [
    "theoretical_ar1_mse_bound",
    "theoretical_ar1_mae_bound",
    "theoretical_ar2_mse_bound",
    "check_against_ar1_bounds",
    "generate_ar1_series",
    "generate_ar2_series",
]
