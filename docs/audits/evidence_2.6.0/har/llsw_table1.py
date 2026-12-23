"""
#56: rows 1 to 3 of Table 1 of Lazarus, Lewis, Stock and Watson (2018), with this library.

Their design: y_t = beta_0 + beta_1 x_t + u_t with T = 200, where x_t and u_t are independent
Gaussian AR(1) series with coefficient sqrt(rho) each, so that z_t = x_t u_t has the
autocovariances of an AR(1) with coefficient rho. The regression has an intercept; the test is
of beta_1 at a nominal 5%, two-sided, with the unrestricted estimator (z from the OLS residuals),
50,000 replications. The published rejection rates, at rho = 0.3, 0.5, 0.7:

    1  NW, S = 0.75 T^(1/3), N(0, 1)            0.088  0.114  0.180
    2  NW, S = 1.3 T^(1/2), fixed-b             0.067  0.079  0.108
    3  EWC, nu = 0.4 T^(2/3), t with nu d.o.f.  0.062  0.071  0.097

Here, with the same number of replications, seed 56 and stationary starts:

    1a newey_west_covariance(u_hat, X, bandwidth=4), 1.96: S = ceil(0.75 * 200**(1/3)) = 5,
       the rule as the paper states it (lag j weighted 1 - j/S)
    1b newey_west_covariance(u_hat, X, bandwidth="auto"), 1.96: this library's default,
       floor(200**(1/3)) = 5, which is S = 6
    2  newey_west_covariance(u_hat, X, bandwidth="llsw") (bandwidth 18, S = 19),
       HACResult.fixed_b_critical_value() (b = 19/200)
    3  ewc_se(u_hat, X) (nu = 13), EWCResult.critical_value()

Rows 2 and 3 are the methods of #56. Row 1 is the paper's baseline; it is printed at both
bandwidths because a trial run of 20,000 replications matched it at S = 6 and not at S = 5.

X has the regressor first, so the standard error returned is that of beta_1. A rate's
standard error is sqrt(r (1 - r) / 50,000), about 0.0011 to 0.0017 here; the column z is the
difference from the published rate over the two standard errors combined.

The first line of the output is the start of the SHA-256 of the hac.py imported.

Run from this folder: python llsw_table1.py
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

import temporalcv.hac as hac
from temporalcv.hac import ewc_se, newey_west_covariance

T = 200
DRAWS = 50_000
RHOS = (0.3, 0.5, 0.7)
PUBLISHED = {
    "1a NW bandwidth 4, N(0,1)": (0.088, 0.114, 0.180),
    "1b NW bandwidth 5, N(0,1)": (0.088, 0.114, 0.180),
    "2 NW 1.3T^(1/2), fixed-b": (0.067, 0.079, 0.108),
    "3 EWC 0.4T^(2/3), t_nu": (0.062, 0.071, 0.097),
}


def ar1(rng: np.random.Generator, phi: float) -> np.ndarray:
    """A stationary Gaussian AR(1) of length T with unit innovations."""
    shocks = rng.standard_normal(T)
    values = np.empty(T)
    values[0] = shocks[0] / math.sqrt(1.0 - phi**2)
    for t in range(1, T):
        values[t] = phi * values[t - 1] + shocks[t]
    return values


def rejections(rng: np.random.Generator, rho: float) -> tuple[list[float], dict[str, float]]:
    """Rejection rates of the three tests at one rho, and the parameters they used."""
    phi = math.sqrt(rho)
    rejected = np.zeros(4)
    used: dict[str, float] = {}
    for _ in range(DRAWS):
        x = ar1(rng, phi)
        u = ar1(rng, phi)
        design = np.column_stack([x, np.ones(T)])
        coefficients, *_ = np.linalg.lstsq(design, u, rcond=None)
        residuals = u - design @ coefficients
        slope = coefficients[0]

        textbook = newey_west_covariance(residuals, design, bandwidth=4)
        rejected[0] += abs(slope / textbook.se) > 1.959963984540054
        default = newey_west_covariance(residuals, design, bandwidth="auto")
        rejected[1] += abs(slope / default.se) > 1.959963984540054

        fixed_b = newey_west_covariance(residuals, design, bandwidth="llsw")
        critical = fixed_b.fixed_b_critical_value()
        rejected[2] += abs(slope / fixed_b.se) > critical

        ewc = ewc_se(residuals, design)
        rejected[3] += abs(slope / ewc.se) > ewc.critical_value()
        used = {
            "default bandwidth": default.bandwidth,
            "NW bandwidth": fixed_b.bandwidth,
            "fixed-b critical value": critical,
            "EWC nu": ewc.nu,
            "t critical value": ewc.critical_value(),
        }
    return list(rejected / DRAWS), used


def main() -> None:
    digest = hashlib.sha256(Path(hac.__file__).read_bytes()).hexdigest()[:16]
    print(f"hac.py sha256 {digest}")
    print(f"T = {T}, {DRAWS:,} replications per rho; seed 56")
    rng = np.random.default_rng(56)
    rates = {}
    for rho in RHOS:
        rates[rho], used = rejections(rng, rho)
    print(
        "  ".join(
            f"{key} {value:.4f}" if isinstance(value, float) else f"{key} {value}"
            for key, value in used.items()
        )
    )
    print(f"\n{'test':<28}" + "".join(f"{f'rho = {rho}: here  paper     z':>32}" for rho in RHOS))
    for row, (name, published) in enumerate(PUBLISHED.items()):
        cells = []
        for rho, paper in zip(RHOS, published):
            here = rates[rho][row]
            se = math.sqrt(here * (1 - here) / DRAWS + paper * (1 - paper) / DRAWS)
            cells.append(f"{here:8.4f} {paper:6.3f} {(here - paper) / se:+6.2f}")
        print(f"{name:<28}" + "".join(f"{cell:>32}" for cell in cells))


if __name__ == "__main__":
    main()
