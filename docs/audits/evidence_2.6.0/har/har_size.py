"""
#56: the size of a test of a mean on persistent data, by standard error and critical value.

The design of the Known issues row of #56: a two-sided z-test at a nominal 5% of the mean of a
stationary Gaussian AR(1) series with coefficient rho, whose mean is zero. 10,000 series per
cell (the standard error of a rate near 0.05 is 0.0022), seed 56. Four tests:

    A  newey_west_se(y)                       N(0, 1)   the default, floor(n**(1/3)) lags
    B  newey_west_se(y, bandwidth="llsw")     N(0, 1)   the larger bandwidth alone
    C  newey_west_se(y, bandwidth="llsw")     fixed-b   HACResult.fixed_b_critical_value()
    D  ewc_se(y)                              t(nu)     EWCResult.critical_value()

C and D are the two recommendations of Lazarus, Lewis, Stock and Watson (2018), who designed
their rules for persistence up to rho = 0.7. Release 2.5.0 has only A.

The first line of the output is the start of the SHA-256 of the hac.py imported.

Run from this folder: python har_size.py
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

import temporalcv.hac as hac
from temporalcv.hac import ewc_se, newey_west_se

DRAWS = 10_000
SIZES = (100, 500, 1000)
RHOS = (0.0, 0.6, 0.9)
NORMAL = 1.959963984540054


def ar1(rng: np.random.Generator, rho: float, n: int) -> np.ndarray:
    """(DRAWS, n) stationary Gaussian AR(1) series with unit innovations."""
    shocks = rng.standard_normal((DRAWS, n))
    first = shocks[:, :1] / math.sqrt(1.0 - rho**2)
    rest, _ = lfilter([1.0], [1.0, -rho], shocks[:, 1:], axis=1, zi=rho * first)
    return np.concatenate([first, rest], axis=1)


def main() -> None:
    digest = hashlib.sha256(Path(hac.__file__).read_bytes()).hexdigest()[:16]
    print(f"hac.py sha256 {digest}")
    print(f"{DRAWS:,} series per cell; seed 56; nominal 0.05, standard error 0.0022\n")
    rng = np.random.default_rng(56)
    for n in SIZES:
        probe_nw = newey_west_se(np.arange(n, dtype=float), bandwidth="llsw")
        probe_ewc = ewc_se(np.arange(n, dtype=float))
        print(
            f"n = {n}: default bandwidth {newey_west_se(np.arange(n, dtype=float)).bandwidth}; "
            f"llsw bandwidth {probe_nw.bandwidth} (b = {(probe_nw.bandwidth + 1) / n:.3f}, "
            f"fixed-b critical value {probe_nw.fixed_b_critical_value():.3f}); "
            f"EWC nu {probe_ewc.nu} (t critical value {probe_ewc.critical_value():.3f})"
        )
    print(
        f"\n{'rho':>4} {'n':>5}   {'A default':>10} {'B llsw, z':>10} {'C fixed-b':>10} {'D EWC':>10}"
    )
    for rho in RHOS:
        for n in SIZES:
            series = ar1(rng, rho, n)
            rejected = np.zeros(4)
            for y in series:
                mean = float(y.mean())
                default = newey_west_se(y)
                rejected[0] += abs(mean / default.se) > NORMAL
                llsw = newey_west_se(y, bandwidth="llsw")
                rejected[1] += abs(mean / llsw.se) > NORMAL
                rejected[2] += abs(mean / llsw.se) > llsw.fixed_b_critical_value()
                ewc = ewc_se(y)
                rejected[3] += abs(mean / ewc.se) > ewc.critical_value()
            rates = rejected / DRAWS
            print(f"{rho:>4} {n:>5}   " + " ".join(f"{rate:>10.4f}" for rate in rates))


if __name__ == "__main__":
    main()
