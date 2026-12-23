"""
#56: Kiefer and Vogelsang's Table I, reproduced with this library's Bartlett estimator.

hac.py copies Table I of Kiefer and Vogelsang (2005): right-tail critical values of the
t-statistic of a mean with the Bartlett kernel and the bandwidth M = bT, for b = 0.02, 0.04,
..., 1.0. This script draws the statistic as they did, from T = 1,000 i.i.d. N(0, 1) values, and
computes the long-run variance as newey_west_se does with bandwidth M - 1 (lag j weighted
1 - j/M). Calling newey_west_se 100,000 times at 100 bandwidths would take hours, so the
autocovariances of each sample come from one FFT; the first 200 samples also go through
newey_west_se at every b, and the largest relative difference is printed.

For each b and each of the table's points p, the script prints the quantile of t at p, taken
from |t| by symmetry (the quantile of |t| at 2p - 1), the value fixed_b_critical_value returns,
and their difference in standard errors. The standard error of the simulated quantile comes
from the order statistics (the binomial interval of 95%, divided by 2 x 1.96); that of Kiefer
and Vogelsang's 50,000 draws is derived from it, since both depend on the same density. At b = 1 the table's values are analytical
(Abadir and Paruolo 2002), so there the difference is divided by the simulation's error alone.

1. The grid b = 0.02, ..., 1.0: the table itself.
2. The midpoints b = 0.01, 0.03, ..., 0.99: the linear interpolation, including the segment
   from b = 0, where the limit is the standard normal, to b = 0.02.

The first line of the output is the start of the SHA-256 of the hac.py imported.

Run from this folder: python fixed_b_table.py
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from scipy import stats

import temporalcv.hac as hac
from temporalcv.hac import fixed_b_critical_value, newey_west_se

T = 1000
DRAWS = 100_000
CHUNK = 5_000
KV_DRAWS = 50_000
POINTS = (0.90, 0.95, 0.975, 0.99)
GRID = [20 * k for k in range(1, 51)]  # M = bT for b = 0.02, ..., 1.0
MIDPOINTS = [10 * (2 * k - 1) for k in range(1, 51)]  # b = 0.01, 0.03, ..., 0.99
CHECKED = 200


def bartlett_weights(bandwidths: list[int]) -> np.ndarray:
    """(T, len(bandwidths)): gamma_0 counted once, gamma_j twice with weight 1 - j/M."""
    lags = np.arange(T, dtype=float).reshape(-1, 1)
    m = np.asarray(bandwidths, dtype=float).reshape(1, -1)
    weights = np.where(lags < m, 2.0 * (1.0 - lags / m), 0.0)
    weights[0, :] = 1.0
    return weights


def autocovariances(samples: np.ndarray) -> np.ndarray:
    """gamma_j = (1/T) sum_t d_t d_{t-j}, j = 0..T-1, of each demeaned row."""
    d = samples - samples.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(d, n=2 * T, axis=1)
    return np.fft.irfft(np.abs(spectrum) ** 2, n=2 * T, axis=1)[:, :T] / T


def statistics(rng: np.random.Generator, bandwidths: list[int]) -> np.ndarray:
    """|t| = sqrt(T) |mean| / sqrt(Omega(M)), (DRAWS, len(bandwidths))."""
    weights = bartlett_weights(bandwidths)
    out = np.empty((DRAWS, len(bandwidths)))
    largest_gap = 0.0
    for start in range(0, DRAWS, CHUNK):
        samples = rng.standard_normal((CHUNK, T))
        omega = autocovariances(samples) @ weights
        out[start : start + CHUNK] = np.abs(
            math.sqrt(T) * samples.mean(axis=1, keepdims=True) / np.sqrt(omega)
        )
        if start == 0:
            for i in range(CHECKED):
                for k, m in enumerate(bandwidths):
                    reference = newey_west_se(samples[i], bandwidth=m - 1).long_run_variance
                    assert reference is not None
                    largest_gap = max(largest_gap, abs(omega[i, k] / reference - 1.0))
    print(
        f"  FFT against newey_west_se: largest relative difference {largest_gap:.1e} "
        f"({CHECKED} samples x {len(bandwidths)} bandwidths)"
    )
    return out


def quantile_with_se(values: np.ndarray, level: float) -> tuple[float, float]:
    """The quantile of values at level, and its standard error from the binomial interval."""
    ordered = np.sort(values)
    n = ordered.size
    half_width = 1.96 * math.sqrt(n * level * (1 - level))
    low = max(0, math.floor(n * level - half_width) - 1)
    high = min(n - 1, math.ceil(n * level + half_width) - 1)
    se = (ordered[high] - ordered[low]) / (2 * 1.96)
    return float(np.quantile(ordered, level)), float(se)


def compare(title: str, bandwidths: list[int], rng: np.random.Generator) -> None:
    print(f"\n{title}")
    draws = statistics(rng, bandwidths)
    z_values = []
    table_errors: dict[float, list[float]] = {p: [] for p in POINTS}
    print(f"  {'b':>5} " + " ".join(f"{f'{p:.3f}: sim  hac.py   z':>27}" for p in POINTS))
    for k, m in enumerate(bandwidths):
        b = m / T
        cells = []
        for p in POINTS:
            q = 2 * p - 1
            simulated, se = quantile_with_se(draws[:, k], q)
            density_abs = math.sqrt(q * (1 - q) / DRAWS) / se
            se_kv = 0.0 if m == T else math.sqrt(p * (1 - p) / KV_DRAWS) / (density_abs / 2)
            if m != T:
                table_errors[p].append(se_kv)
            value = fixed_b_critical_value(b, alpha=1 - p, alternative="greater")
            z = (simulated - value) / math.hypot(se, se_kv)
            z_values.append(z)
            cells.append(f"{simulated:7.3f} {value:7.3f} {z:+6.2f}")
        print(f"  {b:5.2f}   " + "   ".join(cells))
    z = np.asarray(z_values)
    print(
        f"  {z.size} cells: mean z {z.mean():+.2f}, largest |z| {np.abs(z).max():.2f}, "
        f"|z| > 2 in {int(np.sum(np.abs(z) > 2))}, |z| > 3 in {int(np.sum(np.abs(z) > 3))}"
    )
    for p, errors in table_errors.items():
        print(
            f"  standard error of the table's simulated values at {p}: "
            f"{errors[0]:.4f} at the smallest b, {max(errors):.4f} at most"
        )


def main() -> None:
    digest = hashlib.sha256(Path(hac.__file__).read_bytes()).hexdigest()[:16]
    print(f"hac.py sha256 {digest}")
    print(f"T = {T}, {DRAWS:,} draws of |t| per b; seed 56")
    print(f"normal 0.975 point {stats.norm.ppf(0.975):.3f}")
    rng = np.random.default_rng(56)
    compare("1. The grid b = 0.02, ..., 1.0", GRID, rng)
    compare("2. The midpoints b = 0.01, ..., 0.99 (linear interpolation)", MIDPOINTS, rng)


if __name__ == "__main__":
    main()
