"""Size of the Clark-West test at h > 1 under candidate variances, on the same draws (#175).

Run with PYTHONPATH pointing at the temporalcv source whose ``cw_test`` fills the column
"cw_test"; the other columns are computed here from the adjusted loss differential.

    python cw_size.py SAMPLES_A SAMPLES_B

The outputs beside this script were made with 2,000 samples per cell of design A and 10,000 per
cell of design B, the paper's number.

Designs:
  A. The design of #175: y white noise; the target is the sum of its next h values; the restricted
     forecast is 0; the unrestricted forecast is a rolling regression (window 120) of the target
     on a constant and an AR(1) predictor (0.9) independent of y. h in {1, 4, 8}; P in {100, 400}
     forecasts.
  B. Clark and West (2007), DGP 2 of section 6.1 (pseudo-macro, size: the z coefficients are 0),
     rolling regressions with R = 80, horizon 4, P in {40, 80, 120, 160}, so P - h + 1 = 37, 77,
     117 and 157 forecasts. Their Table 6, panel A.3, reports MSPE-adjusted sizes 0.156, 0.118,
     0.106, 0.105 at nominal 0.10 for the four P.

Variances of the mean of the adjusted differential f (n = number of forecasts):
  cw_test   the function on PYTHONPATH, alternative="less" (the larger model more accurate)
  cw_test clark_west  the same with variance_method="clark_west" (2.6.0 on; "n/a" before)
  NW 1.5h   the paper's section 5: Newey-West with L = floor(1.5h) lags (at most n - 1), weights
            1 - j/(L + 1), divisor n; at h = 1 the sum of squares over n - 1 (section 2, the
            t-statistic of a regression on a constant)
  NW S=1.5h the Bartlett kernel read with Andrews' bandwidth S = 1.5h: weights 1 - j/S, j < S;
            at h = 1 as NW 1.5h
  unit+HLN  dm_test's variance: unit weights to lag h - 1, divisor n (Bartlett 1 - j/h if not
            positive), and the factor of Harvey, Leybourne and Newbold (1997)
  NW+HLN    NW 1.5h with that factor
All: one-sided normal critical values; rejection when the statistic exceeds z(1 - level). A draw
whose statistic is not finite counts as no rejection (``cw_test`` then reports p = 1), and the
number of such draws is printed under each table.
"""

from __future__ import annotations

import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

from temporalcv.statistical_tests import cw_test

LEVELS = (0.10, 0.05)
VARIANTS = ("cw_test", "cw_test clark_west", "NW 1.5h", "NW S=1.5h", "unit+HLN", "NW+HLN")

# A sample: design, h, P, cw_test's (p-value, statistic), the statistics of the variants, and
# the (p-value, statistic) of variance_method="clark_west" (nan where it does not exist)
Row = tuple[str, int, int, tuple[float, float], dict[str, float], tuple[float, float]]


def _has_clark_west() -> bool:
    """Whether the ``cw_test`` on PYTHONPATH accepts ``variance_method="clark_west"``."""
    values = np.tile([1.0, 2.0, 0.5], 12)
    try:
        cw_test(values, values[::-1], values, values[::-1], variance_method="clark_west")
    except (TypeError, ValueError) as error:  # an unknown value, or no such parameter
        if "variance_method" in str(error):
            return False
        raise
    return True


HAS_CLARK_WEST = _has_clark_west()


def _autocov(c: np.ndarray, lags: int) -> np.ndarray:
    """Sums of products of the centred series ``c`` over n, for lags 0 to ``lags``."""
    n = len(c)
    return np.array([c[k:] @ c[: n - k] / n for k in range(lags + 1)])


def _statistic(mean: float, variance_of_mean: float) -> float:
    """``mean / sqrt(variance_of_mean)``, or nan where the variance is not positive."""
    return mean / math.sqrt(variance_of_mean) if variance_of_mean > 0 else math.nan


def _variants(f: np.ndarray, h: int) -> dict[str, float]:
    """One-sided statistics of the variants computed here (large favours the larger model)."""
    n = len(f)
    mean = f.mean()
    c = f - mean
    hln = math.sqrt((n - h) * (n - h + 1)) / n if h > 1 else 1.0
    if h == 1:
        nw = nw_s = c @ c / (n - 1)  # the sum of squares over n - 1
    else:
        lags = min(math.floor(1.5 * h), n - 1)
        g = _autocov(c, lags)
        nw = g[0] + 2 * sum((1 - j / (lags + 1)) * g[j] for j in range(1, lags + 1))
        s = 1.5 * h
        g_s = _autocov(c, min(math.ceil(s) - 1, n - 1))
        nw_s = g_s[0] + 2 * sum((1 - j / s) * g_s[j] for j in range(1, len(g_s)))
    g_u = _autocov(c, h - 1)
    unit = g_u[0] + 2 * g_u[1:].sum()
    if unit <= 0:
        unit = g_u[0] + 2 * sum((1 - j / h) * g_u[j] for j in range(1, h))
    return {
        "NW 1.5h": _statistic(mean, nw / n),
        "NW S=1.5h": _statistic(mean, nw_s / n),
        "unit+HLN": _statistic(mean, unit / n) * hln,
        "NW+HLN": _statistic(mean, nw / n) * hln,
    }


def _cw(actual, f_u, f_r, h):
    """``cw_test``'s (p-value, statistic), default and "clark_west", and the variants."""
    e_u, e_r = actual - f_u, actual - f_r
    f = e_r**2 - (e_u**2 - (f_r - f_u) ** 2)  # positive when the larger model is better
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cw_test(e_u, e_r, f_u, f_r, h=h, alternative="less")
        default = (result.pvalue, result.statistic)
        clark_west = (math.nan, math.nan)
        if HAS_CLARK_WEST:
            result = cw_test(
                e_u, e_r, f_u, f_r, h=h, alternative="less", variance_method="clark_west"
            )
            clark_west = (result.pvalue, result.statistic)
    return default, _variants(f, h), clark_west


def design_a(task):
    """One sample of design A: ``("A", h, P, p, statistics, p_clark_west)``."""
    h, P, seed = task
    R = 120
    rng = np.random.default_rng([h, P, seed])
    T = R + P + 2 * h
    y = rng.standard_normal(T + h)
    x = np.empty(T)
    x[0] = rng.standard_normal() / math.sqrt(1 - 0.81)
    for t in range(1, T):
        x[t] = 0.9 * x[t - 1] + rng.standard_normal()
    target = np.array([y[t + 1 : t + 1 + h].sum() for t in range(T)])
    f_u = np.empty(P)
    actual = np.empty(P)
    for i in range(P):
        t = R + h + i
        lo, hi = t - h - R + 1, t - h + 1
        X = np.column_stack([np.ones(R), x[lo:hi]])
        beta = np.linalg.lstsq(X, target[lo:hi], rcond=None)[0]
        f_u[i] = beta[0] + beta[1] * x[t]
        actual[i] = target[t]
    return ("A", h, P) + _cw(actual, f_u, np.zeros(P), h)


def _dgp2(rng, T):
    """Clark and West (2007), eq. 6.5 under the null: y AR(1) with mean, z AR(4), corr(e, v)."""
    cov = np.array([[10.505, 1.036], [1.036, 0.366]])
    burn = 200
    ev = rng.multivariate_normal(np.zeros(2), cov, size=T + burn)
    y = np.zeros(T + burn)
    z = np.zeros(T + burn)
    y[:4] = 2.237 / (1 - 0.261)
    for t in range(4, T + burn):
        y[t] = 2.237 + 0.261 * y[t - 1] + ev[t, 0]
        z[t] = 0.804 * z[t - 1] - 0.221 * z[t - 2] + 0.226 * z[t - 3] - 0.205 * z[t - 4] + ev[t, 1]
    return y[burn:], z[burn:]


def design_b(task):
    """One sample of design B: ``("B", h, P, p, statistics, p_clark_west)``."""
    h, P, seed = task
    R = 80
    rng = np.random.default_rng([2, h, P, seed])
    T = R + P + 2 * h + 8
    y, z = _dgp2(rng, T)
    # Y[s] = y[s+1] + ... + y[s+h], the target of a forecast made at origin s
    Y = np.array([y[s + 1 : s + 1 + h].sum() if s + h < T else np.nan for s in range(T)])
    X1 = np.column_stack([np.ones(T), y])
    X2 = np.column_stack(
        [
            np.ones(T),
            y,
            z,
            np.r_[np.nan, z[:-1]],
            np.r_[[np.nan] * 2, z[:-2]],
            np.r_[[np.nan] * 3, z[:-3]],
        ]
    )
    n_fc = P - h + 1
    f_r = np.empty(n_fc)
    f_u = np.empty(n_fc)
    actual = np.empty(n_fc)
    first_origin = 3 + h + R  # earliest origin whose R training rows have all z lags
    for i in range(n_fc):
        o = first_origin + i
        rows = slice(o - h - R + 1, o - h + 1)  # targets known at the origin
        b1 = np.linalg.lstsq(X1[rows], Y[rows], rcond=None)[0]
        b2 = np.linalg.lstsq(X2[rows], Y[rows], rcond=None)[0]
        f_r[i] = X1[o] @ b1
        f_u[i] = X2[o] @ b2
        actual[i] = Y[o]
    return ("B", h, P) + _cw(actual, f_u, f_r, h)


def _rate(rows: list[Row], variant: str, level: float, critical: float) -> tuple[float, int]:
    """The rejection rate of one variant at one level, and the number of statistics not finite."""
    if variant.startswith("cw_test"):
        results = [r[3] if variant == "cw_test" else r[5] for r in rows]
        p_values = [p for p, statistic in results if math.isfinite(statistic)]
        rejected = sum(p < level for p in p_values)
        return rejected / len(results), len(results) - len(p_values)
    values = [r[4][variant] for r in rows]
    finite = [v for v in values if math.isfinite(v)]
    rejected = sum(v > critical for v in finite)
    return rejected / len(values), len(values) - len(finite)


def _workers() -> int | None:
    """The cores this process may run on; None, the executor's default, where it cannot tell."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # not Linux, or the affinity cannot be read
        return None


def main() -> None:
    """Print the rejection rates of each design, and the draws whose statistic is not finite."""
    reps_a, reps_b = int(sys.argv[1]), int(sys.argv[2])
    tasks_a = [(h, P, s) for h in (1, 4, 8) for P in (100, 400) for s in range(reps_a)]
    tasks_b = [(4, P, s) for P in (40, 80, 120, 160) for s in range(reps_b)]
    with ProcessPoolExecutor(max_workers=_workers()) as pool:
        out = list(pool.map(design_a, tasks_a, chunksize=20))
        out += list(pool.map(design_b, tasks_b, chunksize=20))
    z = {lv: stats.norm.ppf(1 - lv) for lv in LEVELS}
    header = " | ".join(f"{v} {int(lv * 100)}%" for v in VARIANTS for lv in LEVELS)
    ran = [v for v in VARIANTS if HAS_CLARK_WEST or v != "cw_test clark_west"]
    for name, reps in (("A", reps_a), ("B", reps_b)):
        print(f"design {name}, {reps} samples per cell; one-sided rejection rates")
        print(f"h | P | {header}")
        cells = sorted({(r[1], r[2]) for r in out if r[0] == name})
        not_finite = dict.fromkeys(VARIANTS, 0)
        for h, P in cells:
            rows = [r for r in out if r[0] == name and r[1] == h and r[2] == P]
            vals = []
            for v in VARIANTS:
                if v == "cw_test clark_west" and not HAS_CLARK_WEST:
                    vals += ["n/a"] * len(LEVELS)
                    continue
                rates = [_rate(rows, v, lv, z[lv]) for lv in LEVELS]
                vals += [f"{rate:.3f}" for rate, _ in rates]
                not_finite[v] += rates[0][1]  # the same draws at every level
            print(f"{h} | {P} | " + " | ".join(vals))
        counts = [f"{v} {k}" for v, k in not_finite.items() if v in ran]
        print("draws not finite: " + ", ".join(counts))
        print()


if __name__ == "__main__":
    main()
