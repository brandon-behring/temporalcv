"""The three-class Pesaran-Timmermann test: published values, and size under independence (#125).

Run with PYTHONPATH pointing at the temporalcv source whose ``pt_test`` is measured:

    python pt_three_class.py DRAWS

The outputs beside this script were made with 20,000 draws per cell.

Part 1, the paper (Pesaran and Timmermann 1992):
  Table 1, the INSEE survey (n = 1628, three classes): Table 2 prints s_n**2 = 285.6 and a
  chi-square of 410.7. Pearson's chi-square of the printed table is computed here too: it misses
  410.7 by about as much as section 2's statistic misses 285.6.
  The CBI example (n = 95, two classes): the paper prints 5.44.

Part 2, size: the actual and predicted classes are drawn independently, with the same shares, so
the null hypothesis holds. One-sided test at 5% (rejection when the p-value is below 0.05). A
draw whose statistic is undefined (p-value 1, with a warning) counts as no rejection; their share
is printed as "undefined".
"""

from __future__ import annotations

import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

from temporalcv.statistical_tests import pt_test

CLASSES = (1.0, 0.0, -1.0)  # up, flat, down with a threshold of 0.5
INSEE = [[122, 149, 39], [87, 503, 153], [37, 203, 335]]
CBI = [[51, 2], [20, 22]]
DESIGNS = {
    "balanced": (1 / 3, 1 / 3, 1 / 3),
    "flat-heavy": (0.2, 0.6, 0.2),
    "skewed": (0.6, 0.3, 0.1),
}
SIZES = (30, 50, 100, 300, 1000)


def _arrays(table: list[list[int]], classes: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Actual and predicted values with the given table of counts (rows actual)."""
    actual: list[float] = []
    predicted: list[float] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            actual += [classes[i]] * count
            predicted += [classes[j]] * count
    return np.array(actual), np.array(predicted)


def _paper() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        three = pt_test(*_arrays(INSEE, CLASSES), move_threshold=0.5)
        two = pt_test(*_arrays(CBI, (1.0, -1.0)))
    chi_square = stats.chi2_contingency(np.array(INSEE), correction=False)[0]
    print("Part 1: the paper")
    print(
        f"  Table 1, three classes: s_n = {three.statistic:.4f}, s_n**2 = {three.statistic**2:.4f}"
    )
    print("    (Table 2: s_n**2 = 285.6)")
    print(f"  Table 1, Pearson's chi-square: {chi_square:.4f} (Table 2: 410.7)")
    print(f"  CBI, two classes: s_n = {two.statistic:.4f} (the paper: 5.44)")


def _cell(job: tuple[str, int, int, int]) -> tuple[str, int, float, float]:
    name, n, draws, seed = job
    rng = np.random.default_rng(seed)
    shares = DESIGNS[name]
    rejected = undefined = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(draws):
            actual = rng.choice(CLASSES, n, p=shares)
            predicted = rng.choice(CLASSES, n, p=shares)
            result = pt_test(actual, predicted, move_threshold=0.5)
            undefined += math.isnan(result.statistic)
            rejected += result.pvalue < 0.05
    return name, n, rejected / draws, undefined / draws


def _workers() -> int:
    """The cores this process may use, at most one per cell."""
    return min(len(os.sched_getaffinity(0)), len(DESIGNS) * len(SIZES))


def main() -> None:
    draws = int(sys.argv[1])
    _paper()
    jobs = [
        (name, n, draws, 20261223 + 1000 * k + n) for k, name in enumerate(DESIGNS) for n in SIZES
    ]
    with ProcessPoolExecutor(_workers()) as pool:
        results = list(pool.map(_cell, jobs))
    print(f"\nPart 2: size at 5%, {draws} draws per cell")
    print("  design          n    size   undefined")
    for name, n, size, undefined in results:
        print(f"  {name:12s} {n:5d}   {size:.4f}   {undefined:.4f}")


if __name__ == "__main__":
    main()
