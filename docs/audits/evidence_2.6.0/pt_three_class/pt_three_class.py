"""The three-class Pesaran-Timmermann test: published values, and size under independence (#125).

Run with PYTHONPATH pointing at the temporalcv source whose ``pt_test`` is measured:

    python pt_three_class.py DRAWS

The outputs beside this script were made with 20,000 draws per cell.

Part 1, the paper (Pesaran and Timmermann 1992):
  Table 1, the INSEE survey (n = 1628, three classes): Table 2 prints s_n**2 = 285.6 and a
  chi-square of 410.7. The paper took the variance at the observed shares
  (variance_method="observed"); the default takes it under independence. Both are printed.
  Pearson's chi-square of the printed table is computed here too: it misses 410.7 by about
  as much as section 2's statistic at the observed shares misses 285.6.
  The CBI example (n = 95, two classes): the paper prints 5.44.

Part 2, size of the three-class test: the actual and predicted classes are drawn independently,
so the null hypothesis holds; in the first four designs with the same shares, in the last three
with different ones. One-sided test at 5% (rejection when the p-value is below 0.05), with the
default variance (under independence) and, where the source has it, variance_method="observed"
(at the observed shares, the paper's Table 2). Draws whose variance is zero warn and return nan
(p-value 1) or an infinite statistic (p-value 0 or 1); their shares are printed beside each
size. Where the design has no flat values, the two-class test (section 1) is run on the same
draws too.

Part 3, size of the two-class test with zero predictions (#196): the actual signs are +1 or -1
with equal shares, and each prediction is zero with the given probability, otherwise +1 or -1
with equal shares, independently. n = 200. The three-class test with move_threshold=0 is run on
the same draws.

Only the warnings of a zero variance are silenced; any other warning stops the run, and every
p-value is checked to lie in [0, 1].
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
# The shares of up, flat and down in the actual and in the predicted values. The first three
# keep their place, and so their seeds, from the first version of this script.
DESIGNS = {
    "balanced": ((1 / 3, 1 / 3, 1 / 3),) * 2,
    "flat-heavy": ((0.2, 0.6, 0.2),) * 2,
    "skewed": ((0.6, 0.3, 0.1),) * 2,
    "very skewed": ((0.85, 0.10, 0.05),) * 2,
    "unequal": ((1 / 3, 1 / 3, 1 / 3), (0.2, 0.6, 0.2)),
    "opposed": ((0.7, 0.2, 0.1), (0.1, 0.2, 0.7)),
    "opposed, no flat": ((0.8, 0.0, 0.2), (0.2, 0.0, 0.8)),
}
SIZES = (30, 50, 100, 300, 1000)
ZERO_SHARES = (0.0, 0.05, 0.10, 0.30)
ZERO_N = 200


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
    insee = _arrays(INSEE, CLASSES)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        three = pt_test(*insee, move_threshold=0.5)
        two = pt_test(*_arrays(CBI, (1.0, -1.0)))
        if HAS_OBSERVED:
            observed = pt_test(*insee, move_threshold=0.5, variance_method="observed")
    chi_square = stats.chi2_contingency(np.array(INSEE), correction=False)[0]
    print("Part 1: the paper")
    print(
        f"  Table 1, three classes, default: s_n = {three.statistic:.4f}, "
        f"s_n**2 = {three.statistic**2:.4f}"
    )
    if HAS_OBSERVED:
        print(
            f'  Table 1, three classes, variance_method="observed": s_n = '
            f"{observed.statistic:.4f}, s_n**2 = {observed.statistic**2:.4f}"
        )
    print("    (Table 2: s_n**2 = 285.6)")
    print(f"  Table 1, Pearson's chi-square: {chi_square:.4f} (Table 2: 410.7)")
    print(f"  CBI, two classes: s_n = {two.statistic:.4f} (the paper: 5.44)")


def _checked(result) -> tuple[bool, bool, bool]:
    """Whether the test rejects at 5%, and whether its statistic is nan, or infinite."""
    if not 0.0 <= result.pvalue <= 1.0:
        raise AssertionError(f"p-value outside [0, 1]: {result!r}")
    return result.pvalue < 0.05, math.isnan(result.statistic), math.isinf(result.statistic)


def _tally(results: list[tuple[bool, bool, bool]]) -> tuple[float, float, float]:
    """The shares of draws that reject, that are nan and that are infinite."""
    draws = len(results)
    return tuple(sum(r[k] for r in results) / draws for k in range(3))  # type: ignore[return-value]


def _has_observed() -> bool:
    """Whether the ``pt_test`` on PYTHONPATH accepts ``variance_method="observed"``."""
    values = np.tile([1.0, 0.0, -1.0], 10)
    try:
        pt_test(values, values[::-1], move_threshold=0.5, variance_method="observed")
    except TypeError as error:  # no such parameter
        if "variance_method" in str(error):
            return False
        raise
    return True


HAS_OBSERVED = _has_observed()


def _size_cell(
    job: tuple[str, int, int, int],
) -> tuple[str, int, tuple, tuple | None, tuple | None]:
    """Part 2: one design at one n."""
    name, n, draws, seed = job
    rng = np.random.default_rng(seed)
    shares_actual, shares_predicted = DESIGNS[name]
    two_classes = shares_actual[1] == 0.0 and shares_predicted[1] == 0.0
    default: list[tuple[bool, bool, bool]] = []
    observed: list[tuple[bool, bool, bool]] = []
    two: list[tuple[bool, bool, bool]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="PT test variance is", category=UserWarning)
        for _ in range(draws):
            actual = rng.choice(CLASSES, n, p=shares_actual)
            predicted = rng.choice(CLASSES, n, p=shares_predicted)
            default.append(_checked(pt_test(actual, predicted, move_threshold=0.5)))
            if HAS_OBSERVED:
                observed.append(
                    _checked(
                        pt_test(actual, predicted, move_threshold=0.5, variance_method="observed")
                    )
                )
            if two_classes:
                two.append(_checked(pt_test(actual, predicted)))
    return (
        name,
        n,
        _tally(default),
        _tally(observed) if HAS_OBSERVED else None,
        _tally(two) if two_classes else None,
    )


def _zero_cell(job: tuple[float, int, int]) -> tuple[float, tuple, tuple]:
    """Part 3: one share of zero predictions."""
    zero, draws, seed = job
    rng = np.random.default_rng(seed)
    two: list[tuple[bool, bool, bool]] = []
    three: list[tuple[bool, bool, bool]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="PT test variance is", category=UserWarning)
        for _ in range(draws):
            actual = rng.choice([1.0, -1.0], ZERO_N)
            predicted = rng.choice(CLASSES, ZERO_N, p=((1 - zero) / 2, zero, (1 - zero) / 2))
            two.append(_checked(pt_test(actual, predicted)))
            three.append(_checked(pt_test(actual, predicted, move_threshold=0.0)))
    return zero, _tally(two), _tally(three)


def _workers(cells: int) -> int | None:
    """The cores this process may use, at most one per cell; None, the default, if unknown."""
    try:
        return min(len(os.sched_getaffinity(0)), cells)
    except (AttributeError, OSError):  # not Linux, or the affinity cannot be read
        return None


def _draws() -> int:
    """The number of draws per cell, from the command line."""
    if len(sys.argv) != 2 or not sys.argv[1].isdigit() or int(sys.argv[1]) < 1:
        raise SystemExit("usage: python pt_three_class.py DRAWS (a whole number, at least 1)")
    return int(sys.argv[1])


def main() -> None:
    draws = _draws()
    _paper()
    size_jobs = [
        (name, n, draws, 20261223 + 1000 * k + n) for k, name in enumerate(DESIGNS) for n in SIZES
    ]
    zero_jobs = [(zero, draws, 20261224 + k) for k, zero in enumerate(ZERO_SHARES)]
    with ProcessPoolExecutor(_workers(len(size_jobs) + len(zero_jobs))) as pool:
        sizes = list(pool.map(_size_cell, size_jobs))
        zeros = list(pool.map(_zero_cell, zero_jobs))
    print(f"\nPart 2: size at 5%, three classes, {draws} draws per cell")
    print("  design              n | default: size  nan    inf   | observed: size  nan    inf")
    print("    | two classes: size  nan")

    def shown(tally: tuple | None) -> str:
        return "  n/a" if tally is None else "  ".join(f"{x:.4f}" for x in tally)

    for name, n, default, observed, two in sizes:
        other = "" if two is None else f" | {two[0]:.4f}  {two[1]:.4f}"
        print(f"  {name:16s} {n:5d} | {shown(default)} | {shown(observed)}{other}")
    print(f"\nPart 3: size at 5% with zero predictions, n = {ZERO_N}, {draws} draws per cell")
    print("  zero predictions   two classes   three classes, move_threshold=0")
    for zero, two, three in zeros:
        print(f"  {zero:16.2f}   {two[0]:.4f}        {three[0]:.4f}")


if __name__ == "__main__":
    main()
