"""The Pesaran-Timmermann test: published values, size under independence, coarse tables (#125, #196).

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
  Then the tables the documentation names, each with both variances and the exact conditional
  p-value: the probability, over the permutations of the predicted classes with the counts of
  each class held fixed, of at least as many correct forecasts. It is computed here by
  enumerating every table with those counts.

Part 2, size of the three-class test: the actual and predicted classes are drawn independently,
so the null hypothesis holds; in the designs named by one set of shares both series have them,
in the others the shares differ. One-sided test at 5% (rejection when the p-value is below
0.05), with the default variance (under independence) and, where the source has it,
variance_method="observed" (at the observed shares, the paper's Table 2). Draws whose variance is
zero warn and return a nan statistic, with a p-value of 1 where a class never changes, and in
this source of nan at the observed shares where both series change class; the shares of nan and
of infinite statistics are printed beside each size. A nan p-value is not a rejection. Where the design has no flat values, the two-class test (section 1)
is run on the same draws too.

Part 3, size of the two-class test with zero predictions (#196): the actual signs are +1 or -1
with equal shares, and each prediction is zero with the given probability, otherwise +1 or -1
with equal shares, independently. n = 200. The three-class test with move_threshold=0 is run on
the same draws.

Part 4, coarse tables: Part 2's draws, split by the standard deviation of the number of correct
forecasts over the permutations of the predicted classes, the counts of each class held fixed.
Where the two series use two classes between them that number moves in steps of 2, else of 1;
below one step it takes few values, and the source of 2.6.0 warns there. For each test: the
share of draws below one step, the size among them and the size among the others.

Every result is checked: a p-value in [0, 1], nan with a p-value of 1 (or of nan, where both
series change class), inf with 0 and -inf with 1. Every warning must be one of those pt_test
gives (a zero variance, a coarse table, periods left out); any other stops the run. Where the
source warns of coarse tables, its warning must agree with the standard deviation and the step
computed here.
"""

from __future__ import annotations

import inspect
import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import stats

from temporalcv.statistical_tests import pt_test

CLASSES = (1.0, 0.0, -1.0)  # up, flat, down with a threshold of 0.5
INSEE = [[122, 149, 39], [87, 503, 153], [37, 203, 335]]
CBI = [[51, 2], [20, 22]]
# Tables the documentation names (rows actual, columns predicted; up, flat, down).
NAMED = {
    "sparse": [[24, 3, 1], [1, 0, 0], [0, 0, 1]],
    "sparse margins": [[5, 0, 0], [88, 5, 1], [1, 0, 0]],
    "all right, equal classes": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
    "one wrong": [[10, 0, 0], [0, 10, 0], [0, 1, 9]],
    "partial match": [[20, 0, 0], [0, 0, 5], [0, 5, 0]],
    "one off the partial match": [[19, 1, 0], [0, 0, 5], [0, 5, 0]],
}
# The shares of up, flat and down in the actual and in the predicted values. The designs keep
# their place, and so their seeds, from the earlier versions of this script; new ones go last.
DESIGNS = {
    "balanced": ((1 / 3, 1 / 3, 1 / 3),) * 2,
    "flat-heavy": ((0.2, 0.6, 0.2),) * 2,
    "skewed": ((0.6, 0.3, 0.1),) * 2,
    "very skewed": ((0.85, 0.10, 0.05),) * 2,
    "unequal": ((1 / 3, 1 / 3, 1 / 3), (0.2, 0.6, 0.2)),
    "opposed": ((0.7, 0.2, 0.1), (0.1, 0.2, 0.7)),
    "opposed, no flat": ((0.8, 0.0, 0.2), (0.2, 0.0, 0.8)),
    "80/20, no flat": ((0.8, 0.0, 0.2),) * 2,
    "90/10, no flat": ((0.9, 0.0, 0.1),) * 2,
}
SIZES = (30, 50, 100, 300, 1000)
ZERO_SHARES = (0.0, 0.05, 0.10, 0.30)
ZERO_N = 200
COARSE_SD = 1.0  # steps of the number of correct forecasts
# The warnings pt_test gives, by the start of their message, in 2.5.0 and in this source.
ZERO_VARIANCE = ("PT test variance is zero:", "PT test variance is non-positive")
COARSE = "PT test p-value is coarse:"
LEFT_OUT = "PT test left out"
KNOWN = (*ZERO_VARIANCE, COARSE, LEFT_OUT)
SIZE_SEED = 20261223
ZERO_SEED = 20261224


class Result(Protocol):
    @property
    def statistic(self) -> float: ...

    @property
    def pvalue(self) -> float: ...


@dataclass
class Tally:
    """Running counts for one test in one cell."""

    draws: int = 0
    rejected: int = 0
    nan: int = 0
    inf: int = 0
    coarse: int = 0
    coarse_rejected: int = 0
    left_out: int = 0

    def add(
        self, result: Result, kinds: list[str], spread: tuple[float, int], has_coarse: bool
    ) -> None:
        """Count one draw; ``spread`` is the standard deviation of D and its step."""
        rejected, is_nan, is_inf = _checked(result)
        sd, step = spread
        coarse = 0.0 < sd < COARSE_SD * step
        # The source warns of a coarse table where the statistic is finite, and after a zero
        # variance at the observed shares where both series change class (a p-value of nan).
        expected = coarse and (math.isfinite(result.statistic) or math.isnan(result.pvalue))
        if has_coarse and (COARSE in kinds) != expected:
            raise AssertionError(f"coarse warning {COARSE in kinds}, sd {sd}: {result!r}")
        self.draws += 1
        self.rejected += rejected
        self.nan += is_nan
        self.inf += is_inf
        self.coarse += coarse
        self.coarse_rejected += rejected and coarse
        self.left_out += LEFT_OUT in kinds

    def size(self) -> str:
        """The size, and the shares of nan and of infinite statistics."""
        shares = (self.rejected, self.nan, self.inf)
        return "  ".join(f"{count / self.draws:.4f}" for count in shares)

    def split(self) -> str:
        """The share of coarse draws, and the size among them and among the others."""
        other = self.draws - self.coarse
        among = f"{self.coarse_rejected / self.coarse:.4f}" if self.coarse else "  -   "
        rest = f"{(self.rejected - self.coarse_rejected) / other:.4f}" if other else "  -   "
        return f"{self.coarse / self.draws:.4f}  {among}  {rest}"


NOT_RUN = "n/a".center(22)


def _arrays(table: list[list[int]], classes: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Actual and predicted values with the given table of counts (rows actual)."""
    actual: list[float] = []
    predicted: list[float] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            actual += [classes[i]] * count
            predicted += [classes[j]] * count
    return np.array(actual), np.array(predicted)


def _checked(result: Result) -> tuple[bool, bool, bool]:
    """Whether the test rejects at 5%, and whether its statistic is nan, or infinite.

    The statistic and the p-value must agree: nan with 1 or nan, inf with 0, -inf with 1.
    """
    statistic, pvalue = result.statistic, result.pvalue
    if math.isnan(statistic):
        consistent = pvalue == 1.0 or math.isnan(pvalue)
    elif statistic == math.inf:
        consistent = pvalue == 0.0
    elif statistic == -math.inf:
        consistent = pvalue == 1.0
    else:
        consistent = 0.0 <= pvalue <= 1.0
    if not consistent:
        raise AssertionError(f"statistic and p-value disagree: {result!r}")
    return pvalue < 0.05, math.isnan(statistic), math.isinf(statistic)


def _run(*args: np.ndarray, **options: object) -> tuple[Result, list[str]]:
    """Run pt_test, and name the warnings it gave; any warning not in KNOWN stops the run."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result: Result = pt_test(*args, **options)  # type: ignore[arg-type]
    kinds = []
    for warning in caught:
        message = str(warning.message)
        kind = next((k for k in KNOWN if message.startswith(k)), None)
        if kind is None or warning.category is not UserWarning:
            raise AssertionError(f"unexpected {warning.category.__name__}: {message}")
        kinds.append(kind)
    return result, kinds


def _spread(rows: list[int], columns: list[int]) -> tuple[float, int]:
    """The standard deviation of the number of correct forecasts over the permutations, and
    its step: 2 where the two series use two classes between them, else 1."""
    used = sum(1 for r, c in zip(rows, columns) if r > 0 or c > 0)
    return _sd(rows, columns), 2 if used <= 2 else 1


def _sd(rows: list[int], columns: list[int]) -> float:
    """The standard deviation of the number of correct forecasts over the permutations."""
    n = sum(rows)
    if n < 2:
        return 0.0
    products = [r * c for r, c in zip(rows, columns)]
    total = sum(products)
    numerator = (
        sum(p * (n - r) * (n - c) for p, r, c in zip(products, rows, columns))
        + total**2
        - sum(p * p for p in products)
    )
    return math.sqrt(numerator / (n * n * (n - 1)))


def _margins(actual: np.ndarray, predicted: np.ndarray, two: bool) -> tuple[list[int], list[int]]:
    """The counts of each class; with two classes, of the signs where neither value is zero."""
    if two:
        kept = (actual != 0.0) & (predicted != 0.0)
        actual, predicted = actual[kept], predicted[kept]
        labels: tuple[float, ...] = (1.0, -1.0)
        actual, predicted = np.sign(actual), np.sign(predicted)
    else:
        labels = CLASSES
    rows = [int(np.count_nonzero(actual == label)) for label in labels]
    columns = [int(np.count_nonzero(predicted == label)) for label in labels]
    return rows, columns


def _exact(table: list[list[int]]) -> float:
    """P(at least the observed number of correct forecasts) over the permutations, enumerated.

    Every 3-by-3 table with the observed row and column totals is visited; its probability is
    prod(r_i!) prod(c_j!) / (N! prod(n_ij!)).
    """
    rows = [sum(row) for row in table]
    columns = [sum(column) for column in zip(*table)]
    n = sum(rows)
    observed = sum(table[i][i] for i in range(3))
    log_constant = (
        sum(math.lgamma(r + 1) for r in rows)
        + sum(math.lgamma(c + 1) for c in columns)
        - math.lgamma(n + 1)
    )
    tail = 0.0
    total = 0.0
    r0, r1, _ = rows
    c0, c1, c2 = columns
    for n00 in range(min(r0, c0) + 1):
        for n01 in range(min(r0 - n00, c1) + 1):
            n02 = r0 - n00 - n01
            if n02 > c2:
                continue
            for n10 in range(min(r1, c0 - n00) + 1):
                for n11 in range(min(r1 - n10, c1 - n01) + 1):
                    n12 = r1 - n10 - n11
                    n20, n21, n22 = c0 - n00 - n10, c1 - n01 - n11, c2 - n02 - n12
                    if min(n12, n20, n21, n22) < 0:
                        continue
                    cells = (n00, n01, n02, n10, n11, n12, n20, n21, n22)
                    probability = math.exp(log_constant - sum(math.lgamma(k + 1) for k in cells))
                    total += probability
                    if n00 + n11 + n22 >= observed:
                        tail += probability
    if abs(total - 1.0) > 1e-9:
        raise AssertionError(f"the enumeration of {table} sums to {total}")
    return tail


def _paper(has_observed: bool) -> None:
    def checked(*args: np.ndarray, **options: object) -> Result:
        result, kinds = _run(*args, **options)
        _checked(result)
        if kinds:
            raise AssertionError(f"a published table warned: {kinds}")
        return result

    insee = _arrays(INSEE, CLASSES)
    three = checked(*insee, move_threshold=0.5)
    two = checked(*_arrays(CBI, (1.0, -1.0)))
    chi_square = stats.chi2_contingency(np.array(INSEE), correction=False)[0]
    print("Part 1: the paper")
    print(
        f"  Table 1, three classes, default: s_n = {three.statistic:.4f}, "
        f"s_n**2 = {three.statistic**2:.4f}"
    )
    if has_observed:
        observed = checked(*insee, move_threshold=0.5, variance_method="observed")
        print(
            f'  Table 1, three classes, variance_method="observed": s_n = '
            f"{observed.statistic:.4f}, s_n**2 = {observed.statistic**2:.4f}"
        )
    print("    (Table 2: s_n**2 = 285.6)")
    print(f"  Table 1, Pearson's chi-square: {chi_square:.4f} (Table 2: 410.7)")
    print(f"  CBI, two classes: s_n = {two.statistic:.4f} (the paper: 5.44)")
    print("\n  Tables the documentation names (rows actual; up, flat, down):")
    print(
        f"  {'table':26s} {'default: s_n   p':>22s} {'observed: s_n   p':>24s}   exact p   warned"
    )
    for name, table in NAMED.items():
        values = _arrays(table, CLASSES)
        default, kinds = _run(*values, move_threshold=0.5)
        _checked(default)
        shown = f"{default.statistic:9.4f} {default.pvalue:10.3g}"
        if has_observed:
            observed, more = _run(*values, move_threshold=0.5, variance_method="observed")
            _checked(observed)
            kinds += more
            shown += f"  {observed.statistic:9.4f} {observed.pvalue:10.3g}"
        else:
            shown += f"  {NOT_RUN}"
        warned = ", ".join(sorted({k.split(":")[0].removeprefix("PT test ") for k in kinds}))
        print(f"  {name:26s} {shown}  {_exact(table):9.3g}   {warned or '-'}")
        print(f"    {table}")


def _size_cell(job: tuple[str, int, int, int, bool, bool]) -> tuple[str, int, dict[str, Tally]]:
    """Parts 2 and 4: one design at one n."""
    name, n, draws, seed, has_observed, has_coarse = job
    rng = np.random.default_rng(seed)
    shares_actual, shares_predicted = DESIGNS[name]
    two_classes = shares_actual[1] == 0.0 and shares_predicted[1] == 0.0
    tallies = {"default": Tally(), "observed": Tally(), "two": Tally()}
    for _ in range(draws):
        actual = rng.choice(CLASSES, n, p=shares_actual)
        predicted = rng.choice(CLASSES, n, p=shares_predicted)
        spread = _spread(*_margins(actual, predicted, two=False))
        result, kinds = _run(actual, predicted, move_threshold=0.5)
        tallies["default"].add(result, kinds, spread, has_coarse)
        if has_observed:
            result, kinds = _run(actual, predicted, move_threshold=0.5, variance_method="observed")
            tallies["observed"].add(result, kinds, spread, has_coarse)
        if two_classes:
            result, kinds = _run(actual, predicted)
            tallies["two"].add(
                result, kinds, _spread(*_margins(actual, predicted, two=True)), has_coarse
            )
    return name, n, tallies


def _zero_cell(job: tuple[float, int, int, bool]) -> tuple[float, Tally, Tally]:
    """Part 3: one share of zero predictions."""
    zero, draws, seed, has_coarse = job
    rng = np.random.default_rng(seed)
    two, three = Tally(), Tally()
    for _ in range(draws):
        actual = rng.choice([1.0, -1.0], ZERO_N)
        predicted = rng.choice(CLASSES, ZERO_N, p=((1 - zero) / 2, zero, (1 - zero) / 2))
        result, kinds = _run(actual, predicted)
        two.add(result, kinds, _spread(*_margins(actual, predicted, two=True)), has_coarse)
        result, kinds = _run(actual, predicted, move_threshold=0.0)
        three.add(result, kinds, _spread(*_margins(actual, predicted, two=False)), has_coarse)
    return zero, two, three


def _workers(cells: int) -> int:
    """The cores this process may use, at most one per cell, and at least one."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # not Linux, or the affinity cannot be read
        cores = os.cpu_count() or 1
    return max(1, min(cores, cells))


def _draws() -> int:
    """The number of draws per cell, from the command line."""
    usage = "usage: python pt_three_class.py DRAWS (a whole number, at least 1)"
    if len(sys.argv) != 2:
        raise SystemExit(usage)
    try:
        draws = int(sys.argv[1])
    except ValueError:
        raise SystemExit(usage) from None
    if draws < 1:
        raise SystemExit(usage)
    return draws


def main() -> None:
    draws = _draws()
    has_observed = "variance_method" in inspect.signature(pt_test).parameters
    sparse = _arrays(NAMED["sparse"], CLASSES)
    has_coarse = COARSE in _run(*sparse, move_threshold=0.5)[1]
    _paper(has_observed)
    size_jobs = [
        (name, n, draws, SIZE_SEED + 1000 * k + n, has_observed, has_coarse)
        for k, name in enumerate(DESIGNS)
        for n in SIZES
    ]
    zero_jobs = [(zero, draws, ZERO_SEED + k, has_coarse) for k, zero in enumerate(ZERO_SHARES)]
    seeds = [job[3] for job in size_jobs] + [job[2] for job in zero_jobs]
    if len(set(seeds)) != len(seeds):
        raise AssertionError("two cells share a seed")
    with ProcessPoolExecutor(_workers(len(size_jobs) + len(zero_jobs))) as pool:
        size_futures = [pool.submit(_size_cell, job) for job in size_jobs]
        zero_futures = [pool.submit(_zero_cell, job) for job in zero_jobs]
        sizes = [future.result() for future in size_futures]
        zeros = [future.result() for future in zero_futures]

    print(f"\nPart 2: size at 5%, {draws} draws per cell (size, share nan, share inf)")
    print(
        f"  {'design':18s} {'n':>5s} | {'default':^22s} | {'observed':^22s} | {'two classes':^22s}"
    )
    for name, n, tallies in sizes:
        observed = tallies["observed"].size() if has_observed else NOT_RUN
        two = tallies["two"].size() if tallies["two"].draws else NOT_RUN
        print(f"  {name:18s} {n:5d} | {tallies['default'].size()} | {observed} | {two}")

    print(f"\nPart 3: size at 5% with zero predictions, n = {ZERO_N}, {draws} draws per cell")
    print(
        f"  {'zero share':>10s} | {'two classes':^22s} | {'three, threshold 0':^22s} | warned of periods left out"
    )
    for zero, two, three in zeros:
        print(f"  {zero:10.2f} | {two.size()} | {three.size()} | {two.left_out / two.draws:.4f}")

    print(
        f"\nPart 4: coarse draws, sd of the number of correct forecasts below {COARSE_SD} step "
        "(2 with two classes, else 1; share coarse, size among them, size among the others)"
    )
    print(
        f"  {'design':18s} {'n':>5s} | {'default':^22s} | {'observed':^22s} | {'two classes':^22s}"
    )
    for name, n, tallies in sizes:
        observed = tallies["observed"].split() if has_observed else NOT_RUN
        two = tallies["two"].split() if tallies["two"].draws else NOT_RUN
        print(f"  {name:18s} {n:5d} | {tallies['default'].split()} | {observed} | {two}")


if __name__ == "__main__":
    main()
