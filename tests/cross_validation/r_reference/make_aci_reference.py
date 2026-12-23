"""
Write the error series for the comparison of adaptive conformal inference with R, run R on
them, and check what R read.

Usage (R with the conformalForecast package must be installed; ``R_LIBS`` may name the
library that holds it)::

    python tests/cross_validation/r_reference/make_aci_reference.py

It writes ``aci_data.csv`` and ``aci_runs.csv`` into a temporary folder and calls
``generate_aci_reference.R`` there, which writes ``aci_reference.csv`` and
``aci_r_session.txt``. Only when R has read every error bit for bit as it was written, and no
run comes within rounding of a tie in the rank of its quantile, are the four files copied
next to this script. The files are committed; ``test_aci_vs_r_conformalforecast.py`` reads
them and needs no R.

The rank of the quantile at level ``1 - alpha_t`` among n errors is
``ceil((n + 1)(1 - alpha_t))``. Where ``(n + 1)(1 - alpha_t)`` is a whole number, R decides
the rank by comparing with a cumulative sum of the weights ``1 / (n + 1)``, whose rounding
can take the next rank; this library takes the exact rank. Such a step would make the two
paths part for a reason that is not the method, so no run may have one.

Cases
-----
==============  =====  =====================================================================
case            n      errors
==============  =====  =====================================================================
shift           1200   N(0, 1) for 700 periods, then N(0, 9): the design of the audit's
                       comparison S16, with its 200 calibration periods first
falling         600    N(0, 9) for 300 periods, then N(0, 1)
rounded         400    Student t with 3 degrees of freedom, rounded to one decimal, so that
                       many absolute errors are equal, and equal to the quantile
==============  =====  =====================================================================

Runs
----
===============  =======  =====  =====  =========  ====  ==================================
run              case     alpha  gamma  window     ncal  what it reaches
===============  =======  =====  =====  =========  ====  ==================================
paper_rolling    shift    0.1    0.005  rolling    200   the paper's step and window
paper_expanding  shift    0.1    0.004  expanding  200   every error so far
fast             shift    0.1    0.05   rolling    200   alpha_t <= 0: unbounded intervals
small_window     shift    0.05   0.02   rolling    18    the rank exceeds n, from the start
falling          falling  0.1    0.02   rolling    100   alpha_t rising
equal_errors     rounded  0.2    0.03   rolling    48    errors equal to the quantile
above_one        rounded  0.5    0.3    rolling    10    alpha_t >= 1: an empty interval
===============  =======  =====  =====  =========  ====  ==================================

The expanding run takes ``gamma = 0.004``: with 0.005 its path comes to a tie (see above).
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from make_reference import install, scratch_folder  # noqa: E402

SEED = 20261223
NAMES = ("aci_data.csv", "aci_runs.csv", "aci_reference.csv", "aci_r_session.txt")


class Run(NamedTuple):
    """One call of ``conformalForecast::acp``."""

    run: str
    case: str
    alpha: float
    gamma: float
    rolling: bool
    ncal: int


RUNS = (
    Run("paper_rolling", "shift", 0.1, 0.005, True, 200),
    Run("paper_expanding", "shift", 0.1, 0.004, False, 200),
    Run("fast", "shift", 0.1, 0.05, True, 200),
    Run("small_window", "shift", 0.05, 0.02, True, 18),
    Run("falling", "falling", 0.1, 0.02, True, 100),
    Run("equal_errors", "rounded", 0.2, 0.03, True, 48),
    Run("above_one", "rounded", 0.5, 0.3, True, 10),
)


def make_cases() -> dict[str, np.ndarray]:
    """
    Return the error series of every case, by name.

    Examples
    --------
    >>> {name: errors.shape for name, errors in make_cases().items()}
    {'shift': (1200,), 'falling': (600,), 'rounded': (400,)}
    """
    rng = np.random.default_rng(SEED)
    shift = np.where(np.arange(1200) < 700, 1.0, 3.0) * rng.normal(size=1200)
    falling = np.where(np.arange(600) < 300, 3.0, 1.0) * rng.normal(size=600)
    rounded = np.round(rng.standard_t(3, size=400), 1)
    return {"shift": shift, "falling": falling, "rounded": rounded}


def window_sizes(run: Run, n_errors: int) -> np.ndarray:
    """
    The number of errors each interval of ``run`` is taken over, for periods ncal + 1 to n.

    Examples
    --------
    >>> window_sizes(Run("r", "c", 0.1, 0.1, False, 3), 6).tolist()
    [3, 4, 5]
    """
    periods = np.arange(run.ncal + 1, n_errors + 1)
    return np.full(len(periods), run.ncal) if run.rolling else periods - 1


def near_ties(alpha_t: np.ndarray, sizes: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    """
    Where ``(n + 1)(1 - alpha_t)`` is within ``tolerance`` of a whole number from 1 to n, for
    ``0 < alpha_t < 1``: steps at which R's rank and the exact rank may differ.

    A whole number of n + 1 is no tie: ranks n + 1 and n + 2 both give an unbounded interval.

    Examples
    --------
    >>> alpha_t = np.array([0.1, 0.105, 1.0, 1e-17])
    >>> near_ties(alpha_t, np.array([9, 9, 9, 9])).tolist()
    [True, False, False, False]
    """
    position = (sizes + 1) * (1 - alpha_t)
    whole = np.round(position)
    inside = (alpha_t > 0) & (alpha_t < 1) & (whole >= 1) & (whole <= sizes)
    return inside & (np.abs(position - whole) < tolerance)


def write_files(cases: dict[str, np.ndarray], folder: Path) -> None:
    """
    Write the errors and the runs; every float as a hexadecimal float, which R reads exactly.

    Examples
    --------
    >>> import tempfile
    >>> folder = Path(tempfile.mkdtemp())
    >>> write_files({"a": np.array([0.5, -2.0])}, folder)
    >>> (folder / "aci_data.csv").read_text().splitlines()
    ['case,i,error', 'a,1,0x1.0000000000000p-1', 'a,2,-0x1.0000000000000p+1']
    >>> (folder / "aci_runs.csv").read_text().splitlines()[1]
    'paper_rolling,shift,0x1.999999999999ap-4,0x1.47ae147ae147bp-8,TRUE,200'
    """
    with (folder / "aci_data.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["case", "i", "error"])
        for name, errors in cases.items():
            for i, error in enumerate(errors, start=1):
                writer.writerow([name, i, float(error).hex()])
    with (folder / "aci_runs.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["run", "case", "alpha", "gamma", "rolling", "ncal"])
        for run in RUNS:
            writer.writerow(
                [
                    run.run,
                    run.case,
                    run.alpha.hex(),
                    run.gamma.hex(),
                    "TRUE" if run.rolling else "FALSE",
                    run.ncal,
                ]
            )


def read_errors(path: Path) -> list[tuple[str, str, str]]:
    """
    Read ``case, i, error`` rows, with each error in Python's own hexadecimal form.

    R prints ``0x1p-1`` where Python prints ``0x1.0000000000000p-1``; both pass through
    ``float.fromhex(...).hex()``, so two files compare equal only if every float has the
    same bits.

    Examples
    --------
    >>> import tempfile
    >>> folder = Path(tempfile.mkdtemp())
    >>> _ = (folder / "e.csv").write_text("case,i,error\\na,1,0x1p-1\\n")
    >>> read_errors(folder / "e.csv")
    [('a', '1', '0x1.0000000000000p-1')]
    """
    with path.open(newline="") as handle:
        return [
            (row["case"], row["i"], float.fromhex(row["error"]).hex())
            for row in csv.DictReader(handle)
        ]


def ties_in(folder: Path, cases: dict[str, np.ndarray]) -> list[str]:
    """
    The runs of R's output in ``folder`` with a near tie, each with its first such period.

    Examples
    --------
    >>> ties_in(Path("."), {})  # doctest: +SKIP
    []
    """
    found = []
    with (folder / "aci_reference.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for run in RUNS:
        alpha_t = np.array([float.fromhex(r["alpha_t"]) for r in rows if r["run"] == run.run])
        sizes = window_sizes(run, len(cases[run.case]))
        tied = near_ties(alpha_t, sizes)
        if tied.any():
            found.append(f"{run.run} at period {run.ncal + 1 + int(np.argmax(tied))}")
    return found


def main() -> int:
    """
    Write the data, run R, check what R read and the ties, and install the files.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    0
    """
    cases = make_cases()
    with scratch_folder() as work:
        write_files(cases, work)
        script = HERE / "generate_aci_reference.R"
        subprocess.run(["Rscript", str(script), str(work)], check=True)
        if read_errors(work / "aci_echo.csv") != read_errors(work / "aci_data.csv"):
            print("R did not read the data bit for bit; the committed files are unchanged.")
            return 1
        tied = ties_in(work, cases)
        if tied:
            print("Runs that come to a tie; the committed files are unchanged:", tied)
            return 1
        install(work, NAMES)
    print("R read every value bit for bit.", (HERE / "aci_r_session.txt").read_text().strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
