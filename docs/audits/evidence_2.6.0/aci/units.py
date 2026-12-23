"""Coverage of ``AdaptiveConformalPredictor`` after a shift, at three units of y (#55).

Run against a release and against a branch::

    PYTHONPATH=src python docs/audits/evidence_2.6.0/aci/units.py [--check]

The first line printed identifies the module by the hash of its source; the computation uses
nothing else from temporalcv, and only what release 2.5.0 already had: the constructor's
``alpha`` and ``gamma``, ``initialize``, ``predict_interval`` and ``update``. With
``--check`` the script exits with status 1 if any path is covered differently at some unit,
the acceptance of #55; release 2.5.0 fails it, so its output is made without.

The design is S16 of the audit of 2026-12-08
(``docs/audits/2026-12-08/evidence/resolve/r2_aci_variants.py``): predictions 0; 200
calibration errors N(0, 1), then 1,000 steps whose errors are N(0, 1) for 500 steps and
N(0, 9) after, a ninefold rise in variance; 300 paths, path r drawn from seed 1000 + r. Each
path is run at three units, the same errors times 0.01, 1 and 100. The estimator is built
with ``alpha=0.10`` and the release's default ``gamma`` (2.5.0: 0.1; 2.6.0: 0.005), then
with ``gamma=0.05``.

A step is covered when the actual value lies in the interval ``predict_interval`` returned,
its bounds included, as a user would count it; from 2.6.0 that is also the predictor's own
count. A path recovers at the first step after the shift where at least 43 of the last 50
steps, 0.85 of them, were covered; a path that never does is counted apart, not given the
length of the run.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import pathlib
import sys
import time
from typing import NamedTuple

import numpy as np

import temporalcv.conformal as conformal
from temporalcv.conformal import AdaptiveConformalPredictor

ALPHA, N_CAL, STEPS, SHIFT, PATHS = 0.10, 200, 1000, 500, 300
SCALES = (0.01, 1.0, 100.0)
RECOVERY_WINDOW, RECOVERY_HITS = 50, 43  # 43 of 50: the first count of hits at or above 0.85


def module_hash() -> str:
    """
    The first 16 hexadecimal digits of the SHA-256 of ``temporalcv/conformal.py``.

    Examples
    --------
    >>> len(module_hash())
    16
    """
    if conformal.__file__ is None:
        raise RuntimeError("temporalcv.conformal has no source file to identify it by")
    return hashlib.sha256(pathlib.Path(conformal.__file__).read_bytes()).hexdigest()[:16]


def path(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    The calibration errors and the errors of the steps, as S16 drew them.

    Examples
    --------
    >>> calibration, errors = path(1000)
    >>> calibration.shape, errors.shape
    ((200,), (1000,))
    """
    rng = np.random.default_rng(seed)
    calibration = rng.normal(size=N_CAL)
    sigma = np.where(np.arange(STEPS) < SHIFT, 1.0, 3.0)
    return calibration, rng.normal(size=STEPS) * sigma


def covered(
    calibration: np.ndarray, errors: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Whether each step's actual value lies in its interval, and whether the interval is
    unbounded; each step's prediction is 0.

    Examples
    --------
    >>> inside, unbounded = covered(np.arange(1.0, 20.0), np.array([0.5, 30.0, 0.5]), 0.05)
    >>> inside.tolist(), unbounded.tolist()
    ([True, False, True], [False, False, False])
    """
    acp = AdaptiveConformalPredictor(alpha=ALPHA, gamma=gamma)
    acp.initialize(np.zeros(len(calibration)), calibration)
    inside = np.empty(len(errors), dtype=bool)
    unbounded = np.empty(len(errors), dtype=bool)
    for t, error in enumerate(errors):
        lower, upper = acp.predict_interval(0.0)
        inside[t] = lower <= error <= upper
        unbounded[t] = lower == -np.inf and upper == np.inf
        acp.update(0.0, float(error))
    return inside, unbounded


class Summary(NamedTuple):
    """One path's coverage and recovery."""

    before: float  # coverage before the shift
    first: float  # in the first 100 steps after it
    late: float  # in the last 200 steps
    unbounded_first: float  # share of unbounded intervals in the first 100 steps after it
    recover: int | None  # steps after the shift to recovery; None if it never recovers


def summary(inside: np.ndarray, unbounded: np.ndarray) -> Summary:
    """
    The coverage of one path before the shift and after it, and its recovery.

    Examples
    --------
    >>> inside = np.ones(STEPS, dtype=bool)
    >>> inside[SHIFT : SHIFT + 20] = False  # 20 misses after the shift
    >>> summary(inside, np.zeros(STEPS, dtype=bool)).recover  # 43 of 50 at step 63
    63
    >>> inside[SHIFT:] = False
    >>> summary(inside, np.zeros(STEPS, dtype=bool)).recover is None
    True
    """
    if inside.shape != (STEPS,) or unbounded.shape != (STEPS,):
        raise ValueError(f"a path has {STEPS} steps, got {inside.shape} and {unbounded.shape}")
    after = inside[SHIFT:].astype(np.int64)
    hits = np.convolve(after, np.ones(RECOVERY_WINDOW, dtype=np.int64), mode="valid")
    reached = np.flatnonzero(hits >= RECOVERY_HITS)
    return Summary(
        before=float(inside[:SHIFT].mean()),
        first=float(after[:100].mean()),
        late=float(inside[-200:].mean()),
        unbounded_first=float(unbounded[SHIFT : SHIFT + 100].mean()),
        recover=int(reached[0]) + RECOVERY_WINDOW if len(reached) else None,
    )


def main(argv: list[str] | None = None) -> int:
    """
    Print the table, one row per gamma and unit; with ``--check``, 1 if the units part a path.

    Examples
    --------
    >>> main(["--check"])  # doctest: +SKIP
    0
    """
    parser = argparse.ArgumentParser(description="ACI coverage after a shift, at three units")
    parser.add_argument("--check", action="store_true", help="exit 1 if the units part a path")
    check = parser.parse_args(argv).check

    print(f"temporalcv.conformal sha256[:16] = {module_hash()}")
    default = inspect.signature(AdaptiveConformalPredictor).parameters["gamma"].default
    print(f"alpha = {ALPHA}; default gamma = {default}; {PATHS} paths; shift at step {SHIFT}")
    print(
        "gamma  units  before  first 100 after  last 200  unbounded, first 100 after"
        "  never recover  steps to recover  seconds"
    )
    paths = [path(1000 + r) for r in range(PATHS)]
    parted = 0
    for gamma in (default, 0.05):
        by_scale = []
        for scale in SCALES:
            start = time.perf_counter()
            runs = [covered(scale * c, scale * e, gamma) for c, e in paths]
            seconds = time.perf_counter() - start
            rows = [summary(*run) for run in runs]
            recovered = [row.recover for row in rows if row.recover is not None]
            never = 1 - len(recovered) / PATHS
            mean_recover = f"{np.mean(recovered):16.1f}" if recovered else f"{'-':>16}"
            print(
                f"{gamma:5g}  {scale:5g}  {np.mean([r.before for r in rows]):6.3f}"
                f"  {np.mean([r.first for r in rows]):15.3f}"
                f"  {np.mean([r.late for r in rows]):8.3f}"
                f"  {np.mean([r.unbounded_first for r in rows]):26.3f}"
                f"  {never:13.3f}  {mean_recover}  {seconds:7.1f}"
            )
            by_scale.append([inside for inside, _ in runs])
        differ = sum(
            not all(np.array_equal(by_scale[0][r], runs[r]) for runs in by_scale[1:])
            for r in range(PATHS)
        )
        parted += differ
        print(f"       paths covered differently at some unit: {differ} of {PATHS}")
    print("Steps to recover: the mean over the paths that recover.")
    if check and parted:
        print(f"--check: the units part {parted} paths", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
