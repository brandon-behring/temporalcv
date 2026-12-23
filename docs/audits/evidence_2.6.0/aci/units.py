"""Coverage of ``AdaptiveConformalPredictor`` after a shift, at three units of y (#55; 16 S16).

Run against a release and against a branch. The first line printed identifies the module by
the hash of its source; the computation uses nothing else from temporalcv, and only what
release 2.5.0 already had: the constructor's ``alpha`` and ``gamma``, ``initialize``,
``predict_interval`` and ``update``.

Design S16 (``docs/audits/2026-12-08/evidence/resolve/r2_aci_variants.py``): predictions 0;
200 calibration errors N(0, 1), then 1,000 steps whose errors are N(0, 1) for 500 steps and
N(0, 9) after; 300 paths, path r drawn from seed 1000 + r. Each path is run at three units,
the same errors times 0.01, 1 and 100. The estimator is built with ``alpha=0.10`` and the
release's default ``gamma`` (2.5.0: 0.1; 2.6.0: 0.005), then with ``gamma=0.05``.

The acceptance of #55: coverage equal at the three units. A step is covered when the actual
value lies in the interval, its bounds included, as a user would count it. Recovery is the
number of steps after the shift until the coverage of the last 50 steps first reaches 0.85.
"""

from __future__ import annotations

import hashlib
import inspect
import pathlib
import time

import numpy as np

import temporalcv.conformal as conformal
from temporalcv.conformal import AdaptiveConformalPredictor

ALPHA, N_CAL, STEPS, SHIFT, PATHS = 0.10, 200, 1000, 500, 300
SCALES = (0.01, 1.0, 100.0)


def module_hash() -> str:
    """The first 16 hexadecimal digits of the SHA-256 of ``temporalcv/conformal.py``."""
    if conformal.__file__ is None:
        raise RuntimeError("temporalcv.conformal has no source file to identify it by")
    return hashlib.sha256(pathlib.Path(conformal.__file__).read_bytes()).hexdigest()[:16]


def path(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The calibration errors and the errors of the steps, as S16 drew them."""
    rng = np.random.default_rng(seed)
    calibration = rng.normal(size=N_CAL)
    sigma = np.where(np.arange(STEPS) < SHIFT, 1.0, 3.0)
    return calibration, rng.normal(size=STEPS) * sigma


def covered(calibration: np.ndarray, errors: np.ndarray, gamma: float) -> np.ndarray:
    """Whether each step's actual value lies in its interval; the step's prediction is 0."""
    acp = AdaptiveConformalPredictor(alpha=ALPHA, gamma=gamma)
    acp.initialize(np.zeros(len(calibration)), calibration)
    inside = np.empty(len(errors), dtype=bool)
    for t, error in enumerate(errors):
        lower, upper = acp.predict_interval(0.0)
        inside[t] = lower <= error <= upper
        acp.update(0.0, float(error))
    return inside


def summary(inside: np.ndarray) -> tuple[float, float, float, int]:
    """Coverage before the shift, in its first 100 steps, in the last 200; steps to recover."""
    after = inside[SHIFT:].astype(float)
    rolling = np.convolve(after, np.ones(50) / 50, mode="valid")
    reached = np.flatnonzero(rolling >= 0.85)
    recover = int(reached[0]) + 50 if len(reached) else STEPS - SHIFT
    first = float(after[:100].mean())
    return float(inside[:SHIFT].mean()), first, float(inside[-200:].mean()), recover


def main() -> None:
    print(f"temporalcv.conformal sha256[:16] = {module_hash()}")
    default = inspect.signature(AdaptiveConformalPredictor).parameters["gamma"].default
    print(f"alpha = {ALPHA}; default gamma = {default}; {PATHS} paths; shift at step {SHIFT}")
    print("gamma  units  before  first 100 after  last 200  steps to recover  seconds")
    for gamma in (default, 0.05):
        by_scale = []
        for scale in SCALES:
            start = time.perf_counter()
            runs = []
            for r in range(PATHS):
                calibration, errors = path(1000 + r)
                runs.append(covered(scale * calibration, scale * errors, gamma))
            before, after, late, recover = np.mean([summary(run) for run in runs], axis=0)
            seconds = time.perf_counter() - start
            print(
                f"{gamma:5g}  {scale:5g}  {before:6.3f}  {after:15.3f}  {late:8.3f}"
                f"  {recover:16.1f}  {seconds:7.1f}"
            )
            by_scale.append(runs)
        differ = sum(
            not all(np.array_equal(by_scale[0][r], runs[r]) for runs in by_scale[1:])
            for r in range(PATHS)
        )
        print(f"       paths covered differently at some unit: {differ} of {PATHS}")


if __name__ == "__main__":
    main()
