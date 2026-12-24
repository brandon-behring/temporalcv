"""
AdaptiveConformalPredictor against R's conformalForecast::acp, on the committed reference.

``r_reference/make_aci_reference.py`` ran ``acp(symmetric = TRUE)`` with every forecast 0, so
that each interval is ``(-q, q)``: q is the quantile at level ``1 - alpha_t`` of the absolute
errors with an infinity appended (the (n + 1) correction), and ``alpha_t`` moves by
``gamma * (alpha - err_t)``. That is the method of Gibbs and Candès (2021) as this library
implements it, so the two paths must agree bit for bit:

- ``alpha_t`` at every period;
- q wherever ``alpha_t < 1``, unbounded intervals included.

Where ``alpha_t >= 1`` they differ by design. acp gives the interval of the smallest error in
the window and counts the step a miss whatever the error; this library gives an empty
interval, ``(inf, -inf)``, with a half-width of ``-inf``, the paper's quantile at a level at or
below 0, and counts it a miss. The counts agree, so ``alpha_t`` does; the run
``empty_on_zero`` reaches ``alpha_t >= 1`` where the error is 0, the window's smallest, so
that the two agree there only because both count a miss.

The comparison covers these eight runs, none of which comes near a tie in the rank of its
quantile; where one does, R's rounding can take the next rank and the paths can part.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from temporalcv.conformal import AdaptiveConformalPredictor

HERE = Path(__file__).resolve().parent / "r_reference"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MAKE = _load("make_aci_reference")


def _rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


ERRORS: dict[str, list[float]] = {}
for _row in _rows("aci_data.csv"):
    ERRORS.setdefault(_row["case"], []).append(float.fromhex(_row["error"]))
RUNS = _rows("aci_runs.csv")
NCAL = {run["run"]: int(run["ncal"]) for run in RUNS}
REFERENCE: dict[str, list[dict[str, str]]] = {}
for _row in _rows("aci_reference.csv"):
    REFERENCE.setdefault(_row["run"], []).append(_row)


def _run(run: dict[str, str]) -> tuple[AdaptiveConformalPredictor, np.ndarray]:
    """This library's path over the run's errors: one interval per period ncal + 1 to n."""
    errors = np.array(ERRORS[run["case"]])
    ncal = int(run["ncal"])
    acp = AdaptiveConformalPredictor(
        alpha=float.fromhex(run["alpha"]),
        gamma=float.fromhex(run["gamma"]),
        window=ncal if run["rolling"] == "TRUE" else "all",
    )
    with warnings.catch_warnings():
        # small_window starts unbounded, and says so; acp does not warn
        warnings.filterwarnings("ignore", "With 18 absolute errors", UserWarning)
        acp.initialize(initial_predictions=np.zeros(ncal), initial_actuals=errors[:ncal])
    for error in errors[ncal:-1]:
        acp.update(prediction=0.0, actual=float(error))
    return acp, errors


def _sizes(run: dict[str, str]) -> np.ndarray:
    as_run = MAKE.Run(run["run"], run["case"], 0.0, 0.0, run["rolling"] == "TRUE", int(run["ncal"]))
    return np.asarray(MAKE.window_sizes(as_run, len(ERRORS[run["case"]])))


@pytest.mark.parametrize("run", RUNS, ids=[run["run"] for run in RUNS])
def test_paths_agree_with_conformalforecast_bit_for_bit(run: dict[str, str]) -> None:
    acp, errors = _run(run)
    reference = REFERENCE[run["run"]]
    ncal = int(run["ncal"])
    assert [int(row["i"]) for row in reference] == list(range(ncal + 1, len(errors) + 1))
    r_alpha = np.array([float.fromhex(row["alpha_t"]) for row in reference])
    r_upper = [float.fromhex(row["upper"]) for row in reference]
    # A rank tie would be decided by rounding in R; the generator refuses runs with one.
    assert not MAKE.near_ties(r_alpha, _sizes(run)).any()

    assert len(acp.alpha_history) == len(acp.quantile_history) == len(reference)
    assert [value.hex() for value in acp.alpha_history] == [value.hex() for value in r_alpha]
    steps = zip(r_alpha, acp.quantile_history, r_upper, strict=True)
    for step, (alpha_t, ours, theirs) in enumerate(steps):
        period = ncal + 1 + step
        if alpha_t < 1:
            assert ours.hex() == theirs.hex(), (period, ours, theirs)
        else:
            window = np.abs(errors[: period - 1])
            if run["rolling"] == "TRUE":
                window = window[-ncal:]
            assert (ours, theirs) == (-math.inf, float(np.min(window))), period


def _stepped(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """alpha_t, the half-width and the absolute error of each step the run updates on."""
    run = next(r for r in RUNS if r["run"] == name)
    acp, errors = _run(run)
    ncal = NCAL[name]
    alpha = np.array(acp.alpha_history[:-1])  # the last interval has no update after it
    half = np.array(acp.quantile_history[:-1])
    return alpha, half, np.abs(errors[ncal:-1])


def test_the_runs_reach_their_regimes() -> None:
    """The reference holds what its table says, so a regenerated one cannot lose a case."""
    by_run = {run["run"]: _run(run)[0] for run in RUNS}
    alpha = {name: np.array(acp.alpha_history) for name, acp in by_run.items()}
    half = {name: np.array(acp.quantile_history) for name, acp in by_run.items()}

    assert (alpha["fast"] <= 0).sum() > 0 and np.isposinf(half["fast"]).sum() > 0
    assert np.isinf(half["small_window"][0]) and np.isinf(half["small_window"]).sum() > 50
    assert (alpha["above_one"] >= 1).sum() > 0 and np.isneginf(half["above_one"]).sum() > 0
    assert alpha["falling"].max() > 0.2
    assert np.isinf(half["paper_rolling"]).sum() == 0

    # An error equal to a finite q is a hit: alpha_t rises after it.
    level, width, error = _stepped("equal_errors")
    tied = (level < 1) & (error == width)
    assert tied.sum() > 0
    assert np.all(np.diff(alpha["equal_errors"])[tied] > 0)

    # alpha_t >= 1 where the error is 0, the window's smallest: a miss all the same, as acp
    # counts it; and an error of 0 in an interval of width 0 is a hit.
    level, width, error = _stepped("empty_on_zero")
    empty_on_zero = (level >= 1) & (error == 0)
    assert empty_on_zero.sum() >= 5
    assert np.all(np.diff(alpha["empty_on_zero"])[empty_on_zero] < 0)
    zero_width = (level < 1) & (width == 0) & (error == 0)
    assert zero_width.sum() > 0
    assert np.all(np.diff(alpha["empty_on_zero"])[zero_width] > 0)

    # Every error so far: the window grows past the calibration, and its quantile then
    # differs from that of a window of the calibration's size.
    run = next(r for r in RUNS if r["run"] == "paper_expanding")
    rolling = dict(run, rolling="TRUE")
    assert half["paper_expanding"].tolist() != _run(rolling)[0].quantile_history
    assert np.isinf(half["paper_expanding"]).sum() == 0


@pytest.mark.parametrize("run", [r for r in RUNS if r["rolling"] == "TRUE"], ids=lambda r: r["run"])
def test_the_default_window_is_the_calibration_size(run: dict[str, str]) -> None:
    errors = np.array(ERRORS[run["case"]])
    ncal = int(run["ncal"])
    acp = AdaptiveConformalPredictor(
        alpha=float.fromhex(run["alpha"]), gamma=float.fromhex(run["gamma"])
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "With 18 absolute errors", UserWarning)
        acp.initialize(initial_predictions=np.zeros(ncal), initial_actuals=errors[:ncal])
    for error in errors[ncal:-1]:
        acp.update(prediction=0.0, actual=float(error))
    assert acp.quantile_history == _run(run)[0].quantile_history


def test_the_session_is_recorded() -> None:
    session = (HERE / "aci_r_session.txt").read_text().splitlines()
    assert session[0].startswith("R version")
    assert session[1].startswith("conformalForecast ")
    assert session[2].startswith("ggdist ")
