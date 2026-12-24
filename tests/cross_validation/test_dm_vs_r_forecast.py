"""
``dm_test`` against R's ``forecast::dm.test`` on the same numbers.

The files in ``r_reference`` are the data and what R returned for them:

- ``dm_data.csv``: the error series of twelve cases, as hexadecimal floats, so that R
  and Python read the same bits;
- ``dm_reference.csv``: R's statistic and p-value for every case, horizon (1, 2, 4, 8),
  loss (absolute, squared) and alternative, as R wrote them;
- ``r_session.txt``: the versions of R and of the forecast package.

``r_reference/make_reference.py`` regenerates all three and needs R; these tests do not.

What is asserted
----------------
- Where R's default variance estimate is positive, the statistic agrees with R to
  1e-10 and the p-value to an absolute 1e-15, at every horizon.
- Where it is not positive, R repeats its test at ``h = 1``. ``dm_test`` warns and
  uses Bartlett weights, and then agrees with R's ``varestimator = "bartlett"``.
"""

from __future__ import annotations

import csv
import itertools
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from temporalcv.statistical_tests import dm_test

REFERENCE = Path(__file__).parent / "r_reference"
AUDIT_DATA = Path(__file__).parents[2] / "docs/audits/2026-12-08/evidence/multistep/data"
LOSS = {"1": "absolute", "2": "squared"}
ALTERNATIVE = {"two.sided": "two-sided", "less": "less", "greater": "greater"}
CASES = {
    "iid_equal",
    "model1_better",
    "ma3_biased",
    "ma1_n500",
    "small_n30",
    "extreme",
    "alternating",
    *(f"e1_ds{k}" for k in range(1, 6)),
}
# R's p-values go down to 2.4e-48. An absolute bound alone would accept 0 for those.
P_ABS, P_REL = 1e-15, 1e-9


def _read_errors() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return the two error series of every case in ``dm_data.csv``."""
    columns: dict[str, tuple[list[float], list[float]]] = {}
    with (REFERENCE / "dm_data.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            e1, e2 = columns.setdefault(row["case"], ([], []))
            e1.append(float.fromhex(row["e1"]))
            e2.append(float.fromhex(row["e2"]))
    return {case: (np.array(e1), np.array(e2)) for case, (e1, e2) in columns.items()}


def _read_reference() -> list[dict[str, str]]:
    """Return the rows of ``dm_reference.csv``."""
    with (REFERENCE / "dm_reference.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


ERRORS = _read_errors()
ROWS = _read_reference()
ROWS_R_COMPUTED_AT_H = [row for row in ROWS if row["fell_back_to_h1"] == "FALSE"]
ROWS_R_FELL_BACK = [row for row in ROWS if row["fell_back_to_h1"] == "TRUE"]


def _row_id(row: dict[str, str]) -> str:
    return f"{row['case']}-h{row['h']}-{LOSS[row['power']]}-{row['alternative']}"


def _run(row: dict[str, str]) -> Any:
    e1, e2 = ERRORS[row["case"]]
    return dm_test(
        errors_1=e1,
        errors_2=e2,
        horizon=int(row["h"]),
        loss=LOSS[row["power"]],
        alternative=ALTERNATIVE[row["alternative"]],
    )


class TestTheReferenceIsWhatTheTestsAssume:
    """The committed files have the cases, the grid and the provenance stated above."""

    def test_the_cases_are_the_twelve_named(self) -> None:
        assert set(ERRORS) == {row["case"] for row in ROWS} == CASES

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_every_case_has_the_whole_grid_once(self, case: str) -> None:
        """Four horizons, two losses, three alternatives: 24 rows for each case."""
        cells = [
            (row["h"], row["power"], row["alternative"]) for row in ROWS if row["case"] == case
        ]

        assert sorted(cells) == sorted(itertools.product("1248", "12", ALTERNATIVE))

    def test_every_row_says_whether_r_fell_back(self) -> None:
        """A flag that is neither value would leave its row out of both comparisons."""
        assert {row["fell_back_to_h1"] for row in ROWS} == {"FALSE", "TRUE"}
        assert len(ROWS_R_COMPUTED_AT_H) + len(ROWS_R_FELL_BACK) == len(ROWS) == 288
        assert all(row["fell_back_to_h1"] == "FALSE" for row in ROWS if row["h"] == "1")

    def test_every_row_has_the_length_of_its_series(self) -> None:
        assert all(int(row["n"]) == ERRORS[row["case"]][0].size for row in ROWS)

    def test_r_fell_back_only_in_the_alternating_case(self) -> None:
        """18 rows: the alternating case at h = 2, 4 and 8, two losses, three alternatives."""
        assert len(ROWS_R_FELL_BACK) == 18
        assert {row["case"] for row in ROWS_R_FELL_BACK} == {"alternating"}
        assert {row["h"] for row in ROWS_R_FELL_BACK} == {"2", "4", "8"}

    @pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
    def test_the_audit_cases_are_the_audit_files(self, k: int) -> None:
        """The five data sets that the acceptance line of the repair names."""
        table = np.genfromtxt(AUDIT_DATA / f"ds{k}.csv", delimiter=",", names=True)
        e1, e2 = ERRORS[f"e1_ds{k}"]

        assert np.array_equal(e1, table["e1"])
        assert np.array_equal(e2, table["e2"])

    def test_the_session_file_names_r_and_forecast(self) -> None:
        lines = (REFERENCE / "r_session.txt").read_text().splitlines()

        assert lines[0].startswith("R version ")
        assert lines[1].startswith("forecast ")


class TestEqualToRWhereItsVarianceIsPositive:
    """270 rows, of which 198 are at a horizon above 1."""

    @pytest.mark.parametrize("row", ROWS_R_COMPUTED_AT_H, ids=_row_id)
    def test_statistic_and_pvalue(self, row: dict[str, str]) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no fallback, no warning about the horizon
            result = _run(row)

        expected = float(row["pvalue"])
        assert abs(result.statistic - float(row["statistic"])) <= 1e-10
        assert abs(result.pvalue - expected) <= min(P_ABS, P_REL * expected)

    def test_the_rows_above_one_step_are_many(self) -> None:
        assert sum(row["h"] != "1" for row in ROWS_R_COMPUTED_AT_H) == 198

    def test_the_values_of_the_audit_for_its_five_data_sets(self) -> None:
        """
        R's statistics as the audit of 2026-12-08 recorded them, with forecast 9.0.2.

        The committed file was written by a later forecast; on these five rows the two
        agree, and so does ``dm_test``. Release 2.5.0 returned 1.495914, -1.600552,
        0.397471 and -1.058412 for the four rows at a horizon above 1.
        """
        recorded = {
            ("e1_ds1", 1, "squared", "two-sided"): -1.814301,
            ("e1_ds2", 2, "squared", "two-sided"): 1.361261,
            ("e1_ds3", 4, "squared", "two-sided"): -1.506784,
            ("e1_ds4", 8, "squared", "less"): 0.373711,
            ("e1_ds5", 4, "absolute", "greater"): -0.938788,
        }
        for (case, h, loss, alternative), statistic in recorded.items():
            e1, e2 = ERRORS[case]

            result = dm_test(
                errors_1=e1, errors_2=e2, horizon=h, loss=loss, alternative=alternative
            )

            assert result.statistic == pytest.approx(statistic, abs=5e-7)


class TestWhereRsVarianceIsNotPositive:
    """R repeats its test at h = 1. dm_test says so and uses Bartlett weights."""

    @pytest.mark.parametrize("row", ROWS_R_FELL_BACK, ids=_row_id)
    def test_warns_and_equals_r_with_bartlett_weights(self, row: dict[str, str]) -> None:
        with pytest.warns(UserWarning, match="Bartlett weights are used instead"):
            result = _run(row)

        # These variances are small differences of large terms: the statistics agree with
        # R's to 1.2e-13, relatively, and the p-values are held to a relative bound only.
        expected = float(row["pvalue_bartlett"])
        assert result.statistic == pytest.approx(
            float(row["statistic_bartlett"]), rel=1e-10, abs=0.0
        )
        assert abs(result.pvalue - expected) <= P_REL * expected
