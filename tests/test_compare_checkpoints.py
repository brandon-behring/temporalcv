"""Checkpoints of ``run_benchmark_suite`` (#136, audit of 2026-12-08, 03 CODE-16).

Until 2.5.0 a checkpoint was found by the dataset's name alone. A second run with other
models, other settings or other data of the same name returned the stored result, and
within one run, three synthetic datasets that share a name all received the result of
the first.

A checkpoint now carries a key: a hash of the data the comparison reads, the adapters
with their parameters, the settings and the package version. A checkpoint is used only
when its key is the key of the run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import temporalcv
from temporalcv.benchmarks import create_synthetic_dataset
from temporalcv.compare import (
    ForecastAdapter,
    NaiveAdapter,
    SeasonalNaiveAdapter,
    run_benchmark_suite,
)
from temporalcv.compare.results import list_checkpoints, load_checkpoint, save_checkpoint
from temporalcv.compare.runner import _checkpoint_key


class CountingAdapter(ForecastAdapter):
    """Predicts a constant and counts how often it is fitted."""

    def __init__(self, level: float = 0.0) -> None:
        self.level = level
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "Counting"

    @property
    def package_name(self) -> str:
        return "tests"

    def fit_predict(self, train_values: np.ndarray, test_size: int, horizon: int) -> np.ndarray:
        self.calls += 1
        return np.full(test_size, self.level)

    def get_params(self) -> dict[str, Any]:
        return {"level": self.level}


def _maes(report: Any) -> list[float]:
    return [result.models[0].get_metric("mae") for result in report.results]


def _key(dataset: Any, adapters: list[Any], **settings: Any) -> str:
    defaults = {"primary_metric": "mae", "include_dm_test": True, "aggregation_mode": "flatten"}
    return _checkpoint_key(dataset, adapters, **{**defaults, **settings})


class TestAStoredResultIsReturnedOnlyForTheSameRun:
    def test_another_model_is_not_given_the_stored_result(self, tmp_path: Path) -> None:
        dataset = create_synthetic_dataset(seed=0)
        first = run_benchmark_suite([dataset], [NaiveAdapter()], checkpoint_dir=tmp_path)
        second = run_benchmark_suite(
            [dataset], [SeasonalNaiveAdapter(season_length=4)], checkpoint_dir=tmp_path
        )
        fresh = run_benchmark_suite([dataset], [SeasonalNaiveAdapter(season_length=4)])

        assert [m.model_name for m in first.results[0].models] == ["Naive"]
        assert [m.model_name for m in second.results[0].models] == ["SeasonalNaive_4"]
        assert _maes(second) == _maes(fresh)

    def test_datasets_that_share_a_name_keep_their_own_results(self, tmp_path: Path) -> None:
        """Three synthetic series, all named ``synthetic_ar1``, as in the function's example."""
        datasets = [create_synthetic_dataset(seed=seed) for seed in range(3)]
        assert {d.metadata.name for d in datasets} == {"synthetic_ar1"}

        expected = _maes(run_benchmark_suite(datasets, [NaiveAdapter()]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            first = _maes(run_benchmark_suite(datasets, [NaiveAdapter()], checkpoint_dir=tmp_path))
            resumed = _maes(
                run_benchmark_suite(datasets, [NaiveAdapter()], checkpoint_dir=tmp_path)
            )

        assert len(set(expected)) == 3
        assert first == expected
        assert resumed == expected

    @pytest.mark.parametrize(
        "setting",
        [
            {"primary_metric": "rmse"},
            {"include_dm_test": False},
            {"aggregation_mode": "per_series_mean"},
        ],
    )
    def test_another_setting_is_not_given_the_stored_result(
        self, tmp_path: Path, setting: dict[str, Any]
    ) -> None:
        dataset = create_synthetic_dataset(seed=0)
        adapter = CountingAdapter()
        run_benchmark_suite([dataset], [adapter], checkpoint_dir=tmp_path)
        second = run_benchmark_suite([dataset], [adapter], checkpoint_dir=tmp_path, **setting)

        assert adapter.calls == 2
        assert second.results[0].primary_metric == setting.get("primary_metric", "mae")

    def test_another_parameter_of_the_same_model_is_not_given_the_stored_result(
        self, tmp_path: Path
    ) -> None:
        dataset = create_synthetic_dataset(seed=0)
        run_benchmark_suite([dataset], [CountingAdapter(level=0.0)], checkpoint_dir=tmp_path)
        second = run_benchmark_suite(
            [dataset], [CountingAdapter(level=5.0)], checkpoint_dir=tmp_path
        )
        fresh = run_benchmark_suite([dataset], [CountingAdapter(level=5.0)])

        assert second.results[0].models[0].model_params == {"level": 5.0}
        assert _maes(second) == _maes(fresh)

    def test_other_data_under_the_same_name_is_not_given_the_stored_result(
        self, tmp_path: Path
    ) -> None:
        first = run_benchmark_suite(
            [create_synthetic_dataset(seed=0)], [NaiveAdapter()], checkpoint_dir=tmp_path
        )
        second = run_benchmark_suite(
            [create_synthetic_dataset(seed=1)], [NaiveAdapter()], checkpoint_dir=tmp_path
        )
        assert _maes(first) != _maes(second)

    def test_another_package_version_is_not_given_the_stored_result(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = create_synthetic_dataset(seed=0)
        adapter = CountingAdapter()
        run_benchmark_suite([dataset], [adapter], checkpoint_dir=tmp_path)
        monkeypatch.setattr(temporalcv, "__version__", "0.0.0+other")
        run_benchmark_suite([dataset], [adapter], checkpoint_dir=tmp_path)
        assert adapter.calls == 2


class TestTheSameRunResumes:
    def test_an_identical_run_is_served_from_the_checkpoint(self, tmp_path: Path) -> None:
        datasets = [create_synthetic_dataset(seed=seed) for seed in range(2)]
        adapter = CountingAdapter(level=1.0)
        seen: list[str] = []

        def note(_current: int, _total: int, name: str) -> None:
            seen.append(name)

        first = run_benchmark_suite(datasets, [adapter], checkpoint_dir=tmp_path)
        second = run_benchmark_suite(
            datasets, [adapter], checkpoint_dir=tmp_path, progress_callback=note
        )

        assert adapter.calls == 2  # both fits belong to the first run
        assert seen == ["synthetic_ar1 (cached)", "synthetic_ar1 (cached)"]
        assert _maes(second) == _maes(first)

    def test_an_interrupted_run_recomputes_only_what_is_missing(self, tmp_path: Path) -> None:
        datasets = [create_synthetic_dataset(seed=seed) for seed in range(3)]
        adapter = CountingAdapter()
        run_benchmark_suite(datasets[:2], [adapter], checkpoint_dir=tmp_path)
        report = run_benchmark_suite(datasets, [adapter], checkpoint_dir=tmp_path)

        assert adapter.calls == 3
        assert len(report.results) == 3

    def test_the_key_is_the_same_in_another_process(self) -> None:
        """A run is resumed by a new process, so the key cannot depend on the process."""
        code = (
            "from temporalcv.benchmarks import create_synthetic_dataset\n"
            "from temporalcv.compare import SeasonalNaiveAdapter\n"
            "from temporalcv.compare.runner import _checkpoint_key\n"
            "print(_checkpoint_key(create_synthetic_dataset(seed=3),"
            " [SeasonalNaiveAdapter(season_length=4)], primary_metric='mae',"
            " include_dm_test=True, aggregation_mode='flatten'))\n"
        )
        root = str(Path(temporalcv.__file__).resolve().parents[1])
        done = subprocess.run(
            [
                sys.executable,
                "-W",
                "ignore",
                "-c",
                f"import sys; sys.path.insert(0, {root!r})\n{code}",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        here = _key(create_synthetic_dataset(seed=3), [SeasonalNaiveAdapter(season_length=4)])
        assert done.stdout.strip() == here
        assert len(here) == 64 and int(here, 16) >= 0


class TestTheKey:
    dataset = create_synthetic_dataset(seed=0)

    def test_it_changes_with_each_input(self) -> None:
        base = _key(self.dataset, [NaiveAdapter()])
        others = [
            _key(create_synthetic_dataset(seed=1), [NaiveAdapter()]),
            _key(create_synthetic_dataset(seed=0, horizon=3), [NaiveAdapter()]),
            _key(self.dataset, [SeasonalNaiveAdapter(season_length=4)]),
            _key(self.dataset, [NaiveAdapter(), SeasonalNaiveAdapter(season_length=4)]),
            _key(self.dataset, [NaiveAdapter()], primary_metric="rmse"),
            _key(self.dataset, [NaiveAdapter()], include_dm_test=False),
            _key(self.dataset, [NaiveAdapter()], aggregation_mode="per_series_median"),
        ]
        assert len({base, *others}) == len(others) + 1

    def test_the_order_of_the_adapters_is_part_of_it(self) -> None:
        """The order decides the order of the models in the result."""
        a, b = NaiveAdapter(), SeasonalNaiveAdapter(season_length=4)
        assert _key(self.dataset, [a, b]) != _key(self.dataset, [b, a])

    def test_equal_inputs_give_the_same_key(self) -> None:
        again = create_synthetic_dataset(seed=0)
        assert _key(self.dataset, [CountingAdapter(2.0)]) == _key(again, [CountingAdapter(2.0)])

    def test_parameters_that_are_arrays_or_objects_are_hashed(self) -> None:
        class WithArray(CountingAdapter):
            def __init__(self, weights: np.ndarray) -> None:
                super().__init__()
                self.weights = weights

            def get_params(self) -> dict[str, Any]:
                return {"weights": self.weights, "where": Path("a/b"), "kinds": {"x", "y"}}

        one = _key(self.dataset, [WithArray(np.array([1.0, 2.0]))])
        same = _key(self.dataset, [WithArray(np.array([1.0, 2.0]))])
        other = _key(self.dataset, [WithArray(np.array([1.0, 2.5]))])
        assert one == same != other


class TestCheckpointFiles:
    def _result(self) -> Any:
        return run_benchmark_suite([create_synthetic_dataset(seed=0)], [NaiveAdapter()]).results[0]

    def test_a_checkpoint_without_a_key_is_ignored_with_a_warning(self, tmp_path: Path) -> None:
        """A file written by 2.5.0 does not say which data and settings it holds."""
        dataset = create_synthetic_dataset(seed=0)
        stale = run_benchmark_suite([dataset], [SeasonalNaiveAdapter(season_length=4)]).results[0]
        old_file = save_checkpoint(stale, checkpoint_dir=tmp_path, dataset_name="synthetic_ar1")
        assert old_file.name == "synthetic_ar1.json"

        with pytest.warns(UserWarning, match=r"synthetic_ar1\.json.*no key"):
            report = run_benchmark_suite([dataset], [NaiveAdapter()], checkpoint_dir=tmp_path)

        assert [m.model_name for m in report.results[0].models] == ["Naive"]

    def test_load_checkpoint_refuses_a_key_that_differs(self, tmp_path: Path) -> None:
        path = save_checkpoint(
            self._result(), checkpoint_dir=tmp_path, dataset_name="synthetic_ar1", key="a" * 64
        )

        assert load_checkpoint(path, key="a" * 64) is not None
        with pytest.warns(UserWarning, match=path.name):
            assert load_checkpoint(path, key="b" * 64) is None

    def test_load_checkpoint_refuses_a_keyless_file_when_a_key_is_expected(
        self, tmp_path: Path
    ) -> None:
        path = save_checkpoint(
            self._result(), checkpoint_dir=tmp_path, dataset_name="synthetic_ar1"
        )
        with pytest.warns(UserWarning, match="no key"):
            assert load_checkpoint(path, key="a" * 64) is None

    def test_without_a_key_the_functions_behave_as_before(self, tmp_path: Path) -> None:
        result = self._result()
        path = save_checkpoint(result, checkpoint_dir=tmp_path, dataset_name="Synthetic AR1/weekly")

        assert path == tmp_path / "synthetic_ar1_weekly.json"
        loaded = load_checkpoint(path)
        assert loaded is not None
        assert loaded.models[0].metrics == result.models[0].metrics
        assert load_checkpoint(tmp_path / "missing.json") is None

    def test_the_file_name_carries_the_start_of_the_key(self, tmp_path: Path) -> None:
        digest = "0f" * 8 + "a" * 48
        path = save_checkpoint(
            self._result(), checkpoint_dir=tmp_path, dataset_name="synthetic_ar1", key=digest
        )

        assert path.name == "synthetic_ar1-0f0f0f0f0f0f0f0f.json"
        assert json.loads(path.read_text())["checkpoint_key"] == digest

    def test_list_checkpoints_names_each_dataset_once(self, tmp_path: Path) -> None:
        result = self._result()
        save_checkpoint(result, checkpoint_dir=tmp_path, dataset_name="synthetic_ar1", key="a" * 64)
        save_checkpoint(result, checkpoint_dir=tmp_path, dataset_name="synthetic_ar1", key="b" * 64)
        save_checkpoint(result, checkpoint_dir=tmp_path, dataset_name="other")

        assert sorted(list_checkpoints(tmp_path)) == ["Other", "Synthetic Ar1"]

    def test_a_key_that_is_not_a_sha256_digest_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="64 hexadecimal"):
            save_checkpoint(
                self._result(), checkpoint_dir=tmp_path, dataset_name="synthetic_ar1", key="abc"
            )
