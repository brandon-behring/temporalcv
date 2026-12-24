"""
Result Serialization for Benchmark Comparison.

Provides JSON serialization and metadata collection for benchmark results.

Example
-------
>>> import tempfile
>>> from pathlib import Path
>>> from temporalcv.compare.results import save_benchmark_results, load_benchmark_results
>>> from temporalcv.compare import run_benchmark_suite, NaiveAdapter
>>> from temporalcv.benchmarks import create_synthetic_dataset
>>>
>>> datasets = [create_synthetic_dataset(seed=i) for i in range(2)]
>>> report = run_benchmark_suite(datasets, [NaiveAdapter()])
>>> with tempfile.TemporaryDirectory() as tmp:
...     path = Path(tmp) / "results.json"
...     save_benchmark_results(report, path=path)
...     loaded_report, metadata = load_benchmark_results(path)
>>> loaded_report.summary["n_datasets"]
2
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import re
import sys
import uuid
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._stacklevel import find_stack_level
from temporalcv.compare.base import (
    ComparisonReport,
    ComparisonResult,
    ModelResult,
)


@keyword_only_after(0)
def create_run_metadata(
    models: list[str] | None = None,
    datasets: list[str] | None = None,
) -> dict[str, Any]:
    """
    Create metadata for a benchmark run.

    Captures environment information for reproducibility.

    Parameters
    ----------
    models : list[str], optional
        List of model names being compared
    datasets : list[str], optional
        List of dataset names being evaluated

    Returns
    -------
    dict[str, Any]
        Metadata dictionary with:
        - run_id: Unique identifier
        - timestamp: ISO 8601 timestamp
        - temporalcv_version: Package version
        - python_version: Python version
        - platform: OS platform
        - cpu_count: Number of CPUs
        - models: List of model names (if provided)
        - datasets: List of dataset names (if provided)
    """
    import temporalcv

    metadata: dict[str, Any] = {
        "run_id": str(uuid.uuid4())[:8],
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "temporalcv_version": getattr(temporalcv, "__version__", "unknown"),
        "python_version": sys.version.split()[0],
        "platform": platform.system(),
        "cpu_count": os.cpu_count() or 1,
    }

    if models:
        metadata["models"] = models
    if datasets:
        metadata["datasets"] = datasets

    return metadata


def _serialize_report(report: ComparisonReport) -> dict[str, Any]:
    """
    Serialize ComparisonReport to JSON-compatible dictionary.

    Parameters
    ----------
    report : ComparisonReport
        Report to serialize

    Returns
    -------
    dict[str, Any]
        JSON-serializable dictionary
    """
    serialized_results = []
    for result in report.results:
        serialized_models = []
        for model in result.models:
            model_dict = model.to_dict()
            # Note: predictions are excluded from serialization (too large)
            # They can be reconstructed by re-running
            serialized_models.append(model_dict)

        result_dict = {
            "dataset_name": result.dataset_name,
            "models": serialized_models,
            "primary_metric": result.primary_metric,
            "best_model": result.best_model,
            "statistical_tests": result.statistical_tests,
        }
        serialized_results.append(result_dict)

    return {
        "results": serialized_results,
        "summary": report.summary,
    }


def _deserialize_report(data: dict[str, Any]) -> ComparisonReport:
    """
    Deserialize dictionary to ComparisonReport.

    Parameters
    ----------
    data : dict[str, Any]
        Serialized report data

    Returns
    -------
    ComparisonReport
        Reconstructed report (without predictions array)
    """
    results = []
    for result_data in data["results"]:
        models = []
        for model_data in result_data["models"]:
            # Create ModelResult without predictions (set to empty array)
            model = ModelResult(
                model_name=model_data["model_name"],
                package=model_data["package"],
                metrics=model_data["metrics"],
                predictions=np.array([]),  # Placeholder
                runtime_seconds=model_data["runtime_seconds"],
                model_params=model_data.get("model_params"),
            )
            models.append(model)

        # Create ComparisonResult
        # Note: We need to set best_model after creation since __post_init__ computes it
        result = ComparisonResult(
            dataset_name=result_data["dataset_name"],
            models=models,
            primary_metric=result_data["primary_metric"],
            statistical_tests=result_data.get("statistical_tests"),
        )
        # Override best_model to match saved value (in case of tie-breaking differences)
        object.__setattr__(result, "best_model", result_data["best_model"])
        results.append(result)

    return ComparisonReport(results=results, summary=data.get("summary", {}))


@keyword_only_after(1)
def save_benchmark_results(
    report: ComparisonReport,
    path: Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Save benchmark results to JSON file.

    Parameters
    ----------
    report : ComparisonReport
        Results to save
    path : Path
        Output file path (should end in .json)
    metadata : dict, optional
        Additional metadata (from create_run_metadata)

    Raises
    ------
    ValueError
        If path doesn't end with .json
    """
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError(f"Output path must end with .json, got: {path}")

    # Ensure parent directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": metadata or create_run_metadata(),
        "report": _serialize_report(report),
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=_json_default)


def load_benchmark_results(path: Path) -> tuple[ComparisonReport, dict[str, Any]]:
    """
    Load benchmark results from JSON file.

    Parameters
    ----------
    path : Path
        Input file path

    Returns
    -------
    tuple[ComparisonReport, dict]
        Loaded report and metadata

    Raises
    ------
    FileNotFoundError
        If file doesn't exist
    ValueError
        If file format is invalid
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if "report" not in data:
        raise ValueError(f"Invalid results file format: missing 'report' key in {path}")

    report = _deserialize_report(data["report"])
    metadata = data.get("metadata", {})

    return report, metadata


def _json_default(obj: Any) -> Any:
    """
    JSON encoder for numpy types and other special objects.

    Parameters
    ----------
    obj : Any
        Object to encode

    Returns
    -------
    Any
        JSON-serializable representation

    Raises
    ------
    TypeError
        If object cannot be serialized
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# A checkpoint key is a SHA-256 digest. Its first 16 characters go into the file name,
# so that runs with other data or settings write other files; the whole key is stored
# in the file and compared on load.
_KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
_KEY_CHARS_IN_NAME = 16
_KEYED_STEM = re.compile(rf"(?P<name>.*)-[0-9a-f]{{{_KEY_CHARS_IN_NAME}}}")


def _checkpoint_path(checkpoint_dir: Path, dataset_name: str, key: str | None = None) -> Path:
    """
    Return the file a checkpoint of ``dataset_name`` is written to.

    Without a key the name is the one 2.5.0 used. With a key the first 16 characters
    of the key follow the dataset's name.

    Examples
    --------
    >>> _checkpoint_path(Path("ckpt"), "M4 Weekly").as_posix()
    'ckpt/m4_weekly.json'
    >>> _checkpoint_path(Path("ckpt"), "M4 Weekly", "ab" * 32).as_posix()
    'ckpt/m4_weekly-abababababababab.json'
    """
    safe_name = dataset_name.replace("/", "_").replace(" ", "_").lower()
    if key is None:
        return Path(checkpoint_dir) / f"{safe_name}.json"
    if not isinstance(key, str) or _KEY_PATTERN.fullmatch(key) is None:
        raise ValueError(
            f"key must be a SHA-256 digest of 64 hexadecimal characters (lower case), got {key!r}"
        )
    return Path(checkpoint_dir) / f"{safe_name}-{key[:_KEY_CHARS_IN_NAME]}.json"


@keyword_only_after(1)
def save_checkpoint(
    result: ComparisonResult,
    checkpoint_dir: Path,
    dataset_name: str,
    *,
    key: str | None = None,
) -> Path:
    """
    Save a single dataset result as a checkpoint.

    Parameters
    ----------
    result : ComparisonResult
        Result to checkpoint
    checkpoint_dir : Path
        Directory for checkpoints
    dataset_name : str
        Name of the dataset (used for filename)
    key : str, optional
        A SHA-256 digest (64 hexadecimal characters) that identifies what the result
        was computed from. ``run_benchmark_suite`` passes a digest of the data, the
        adapters with their parameters, the settings and the package version. The key
        is stored in the file, and its first 16 characters are added to the file name.

        .. versionadded:: 2.6.0

    Returns
    -------
    Path
        Path to saved checkpoint

    Raises
    ------
    ValueError
        If ``key`` is given and is not a SHA-256 digest.

    Examples
    --------
    >>> import tempfile
    >>> from temporalcv.benchmarks import create_synthetic_dataset
    >>> from temporalcv.compare import NaiveAdapter, run_comparison
    >>> result = run_comparison(create_synthetic_dataset(), [NaiveAdapter()])
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = save_checkpoint(
    ...         result, checkpoint_dir=Path(tmp), dataset_name="synthetic_ar1", key="ab" * 32
    ...     )
    ...     same = load_checkpoint(path, key="ab" * 32)
    >>> path.name
    'synthetic_ar1-abababababababab.json'
    >>> same.best_model
    'Naive'
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_path = _checkpoint_path(checkpoint_dir, dataset_name, key)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # A report of this single result, in the format of save_benchmark_results.
    output: dict[str, Any] = {
        "metadata": create_run_metadata(),
        "report": _serialize_report(ComparisonReport(results=[result])),
    }
    if key is not None:
        output["checkpoint_key"] = key

    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=_json_default)

    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    *,
    key: str | None = None,
) -> ComparisonResult | None:
    """
    Load a single dataset result from checkpoint.

    Parameters
    ----------
    checkpoint_path : Path
        Path to checkpoint file
    key : str, optional
        The key the checkpoint must carry (see :func:`save_checkpoint`). A file with
        another key, or without one, is not used: the function warns, naming the
        file, and returns ``None``. Without ``key`` the file is loaded as it is.

        .. versionadded:: 2.6.0

    Returns
    -------
    ComparisonResult or None
        Loaded result, or None if the checkpoint doesn't exist or does not carry
        the expected key

    Warns
    -----
    UserWarning
        If ``key`` is given and the file holds another key or none.

    Examples
    --------
    >>> load_checkpoint(Path("no_such_directory") / "no_such_checkpoint.json") is None
    True
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        return None

    if key is not None:
        with open(checkpoint_path, encoding="utf-8") as f:
            stored = json.load(f).get("checkpoint_key")
        if stored != key:
            if stored is None:
                why = (
                    "has no key, so it does not say which data, models and settings "
                    "it was computed from (temporalcv wrote such files until 2.5.0)"
                )
            else:
                why = (
                    "holds another key: it was computed from other data, models or "
                    "settings, or by another version of temporalcv"
                )
            warnings.warn(
                f"Checkpoint {checkpoint_path} {why}. It is not used; delete it to "
                f"silence this warning.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
            return None

    report, _ = load_benchmark_results(checkpoint_path)
    if report.results:
        return report.results[0]
    return None


def list_checkpoints(checkpoint_dir: Path) -> list[str]:
    """
    List available checkpoints in a directory.

    Parameters
    ----------
    checkpoint_dir : Path
        Directory containing checkpoints

    Returns
    -------
    list[str]
        Dataset names with available checkpoints, each once, in sorted order. A
        dataset that has checkpoints for several keys is listed once.

    Examples
    --------
    >>> list_checkpoints(Path("no_such_directory"))
    []
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return []

    names: set[str] = set()
    for path in checkpoint_dir.glob("*.json"):
        keyed = _KEYED_STEM.fullmatch(path.stem)
        stem = keyed.group("name") if keyed else path.stem
        # Extract dataset name from filename
        names.add(stem.replace("_", " ").title())

    return sorted(names)


__all__ = [
    "create_run_metadata",
    "save_benchmark_results",
    "load_benchmark_results",
    "save_checkpoint",
    "load_checkpoint",
    "list_checkpoints",
]
