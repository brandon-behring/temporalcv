"""
Compare Runner Module.

Provides functions to run model comparisons and benchmark suites.

Example
-------
>>> from temporalcv.compare import run_comparison, run_benchmark_suite
>>> from temporalcv.compare.adapters import NaiveAdapter, StatsforecastAdapter
>>> from temporalcv.benchmarks import create_synthetic_dataset
>>>
>>> dataset = create_synthetic_dataset()
>>> adapters = [NaiveAdapter(), StatsforecastAdapter("AutoARIMA")]
>>> result = run_comparison(dataset, adapters)
>>> print(result.best_model)
Naive
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from collections.abc import Callable
from pathlib import Path, PurePath
from typing import Any, Literal, Protocol

import numpy as np

from temporalcv._stacklevel import find_stack_level

logger = logging.getLogger(__name__)

from temporalcv._keyword_only import keyword_only_after
from temporalcv._validation import check_option
from temporalcv.compare.base import (
    ComparisonReport,
    ComparisonResult,
    ModelResult,
    _best_model_by_metric,
    _higher_is_better,
    compute_comparison_metrics,
)
from temporalcv.protocols import SupportsForecast

_AGGREGATION_MODES = ("flatten", "per_series_mean", "per_series_median")

# =============================================================================
# Dataset Protocol (for type checking)
# =============================================================================


class Dataset(Protocol):
    """Protocol for benchmark datasets."""

    @property
    def metadata(self) -> Any:
        """Return dataset metadata."""
        ...

    @property
    def values(self) -> np.ndarray:
        """Return dataset values."""
        ...

    def get_train_test_split(self) -> tuple[np.ndarray, np.ndarray]:
        """Return train/test split."""
        ...


# =============================================================================
# Comparison Functions
# =============================================================================


def _score(model_name: str, predictions: np.ndarray, actuals: np.ndarray) -> dict[str, float]:
    """Return one model's comparison metrics; an input error names the model."""
    try:
        return compute_comparison_metrics(predictions=predictions, actuals=actuals)
    except ValueError as exc:
        raise ValueError(f"{model_name} cannot be scored: {exc}") from exc


@keyword_only_after(2)
def run_comparison(
    dataset: Dataset,
    adapters: list[SupportsForecast],
    primary_metric: str = "mae",
    include_dm_test: bool = True,
    aggregation_mode: Literal["flatten", "per_series_mean", "per_series_median"] = "flatten",
) -> ComparisonResult:
    """
    Compare multiple models on a single dataset.

    Parameters
    ----------
    dataset : Dataset
        Dataset to evaluate on (must have train/test split)
    adapters : list[SupportsForecast]
        Model adapters to compare
    primary_metric : str, default="mae"
        Metric to use for ranking models: one of ``mae``, ``rmse``, ``mape``
        (lower is better) or ``direction_accuracy`` (higher is better)
    include_dm_test : bool, default=True
        Whether to run Diebold-Mariano test between best and other models
    aggregation_mode : {"flatten", "per_series_mean", "per_series_median"}, default="flatten"
        How to aggregate metrics for multi-series datasets:

        - ``"flatten"``: Concatenate all series, compute single metric (default)
        - ``"per_series_mean"``: Compute metric per series, return mean
        - ``"per_series_median"``: Compute metric per series, return median

        .. versionadded:: 1.0.0

    Returns
    -------
    ComparisonResult
        Comparison result with model rankings

    Raises
    ------
    ValueError
        If adapters list is empty, the dataset cannot be split, or a model's
        predictions cannot be scored against the test set (wrong shape or
        length, empty, or NaN on either side); the message names the model

    Example
    -------
    >>> from temporalcv.compare.adapters import NaiveAdapter
    >>> from temporalcv.benchmarks import create_synthetic_dataset
    >>> dataset = create_synthetic_dataset()
    >>> result = run_comparison(dataset, [NaiveAdapter()])
    >>> print(f"Best model: {result.best_model}")
    Best model: Naive
    """
    check_option("aggregation_mode", aggregation_mode, _AGGREGATION_MODES)
    if not adapters:
        raise ValueError("adapters list cannot be empty")

    # Get train/test split
    train, test = dataset.get_train_test_split()
    test_size = len(test) if test.ndim == 1 else test.shape[-1]
    horizon = dataset.metadata.horizon

    # Run each adapter
    model_results: list[ModelResult] = []

    for adapter in adapters:
        start_time = time.perf_counter()

        try:
            predictions = adapter.fit_predict(train, test_size, horizon)
        except Exception as e:
            # Log error but continue with other models
            logger.warning("%s failed: %s", adapter.model_name, e)
            continue

        elapsed = time.perf_counter() - start_time

        # Compute metrics based on aggregation mode
        if aggregation_mode == "flatten":
            # Flatten test for comparison if multi-series
            test_flat = test.flatten() if test.ndim > 1 else test
            pred_flat = predictions.flatten() if predictions.ndim > 1 else predictions

            # Validate prediction/test alignment
            if len(test_flat) != len(pred_flat):
                raise ValueError(
                    f"{adapter.model_name} returned {len(pred_flat)} predictions, "
                    f"expected {len(test_flat)} (test_size). "
                    f"Check adapter implementation."
                )

            metrics = _score(adapter.model_name, pred_flat, test_flat)

        else:
            # Per-series aggregation
            if test.ndim == 1:
                # Single series - just compute directly
                metrics = _score(adapter.model_name, predictions, test)
            else:
                # Multi-series: compute per series, then aggregate
                n_series = test.shape[0]

                # Validate shape alignment
                if predictions.shape != test.shape:
                    raise ValueError(
                        f"{adapter.model_name} returned shape {predictions.shape}, "
                        f"expected {test.shape}. Check adapter implementation."
                    )

                # Compute metrics for each series
                series_metrics: list[dict[str, float]] = []
                for i in range(n_series):
                    series_metrics.append(_score(adapter.model_name, predictions[i], test[i]))

                # Aggregate across series
                agg_func = np.mean if aggregation_mode == "per_series_mean" else np.median
                metrics = {}
                for key in series_metrics[0].keys():
                    values = [sm[key] for sm in series_metrics]
                    metrics[key] = float(agg_func(values))

        model_results.append(
            ModelResult(
                model_name=adapter.model_name,
                package=adapter.package_name,
                metrics=metrics,
                predictions=predictions,
                runtime_seconds=elapsed,
                model_params=adapter.get_params(),
            )
        )

    if not model_results:
        raise ValueError("All adapters failed to produce results")

    # Compute DM tests first: the best model is needed before the frozen result is built.
    statistical_tests = None
    if include_dm_test and len(model_results) > 1:
        best_model = _best_model_by_metric(model_results, primary_metric)
        statistical_tests = _run_dm_tests(model_results, test, best_model, horizon=horizon)

    return ComparisonResult(
        dataset_name=dataset.metadata.name,
        models=model_results,
        primary_metric=primary_metric,
        statistical_tests=statistical_tests,
    )


def _run_dm_tests(
    model_results: list[ModelResult],
    test: np.ndarray,
    best_model: str,
    horizon: int = 1,
) -> dict[str, Any]:
    """
    Run Diebold-Mariano tests comparing best model to others.

    Parameters
    ----------
    model_results : list[ModelResult]
        All model results
    test : np.ndarray
        Actual test values
    best_model : str
        Name of best model
    horizon : int, default=1
        Forecast horizon (for HAC variance adjustment)

    Returns
    -------
    dict
        DM test results for each comparison
    """
    try:
        from temporalcv.statistical_tests import dm_test
    except ImportError:
        return {"error": "statistical_tests module not available"}

    # Find best model predictions
    best_preds = None
    for result in model_results:
        if result.model_name == best_model:
            best_preds = result.predictions
            break

    if best_preds is None:
        return {"error": f"Best model {best_model} not found"}

    # Flatten arrays
    test_flat = test.flatten() if test.ndim > 1 else test
    best_flat = best_preds.flatten() if best_preds.ndim > 1 else best_preds

    dm_results: dict[str, Any] = {}

    for result in model_results:
        if result.model_name == best_model:
            continue

        other_preds = result.predictions
        other_flat = other_preds.flatten() if other_preds.ndim > 1 else other_preds

        # Align lengths
        min_len = min(len(test_flat), len(best_flat), len(other_flat))

        try:
            # Errors = actual - predicted (positive means underprediction)
            dm_result = dm_test(
                errors_1=test_flat[:min_len] - best_flat[:min_len],
                errors_2=test_flat[:min_len] - other_flat[:min_len],
                horizon=horizon,
                loss="absolute",
            )
            dm_results[result.model_name] = {
                "statistic": dm_result.statistic,
                "p_value": dm_result.pvalue,
                "significant": dm_result.pvalue < 0.05,
            }
        except ValueError as e:
            # Expected: insufficient samples, invalid inputs
            dm_results[result.model_name] = {"error": str(e)}
        except Exception as e:
            # Unexpected error - warn but don't crash
            warnings.warn(
                f"Unexpected error in DM test for {result.model_name}: {type(e).__name__}: {e}. "
                "This may indicate a bug - please report.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
            dm_results[result.model_name] = {"error": f"Unexpected: {type(e).__name__}: {e}"}

    return dm_results


def _array_digest(values: object) -> dict[str, Any]:
    """
    Return the type, the shape and a SHA-256 digest of an array's contents.

    Examples
    --------
    >>> digest = _array_digest(np.array([1.0, 2.0]))
    >>> digest["dtype"], digest["shape"], len(digest["sha256"])
    ('float64', [2], 64)
    >>> digest == _array_digest([1.0, 2.0]), digest == _array_digest([1.0, 2.5])
    (True, False)
    """
    arr = np.asarray(values)
    if arr.dtype == object:
        # The bytes of an object array are pointers; hash what the objects say instead.
        data = repr(arr.tolist()).encode("utf-8")
    else:
        data = np.ascontiguousarray(arr).tobytes()
    return {
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _canonical(value: object) -> Any:
    """
    Return a JSON-serializable form of ``value`` that is the same in every process.

    Arrays become their digest, NumPy scalars become Python numbers, mappings get
    string keys, and sets are sorted. Any other object becomes its type and ``repr``.
    If that ``repr`` holds a memory address, the key differs from run to run and the
    checkpoint is recomputed: a stale result is never returned.

    Examples
    --------
    >>> _canonical({"b": (1, np.float64(2.5)), "a": {"y", "x"}})
    {'b': [1, 2.5], 'a': ["'x'", "'y'"]}
    """
    if isinstance(value, np.generic):
        # First: np.float64 is also a float, and would pass the next test unchanged.
        return value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.ndarray):
        return {"__ndarray__": _array_digest(value)}
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(repr(v) for v in value)
    if isinstance(value, PurePath):
        return value.as_posix()
    return f"{type(value).__module__}.{type(value).__qualname__}:{value!r}"


def _checkpoint_key(
    dataset: Dataset,
    adapters: list[SupportsForecast],
    *,
    primary_metric: str,
    include_dm_test: bool,
    aggregation_mode: str,
) -> str:
    """
    Return the SHA-256 key of one comparison: what its result is computed from.

    The key covers the dataset's name and horizon, the training and test arrays that
    ``get_train_test_split`` returns, each adapter's class, names and parameters in
    the order given, the three settings, and the version of temporalcv. A checkpoint
    is used only by a run with the same key.

    Examples
    --------
    >>> from temporalcv.benchmarks import create_synthetic_dataset
    >>> from temporalcv.compare.base import NaiveAdapter
    >>> settings = dict(primary_metric="mae", include_dm_test=True, aggregation_mode="flatten")
    >>> one = _checkpoint_key(create_synthetic_dataset(rng=0), [NaiveAdapter()], **settings)
    >>> two = _checkpoint_key(create_synthetic_dataset(rng=1), [NaiveAdapter()], **settings)
    >>> len(one), one == two
    (64, False)
    """
    import temporalcv

    train, test = dataset.get_train_test_split()
    payload = {
        "temporalcv_version": getattr(temporalcv, "__version__", "unknown"),
        "dataset": {
            "name": dataset.metadata.name,
            "horizon": _canonical(dataset.metadata.horizon),
            "train": _array_digest(train),
            "test": _array_digest(test),
        },
        "adapters": [
            {
                "class": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
                "model_name": adapter.model_name,
                "package_name": adapter.package_name,
                "params": _canonical(adapter.get_params()),
            }
            for adapter in adapters
        ],
        "primary_metric": primary_metric,
        "include_dm_test": bool(include_dm_test),
        "aggregation_mode": aggregation_mode,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@keyword_only_after(2)
def run_benchmark_suite(
    datasets: list[Dataset],
    adapters: list[SupportsForecast],
    primary_metric: str = "mae",
    include_dm_test: bool = True,
    aggregation_mode: Literal["flatten", "per_series_mean", "per_series_median"] = "flatten",
    progress_callback: Callable[[int, int, str], None] | None = None,
    checkpoint_dir: Path | None = None,
) -> ComparisonReport:
    """
    Run model comparison across multiple datasets.

    Parameters
    ----------
    datasets : list[Dataset]
        Datasets to evaluate
    adapters : list[SupportsForecast]
        Model adapters to compare
    primary_metric : str, default="mae"
        Metric to use for ranking
    include_dm_test : bool, default=True
        Whether to run statistical tests
    aggregation_mode : {"flatten", "per_series_mean", "per_series_median"}, default="flatten"
        How to aggregate metrics for multi-series datasets.
        See ``run_comparison`` for details.

        .. versionadded:: 1.0.0
    progress_callback : callable, optional
        Callback function called after each dataset completes.
        Signature: ``callback(current: int, total: int, dataset_name: str)``

        .. versionadded:: 1.0.0
    checkpoint_dir : Path, optional
        Directory to save checkpoints after each dataset. A later call with the
        same directory resumes an interrupted run: a dataset whose checkpoint is
        found is not computed again.

        A checkpoint is found by a key, not by the dataset's name alone. The key
        is a hash of the dataset's name, horizon and train and test values, of
        each adapter's class, names and parameters, of ``primary_metric``,
        ``include_dm_test`` and ``aggregation_mode``, and of the version of
        temporalcv. A run that differs in any of these computes its own result
        and writes its own file. A checkpoint file without a key, as written
        until 2.5.0, is not used, and a warning names it.

        .. versionadded:: 1.0.0

        .. versionchanged:: 2.6.0
           Until 2.5.0 a checkpoint was found by the dataset's name alone, so a
           run with other models, settings or data returned the stored result.

    Returns
    -------
    ComparisonReport
        Full comparison report with summary

    Examples
    --------
    >>> from temporalcv.compare.adapters import NaiveAdapter
    >>> from temporalcv.benchmarks import create_synthetic_dataset
    >>> datasets = [create_synthetic_dataset(rng=i) for i in range(3)]
    >>> report = run_benchmark_suite(datasets, [NaiveAdapter()])
    >>> report.summary["n_datasets"]
    3

    With progress callback:

    >>> def on_progress(current, total, name):
    ...     print(f"[{current}/{total}] Completed {name}")
    >>> report = run_benchmark_suite(
    ...     datasets, [NaiveAdapter()], progress_callback=on_progress
    ... )
    [1/3] Completed synthetic_ar1
    [2/3] Completed synthetic_ar1
    [3/3] Completed synthetic_ar1
    """
    check_option("aggregation_mode", aggregation_mode, _AGGREGATION_MODES)
    if not datasets:
        raise ValueError("datasets list cannot be empty")
    if not adapters:
        raise ValueError("adapters list cannot be empty")

    # Import checkpoint functions if needed
    if checkpoint_dir is not None:
        from temporalcv.compare.results import _checkpoint_path, load_checkpoint, save_checkpoint

        checkpoint_dir = Path(checkpoint_dir)

    results: list[ComparisonResult] = []
    total = len(datasets)

    for idx, dataset in enumerate(datasets):
        dataset_name = dataset.metadata.name

        # Check for existing checkpoint
        key: str | None = None
        if checkpoint_dir is not None:
            try:
                key = _checkpoint_key(
                    dataset,
                    adapters,
                    primary_metric=primary_metric,
                    include_dm_test=include_dm_test,
                    aggregation_mode=aggregation_mode,
                )
            except Exception as e:
                # The dataset cannot be read, so it cannot be compared either.
                logger.warning("Failed on dataset %s: %s", dataset_name, e)
                continue

            # The file of this key, then the file name used until 2.5.0. A file with
            # another key or without one is not used; load_checkpoint warns and names it.
            cached_result = None
            for checkpoint_path in (
                _checkpoint_path(checkpoint_dir, dataset_name, key),
                _checkpoint_path(checkpoint_dir, dataset_name),
            ):
                cached_result = load_checkpoint(checkpoint_path, key=key)
                if cached_result is not None:
                    break
            if cached_result is not None:
                logger.info("Loaded checkpoint for %s", dataset_name)
                results.append(cached_result)
                if progress_callback:
                    progress_callback(idx + 1, total, f"{dataset_name} (cached)")
                continue

        try:
            result = run_comparison(
                dataset=dataset,
                adapters=adapters,
                primary_metric=primary_metric,
                include_dm_test=include_dm_test,
                aggregation_mode=aggregation_mode,
            )
            results.append(result)

            # Save checkpoint
            if checkpoint_dir is not None:
                save_checkpoint(
                    result, checkpoint_dir=checkpoint_dir, dataset_name=dataset_name, key=key
                )
                logger.debug("Saved checkpoint for %s", dataset_name)

        except Exception as e:
            logger.warning("Failed on dataset %s: %s", dataset_name, e)
            continue

        # Call progress callback
        if progress_callback:
            progress_callback(idx + 1, total, dataset_name)

    if not results:
        raise ValueError("All datasets failed to produce results")

    return ComparisonReport(results=results)


@keyword_only_after(2)
def compare_to_baseline(
    dataset: Dataset,
    adapter: SupportsForecast,
    baseline_adapter: SupportsForecast | None = None,
    primary_metric: str = "mae",
) -> dict[str, Any]:
    """
    Compare a single model to a baseline.

    Parameters
    ----------
    dataset : Dataset
        Dataset to evaluate
    adapter : SupportsForecast
        Model adapter to evaluate
    baseline_adapter : SupportsForecast, optional
        Baseline to compare against. Default: NaiveAdapter
    primary_metric : str, default="mae"
        Metric to use for comparison. ``direction_accuracy`` is read as
        higher-is-better; every other metric as an error, where lower is
        better.

    Returns
    -------
    dict
        Comparison results. ``improvement_pct`` is the model's gain over the
        baseline as a percentage of the size of the baseline's value, and is
        positive exactly when ``model_is_better`` is true: a lower error, or
        a higher direction accuracy. When the baseline's value is 0 it is 0
        for an equal model and plus or minus infinity otherwise.

    Example
    -------
    >>> from temporalcv.compare import SeasonalNaiveAdapter
    >>> from temporalcv.benchmarks import create_synthetic_dataset
    >>> dataset = create_synthetic_dataset()
    >>> my_adapter = SeasonalNaiveAdapter(season_length=52)
    >>> result = compare_to_baseline(dataset, my_adapter)
    >>> result["baseline_name"]
    'Naive'
    >>> isinstance(result["improvement_pct"], float)
    True
    """
    from temporalcv.compare.base import NaiveAdapter

    if baseline_adapter is None:
        baseline_adapter = NaiveAdapter()

    comparison = run_comparison(
        dataset=dataset,
        adapters=[baseline_adapter, adapter],
        primary_metric=primary_metric,
        include_dm_test=True,
    )

    # Extract metrics
    baseline_result = None
    model_result = None

    for result in comparison.models:
        if result.model_name == baseline_adapter.model_name:
            baseline_result = result
        elif result.model_name == adapter.model_name:
            model_result = result

    if baseline_result is None or model_result is None:
        raise ValueError("Could not find both baseline and model results")

    baseline_metric = baseline_result.get_metric(primary_metric)
    model_metric = model_result.get_metric(primary_metric)

    # The gain is positive when the model is the better one: a lower error,
    # or a higher value of a metric where higher is better.
    if _higher_is_better(primary_metric):
        gain = model_metric - baseline_metric
    else:
        gain = baseline_metric - model_metric

    if baseline_metric != 0:
        improvement_pct = gain / abs(baseline_metric) * 100
    elif gain == 0:
        improvement_pct = 0.0
    else:
        improvement_pct = float("inf") if gain > 0 else float("-inf")

    return {
        "model_name": adapter.model_name,
        "baseline_name": baseline_adapter.model_name,
        f"model_{primary_metric}": model_metric,
        f"baseline_{primary_metric}": baseline_metric,
        "improvement_pct": improvement_pct,
        "model_is_better": gain > 0,
        "statistical_tests": comparison.statistical_tests,
    }


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    "run_comparison",
    "run_benchmark_suite",
    "compare_to_baseline",
]
