"""
Walk-Forward Cross-Validation Module.

Provides sklearn-compatible temporal cross-validation with gap enforcement
for h-step forecasting scenarios.

Knowledge Tiers
---------------
[T1] Walk-forward validation is the standard for time-series (Tashman 2000)
[T1] Gap >= horizon prevents information leakage for h-step forecasts
[T1] Expanding window vs sliding window are both valid approaches (Tashman 2000)
[T2] Gap enforcement: train[-1] + gap < test[0] prevents lookahead
[T2] sklearn TimeSeriesSplit-compatible API for ecosystem integration
[T3] Minimum window size and test size not rigorously validated

Example
-------
>>> import numpy as np
>>> from temporalcv import WalkForwardCV
>>> from sklearn.model_selection import cross_val_score
>>> from sklearn.linear_model import Ridge
>>>
>>> rng = np.random.default_rng(0)
>>> X = rng.standard_normal((300, 3))
>>> y = X[:, 0] * 0.5 + rng.standard_normal(300) * 0.1
>>>
>>> # horizon=2 enforces a 2-step gap; sliding window needs window_size
>>> cv = WalkForwardCV(
...     n_splits=5, horizon=2, window_type="sliding", window_size=104, test_size=10
... )
>>> scores = cross_val_score(Ridge(), X, y, cv=cv)
>>> bool(len(scores) == 5)
True
>>>
>>> # Manual iteration with gap verification (separation >= horizon)
>>> for train_idx, test_idx in cv.split(X):
...     assert test_idx[0] - train_idx[-1] - 1 >= cv.horizon  # Gap enforced

References
----------
[T1] Tashman, L.J. (2000). Out-of-sample tests of forecasting accuracy:
     An analysis and review. International Journal of Forecasting, 16(4), 437-450.
     Key insight: "Rolling origin" validation respects temporal ordering.
[T1] Bergmeir, C. & Benitez, J.M. (2012). On the use of cross-validation for
     time series predictor evaluation. Information Sciences, 191, 192-213.
     Compares blocking, h-blocking, and modified CV approaches.
[T2] sklearn TimeSeriesSplit: Extended with gap parameter and sliding window.
     See: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
"""

from __future__ import annotations

import logging
import math
import reprlib
import warnings
from collections.abc import Generator, Sized
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import BaseCrossValidator

from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import RenamedAttribute, renamed_keywords, renamed_state
from temporalcv._rng import generator
from temporalcv._serialization import _jsonify, date_to_json
from temporalcv._stacklevel import find_stack_level
from temporalcv._typing import ArrayLike
from temporalcv._validation import DEPRECATED, check_option, fresh_copy
from temporalcv.statistical_tests import _whole_number
from temporalcv.tags import TemporalTags

if TYPE_CHECKING:
    from temporalcv.protocols import Splitter, SupportsFitPredict

logger = logging.getLogger(__name__)

_WINDOW_TYPES = ("expanding", "sliding")


@dataclass(frozen=True, slots=True)
class SplitInfo:
    """
    Metadata for a single CV split.

    Useful for debugging and visualizing the split structure.
    Supports optional datetime fields when data has DatetimeIndex.

    Attributes
    ----------
    split_idx : int
        Zero-based split index
    train_start : int
        First training index (inclusive)
    train_end : int
        Last training index (inclusive)
    test_start : int
        First test index (inclusive)
    test_end : int
        Last test index (inclusive)
    train_start_date : datetime, optional
        Training period start date (if DatetimeIndex available)
    train_end_date : datetime, optional
        Training period end date
    test_start_date : datetime, optional
        Test period start date
    test_end_date : datetime, optional
        Test period end date

    Example
    -------
    >>> info = SplitInfo(
    ...     split_idx=0,
    ...     train_start=0, train_end=99,
    ...     test_start=102, test_end=111,
    ... )
    >>> print(f"Gap: {info.gap}, Train size: {info.train_size}")
    Gap: 2, Train size: 100
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    split_idx: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    # Optional datetime fields (populated when data has DatetimeIndex)
    train_start_date: Any | None = None  # datetime
    train_end_date: Any | None = None
    test_start_date: Any | None = None
    test_end_date: Any | None = None

    @property
    def train_size(self) -> int:
        """Number of training samples."""
        return self.train_end - self.train_start + 1

    @property
    def test_size(self) -> int:
        """Number of test samples."""
        return self.test_end - self.test_start + 1

    @property
    def gap(self) -> int:
        """Actual gap between train end and test start."""
        return self.test_start - self.train_end - 1

    @property
    def has_dates(self) -> bool:
        """Check if datetime information is available."""
        return self.train_start_date is not None

    def __post_init__(self) -> None:
        """Validate temporal ordering."""
        if self.train_end >= self.test_start:
            raise ValueError(
                f"Temporal leakage: train_end ({self.train_end}) >= test_start ({self.test_start})"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this split's metadata."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "split_idx": self.split_idx,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "train_size": self.train_size,
            "test_size": self.test_size,
            "gap": self.gap,
            "train_start_date": date_to_json(self.train_start_date),
            "train_end_date": date_to_json(self.train_end_date),
            "test_start_date": date_to_json(self.test_start_date),
            "test_end_date": date_to_json(self.test_end_date),
        }


@dataclass(frozen=True, slots=True, eq=False)
class SplitResult:
    """
    Result from a single walk-forward split.

    Contains predictions, actuals, and metadata for one CV split.
    Used as building block for WalkForwardResults.

    Attributes
    ----------
    split_idx : int
        Zero-based split index
    train_start : int
        First training index (inclusive)
    train_end : int
        Last training index (inclusive)
    test_start : int
        First test index (inclusive)
    test_end : int
        Last test index (inclusive)
    predictions : np.ndarray
        Model predictions for this split's test set
    actuals : np.ndarray
        Actual values for this split's test set
    train_start_date : datetime, optional
        Training period start date (if DatetimeIndex available)
    train_end_date : datetime, optional
        Training period end date
    test_start_date : datetime, optional
        Test period start date
    test_end_date : datetime, optional
        Test period end date

    Example
    -------
    >>> import numpy as np
    >>> result = SplitResult(
    ...     split_idx=0,
    ...     train_start=0, train_end=99,
    ...     test_start=102, test_end=111,
    ...     predictions=np.array([1.0, 1.1, 1.2]),
    ...     actuals=np.array([1.05, 1.08, 1.25]),
    ... )
    >>> print(f"Split {result.split_idx}: MAE={result.mae:.4f}")
    Split 0: MAE=0.0400
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    split_idx: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    predictions: np.ndarray
    actuals: np.ndarray
    # Optional datetime fields (populated when X has DatetimeIndex)
    train_start_date: Any | None = None  # datetime
    train_end_date: Any | None = None
    test_start_date: Any | None = None
    test_end_date: Any | None = None

    @property
    def train_size(self) -> int:
        """Number of training samples."""
        return self.train_end - self.train_start + 1

    @property
    def test_size(self) -> int:
        """Number of test samples."""
        return self.test_end - self.test_start + 1

    @property
    def gap(self) -> int:
        """Actual gap between train end and test start."""
        return self.test_start - self.train_end - 1

    @property
    def has_dates(self) -> bool:
        """Check if datetime information is available."""
        return self.train_start_date is not None

    @property
    def errors(self) -> np.ndarray:
        """Prediction errors (predictions - actuals)."""
        return cast(np.ndarray, self.predictions - self.actuals)

    @property
    def absolute_errors(self) -> np.ndarray:
        """Absolute prediction errors."""
        # An annotated local, not cast(): np.abs is typed Any under numpy<2.5 stubs and
        # ndarray from 2.5, so a cast is needed under one and redundant under the other.
        result: np.ndarray = np.abs(self.errors)
        return result

    @property
    def mae(self) -> float:
        """Mean Absolute Error for this split."""
        return float(np.mean(self.absolute_errors))

    @property
    def rmse(self) -> float:
        """Root Mean Squared Error for this split."""
        return float(np.sqrt(np.mean(self.errors**2)))

    @property
    def bias(self) -> float:
        """Mean signed error (positive = over-prediction)."""
        return float(np.mean(self.errors))

    def to_split_info(self) -> SplitInfo:
        """Convert to SplitInfo (metadata without predictions/actuals)."""
        return SplitInfo(
            split_idx=self.split_idx,
            train_start=self.train_start,
            train_end=self.train_end,
            test_start=self.test_start,
            test_end=self.test_end,
            train_start_date=self.train_start_date,
            train_end_date=self.train_end_date,
            test_start_date=self.test_start_date,
            test_end_date=self.test_end_date,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping of this split (arrays become lists)."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "split_idx": self.split_idx,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
            "predictions": np.asarray(self.predictions).tolist(),
            "actuals": np.asarray(self.actuals).tolist(),
            "train_start_date": date_to_json(self.train_start_date),
            "train_end_date": date_to_json(self.train_end_date),
            "test_start_date": date_to_json(self.test_start_date),
            "test_end_date": date_to_json(self.test_end_date),
            "mae": self.mae,
            "rmse": self.rmse,
            "bias": self.bias,
        }


@dataclass(frozen=True, slots=True, eq=False)
class WalkForwardResults:
    """
    Aggregated walk-forward cross-validation results.

    Collects results from all splits and provides lazy-computed
    aggregate metrics. Designed for the common workflow of running
    CV and then analyzing overall performance.

    Attributes
    ----------
    splits : List[SplitResult]
        Results from each CV split
    cv_config : dict, optional
        Configuration of the CV (n_splits, gap, window_type, etc.)

    Properties (lazy-computed)
    --------------------------
    mae : float
        Overall Mean Absolute Error across all splits
    rmse : float
        Overall Root Mean Squared Error
    bias : float
        Overall mean signed error
    predictions : np.ndarray
        All predictions concatenated
    actuals : np.ndarray
        All actuals concatenated

    Example
    -------
    >>> import numpy as np
    >>> from sklearn.linear_model import Ridge
    >>> from temporalcv import walk_forward_evaluate
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((200, 5))
    >>> y = X[:, 0] * 0.5 + rng.standard_normal(200) * 0.1
    >>> results = walk_forward_evaluate(Ridge(), X, y, n_splits=5, extra_gap=2)
    >>> bool(results.mae >= 0) and bool(results.rmse >= results.mae)
    True
    >>> results.n_splits
    5
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    splits: list[SplitResult]
    cv_config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Validate splits list."""
        if not self.splits:
            raise ValueError("WalkForwardResults requires at least one split")

    @property
    def n_splits(self) -> int:
        """Number of CV splits."""
        return len(self.splits)

    @property
    def predictions(self) -> np.ndarray:
        """All predictions concatenated across splits."""
        return np.concatenate([s.predictions for s in self.splits])

    @property
    def actuals(self) -> np.ndarray:
        """All actuals concatenated across splits."""
        return np.concatenate([s.actuals for s in self.splits])

    @property
    def errors(self) -> np.ndarray:
        """All errors concatenated across splits."""
        return cast(np.ndarray, self.predictions - self.actuals)

    @property
    def absolute_errors(self) -> np.ndarray:
        """All absolute errors concatenated."""
        # An annotated local, not cast(): np.abs is typed Any under numpy<2.5 stubs and
        # ndarray from 2.5, so a cast is needed under one and redundant under the other.
        result: np.ndarray = np.abs(self.errors)
        return result

    @property
    def mae(self) -> float:
        """Overall Mean Absolute Error."""
        return float(np.mean(self.absolute_errors))

    @property
    def rmse(self) -> float:
        """Overall Root Mean Squared Error."""
        return float(np.sqrt(np.mean(self.errors**2)))

    @property
    def bias(self) -> float:
        """Overall mean signed error (positive = over-prediction)."""
        return float(np.mean(self.errors))

    @property
    def mse(self) -> float:
        """Overall Mean Squared Error."""
        return float(np.mean(self.errors**2))

    @property
    def total_samples(self) -> int:
        """Total number of test samples across all splits."""
        return sum(s.test_size for s in self.splits)

    def per_split_metrics(self) -> list[dict[str, float]]:
        """Return metrics for each split as list of dicts."""
        return [
            {
                "split_idx": s.split_idx,
                "mae": s.mae,
                "rmse": s.rmse,
                "bias": s.bias,
                "n_samples": s.test_size,
            }
            for s in self.splits
        ]

    def to_dataframe(self) -> Any:
        """
        Export results to pandas DataFrame.

        Returns DataFrame with one row per prediction, including
        split index, prediction, actual, error, and dates if available.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: split_idx, prediction, actual, error,
            and optionally date columns

        Raises
        ------
        ImportError
            If pandas is not installed
        """
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError("pandas required for to_dataframe(): pip install pandas") from e

        rows = []
        for split in self.splits:
            for i, (pred, actual) in enumerate(zip(split.predictions, split.actuals)):
                row = {
                    "split_idx": split.split_idx,
                    "prediction": pred,
                    "actual": actual,
                    "error": pred - actual,
                    "abs_error": abs(pred - actual),
                }
                if split.has_dates and split.test_start_date is not None:
                    # Add date if available (requires DatetimeIndex tracking)
                    row["test_idx"] = split.test_start + i
                rows.append(row)

        return pd.DataFrame(rows)

    def summary(self) -> str:
        """Return formatted summary of results."""
        lines = [
            "WalkForwardResults Summary",
            "=" * 40,
            f"Splits: {self.n_splits}",
            f"Total samples: {self.total_samples}",
            "",
            "Overall Metrics:",
            f"  MAE:  {self.mae:.6f}",
            f"  RMSE: {self.rmse:.6f}",
            f"  Bias: {self.bias:+.6f}",
            "",
            "Per-Split MAE:",
        ]
        for s in self.splits:
            lines.append(f"  Split {s.split_idx}: {s.mae:.6f} (n={s.test_size})")

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping: aggregate metrics + per-split dicts."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "n_splits": self.n_splits,
            "total_samples": self.total_samples,
            "mae": self.mae,
            "rmse": self.rmse,
            "mse": self.mse,
            "bias": self.bias,
            "cv_config": self.cv_config,
            "splits": [s.to_dict() for s in self.splits],
        }


@dataclass(frozen=True, slots=True, eq=False)
class NestedCVResult:
    """
    Result from nested walk-forward cross-validation.

    Contains hyperparameter selection results and unbiased performance estimates
    from the outer CV loop. Use this to assess both the optimal hyperparameters
    and the expected generalization performance.

    Knowledge Tier: [T1] - Nested CV established by Varma & Simon (2006).

    Attributes
    ----------
    best_params : Dict[str, Any]
        Optimal hyperparameters selected across all outer folds.
        Determined by voting: most frequently selected params win.
    outer_scores : np.ndarray
        Unbiased scores from each outer test fold.
        These are the only valid estimates of generalization performance.
    mean_outer_score : float
        Mean of outer_scores. Primary performance estimate.
    std_outer_score : float
        Standard deviation of outer_scores. Measures variance.
    inner_cv_results : List[Dict]
        Per-fold inner CV details including all parameter combinations tried.
    n_outer_splits : int
        Number of outer CV folds.
    n_inner_splits : int
        Number of inner CV folds.
    scoring : str
        Scoring metric name.
    best_params_per_fold : List[Dict[str, Any]]
        Best parameters selected in each outer fold.
        Useful for diagnosing hyperparameter instability.
    params_stability : float
        Fraction of folds that selected the same best_params.
        1.0 = perfect agreement, lower = more instability.

    Example
    -------
    >>> import numpy as np
    >>> from sklearn.linear_model import Ridge
    >>> from temporalcv import NestedWalkForwardCV
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((200, 3))
    >>> y = X[:, 0] * 0.5 + rng.standard_normal(200) * 0.1
    >>> nested_cv = NestedWalkForwardCV(
    ...     estimator=Ridge(),
    ...     param_grid={"alpha": [0.1, 1.0]},
    ...     n_outer_splits=3,
    ...     n_inner_splits=5,
    ...     horizon=2,
    ... )
    >>> nested_cv.fit(X, y)  # fit() returns the estimator (self), not the result
    NestedWalkForwardCV(search='grid', n_outer=3, n_inner=5, horizon=2, extra_gap=0)
    >>> result = nested_cv.get_result()  # NestedCVResult
    >>> bool(0.0 <= result.params_stability <= 1.0)
    True
    >>> "alpha" in result.best_params
    True

    See Also
    --------
    NestedWalkForwardCV : Class that produces this result.
    WalkForwardCV : Single-level CV for model evaluation.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    best_params: dict[str, Any]
    outer_scores: np.ndarray
    mean_outer_score: float
    std_outer_score: float
    inner_cv_results: list[dict[str, Any]]
    n_outer_splits: int
    n_inner_splits: int
    scoring: str
    best_params_per_fold: list[dict[str, Any]]
    params_stability: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping.

        Arrays become lists and numpy scalars become Python scalars, at any depth of
        ``inner_cv_results`` and the parameter mappings, so ``json.dumps`` accepts the result.
        """
        return {
            "schema_version": self.SCHEMA_VERSION,
            "best_params": _jsonify(self.best_params),
            "outer_scores": np.asarray(self.outer_scores).tolist(),
            "mean_outer_score": _jsonify(self.mean_outer_score),
            "std_outer_score": _jsonify(self.std_outer_score),
            "inner_cv_results": _jsonify(self.inner_cv_results),
            "n_outer_splits": self.n_outer_splits,
            "n_inner_splits": self.n_inner_splits,
            "scoring": self.scoring,
            "best_params_per_fold": _jsonify(self.best_params_per_fold),
            "params_stability": _jsonify(self.params_stability),
        }


class WalkForwardCV(BaseCrossValidator):  # type: ignore[misc]
    """
    Walk-forward cross-validation with gap enforcement.

    Provides sklearn-compatible temporal CV that ensures no data leakage
    between training and test sets. Supports both expanding and sliding
    window modes per Tashman (2000) recommendations.

    Parameters
    ----------
    n_splits : int, default=5
        Number of CV folds. ``split`` yields exactly this many, or raises
        ``ValueError`` when the data do not hold them.
    horizon : int, optional
        Forecast horizon (h-step ahead). When provided, validates that
        gap >= horizon to prevent target leakage for multi-step forecasting.
        [T1] Per Bergmeir & Benitez (2012), gap must equal or exceed horizon.
    window_type : {"expanding", "sliding"}, default="expanding"
        Type of training window:
        - "expanding": Training set starts at row 0 and grows
        - "sliding": Fixed-size training window that slides forward
    window_size : int, optional
        Training window size. Required for sliding window.
        For expanding window, this is the minimum training size of the first
        fold; ``split`` raises ``ValueError`` when the first fold would be shorter.
        Default is None (expanding: the first fold takes the rows the test
        folds and the gap leave, at least 1).
    extra_gap : int, default=0
        Additional samples to exclude beyond horizon requirement.
        Creates extra temporal separation for safety margin.

        SEMANTICS: total_separation = horizon + extra_gap
        For h-step forecasting, use horizon=h and extra_gap >= 0.
    test_size : int or None, optional
        Number of samples in each test fold. ``None`` gives
        ``n_samples // (n_splits + 1)``, as ``sklearn.model_selection.TimeSeriesSplit``
        does. Left unset, it is 1 and a ``FutureWarning`` says that the default
        becomes ``None`` in temporalcv 3.0.0: a one-row fold has no R², so
        ``cross_val_score`` with an R² scorer returns NaN for every fold. Pass
        ``test_size=1`` to keep one-row folds without the warning.

        .. versionchanged:: 2.6.0
           ``None`` is accepted, and leaving ``test_size`` unset warns (ADR 0003,
           decision 5).

    Attributes
    ----------
    n_splits : int
        Number of splits.
    horizon : int or None
        Forecast horizon for gap validation.
    window_type : str
        Window type ("expanding" or "sliding").
    window_size : int or None
        Window size parameter.
    extra_gap : int
        Additional gap beyond horizon requirement.
    test_size : int or None
        Test set size: 1 when it was left unset, ``None`` for
        ``n_samples // (n_splits + 1)``.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.arange(200).reshape(-1, 1)
    >>> cv = WalkForwardCV(n_splits=3, extra_gap=2, test_size=1)
    >>> for train, test in cv.split(X):
    ...     assert train[-1] < test[0]  # forward-only, gap enforced
    >>> cv.get_n_splits(X)
    3

    >>> # With sklearn (test_size > 1 so each fold scores on multiple points)
    >>> from sklearn.linear_model import Ridge
    >>> from sklearn.model_selection import cross_val_score
    >>> y = X[:, 0] * 0.5 + 1.0
    >>> cv_scored = WalkForwardCV(n_splits=3, extra_gap=2, test_size=10)
    >>> scores = cross_val_score(Ridge(), X, y, cv=cv_scored)
    >>> bool(len(scores) == 3)
    True

    Notes
    -----
    For h-step change targets where y[t] = rate[t+h] - rate[t], the last
    valid training target is at index (train_end - h). Setting gap >= h
    ensures that computing the training target doesn't require test-period data.

    Test folds are tiled back from the last row, so the earliest fold has the
    fewest rows to train on. ``n_splits`` folds fit when
    ``n_samples >= w + horizon + extra_gap + n_splits * test_size``, where ``w``
    is ``window_size``, or 1 for an expanding window without one.

    .. versionchanged:: 2.5.0
       ``split`` raises ``ValueError`` when ``n_splits`` folds do not fit, and
       when the first expanding fold would be shorter than ``window_size``.
       Through 2.4.1 it yielded the folds that fitted, at whatever length.

    See Also
    --------
    CrossFitCV : Forward-only cross-fitting for out-of-fold predictions.
    sklearn.model_selection.TimeSeriesSplit : sklearn's built-in temporal splitter.
    gate_temporal_boundary : Verify gap enforcement meets requirements.
    """

    @keyword_only_after(1)
    def __init__(
        self,
        n_splits: int = 5,
        horizon: int | None = None,
        window_type: Literal["expanding", "sliding"] = "expanding",
        window_size: int | None = None,
        extra_gap: int = 0,
        test_size: int | None = DEPRECATED,
    ) -> None:
        """Initialize WalkForwardCV."""
        # Validate parameters
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")

        if horizon is not None and horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        check_option("window_type", window_type, _WINDOW_TYPES)

        if window_type == "sliding" and window_size is None:
            raise ValueError("window_size is required for sliding window")

        if window_size is not None and window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        if extra_gap < 0:
            raise ValueError(f"extra_gap must be >= 0, got {extra_gap}")

        if test_size is DEPRECATED:
            warnings.warn(
                "WalkForwardCV tests on 1 row per fold by default. From temporalcv 3.0.0 the "
                "default is n_samples // (n_splits + 1) rows, which test_size=None gives now. "
                "Pass test_size=1 to keep one-row folds.",
                FutureWarning,
                stacklevel=find_stack_level(),
            )
            test_size = 1
        elif test_size is not None and test_size < 1:
            raise ValueError(f"test_size must be >= 1, got {test_size}")

        # [T1] Separation >= horizon prevents target leakage for h-step forecasting
        # Per Bergmeir & Benitez (2012): separation must equal or exceed forecast horizon
        # Semantics: total_separation = horizon + extra_gap
        # So if horizon=5, extra_gap=0, you get exactly 5-step separation (minimum safe)
        # For safety margin, use extra_gap > 0

        self.n_splits = n_splits
        self.horizon = horizon
        self.window_type = window_type
        self.window_size = window_size
        self.extra_gap = extra_gap
        self.test_size = test_size

    def _get_n_samples(self, X: ArrayLike) -> int:
        """Get number of samples from array-like."""
        if hasattr(X, "shape"):
            return int(X.shape[0])
        return len(cast(Sized, X))

    def _calculate_splits(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Calculate all train/test splits.

        Parameters
        ----------
        n_samples : int
            Total number of samples.

        Returns
        -------
        list of (train_indices, test_indices) tuples
        """
        splits: list[tuple[np.ndarray, np.ndarray]] = []

        # Plain Python integers: a NumPy scalar of a narrow type would wrap in the
        # products below and pass the size check.
        n_samples = int(n_samples)
        n_splits = int(self.n_splits)
        test_size = n_samples // (n_splits + 1) if self.test_size is None else int(self.test_size)
        if test_size < 1:
            raise ValueError(
                f"test_size=None gives n_samples // (n_splits + 1) = {n_samples} // "
                f"{n_splits + 1} = 0 rows per test fold. Provide more samples, fewer "
                f"splits, or an integer test_size."
            )
        horizon, extra_gap = int(self.horizon or 0), int(self.extra_gap)
        window_size = None if self.window_size is None else int(self.window_size)

        # Test folds are tiled back from the last row, so the earliest fold (fold 0)
        # trains on the fewest rows. All n_splits folds fit exactly when fold 0 does.
        total_gap = horizon + extra_gap
        first_train_rows = n_samples - total_gap - n_splits * test_size
        min_train = window_size if window_size is not None else 1
        if first_train_rows < min_train:
            if self.window_type == "sliding":
                needs = f"a window of window_size={min_train} samples"
            elif window_size is not None:
                needs = f"at least window_size={min_train} samples"
            else:
                needs = "at least 1 sample"
            raise ValueError(
                f"Not enough samples ({n_samples}) for {n_splits} splits. "
                f"Fold 0 would train on {max(first_train_rows, 0)} samples and needs {needs}. "
                f"Need at least {min_train + total_gap + n_splits * test_size} samples "
                f"(train={min_train}, total_gap={total_gap} "
                f"[horizon={horizon}+extra_gap={extra_gap}], "
                f"n_splits={n_splits} x test_size={test_size}). "
                f"Reduce n_splits, test_size, window_size or the gap."
            )

        # Generate splits working backwards from end: split 0 here is the most
        # recent one, and the list is reversed below.
        for split_idx in range(n_splits):
            test_end = n_samples - 1 - split_idx * test_size
            test_start = test_end - test_size + 1
            train_end = test_start - total_gap - 1

            if self.window_type == "sliding":
                assert window_size is not None  # Validated in __init__
                train_start = train_end - window_size + 1
            else:
                train_start = 0

            train_indices = np.arange(train_start, train_end + 1, dtype=np.intp)
            test_indices = np.arange(test_start, test_end + 1, dtype=np.intp)

            splits.append((train_indices, test_indices))

        # Reverse to get chronological order (earliest split first)
        return list(reversed(splits))

    def split(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test sets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,), optional
            Target variable (not used, for API compatibility).
        groups : array-like of shape (n_samples,), optional
            Group labels (not used, for API compatibility).

        Yields
        ------
        train : np.ndarray
            Training set indices for this split.
        test : np.ndarray
            Test set indices for this split.

        Raises
        ------
        ValueError
            If ``n_splits`` folds do not fit in the data: the earliest fold would
            have no training row, fewer than an expanding ``window_size``, or no
            room for a sliding window. The message names that fold, the rows it
            would train on, and the number of samples needed.

        Examples
        --------
        >>> import numpy as np
        >>> X = np.arange(200).reshape(-1, 1)
        >>> y = X[:, 0] * 0.5 + 1.0
        >>> cv = WalkForwardCV(n_splits=3, extra_gap=2, test_size=1)
        >>> for train, test in cv.split(X):
        ...     X_train, X_test = X[train], X[test]
        ...     y_train, y_test = y[train], y[test]
        ...     assert X_train.shape[0] == y_train.shape[0]
        """
        n_samples = self._get_n_samples(X)
        yield from self._calculate_splits(n_samples)

    def get_n_splits(
        self,
        X: ArrayLike | None = None,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
        *,
        strict: bool = True,
    ) -> int:
        """
        Return the number of splitting iterations.

        Parameters
        ----------
        X : array-like, optional
            Training data. If provided, checks that ``n_splits`` folds fit in it.
            The count is ``n_splits`` in both cases.
        y : array-like, optional
            Not used, for API compatibility.
        groups : array-like, optional
            Not used, for API compatibility.
        strict : bool, default=True
            If True (default), raise ValueError when splits cannot be computed
            (e.g., insufficient data). If False, return 0 on failure.

            .. versionadded:: 1.0.0
               The ``strict`` parameter was added to prevent silent failures.
               Previously, errors were silently swallowed and 0 was returned.

        Returns
        -------
        int
            Number of splits.

        Raises
        ------
        ValueError
            If strict=True and splits cannot be computed due to insufficient data
            or invalid configuration.
        """
        if X is not None:
            n_samples = self._get_n_samples(X)
            try:
                splits = self._calculate_splits(n_samples)
                return len(splits)
            except ValueError as e:
                if strict:
                    raise ValueError(
                        f"Cannot compute n_splits: {e}. "
                        f"Set strict=False to return 0 instead of raising."
                    ) from e
                return 0
        return self.n_splits

    def get_split_info(self, X: ArrayLike) -> list[SplitInfo]:
        """
        Return detailed metadata for all splits.

        Useful for debugging and visualizing the split structure.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data to split.

        Returns
        -------
        list of SplitInfo
            Metadata for each split.

        Examples
        --------
        >>> import numpy as np
        >>> X = np.arange(200).reshape(-1, 1)
        >>> cv = WalkForwardCV(n_splits=3, extra_gap=2, test_size=1)
        >>> for info in cv.get_split_info(X):
        ...     print(f"Split {info.split_idx}: train {info.train_start}-{info.train_end}, "
        ...           f"test {info.test_start}-{info.test_end}, gap={info.gap}")
        Split 0: train 0-194, test 197-197, gap=2
        Split 1: train 0-195, test 198-198, gap=2
        Split 2: train 0-196, test 199-199, gap=2
        """
        n_samples = self._get_n_samples(X)
        splits = self._calculate_splits(n_samples)

        infos: list[SplitInfo] = []
        for idx, (train, test) in enumerate(splits):
            info = SplitInfo(
                split_idx=idx,
                train_start=int(train[0]),
                train_end=int(train[-1]),
                test_start=int(test[0]),
                test_end=int(test[-1]),
            )
            infos.append(info)

        return infos

    def temporal_tags(self) -> TemporalTags:
        """Declared capabilities (see :class:`~temporalcv.TemporalTags`)."""
        return TemporalTags(
            forward_only=True,
            deterministic=True,
            produces_oof=False,
            requires_groups=False,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"WalkForwardCV(n_splits={self.n_splits}, "
            f"window_type={self.window_type!r}, "
            f"window_size={self.window_size}, "
            f"extra_gap={self.extra_gap}, "
            f"test_size={self.test_size})"
        )


# =============================================================================
# TimeSeriesCrossValidator - expanding/sliding window with gap and purge
# =============================================================================


class TimeSeriesCrossValidator(BaseCrossValidator):  # type: ignore[misc]
    """Expanding or sliding window temporal CV with gap and purging.

    .. deprecated:: 2.6.0
       Use :class:`WalkForwardCV`, which yields the same folds. This class is
       removed in temporalcv 3.0.0 (ADR 0003, decision 5). Its ``FutureWarning``
       names the matching call: ``gap + purge_length`` becomes ``extra_gap``,
       ``expanding=False`` becomes ``window_type="sliding"``, ``min_train_size``
       becomes ``window_size``, and an unset ``test_size`` is
       ``n_samples // (n_splits + 1)``. When the call depends on the number of
       rows, the warning comes at the first ``split``, with the numbers for those
       rows; otherwise at construction.

    Forward-only splitter: ``max(train) < min(test)`` for every fold. Test sets are
    tiled from the end of the series; each fold inserts a ``gap`` (and optional
    ``purge_length``) between the train end and the test start. This is the universal
    port of dml_ts's primary DML cross-fitter; it satisfies the
    :class:`~temporalcv.Splitter` Protocol and the
    :func:`~temporalcv.check_temporal_splitter` contract.

    ``split`` yields ``n_splits`` folds or raises ``ValueError``. The message names
    the fold and the size that does not fit.

    Parameters
    ----------
    n_splits : int, default=5
        Number of CV folds.
    gap : int, default=0
        Periods between train end and test start (leakage buffer).
    purge_length : int, default=0
        Periods removed from the train end, in addition to ``gap``.
    test_size : int, optional
        Test-fold size. ``None`` ⇒ ``n_samples // (n_splits + 1)``.
    expanding : bool, default=True
        Expanding (``True``) training window: it starts at row 0 and grows.
        ``False`` gives a sliding window: every fold trains on the same number of
        rows, and the start moves forward by ``test_size`` per fold.
    min_train_size : int, optional
        Expanding: the minimum training size. ``split`` raises ``ValueError`` when
        the first fold, which is the shortest, would hold fewer rows.
        Sliding: the fixed length of the training window; ``split`` raises when
        the first fold cannot hold it.
        ``None`` puts no minimum on the first fold of an expanding window. For a
        sliding window it gives ``n_samples // (n_splits + 1)`` rows, or the rows
        the first fold holds if those are fewer.
        In both modes ``None`` keeps one size check from the original: the data
        must hold ``n_samples // (n_splits + 1)`` rows, the gap, the purge and one
        test window together, or ``split`` raises. A long gap can fail that check
        although the first fold would have training rows; state a
        ``min_train_size`` to replace it with the check on the first fold.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np
    >>> X = np.arange(200).reshape(-1, 1)
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     cv = TimeSeriesCrossValidator(n_splits=5, gap=10, purge_length=5, test_size=20)
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    TimeSeriesCrossValidator is deprecated and will be removed in temporalcv 3.0.0. Use
    WalkForwardCV(n_splits=5, extra_gap=15, test_size=20), which yields the same folds.
    >>> new = WalkForwardCV(n_splits=5, extra_gap=15, test_size=20)
    >>> all(
    ...     (a == c).all() and (b == d).all()
    ...     for (a, b), (c, d) in zip(cv.split(X), new.split(X))
    ... )
    True

    A sliding window keeps its length and moves by ``test_size``:

    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore", FutureWarning)
    ...     cv = TimeSeriesCrossValidator(
    ...         n_splits=3, test_size=20, min_train_size=50, expanding=False
    ...     )
    >>> [(int(train[0]), int(train[-1])) for train, _ in cv.split(X)]
    [(90, 139), (110, 159), (130, 179)]

    Notes
    -----
    .. versionchanged:: 2.5.0
       ``expanding=False`` slides. Through 2.4.1 its training start never moved
       and the window grew by ``test_size`` per fold (issue #62). A first fold
       shorter than ``min_train_size`` raises; it was yielded before.

    See Also
    --------
    WalkForwardCV : Walk-forward CV with horizon-aware gap semantics.
    BlockedTimeSeriesCV : Whole-block-preserving temporal CV.
    """

    def __init__(
        self,
        n_splits: int = 5,
        gap: int = 0,
        purge_length: int = 0,
        test_size: int | None = None,
        expanding: bool = True,
        min_train_size: int | None = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        if gap < 0:
            raise ValueError(f"gap must be >= 0, got {gap}")
        if purge_length < 0:
            raise ValueError(f"purge_length must be >= 0, got {purge_length}")
        if min_train_size is not None and min_train_size < 1:
            raise ValueError(f"min_train_size must be >= 1, got {min_train_size}")

        self.n_splits = n_splits
        self.gap = gap
        self.purge_length = purge_length
        self.test_size = test_size
        self.expanding = expanding
        self.min_train_size = min_train_size
        # The warning names the matching WalkForwardCV call. A call that depends on the
        # number of rows is named at the first split, with the numbers for those rows.
        call = self._walk_forward_call(None)
        self._deprecation_warned = call is not None
        if call is not None:
            warnings.warn(
                self._deprecation_message(call, None), FutureWarning, stacklevel=find_stack_level()
            )

    def _walk_forward_call(self, n_samples: int | None) -> str | None:
        """
        Return the ``WalkForwardCV`` call that yields this object's folds.

        Parameters
        ----------
        n_samples : int or None
            The number of rows, or ``None`` when they are not known yet.

        Returns
        -------
        str or None
            The call. ``None`` when it depends on ``n_samples`` and that is ``None``,
            or when no ``WalkForwardCV`` matches: a sliding window of fewer than one
            row, where ``split`` raises.

        Examples
        --------
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore", FutureWarning)
        ...     cv = TimeSeriesCrossValidator(n_splits=4, gap=2, expanding=False)
        >>> cv._walk_forward_call(None) is None, cv._walk_forward_call(100)
        (True, 'WalkForwardCV(n_splits=4, window_type="sliding", window_size=18, extra_gap=2, test_size=20)')
        """
        k = self.n_splits
        total_gap = self.gap + self.purge_length
        if self.test_size is not None:
            test_size = self.test_size
        elif n_samples is None:
            return None
        else:
            test_size = n_samples // (k + 1)
        parts = [f"n_splits={k}"]
        if not self.expanding:
            if self.min_train_size is not None:
                window = self.min_train_size
            elif n_samples is None:
                return None
            else:
                # The window split() uses: the default minimum, or what fold 0 holds if less.
                window = min(n_samples // (k + 1), n_samples - k * test_size - total_gap)
                if window < 1:
                    return None
            parts += ['window_type="sliding"', f"window_size={window}"]
        elif self.min_train_size is not None:
            parts.append(f"window_size={self.min_train_size}")
        if total_gap:
            parts.append(f"extra_gap={total_gap}")
        parts.append(f"test_size={test_size}")
        return f"WalkForwardCV({', '.join(parts)})"

    @staticmethod
    def _deprecation_message(call: str, n_samples: int | None) -> str:
        """
        Return the text of the deprecation warning.

        Parameters
        ----------
        call : str
            The matching ``WalkForwardCV`` call.
        n_samples : int or None
            The number of rows the call was worked out for, or ``None`` when it holds
            for any number.

        Returns
        -------
        str
            The message.
        """
        where = "" if n_samples is None else f" on these {n_samples} rows"
        return (
            "TimeSeriesCrossValidator is deprecated and will be removed in temporalcv 3.0.0. "
            f"Use {call}, which yields the same folds{where}."
        )

    def split(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Yield ``(train_idx, test_idx)`` integer arrays for each fold.

        Parameters
        ----------
        X : array-like of shape (n_samples, ...)
            Data to split. Only ``n_samples`` (first axis) is used.
        y, groups : array-like, optional
            Unused; accepted for sklearn API compatibility.

        Yields
        ------
        train : np.ndarray
            Training indices for this fold.
        test : np.ndarray
            Test indices for this fold.

        Raises
        ------
        ValueError
            If ``n_samples`` is too small for the requested configuration, if the
            first fold would train on fewer than ``min_train_size`` rows, or if any
            individual fold is degenerate (test window out of bounds/empty, or an empty
            train window) — raised rather than silently yielding an invalid fold.
        """
        X_arr = np.asarray(X)
        n_samples = X_arr.shape[0]
        if not self._deprecation_warned:
            self._deprecation_warned = True
            call = self._walk_forward_call(n_samples)
            # Without a call, no WalkForwardCV matches, and the checks below raise.
            message = (
                "TimeSeriesCrossValidator is deprecated and will be removed in temporalcv "
                "3.0.0. Use WalkForwardCV."
                if call is None
                else self._deprecation_message(call, n_samples)
            )
            warnings.warn(message, FutureWarning, stacklevel=find_stack_level())

        test_size = (
            self.test_size if self.test_size is not None else n_samples // (self.n_splits + 1)
        )
        min_train_size = (
            self.min_train_size
            if self.min_train_size is not None
            else n_samples // (self.n_splits + 1)
        )

        # Test folds are tiled back from the last row, so fold 0 holds the fewest
        # training rows: those before its test window, gap and purge.
        first_train_rows = n_samples - self.n_splits * test_size - self.gap - self.purge_length
        if self.min_train_size is not None and first_train_rows < self.min_train_size:
            if self.test_size is not None:
                needed = (
                    self.min_train_size + self.gap + self.purge_length + self.n_splits * test_size
                )
                remedy = (
                    f"Need at least {needed} samples; reduce n_splits, test_size, gap, "
                    f"purge_length or min_train_size."
                )
            else:
                # The automatic test size grows with n_samples, so no sample count
                # is a sufficient one to name.
                remedy = (
                    f"Each test window takes n_samples // (n_splits + 1) = {test_size} rows; "
                    f"set test_size, or reduce n_splits, gap, purge_length or min_train_size."
                )
            raise ValueError(
                f"Fold 0 can train on only {max(first_train_rows, 0)} samples, fewer than "
                f"min_train_size={self.min_train_size} (n_samples={n_samples}, "
                f"n_splits={self.n_splits}, test_size={test_size}, gap={self.gap}, "
                f"purge_length={self.purge_length}). {remedy}"
            )

        min_required = min_train_size + self.gap + self.purge_length + test_size
        if n_samples < min_required:
            raise ValueError(
                f"Not enough samples ({n_samples}) for requested configuration. "
                f"Need at least {min_required} samples "
                f"(min_train={min_train_size}, gap={self.gap}, "
                f"purge={self.purge_length}, test_size={test_size})"
            )

        # A sliding window has one length in every fold. Without a length from the
        # caller it is the default minimum, or what fold 0 holds if that is less.
        window: int | None = None
        if not self.expanding:
            window = (
                self.min_train_size
                if self.min_train_size is not None
                else min(min_train_size, first_train_rows)
            )

        for fold_idx in range(self.n_splits):
            yield self._get_fold_indices(n_samples, fold_idx, test_size, window)

    def _get_fold_indices(
        self,
        n_samples: int,
        fold_idx: int,
        test_size: int,
        window: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute ``(train_idx, test_idx)`` for one fold (test sets tiled from the end).

        ``window`` is the fixed training length of a sliding window, or ``None``
        for an expanding window, which starts at row 0.
        """
        test_end = n_samples - (self.n_splits - 1 - fold_idx) * test_size
        test_start = test_end - test_size

        train_end_raw = test_start - self.gap
        train_end = train_end_raw - self.purge_length  # purge removes from train end

        train_start = 0 if window is None else train_end - window

        # Fail loud on a degenerate fold. The up-front min_required check in split() bounds only
        # the aggregate; a per-fold window can still be out of bounds or empty (e.g. an explicit
        # test_size too large for the early folds, or a large gap/purge collapsing the train
        # window). Without this, np.arange would silently yield a negative-index (wrap-around) or
        # empty fold — temporally invalid, with no diagnostic signal downstream.
        if test_start < 0 or test_end > n_samples or test_end <= test_start:
            raise ValueError(
                f"Fold {fold_idx} test window [{test_start}, {test_end}) is invalid for "
                f"n_samples={n_samples} (n_splits={self.n_splits}, gap={self.gap}, "
                f"purge_length={self.purge_length}, test_size={test_size}). Reduce "
                f"n_splits/test_size/gap or provide more samples."
            )
        if train_end <= train_start or train_start < 0:
            raise ValueError(
                f"Fold {fold_idx} has an empty train window [{max(train_start, 0)}, {train_end}) "
                f"(gap={self.gap}, purge_length={self.purge_length}, "
                f"min_train_size={self.min_train_size}). The aggregate size check passed but "
                f"this fold is under-provisioned; reduce gap/purge_length/n_splits or add samples."
            )

        train_idx = np.arange(train_start, train_end, dtype=np.intp)
        test_idx = np.arange(test_start, test_end, dtype=np.intp)
        return train_idx, test_idx

    def get_n_splits(
        self,
        X: ArrayLike | None = None,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> int:
        """Return the number of folds."""
        return self.n_splits

    def get_split_info(self, X: ArrayLike) -> list[SplitInfo]:
        """
        Return :class:`SplitInfo` boundary metadata for each fold.

        Mirrors :meth:`WalkForwardCV.get_split_info`. Boundaries use temporalcv's
        inclusive ``train_end``/``test_end`` convention; the raw index arrays remain
        available via :meth:`split`.
        """
        infos: list[SplitInfo] = []
        for idx, (train, test) in enumerate(self.split(X)):
            infos.append(
                SplitInfo(
                    split_idx=idx,
                    train_start=int(train[0]),
                    train_end=int(train[-1]),
                    test_start=int(test[0]),
                    test_end=int(test[-1]),
                )
            )
        return infos

    def temporal_tags(self) -> TemporalTags:
        """Declared capabilities (see :class:`~temporalcv.TemporalTags`)."""
        return TemporalTags(
            forward_only=True,
            deterministic=True,
            produces_oof=False,
            requires_groups=False,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"TimeSeriesCrossValidator(n_splits={self.n_splits}, gap={self.gap}, "
            f"purge_length={self.purge_length}, test_size={self.test_size}, "
            f"expanding={self.expanding}, min_train_size={self.min_train_size})"
        )


# =============================================================================
# BlockedTimeSeriesCV - whole-block-preserving temporal CV
# =============================================================================


class BlockedTimeSeriesCV(BaseCrossValidator):  # type: ignore[misc]
    """Blocked temporal CV: whole blocks stay together in train or test.

    Forward-only splitter that groups observations into contiguous blocks and keeps
    each block entirely in train or test (never split), with a block-level gap. Useful
    when autocorrelation spans multiple periods. Satisfies the
    :class:`~temporalcv.Splitter` Protocol / :func:`~temporalcv.check_temporal_splitter`.

    Unlike dml_ts's original, an under-provisioned configuration (a fold left with no
    training blocks) raises ``ValueError`` rather than silently dropping the fold, so
    ``split`` always yields exactly ``n_splits`` folds on a valid configuration; and
    ``block_size``/``test_blocks`` are validated as ``>= 1`` at construction (the original
    accepted ``0``, which silently produced empty test folds or a ``ZeroDivisionError``).

    Only whole blocks are used: the data are cut into ``n_samples // block_size`` blocks
    from row 0, and the newest ``n_samples % block_size`` rows are in no fold. With 110
    rows and ``block_size=20``, rows 100 to 109 are neither trained on nor tested. Choose
    ``block_size`` to divide ``n_samples``, or drop the oldest rows, when the most recent
    observations matter.

    Parameters
    ----------
    n_splits : int, default=5
        Number of CV folds.
    block_size : int, optional
        Size of each block. ``None`` ⇒ auto (``n_samples // (2*n_splits + gap_blocks + 1)``).
    gap_blocks : int, default=1
        Number of blocks between train and test.
    test_blocks : int, optional
        Number of blocks per test set. ``None`` ⇒ ``max(1, n_blocks // (n_splits + 1))``.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.arange(200).reshape(-1, 1)
    >>> cv = BlockedTimeSeriesCV(n_splits=3, block_size=20, gap_blocks=1)
    >>> for train, test in cv.split(X):
    ...     assert train[-1] < test[0]

    See Also
    --------
    TimeSeriesCrossValidator : Expanding/sliding window CV with gap and purge.
    """

    @keyword_only_after(1)
    def __init__(
        self,
        n_splits: int = 5,
        block_size: int | None = None,
        gap_blocks: int = 1,
        test_blocks: int | None = None,
    ) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        if gap_blocks < 0:
            raise ValueError(f"gap_blocks must be >= 0, got {gap_blocks}")
        if block_size is not None and block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if test_blocks is not None and test_blocks < 1:
            raise ValueError(f"test_blocks must be >= 1, got {test_blocks}")

        self.n_splits = n_splits
        self.block_size = block_size
        self.gap_blocks = gap_blocks
        self.test_blocks = test_blocks

    def split(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Yield blocked ``(train_idx, test_idx)`` integer arrays for each fold.

        Parameters
        ----------
        X : array-like of shape (n_samples, ...)
            Data to split. Only ``n_samples`` (first axis) is used.
        y, groups : array-like, optional
            Unused; accepted for sklearn API compatibility.

        Yields
        ------
        train : np.ndarray
            Training indices for this fold.
        test : np.ndarray
            Test indices for this fold.

        Raises
        ------
        ValueError
            If there are too few blocks for the configuration, or if any fold would
            be left with no training blocks (fail-loud, vs silently dropping the fold).
        """
        X_arr = np.asarray(X)
        n_samples = X_arr.shape[0]

        if self.block_size is not None:
            block_size = self.block_size
        else:
            n_blocks_needed = self.n_splits * 2 + self.gap_blocks + 1
            block_size = max(1, n_samples // n_blocks_needed)

        n_blocks = n_samples // block_size

        if self.test_blocks is not None:
            test_blocks = self.test_blocks
        else:
            test_blocks = max(1, n_blocks // (self.n_splits + 1))

        min_blocks = 1 + self.gap_blocks + test_blocks
        if n_blocks < min_blocks:
            raise ValueError(
                f"Not enough blocks ({n_blocks}) for requested configuration. "
                f"Need at least {min_blocks} blocks "
                f"(min_train=1, gap={self.gap_blocks}, test={test_blocks})"
            )

        for fold_idx in range(self.n_splits):
            test_block_end = n_blocks - (self.n_splits - 1 - fold_idx) * test_blocks
            test_block_start = test_block_end - test_blocks
            train_block_end = test_block_start - self.gap_blocks

            if train_block_end <= 0:
                raise ValueError(
                    f"Fold {fold_idx} would have no training blocks "
                    f"(train_block_end={train_block_end} <= 0) for configuration "
                    f"n_splits={self.n_splits}, block_size={block_size}, "
                    f"gap_blocks={self.gap_blocks}, test_blocks={test_blocks}, "
                    f"n_blocks={n_blocks}. Provide more samples/blocks or reduce "
                    f"n_splits/gap_blocks/test_blocks."
                )

            train_end_sample = train_block_end * block_size
            test_start_sample = test_block_start * block_size
            test_end_sample = min(test_block_end * block_size, n_samples)

            train_idx = np.arange(0, train_end_sample, dtype=np.intp)
            test_idx = np.arange(test_start_sample, test_end_sample, dtype=np.intp)
            yield train_idx, test_idx

    def get_n_splits(
        self,
        X: ArrayLike | None = None,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> int:
        """Return the number of folds."""
        return self.n_splits

    def temporal_tags(self) -> TemporalTags:
        """Declared capabilities (see :class:`~temporalcv.TemporalTags`)."""
        return TemporalTags(
            forward_only=True,
            deterministic=True,
            produces_oof=False,
            requires_groups=False,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"BlockedTimeSeriesCV(n_splits={self.n_splits}, block_size={self.block_size}, "
            f"gap_blocks={self.gap_blocks}, test_blocks={self.test_blocks})"
        )


# =============================================================================
# CrossFitCV - Temporal Cross-Fitting for Out-of-Fold Predictions
# =============================================================================


class CrossFitCV(BaseCrossValidator):  # type: ignore[misc]
    """
    Temporal cross-fitting for out-of-fold predictions.

    For each fold k, a model trained only on data before fold k (minus
    ``extra_gap``) predicts fold k, so no observation is ever predicted by a
    model that saw it. This removes the own-observation (overfitting) bias of
    in-sample nuisance predictions. Cross-fitting does **not** remove
    regularization bias: in Double ML that is handled by a Neyman-orthogonal
    score, together with sufficiently fast nuisance convergence rates
    (Chernozhukov et al. 2018). Unlike the random K-fold cross-fitting analysed
    there, every fold here is trained on earlier data only, so fold 0 receives
    no prediction.

    Knowledge Tier: [T1] - Cross-fitting removes own-observation overfitting
    bias (Chernozhukov et al. 2018). [T2] - The forward-only temporal
    adaptation: the DML guarantees are proved for random K-fold splits of
    i.i.d. data and are not established for forward-only folds on dependent
    data.

    Parameters
    ----------
    n_splits : int, default=5
        Number of temporal folds. Data is divided into n_splits consecutive
        chunks of approximately equal size.
    extra_gap : int, default=0
        Additional samples to exclude between training and test for each fold.
        Creates extra temporal separation beyond minimum requirements.
    test_size : int, optional
        Size of each test fold. If None, computed automatically as
        n_samples // n_splits. The last fold also takes the rows that remain,
        so that every row after fold 0 is predicted once.

    Attributes
    ----------
    n_splits : int
        Number of splits
    extra_gap : int
        Additional gap between train and test
    test_size : int or None
        Test fold size

    Raises
    ------
    ValueError
        From ``split``, ``get_fold_indices``, ``fit_predict`` and ``get_n_splits(X)``
        when the folds do not fit: ``n_splits`` folds of ``test_size`` rows need more
        rows than the data has, or ``extra_gap`` is at least as long as a fold, so
        that fold 1 would have no training row. ``split`` therefore yields exactly
        ``n_splits - 1`` folds, the number ``get_n_splits()`` returns.

        .. versionchanged:: 2.6.0
           Until 2.5.0 a ``test_size`` that overran the data yielded test indices
           beyond the last row, and a fold emptied by ``extra_gap`` was skipped
           silently.

    Notes
    -----
    **Forward-only semantics**:
    - Fold 0: No training data → predictions are NaN
    - Fold 1: Train on fold 0, predict on fold 1
    - Fold k: Train on folds 0..k-1, predict on fold k

    This is stricter than bidirectional cross-fitting but guarantees
    temporal safety. The first fold cannot receive predictions since
    there's no historical data to train on.

    **vs WalkForwardCV**:
    - WalkForwardCV: Each split is a train/test pair for evaluation
    - CrossFitCV: Each observation gets ONE out-of-sample prediction

    Example
    -------
    >>> import numpy as np
    >>> X = np.arange(200).reshape(-1, 1)
    >>> cv = CrossFitCV(n_splits=5, extra_gap=2)
    >>> for train_idx, test_idx in cv.split(X):
    ...     print(f"Train: 0-{train_idx[-1]}, Test: {test_idx[0]}-{test_idx[-1]}")
    Train: 0-37, Test: 40-79
    Train: 0-77, Test: 80-119
    Train: 0-117, Test: 120-159
    Train: 0-157, Test: 160-199

    References
    ----------
    Chernozhukov, V., et al. (2018). Double/debiased machine learning for
    treatment and structural parameters. The Econometrics Journal, 21(1), C1-C68.

    See Also
    --------
    WalkForwardCV : Standard walk-forward CV for model evaluation.
    dm_test : Uses cross-fitted predictions for forecast comparison.
    """

    @keyword_only_after(1)
    def __init__(
        self,
        n_splits: int = 5,
        extra_gap: int = 0,
        test_size: int | None = None,
    ) -> None:
        """Initialize CrossFitCV."""
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")

        if extra_gap < 0:
            raise ValueError(f"extra_gap must be >= 0, got {extra_gap}")

        if test_size is not None and test_size < 1:
            raise ValueError(f"test_size must be >= 1, got {test_size}")

        self.n_splits = n_splits
        self.extra_gap = extra_gap
        self.test_size = test_size

    def _fold_size(self, n_samples: int) -> int:
        """
        Return the rows per fold, or raise ``ValueError`` when the folds do not fit.

        Two conditions are checked. ``n_splits`` folds of that size must fit in
        ``n_samples`` rows. And fold 1, which trains on the fewest rows, must keep at
        least one training row after ``extra_gap`` rows are left out.

        Examples
        --------
        >>> CrossFitCV(n_splits=5)._fold_size(100)
        20
        >>> CrossFitCV(n_splits=5, test_size=30)._fold_size(100)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: Not enough samples (100) for 5 splits. Need at least 150 samples ...
        """
        # Plain Python integers: a NumPy scalar of a narrow type would wrap in the
        # products below and pass the size check.
        n_samples, n_splits, extra_gap = int(n_samples), int(self.n_splits), int(self.extra_gap)
        fold_size = n_samples // n_splits if self.test_size is None else int(self.test_size)

        if fold_size < 1:
            raise ValueError(f"Not enough samples ({n_samples}) for {n_splits} splits")
        if n_splits * fold_size > n_samples:
            raise ValueError(
                f"Not enough samples ({n_samples}) for {n_splits} splits. "
                f"Need at least {n_splits * fold_size} samples "
                f"(n_splits={n_splits} x test_size={fold_size}). "
                f"Reduce n_splits or test_size."
            )
        if fold_size <= extra_gap:
            why = (
                f"Fold 1 would train on 0 samples and needs at least 1 sample: "
                f"its test rows start at row {fold_size}, and extra_gap={extra_gap} rows "
                f"are left out before them."
            )
            if self.test_size is not None:
                # No number of samples helps: the fold size is fixed by test_size.
                raise ValueError(
                    f"test_size={fold_size} must be larger than extra_gap={extra_gap}. {why} "
                    f"Increase test_size or reduce extra_gap."
                )
            raise ValueError(
                f"Not enough samples ({n_samples}) for {n_splits} splits. {why} "
                f"Need at least {n_splits * (extra_gap + 1)} samples "
                f"(n_splits={n_splits} x (extra_gap + 1)). Reduce n_splits or extra_gap."
            )
        return fold_size

    def _calculate_fold_indices(self, n_samples: int) -> list[tuple[int, int]]:
        """
        Calculate (start, end) indices for each fold.

        Returns list of (start, end) tuples where end is exclusive. There are
        ``n_splits`` of them, and the last one ends at ``n_samples``.

        Raises
        ------
        ValueError
            If the folds do not fit (see :meth:`_fold_size`).

        Examples
        --------
        >>> CrossFitCV(n_splits=4, test_size=10)._calculate_fold_indices(100)
        [(0, 10), (10, 20), (20, 30), (30, 100)]
        """
        fold_size = self._fold_size(n_samples)
        folds = [(k * fold_size, (k + 1) * fold_size) for k in range(self.n_splits - 1)]
        # The last fold takes the rows that remain.
        folds.append(((self.n_splits - 1) * fold_size, int(n_samples)))
        return folds

    def split(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test sets.

        For fold k (k >= 1):
        - Train indices: all samples from folds 0 to k-1 (minus gap)
        - Test indices: samples in fold k

        Fold 0 is skipped since there's no training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data
        y : array-like of shape (n_samples,), optional
            Target (not used, for API compatibility)
        groups : array-like of shape (n_samples,), optional
            Group labels (not used, for API compatibility)

        Yields
        ------
        train : np.ndarray
            Training set indices
        test : np.ndarray
            Test set indices

        Raises
        ------
        ValueError
            If the folds do not fit in the data, or ``extra_gap`` leaves fold 1
            without a training row. The check runs when the first fold is asked for.

        Examples
        --------
        >>> import numpy as np
        >>> cv = CrossFitCV(n_splits=3, extra_gap=1)
        >>> [(tr.tolist(), te.tolist()) for tr, te in cv.split(np.zeros((6, 1)))]
        [([0], [2, 3]), ([0, 1, 2], [4, 5])]
        """
        n_samples = len(cast(Sized, X)) if not hasattr(X, "shape") else X.shape[0]
        folds = self._calculate_fold_indices(n_samples)

        # Skip fold 0 - no training data available
        for k in range(1, len(folds)):
            test_start, test_end = folds[k]

            # Train on all previous folds. CrossFitCV has no horizon parameter, so the
            # rows left out are extra_gap. _fold_size has checked that train_end >= 1.
            train_end = test_start - self.extra_gap

            train_indices = np.arange(0, train_end, dtype=np.intp)
            test_indices = np.arange(test_start, test_end, dtype=np.intp)

            yield train_indices, test_indices

    def get_n_splits(
        self,
        X: ArrayLike | None = None,
        y: ArrayLike | None = None,
        groups: ArrayLike | None = None,
        *,
        strict: bool = True,
    ) -> int:
        """
        Return number of splitting iterations.

        Parameters
        ----------
        X : array-like, optional
            Training data. If provided, the folds are computed for it, so a
            configuration that does not fit raises (or returns 0, see ``strict``).
        y : array-like, optional
            Not used, for API compatibility.
        groups : array-like, optional
            Not used, for API compatibility.
        strict : bool, default=True
            If True (default), raise ValueError on failure.
            If False, return 0 on failure.

            .. versionadded:: 1.0.0

        Returns
        -------
        int
            Number of splits: ``n_splits - 1``, because fold 0 has no training
            data. ``split`` yields that many folds or raises.

        Examples
        --------
        >>> CrossFitCV(n_splits=5).get_n_splits()
        4
        """
        if X is not None:
            try:
                return sum(1 for _ in self.split(X))
            except ValueError as e:
                if strict:
                    raise ValueError(
                        f"Cannot compute n_splits: {e}. "
                        f"Set strict=False to return 0 instead of raising."
                    ) from e
                return 0
        return self.n_splits - 1

    def fit_predict(
        self,
        model: SupportsFitPredict,
        X: ArrayLike,
        y: ArrayLike,
    ) -> np.ndarray:
        """
        Return out-of-sample predictions for all observations.

        Each observation (except fold 0) appears in exactly one test fold.
        Predictions for fold 0 are NaN since there's no training data.

        Parameters
        ----------
        model : sklearn estimator
            Model with fit(X, y) and predict(X) methods.
        X : ArrayLike
            Features array of shape (n_samples, n_features)
        y : ArrayLike
            Target array of shape (n_samples,)

        Returns
        -------
        np.ndarray
            Out-of-sample predictions, shape (n_samples,).
            First fold values are NaN.
        """
        X = np.asarray(X)
        y = np.asarray(y)
        n_samples = len(y)

        predictions = np.full(n_samples, np.nan)

        for train_idx, test_idx in self.split(X):
            try:
                model_clone = clone(model)
            except TypeError:
                # Not an sklearn estimator: deep-copy for a fresh per-fold instance
                # (avoids cross-fold state leakage for stateful learners).
                model_clone = deepcopy(model)

            model_clone.fit(X[train_idx], y[train_idx])
            predictions[test_idx] = model_clone.predict(X[test_idx])

        return cast(np.ndarray, predictions)

    def fit_predict_residuals(
        self,
        model: SupportsFitPredict,
        X: ArrayLike,
        y: ArrayLike,
    ) -> np.ndarray:
        """
        Return out-of-sample residuals (y - y_hat).

        Parameters
        ----------
        model : sklearn estimator
            Model with fit/predict interface
        X : ArrayLike
            Features
        y : ArrayLike
            Target

        Returns
        -------
        np.ndarray
            Out-of-sample residuals, shape (n_samples,)
        """
        predictions = self.fit_predict(model, X, y)
        return cast(np.ndarray, np.asarray(y) - predictions)

    def get_fold_indices(self, X: ArrayLike) -> list[tuple[int, int]]:
        """
        Return (start, end) indices for each fold.

        Parameters
        ----------
        X : array-like
            Data array

        Returns
        -------
        List[Tuple[int, int]]
            List of (start, end) for each fold
        """
        n_samples = len(cast(Sized, X)) if not hasattr(X, "shape") else X.shape[0]
        return self._calculate_fold_indices(n_samples)

    def temporal_tags(self) -> TemporalTags:
        """Declared capabilities (see :class:`~temporalcv.TemporalTags`).

        ``produces_oof=True``: ``CrossFitCV`` is a :class:`~temporalcv.CrossFitter`.
        """
        return TemporalTags(
            forward_only=True,
            deterministic=True,
            produces_oof=True,
            requires_groups=False,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"CrossFitCV(n_splits={self.n_splits}, "
            f"extra_gap={self.extra_gap}, "
            f"test_size={self.test_size})"
        )


# =============================================================================
# cross_fit_residualize - Dual-variable Out-of-Fold Residualization
# =============================================================================


@keyword_only_after(0)
def cross_fit_residualize(
    model_a: SupportsFitPredict,
    model_b: SupportsFitPredict,
    X: ArrayLike,
    A: ArrayLike,
    B: ArrayLike,
    cv: Splitter,
) -> tuple[np.ndarray, np.ndarray]:
    """Residualize two targets on shared controls out-of-fold (partialling-out seam).

    Estimates ``A_resid = A - E[A | X]`` and ``B_resid = B - E[B | X]`` using
    out-of-fold predictions over the *same* temporal fold sequence, so the two residual
    vectors are mutually aligned. This is the residual-on-residual seam that
    Frisch-Waugh-Lovell partialling-out and Double ML build on: regressing ``A_resid``
    on ``B_resid`` is the partialling-out (Neyman-orthogonal) estimator. Out-of-fold
    residuals remove own-observation overfitting bias; orthogonality makes the estimate
    insensitive to first-order nuisance error, which still requires adequate nuisance
    convergence rates.

    Parameters
    ----------
    model_a, model_b : sklearn estimator
        Nuisance learners for ``A`` and ``B`` respectively. Each must implement
        ``fit(X, y)`` and ``predict(X)``; both are cloned per fold via
        :func:`sklearn.base.clone` (falling back to the original object if it is not
        cloneable, matching :meth:`CrossFitCV.fit_predict`).
    X : ArrayLike of shape (n_samples, n_features)
        Shared controls / conditioning set both targets are residualized on.
    A, B : ArrayLike of shape (n_samples,)
        The two targets to residualize (e.g. outcome and treatment).
    cv : Splitter
        Any temporal splitter yielding ``(train_idx, test_idx)`` index pairs
        (e.g. :class:`CrossFitCV`, :class:`WalkForwardCV`). Only :meth:`split` is used,
        so the residualization inherits the splitter's leakage guarantees.

    Returns
    -------
    A_resid, B_resid : np.ndarray of shape (n_samples,)
        Out-of-fold residuals. Rows never covered by any test fold (e.g. fold 0 of a
        forward-only :class:`CrossFitCV`, which has no history to train on) are ``NaN``
        in **both** outputs, identically — a single ``~np.isnan`` mask drops them while
        keeping the two vectors aligned.

    Raises
    ------
    ValueError
        If ``X``, ``A`` and ``B`` do not share their first-axis length, or if
        ``cv.split(X)`` yields no folds (returning all-NaN would silently propagate NaN
        estimates downstream under partialling-out, so an empty splitter is rejected).

    Notes
    -----
    The fold loop runs **once**: for each ``(train_idx, test_idx)`` both models are fit
    on ``X[train_idx]`` (against ``A`` / ``B``) and predict on ``X[test_idx]``. Iterating
    the splitter a single time guarantees the shared coverage mask and is safe for
    single-use generator splitters.

    Knowledge Tier: [T1] - Partialling-out (Robinson 1988); [T2] - forward-only
    cross-fitting (the DML guarantees of Chernozhukov et al. 2018 are proved for
    random K-fold splits of i.i.d. data).

    Example
    -------
    >>> from sklearn.linear_model import LinearRegression
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((200, 3))
    >>> d = X[:, 0] + rng.standard_normal(200) * 0.1
    >>> y = 2.0 * d + X[:, 1] + rng.standard_normal(200) * 0.1
    >>> cv = CrossFitCV(n_splits=5)
    >>> y_res, d_res = cross_fit_residualize(
    ...     model_a=LinearRegression(), model_b=LinearRegression(), X=X, A=y, B=d, cv=cv
    ... )
    >>> mask = ~np.isnan(y_res)  # identical mask applies to d_res
    >>> theta = float(np.polyfit(d_res[mask], y_res[mask], 1)[0])  # ~2.0 (true effect)

    Note: use a nuisance learner matched to the data-generating process; an underfitting
    learner biases the partialled-out estimate. The seam does not validate fit quality.

    See Also
    --------
    CrossFitCV.fit_predict : Single-target out-of-fold predictions.
    CrossFitCV.fit_predict_residuals : Single-target out-of-fold residuals.
    """
    X = np.asarray(X)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    n_samples = A.shape[0]

    if X.shape[0] != n_samples or B.shape[0] != n_samples:
        raise ValueError(
            "X, A, B must share the first-axis length; got "
            f"X={X.shape[0]}, A={n_samples}, B={B.shape[0]}."
        )

    folds = list(cv.split(X))
    if not folds:
        raise ValueError(
            f"{type(cv).__name__}.split yielded no folds for n_samples={n_samples}; "
            "cannot residualize (an all-NaN result would silently produce NaN estimates "
            "downstream). Use more observations, fewer splits, or a smaller gap."
        )

    a_hat = np.full(n_samples, np.nan)
    b_hat = np.full(n_samples, np.nan)

    for train_idx, test_idx in folds:
        for model, target, out in ((model_a, A, a_hat), (model_b, B, b_hat)):
            try:
                fold_model = clone(model)
            except TypeError:
                # Not an sklearn estimator: deep-copy so each fold trains a fresh,
                # independent instance (no state leakage across folds for stateful
                # learners). Raises if the object is genuinely un-copyable.
                fold_model = deepcopy(model)
            fold_model.fit(X[train_idx], target[train_idx])
            out[test_idx] = fold_model.predict(X[test_idx])

    return A - a_hat, B - b_hat


# =============================================================================
# walk_forward_evaluate Function
# =============================================================================


@keyword_only_after(3)
def walk_forward_evaluate(
    model: SupportsFitPredict,
    X: ArrayLike,
    y: ArrayLike,
    cv: WalkForwardCV | None = None,
    n_splits: int = 5,
    horizon: int | None = None,
    window_type: Literal["expanding", "sliding"] = "expanding",
    window_size: int | None = None,
    extra_gap: int = 0,
    test_size: int = 1,
    verbose: bool = False,
) -> WalkForwardResults:
    """
    Evaluate model using walk-forward cross-validation.

    Convenience function that runs walk-forward CV and returns structured
    results with per-split and aggregate metrics. Follows sklearn patterns:
    clones model for each split to ensure independence.

    Parameters
    ----------
    model : sklearn-compatible estimator
        Model with fit(X, y) and predict(X) methods. Will be cloned
        for each split.
    X : ArrayLike
        Features array of shape (n_samples, n_features) or (n_samples,).
        If pandas DataFrame/Series with DatetimeIndex, dates are captured.
    y : ArrayLike
        Target array of shape (n_samples,)
    cv : WalkForwardCV, optional
        Pre-configured CV splitter. If provided, other CV parameters
        are ignored.
    n_splits : int, default=5
        Number of CV folds (ignored if cv is provided)
    horizon : int, optional
        Forecast horizon for gap validation (ignored if cv is provided)
    window_type : {"expanding", "sliding"}, default="expanding"
        Training window type (ignored if cv is provided)
    window_size : int, optional
        Window size for sliding window (ignored if cv is provided)
    extra_gap : int, default=0
        Additional gap between train and test (ignored if cv is provided)
    test_size : int, default=1
        Number of test samples per fold (ignored if cv is provided)
    verbose : bool, default=False
        If True, print progress for each split

    Returns
    -------
    WalkForwardResults
        Aggregated results with per-split metrics and overall metrics.
        Access via .mae, .rmse, .bias properties or iterate over .splits.

    Example
    -------
    >>> from sklearn.linear_model import Ridge
    >>> import numpy as np
    >>>
    >>> # Generate sample data
    >>> rng = np.random.default_rng(42)
    >>> X = rng.standard_normal((200, 5))
    >>> y = X[:, 0] * 0.5 + rng.standard_normal(200) * 0.1
    >>>
    >>> # Evaluate model
    >>> results = walk_forward_evaluate(Ridge(), X, y, n_splits=5, extra_gap=2)
    >>> bool(results.mae >= 0)
    True
    >>> bool(results.rmse >= results.mae)  # RMSE >= MAE always
    True
    >>>
    >>> # Access per-split details
    >>> bool(len(results.splits) == 5)
    True
    >>> all(s.mae >= 0 for s in results.splits)
    True

    Notes
    -----
    **Model cloning**: Each split gets a fresh clone of the model via
    sklearn.base.clone(). If clone() fails (non-sklearn model), the
    original model is reused (be aware this may cause state leakage).

    **Date extraction**: If X is a pandas DataFrame/Series with DatetimeIndex,
    the SplitResult objects will include train_start_date, train_end_date,
    test_start_date, and test_end_date fields.

    Knowledge Tier: [T2] - Convenience wrapper over established WalkForwardCV.
    """
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)

    # Create CV splitter if not provided
    if cv is None:
        cv = WalkForwardCV(
            n_splits=n_splits,
            horizon=horizon,
            window_type=window_type,
            window_size=window_size,
            extra_gap=extra_gap,
            test_size=test_size,
        )

    # Attempt to extract dates from X if it's a pandas object
    dates = None
    try:
        import pandas as pd

        if hasattr(X, "index") and isinstance(X.index, pd.DatetimeIndex):
            dates = X.index
    except ImportError:
        pass  # pandas not available

    # Collect split results
    split_results: list[SplitResult] = []

    for split_idx, (train_idx, test_idx) in enumerate(cv.split(X_arr)):
        if verbose:
            logger.info(
                "Split %d: train[%d:%d], test[%d:%d]",
                split_idx,
                train_idx[0],
                train_idx[-1],
                test_idx[0],
                test_idx[-1],
            )

        # A fresh copy for this split: the caller's object is never fitted.
        model_clone = fresh_copy(model)

        # Fit and predict
        model_clone.fit(X_arr[train_idx], y_arr[train_idx])
        predictions = model_clone.predict(X_arr[test_idx])
        actuals = y_arr[test_idx]

        # Build SplitResult
        train_start_date = None
        train_end_date = None
        test_start_date = None
        test_end_date = None

        if dates is not None:
            train_start_date = dates[train_idx[0]]
            train_end_date = dates[train_idx[-1]]
            test_start_date = dates[test_idx[0]]
            test_end_date = dates[test_idx[-1]]

        split_result = SplitResult(
            split_idx=split_idx,
            train_start=int(train_idx[0]),
            train_end=int(train_idx[-1]),
            test_start=int(test_idx[0]),
            test_end=int(test_idx[-1]),
            predictions=np.asarray(predictions),
            actuals=np.asarray(actuals),
            train_start_date=train_start_date,
            train_end_date=train_end_date,
            test_start_date=test_start_date,
            test_end_date=test_end_date,
        )
        split_results.append(split_result)

    # Build CV config for reference
    cv_config = {
        "n_splits": cv.n_splits,
        "horizon": cv.horizon,
        "window_type": cv.window_type,
        "window_size": cv.window_size,
        "extra_gap": cv.extra_gap,
        "test_size": cv.test_size,
    }

    return WalkForwardResults(splits=split_results, cv_config=cv_config)


# =============================================================================
# NestedWalkForwardCV - Nested CV for Hyperparameter Tuning
# =============================================================================


_SCORINGS = ("neg_mean_squared_error", "neg_mean_absolute_error")

_R2_REFUSED = (
    'scoring="r2" is not defined here: every inner validation fold and every outer test fold of '
    "NestedWalkForwardCV holds one row, and R² needs two or more. Over the pooled validation rows "
    "of targets that are not all equal, R² ranks the candidates as "
    '"neg_mean_squared_error" does: use that.'
)


def _check_scoring(scoring: Any) -> None:
    """
    Refuse a scoring that is unknown, or not defined on the one row of a fold.

    Parameters
    ----------
    scoring : str or callable
        The ``scoring`` of ``NestedWalkForwardCV``.

    Raises
    ------
    ValueError
        For ``"r2"`` or ``sklearn.metrics.r2_score``, and for a string that is not one of
        ``_SCORINGS``.
    """
    from sklearn.metrics import r2_score

    if scoring is r2_score or (isinstance(scoring, str) and scoring == "r2"):
        raise ValueError(_R2_REFUSED)
    if callable(scoring):
        return
    if not isinstance(scoring, str) or scoring not in _SCORINGS:
        raise ValueError(
            f"Unknown scoring: {scoring!r}. Available: {list(_SCORINGS)} or a callable."
        )


def _finite(value: Any) -> bool:
    """
    Whether a score is a finite number, decided in its own type.

    ``np.isfinite`` refuses a ``Decimal`` and an integer beyond ``int64``, and converting a
    ``np.longdouble`` to a float would make a finite value beyond the largest float infinite.
    NaN is the one value unequal to itself.

    Parameters
    ----------
    value : number
        A score, or the mean of scores.

    Returns
    -------
    bool
        False for NaN and for an infinity of either sign.
    """
    return bool(value == value) and bool(abs(value) != math.inf)


def _shown(value: Any) -> str:
    """A short description of a parameter combination that no ``__repr__`` can make fail."""
    shorter = reprlib.Repr()
    shorter.maxlevel, shorter.maxdict, shorter.maxlist = 2, 4, 4
    shorter.maxstring = shorter.maxother = 60
    return shorter.repr(value)


def _best_finite(results: list[dict[str, Any]], outer_fold: int) -> int:
    """
    The index of the candidate with the highest finite mean score.

    ``np.argmax`` ranks NaN above every number, so a candidate whose mean is NaN would win
    the search in silence (#187). Candidates whose mean is not finite are left out with a
    ``UserWarning``. The means are compared in their own type, as Python compares them:
    the first of equal means wins, as with ``np.argmax``.

    Parameters
    ----------
    results : list of dict
        One entry per candidate, with its ``"mean_score"`` and ``"params"``.
    outer_fold : int
        The outer fold of this inner search, named in the warning and the error.

    Returns
    -------
    int
        The index into ``results``.

    Raises
    ------
    ValueError
        If no candidate has a finite mean.
    """
    means = [r["mean_score"] for r in results]
    finite = [k for k, mean in enumerate(means) if _finite(mean)]
    if not finite:
        shown = ", ".join(str(mean) for mean in means[:6]) + (", ..." if len(means) > 6 else "")
        raise ValueError(
            f"Outer fold {outer_fold}: no parameter combination has a finite mean inner score "
            f"(means: {shown}). The scorer must give a finite number for one row: every inner "
            "validation fold holds one."
        )
    if len(finite) < len(results):
        kept = set(finite)
        left_out = [k for k in range(len(results)) if k not in kept]
        named = "; ".join(f"{k}: {_shown(results[k]['params'])}" for k in left_out[:5])
        more = f"; and {len(left_out) - 5} more" if len(left_out) > 5 else ""
        warnings.warn(
            f"Outer fold {outer_fold}: {len(left_out)} of {len(results)} parameter combinations "
            f"have a mean inner score that is not finite, and are not selected (by their index "
            f"in cv_results_['param_combinations']): {named}{more}.",
            UserWarning,
            stacklevel=find_stack_level(),
        )
    return max(finite, key=lambda k: means[k])


def _vote_key(params: dict[str, Any], index: int) -> Any:
    """
    What the outer folds vote on: the parameter values where they can be hashed, else the index.

    Equal values drawn twice by a randomized search then pool their votes, as before; a list or
    an array as a value no longer fails the vote after every fit.
    """
    key = tuple(sorted(params.items()))
    try:
        hash(key)
    except TypeError:
        return index
    return key


class NestedWalkForwardCV:
    """
    Nested walk-forward cross-validation for hyperparameter tuning.

    Maintains temporal integrity in both inner and outer loops. The outer loop
    provides unbiased performance estimates while the inner loop selects
    hyperparameters. Supports both exhaustive grid search and randomized search.

    Knowledge Tier: [T1] - Nested CV established by Bergmeir & Benítez (2012),
    Varma & Simon (2006).

    Parameters
    ----------
    estimator : sklearn estimator
        Model with fit(X, y) and predict(X) methods. Must support set_params().
    param_grid : Dict[str, List], optional
        Parameter grid for exhaustive search. Each key is a parameter name,
        each value is a list of values to try. Mutually exclusive with
        param_distributions.
    param_distributions : Dict[str, Any], optional
        Parameter distributions for randomized search. Each key is a parameter
        name, each value is a distribution (list or scipy.stats distribution).
        Requires n_iter to be set. Mutually exclusive with param_grid.
    n_iter : int, optional
        Number of parameter combinations to try for randomized search.
        Required when using param_distributions.
    n_outer_splits : int, default=3
        Number of outer CV folds for performance estimation.
    n_inner_splits : int, default=5
        Number of inner CV folds for hyperparameter selection. An outer
        training fold that holds fewer is searched on the folds it holds, with
        a ``UserWarning`` that states the count; one that holds fewer than two
        is not searched, and the first parameter combination is returned for it.
    horizon : int, default=1
        Forecast horizon. Used to enforce gap >= horizon in both loops.
    extra_gap : int, optional
        Additional gap beyond the horizon. Defaults to zero.
    window_type : {"expanding", "sliding"}, default="expanding"
        Outer training window type. The inner folds always expand inside the
        outer training fold and keep the gap ``horizon + extra_gap``. Within a
        sliding window they start at its left edge, so the earliest of ``k``
        inner folds trains on ``window_size - (horizon + extra_gap) - k`` rows,
        and the search tunes for a sample smaller than the outer fit's: keep
        ``n_inner_splits`` small against ``window_size``.
    window_size : int, optional
        Training rows. Required for ``window_type="sliding"``, where every
        outer training fold holds exactly ``window_size`` rows and an inner
        fold needs one training row at least. With ``"expanding"``, the
        minimum number of training rows of every outer and inner fold.
    scoring : str or callable, default="neg_mean_squared_error"
        Scoring metric, higher is better: "neg_mean_squared_error",
        "neg_mean_absolute_error", or a callable ``scorer(y_true, y_pred) ->
        float``. Every inner validation fold and every outer test fold holds
        one row, so a scorer must give a finite number for one row. "r2", and
        ``sklearn.metrics.r2_score`` as the callable, raise ``ValueError`` here:
        R² needs two rows, and over the pooled validation rows of targets that
        are not all equal it ranks the candidates as "neg_mean_squared_error"
        does. A candidate whose mean inner score is not finite is not selected,
        with a ``UserWarning``; if no candidate has a finite mean, ``fit``
        raises ``ValueError``. Scores are compared in the type the scorer
        returns. When an outer training fold is too short for two inner folds,
        the search warns and takes the first candidate without scoring any.
    refit : bool, default=True
        If True, refit the estimator on all data using best_params after CV.
    rng : numpy.random.Generator, int or None, optional
        Seed of the randomized search: an int gives the same candidates at every fit, a
        Generator is drawn from at each fit and advances, and None gives new candidates.
    n_jobs : int, default=1
        Number of parallel jobs. -1 uses all cores.
    verbose : int, default=0
        Verbosity level. 0=silent, 1=progress, 2=detailed.

    Attributes
    ----------
    best_params_ : Dict[str, Any]
        Best hyperparameters found (most frequently selected across folds).
    best_estimator_ : estimator
        Estimator refitted on all data with best_params_ (requires refit=True).
    cv_results_ : Dict[str, np.ndarray]
        Detailed results per outer fold and parameter combination.
    outer_scores_ : np.ndarray
        Unbiased scores on each outer test fold.
    mean_outer_score_ : float
        Mean of outer_scores_.
    std_outer_score_ : float
        Standard deviation of outer_scores_.
    best_params_per_fold_ : List[Dict[str, Any]]
        Best parameters selected in each outer fold.
    params_stability_ : float
        Fraction of folds that selected the same parameters as best_params_.

    Examples
    --------
    >>> import numpy as np
    >>> from temporalcv import NestedWalkForwardCV
    >>> from sklearn.linear_model import Ridge
    >>>
    >>> rng = np.random.default_rng(0)
    >>> X = rng.standard_normal((200, 3))
    >>> y = X[:, 0] * 0.5 + rng.standard_normal(200) * 0.1
    >>>
    >>> # Grid search
    >>> nested_cv = NestedWalkForwardCV(
    ...     estimator=Ridge(),
    ...     param_grid={"alpha": [0.01, 0.1, 1.0, 10.0]},
    ...     n_outer_splits=3,
    ...     n_inner_splits=5,
    ...     horizon=4,
    ... )
    >>> nested_cv.fit(X, y)
    NestedWalkForwardCV(search='grid', n_outer=3, n_inner=5, horizon=4, extra_gap=0)
    >>> "alpha" in nested_cv.best_params_
    True
    >>> bool(np.isfinite(nested_cv.mean_outer_score_))
    True
    >>>
    >>> # Randomized search with distributions
    >>> from scipy.stats import loguniform
    >>> nested_cv = NestedWalkForwardCV(
    ...     estimator=Ridge(),
    ...     param_distributions={"alpha": loguniform(1e-3, 1e2)},
    ...     n_iter=20,
    ...     n_outer_splits=3,
    ... )

    Notes
    -----
    **Temporal Safety**: Both inner and outer loops use WalkForwardCV with
    gap >= horizon. The inner loop only sees outer training data, never
    outer test data. Every fit, inner, outer or the refit, gets its own copy
    of the estimator and of each parameter value (``sklearn.base.clone`` with
    ``safe=False``, as scikit-learn's searches do), so an estimator given as
    a grid value carries no state from one fit into the next. A value that
    can be neither cloned nor deep-copied raises ``TypeError``, naming the
    parameter. An estimator whose ``__sklearn_clone__`` returns itself, such
    as scikit-learn's ``FrozenEstimator``, is shared by every fit, as in
    scikit-learn's searches.

    **Best Params Selection**: Uses voting across outer folds. The parameter
    combination selected most frequently wins; of combinations selected
    equally often, the one an earlier outer fold selected. Equal values vote
    together, and a combination with a value that cannot be hashed, such as
    a list, votes by its index in ``cv_results_["param_combinations"]``.

    **Params Stability**: Low stability (<0.6) suggests hyperparameters are
    sensitive to the training data, which may indicate overfitting or
    insufficient data.

    References
    ----------
    Bergmeir, C. & Benítez, J.M. (2012). On the use of cross-validation for
    time series predictor evaluation. Information Sciences, 191, 192-213.

    Varma, S. & Simon, R. (2006). Bias in error estimation when using
    cross-validation for model selection. BMC Bioinformatics, 7(1), 91.

    See Also
    --------
    WalkForwardCV : Single-level walk-forward CV.
    sklearn.model_selection.GridSearchCV : sklearn's grid search (non-temporal).
    """

    # The old name of rng, until 3.0.0 (ADR 0003, decision 4)
    random_state = RenamedAttribute("random_state", "rng")

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A search pickled by 2.5.0 holds its seed under random_state
        self.__dict__.update(renamed_state(state, random_state="rng"))

    @renamed_keywords(random_state="rng")
    @keyword_only_after(1)
    def __init__(
        self,
        estimator: Any,
        param_grid: dict[str, list[Any]] | None = None,
        param_distributions: dict[str, Any] | None = None,
        *,
        n_iter: int | None = None,
        n_outer_splits: int = 3,
        n_inner_splits: int = 5,
        horizon: int = 1,
        extra_gap: int | None = None,
        window_type: Literal["expanding", "sliding"] = "expanding",
        window_size: int | None = None,
        scoring: str | Any = "neg_mean_squared_error",
        refit: bool = True,
        rng: np.random.Generator | int | None = None,
        n_jobs: int = 1,
        verbose: int = 0,
    ) -> None:
        """Initialize NestedWalkForwardCV."""
        # Validate search type
        if param_grid is None and param_distributions is None:
            raise ValueError("Either param_grid or param_distributions must be provided")
        if param_grid is not None and param_distributions is not None:
            raise ValueError(
                "Cannot specify both param_grid and param_distributions. "
                "Use param_grid for exhaustive search or "
                "param_distributions + n_iter for randomized search."
            )
        if param_distributions is not None and n_iter is None:
            raise ValueError("n_iter is required when using param_distributions")

        # Validate CV parameters
        if n_outer_splits < 2:
            raise ValueError(f"n_outer_splits must be >= 2, got {n_outer_splits}")
        if n_inner_splits < 2:
            raise ValueError(f"n_inner_splits must be >= 2, got {n_inner_splits}")
        # Count inner folds with Python integers. A narrow NumPy scalar can
        # overflow on a large outer fold or wrap a negative count to positive.
        horizon = _whole_number(horizon, "horizon")
        if extra_gap is not None:
            extra_gap = _whole_number(extra_gap, "extra_gap")
        if window_size is not None:
            window_size = _whole_number(window_size, "window_size")
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        check_option("window_type", window_type, _WINDOW_TYPES)
        _check_scoring(scoring)

        # Default extra_gap to 0 (minimum safe separation = horizon only)
        # Formula: total_separation = horizon + extra_gap
        if extra_gap is None:
            extra_gap = 0
            if verbose >= 1:
                warnings.warn(
                    f"extra_gap defaulting to 0. Total separation will be {horizon} (horizon only). "
                    f"For safety margin, consider extra_gap > 0.",
                    UserWarning,
                    stacklevel=find_stack_level(),
                )

        self.estimator = estimator
        self.param_grid = param_grid
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.n_outer_splits = n_outer_splits
        self.n_inner_splits = n_inner_splits
        self.horizon = horizon
        self.extra_gap = extra_gap
        self.window_type = window_type
        self.window_size = window_size
        self.scoring = scoring
        self.refit = refit
        self.rng = rng
        self.n_jobs = n_jobs
        self.verbose = verbose

        # Results (populated by fit)
        self._best_params: dict[str, Any] | None = None
        self._best_estimator: Any | None = None
        self._cv_results: dict[str, Any] | None = None
        self._outer_scores: np.ndarray | None = None
        self._best_params_per_fold: list[dict[str, Any]] | None = None
        self._inner_cv_results: list[dict[str, Any]] | None = None

    def _get_param_combinations(
        self, rng: np.random.Generator | None = None
    ) -> list[dict[str, Any]]:
        """
        Generate parameter combinations to evaluate.

        For grid search: all combinations.
        For randomized search: n_iter sampled combinations.
        """
        from itertools import product

        if self.param_grid is not None:
            # Grid search: all combinations
            keys = list(self.param_grid.keys())
            values = [self.param_grid[k] for k in keys]
            return [dict(zip(keys, combo)) for combo in product(*values)]
        else:
            # Randomized search: sample n_iter combinations
            assert self.param_distributions is not None
            assert self.n_iter is not None

            if rng is None:
                rng = generator(self.rng)

            combinations = []
            for _ in range(self.n_iter):
                combo = {}
                for param, dist in self.param_distributions.items():
                    if hasattr(dist, "rvs"):
                        # scipy.stats distribution
                        combo[param] = dist.rvs(random_state=rng)
                    elif isinstance(dist, (list, tuple, np.ndarray)):
                        # List of choices
                        combo[param] = rng.choice(dist)
                    else:
                        # Single value
                        combo[param] = dist
                combinations.append(combo)
            return combinations

    def _get_scorer(self) -> Any:
        """Get the scoring function, checking the scoring again in case it was set later."""
        _check_scoring(self.scoring)
        if callable(self.scoring):
            return self.scoring

        from sklearn.metrics import mean_absolute_error, mean_squared_error

        scorers = {
            "neg_mean_squared_error": lambda y, p: -mean_squared_error(y, p),
            "neg_mean_absolute_error": lambda y, p: -mean_absolute_error(y, p),
        }
        return scorers[self.scoring]

    def _configured(self, params: dict[str, Any]) -> Any:
        """
        A fresh copy of the estimator with ``params`` set, each value a copy of its own.

        Parameters
        ----------
        params : dict
            One parameter combination.

        Returns
        -------
        estimator
            ``fresh_copy`` of the estimator, with each value copied by
            ``sklearn.base.clone(value, safe=False)``, as scikit-learn's searches copy them:
            an estimator is cloned, a list, tuple, set or dict is copied element by element,
            and any other value is deep-copied.

        Raises
        ------
        TypeError
            If a value can be neither cloned nor deep-copied.

        Notes
        -----
        An estimator given as a grid value is one object; set on every fit as it is, a
        warm-started one would carry each fit's state into the next (#188). An estimator whose
        ``__sklearn_clone__`` returns itself, such as scikit-learn's ``FrozenEstimator``, is
        shared by every fit, as in scikit-learn's searches.
        """
        model = fresh_copy(self.estimator)
        copies = {}
        for name, value in params.items():
            try:
                copies[name] = clone(value, safe=False)
            except Exception as exc:
                raise TypeError(
                    f"Cannot copy the value of {name!r}, a {type(value).__name__}, for a fit "
                    f"of its own ({type(exc).__name__}: {exc}). Every fit gets its own copy of "
                    "each parameter value, as in scikit-learn's searches: give a value that "
                    "sklearn.base.clone or copy.deepcopy can copy."
                ) from exc
        model.set_params(**copies)
        return model

    def _inner_cv_search(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_combinations: list[dict[str, Any]],
        outer_fold: int,
    ) -> tuple[int, dict[str, Any]]:
        """
        Run inner CV to find best parameters.

        Returns (the index of the best combination, cv_details).
        """
        # The inner folds have one test row each and are tiled back from the last
        # row of this outer training fold, so k of them fit when the earliest one
        # has its training rows. A sliding outer fold is already exactly
        # window_size rows long. Requiring that size again leaves no test row.
        inner_size = None if self.window_type == "sliding" else self.window_size
        min_train = inner_size if inner_size is not None else 1
        n_fitting = max(0, len(X) - (self.horizon + self.extra_gap) - min_train)
        n_actual_splits = min(self.n_inner_splits, n_fitting)

        if n_actual_splits < 2:
            warnings.warn(
                f"Inner CV has only {n_actual_splits} splits. "
                f"Returning first parameter combination.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
            return 0, {"warning": "insufficient_inner_splits"}

        if n_actual_splits < self.n_inner_splits:
            warnings.warn(
                f"Inner CV uses {n_actual_splits} of the {self.n_inner_splits} folds requested: "
                f"an outer training fold of {len(X)} samples holds no more "
                f"(horizon={self.horizon}, extra_gap={self.extra_gap}, "
                f"minimum inner training rows={min_train}). Reduce n_inner_splits or the gap, "
                f"or give the outer training folds more rows.",
                UserWarning,
                stacklevel=find_stack_level(),
            )

        inner_cv = WalkForwardCV(
            n_splits=n_actual_splits,
            horizon=self.horizon,
            extra_gap=self.extra_gap,
            window_type="expanding",
            window_size=inner_size,
            test_size=1,
        )

        scorer = self._get_scorer()
        results: list[dict[str, Any]] = []

        # Evaluate each parameter combination
        for params in param_combinations:
            scores = []

            for train_idx, test_idx in inner_cv.split(X):
                model = self._configured(params)

                # Fit and score
                model.fit(X[train_idx], y[train_idx])
                preds = model.predict(X[test_idx])
                score = scorer(y[test_idx], preds)
                scores.append(score)

            # A score that is not finite makes these NaN or infinite; _best_finite reports it.
            with np.errstate(invalid="ignore", over="ignore"):
                mean_score, std_score = np.mean(scores), np.std(scores)
            results.append(
                {
                    "params": params,
                    "mean_score": mean_score,
                    "std_score": std_score,
                    "scores": scores,
                }
            )

        best_idx = _best_finite(results, outer_fold)

        cv_details = {
            "results": results,
            "best_idx": best_idx,
            "n_inner_splits": n_actual_splits,
        }

        return best_idx, cv_details

    def fit(self, X: ArrayLike, y: ArrayLike) -> NestedWalkForwardCV:
        """
        Run nested cross-validation.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features.
        y : array-like of shape (n_samples,)
            Target values.

        Returns
        -------
        self
            Fitted estimator with results populated.
        """
        from collections import Counter

        X_arr = np.asarray(X)
        y_arr = np.asarray(y)

        # Get parameter combinations
        rng = generator(self.rng)
        param_combinations = self._get_param_combinations(rng)
        if not param_combinations:
            raise ValueError(
                "The search has no parameter combination: param_grid holds an empty list of "
                "values, or n_iter is below 1."
            )

        if self.verbose:
            logger.info(
                "NestedWalkForwardCV: %d param combinations, Outer: %d splits, Inner: %d splits",
                len(param_combinations),
                self.n_outer_splits,
                self.n_inner_splits,
            )

        # Outer CV
        outer_cv = WalkForwardCV(
            n_splits=self.n_outer_splits,
            horizon=self.horizon,
            extra_gap=self.extra_gap,
            window_type=self.window_type,
            window_size=self.window_size,
            test_size=1,
        )

        scorer = self._get_scorer()
        outer_scores: list[float] = []
        best_index_per_fold: list[int] = []
        best_params_per_fold: list[dict[str, Any]] = []
        inner_cv_results: list[dict[str, Any]] = []

        for fold_idx, (train_outer, test_outer) in enumerate(outer_cv.split(X_arr)):
            if self.verbose:
                logger.info("Outer fold %d/%d", fold_idx + 1, self.n_outer_splits)

            X_train_outer = X_arr[train_outer]
            y_train_outer = y_arr[train_outer]
            X_test_outer = X_arr[test_outer]
            y_test_outer = y_arr[test_outer]

            # Warn if inner samples are too small
            if len(X_train_outer) < 30 * self.n_inner_splits:
                warnings.warn(
                    f"Outer fold {fold_idx}: Only {len(X_train_outer)} samples for "
                    f"{self.n_inner_splits} inner splits. "
                    f"Consider fewer inner splits or more data.",
                    UserWarning,
                    stacklevel=find_stack_level(),
                )

            # Inner CV on outer training data only
            fold_best_index, fold_cv_details = self._inner_cv_search(
                X_train_outer, y_train_outer, param_combinations, fold_idx
            )
            fold_best_params = param_combinations[fold_best_index]
            best_index_per_fold.append(fold_best_index)
            best_params_per_fold.append(fold_best_params)
            inner_cv_results.append(fold_cv_details)

            # Evaluate on outer test with best params
            final_model = self._configured(fold_best_params)
            final_model.fit(X_train_outer, y_train_outer)
            preds = final_model.predict(X_test_outer)
            score = scorer(y_test_outer, preds)
            outer_scores.append(score)

            if self.verbose >= 2:
                logger.info("  Best params: %s, Outer score: %.4f", fold_best_params, score)

        with np.errstate(invalid="ignore", over="ignore"):
            mean_outer, std_outer = np.mean(outer_scores), np.std(outer_scores)
        not_finite = [i for i, score in enumerate(outer_scores) if not _finite(score)]
        if not_finite:
            warnings.warn(
                f"The outer scores of folds {not_finite} of {len(outer_scores)} are not finite, "
                "so mean_outer_score_ is not finite. A scorer must give a finite number for one "
                "row, and a model whose prediction is not finite gives none.",
                UserWarning,
                stacklevel=find_stack_level(),
            )
        elif not _finite(mean_outer):
            warnings.warn(
                f"Every outer score is finite, but their mean is not: their sum overflows "
                f"(scores from {min(outer_scores)} to {max(outer_scores)}).",
                UserWarning,
                stacklevel=find_stack_level(),
            )

        # Determine best params by voting; the first of equal counts wins
        keys = [_vote_key(p, i) for p, i in zip(best_params_per_fold, best_index_per_fold)]
        winner, most_common_count = Counter(keys).most_common(1)[0]
        best_params = dict(best_params_per_fold[keys.index(winner)])

        # Calculate stability
        params_stability = most_common_count / len(best_params_per_fold)

        # Store results
        self._best_params = best_params
        self._outer_scores = np.array(outer_scores)
        self._best_params_per_fold = best_params_per_fold
        self._inner_cv_results = inner_cv_results

        # Build cv_results_ dict (sklearn-style)
        self._cv_results = {
            "mean_outer_score": mean_outer,
            "std_outer_score": std_outer,
            "outer_scores": np.array(outer_scores),
            "best_params_per_fold": best_params_per_fold,
            "params_stability": params_stability,
            "param_combinations": param_combinations,
            "inner_cv_results": inner_cv_results,
        }

        # Refit on all data
        if self.refit:
            final_estimator = self._configured(best_params)
            final_estimator.fit(X_arr, y_arr)
            self._best_estimator = final_estimator
        else:
            self._best_estimator = None

        if self.verbose:
            logger.info(
                "Best params: %s, Outer score: %.4f ± %.4f, Params stability: %.1f%%",
                best_params,
                mean_outer,
                std_outer,
                params_stability * 100,
            )

        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """
        Predict using the best estimator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples to predict.

        Returns
        -------
        np.ndarray
            Predicted values.

        Raises
        ------
        RuntimeError
            If refit=False or fit() has not been called.
        """
        if self._best_estimator is None:
            if not self.refit:
                raise RuntimeError(
                    "predict() requires refit=True. Set refit=True and call fit() again."
                )
            raise RuntimeError("Call fit() before predict().")
        return cast(np.ndarray, self._best_estimator.predict(X))

    @property
    def best_params_(self) -> dict[str, Any]:
        """Best hyperparameters found (most frequently selected)."""
        if self._best_params is None:
            raise RuntimeError("Call fit() first.")
        return self._best_params

    @property
    def best_estimator_(self) -> Any:
        """Estimator refitted on all data with best_params_."""
        if self._best_estimator is None:
            if not self.refit:
                raise RuntimeError("best_estimator_ requires refit=True.")
            raise RuntimeError("Call fit() first.")
        return self._best_estimator

    @property
    def cv_results_(self) -> dict[str, Any]:
        """Detailed CV results."""
        if self._cv_results is None:
            raise RuntimeError("Call fit() first.")
        return self._cv_results

    @property
    def outer_scores_(self) -> np.ndarray:
        """Unbiased scores on each outer test fold."""
        if self._outer_scores is None:
            raise RuntimeError("Call fit() first.")
        return self._outer_scores

    @property
    def mean_outer_score_(self) -> float:
        """Mean of outer_scores_, as ``cv_results_["mean_outer_score"]``."""
        return float(self.cv_results_["mean_outer_score"])

    @property
    def std_outer_score_(self) -> float:
        """Standard deviation of outer_scores_, as ``cv_results_["std_outer_score"]``."""
        return float(self.cv_results_["std_outer_score"])

    @property
    def best_params_per_fold_(self) -> list[dict[str, Any]]:
        """Best parameters selected in each outer fold."""
        if self._best_params_per_fold is None:
            raise RuntimeError("Call fit() first.")
        return self._best_params_per_fold

    @property
    def params_stability_(self) -> float:
        """Fraction of folds that selected the same best_params_."""
        if self._cv_results is None:
            raise RuntimeError("Call fit() first.")
        return cast(float, self._cv_results["params_stability"])

    def get_result(self) -> NestedCVResult:
        """
        Return structured result object.

        Returns
        -------
        NestedCVResult
            Structured result with all CV information.
        """
        if self._cv_results is None:
            raise RuntimeError("Call fit() first.")

        scoring_name = self.scoring if isinstance(self.scoring, str) else "custom"

        return NestedCVResult(
            best_params=self.best_params_,
            outer_scores=self.outer_scores_,
            mean_outer_score=self.mean_outer_score_,
            std_outer_score=self.std_outer_score_,
            inner_cv_results=self._inner_cv_results or [],
            n_outer_splits=self.n_outer_splits,
            n_inner_splits=self.n_inner_splits,
            scoring=scoring_name,
            best_params_per_fold=self.best_params_per_fold_,
            params_stability=self.params_stability_,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        search_type = "grid" if self.param_grid is not None else "random"
        return (
            f"NestedWalkForwardCV(search={search_type!r}, "
            f"n_outer={self.n_outer_splits}, n_inner={self.n_inner_splits}, "
            f"horizon={self.horizon}, extra_gap={self.extra_gap})"
        )


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    "SplitInfo",
    "SplitResult",
    "WalkForwardResults",
    "NestedCVResult",
    "WalkForwardCV",
    "TimeSeriesCrossValidator",
    "BlockedTimeSeriesCV",
    "CrossFitCV",
    "NestedWalkForwardCV",
    "walk_forward_evaluate",
    "cross_fit_residualize",
]
