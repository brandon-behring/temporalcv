"""
Time Series Bagging Framework - Base Classes.

Generic, model-agnostic bagging framework for time series that wraps ANY
model with fit/predict interface using time-series-aware resampling strategies.

Example
-------
>>> import numpy as np
>>> from temporalcv.bagging import TimeSeriesBagger, MovingBlockBootstrap
>>> from sklearn.linear_model import Ridge
>>>
>>> rng = np.random.default_rng(0)
>>> X_train = rng.standard_normal((100, 3))
>>> y_train = X_train[:, 0] + 0.1 * rng.standard_normal(100)
>>> X_test = rng.standard_normal((10, 3))
>>>
>>> strategy = MovingBlockBootstrap(block_length=10)
>>> bagger = TimeSeriesBagger(Ridge(), strategy=strategy, n_estimators=20, rng=42)
>>> _ = bagger.fit(X_train, y_train)
>>> predictions = bagger.predict(X_test)
>>> mean, std = bagger.predict_with_uncertainty(X_test)
>>> bool(np.all(std >= 0))
True

References
----------
- Bergmeir, Hyndman & Benitez (2016). "Bagging Exponential Smoothing Methods"
- Kunsch (1989). "The Jackknife and Bootstrap for General Stationary Observations"
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np

from temporalcv._keyword_only import keyword_only_after
from temporalcv._renamed import RenamedAttribute, renamed_keywords, renamed_state
from temporalcv._rng import refuse_random_state, seed_sequence
from temporalcv._typing import ArrayLike
from temporalcv._validation import check_option
from temporalcv.protocols import SupportsBootstrap, SupportsFitPredict


class BootstrapStrategy(ABC):
    """
    Abstract base class for bootstrap resampling strategies.

    All strategies must implement generate_samples() to produce bootstrap
    samples while preserving time series properties.

    The transform_for_predict() method allows strategies to transform X
    during prediction (critical for feature bagging).

    The typed accept-seam consumers annotate against is the
    :class:`~temporalcv.protocols.SupportsBootstrap` Protocol; this ABC is the owned shared-impl base that
    supplies the default ``transform_for_predict`` (identity) and instantiation fail-fast.
    """

    @abstractmethod
    def generate_samples(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Generate bootstrap samples preserving time series properties.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        y : np.ndarray
            Target series (n_samples,)
        n_samples : int
            Number of bootstrap samples to generate
        rng : np.random.Generator
            Random number generator for reproducibility

        Returns
        -------
        list[tuple[np.ndarray, np.ndarray]]
            List of (X_boot, y_boot) bootstrap samples
        """
        pass

    def transform_for_predict(
        self,
        X: np.ndarray,
        _estimator_idx: int,
    ) -> np.ndarray:
        """
        Transform X for prediction (default: identity).

        Override this method for strategies like feature bagging where
        each estimator sees a different feature subset.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix for prediction
        estimator_idx : int
            Index of the estimator (0 to n_estimators-1)

        Returns
        -------
        np.ndarray
            Transformed feature matrix
        """
        return X


def _clone_model(model: SupportsFitPredict) -> SupportsFitPredict:
    """
    Clone a model, handling both sklearn and custom model instances.

    Uses sklearn.base.clone for sklearn estimators, deepcopy for custom models.

    Parameters
    ----------
    model : SupportsFitPredict
        Model to clone

    Returns
    -------
    SupportsFitPredict
        Fresh, unfitted clone of the model
    """
    # Check if model has sklearn's get_params (sklearn-compatible)
    if hasattr(model, "get_params") and callable(model.get_params):
        try:
            from sklearn.base import clone

            cloned: SupportsFitPredict = clone(model)
            return cloned
        except (ImportError, Exception):
            # Fallback to deepcopy if clone fails
            pass

    # Use deepcopy for custom models
    cloned_model: SupportsFitPredict = copy.deepcopy(model)
    return cloned_model


def _seed_estimator(estimator: SupportsFitPredict, seed: np.random.SeedSequence) -> None:
    """
    Seed an estimator's unset ``random_state`` parameters from ``seed``.

    Follows the scikit-learn parameter protocol: every parameter that
    ``get_params()`` names ``random_state`` or ``<step>__random_state`` and whose
    value is None is set to an integer drawn from ``seed``. A value the user set
    is kept. An estimator without ``get_params``/``set_params``, or without such
    a parameter, is left as it is. The integers are below 2**31, the range
    scikit-learn's own ensembles use, because some libraries read a seed as a
    32-bit signed integer.

    Parameters
    ----------
    estimator : SupportsFitPredict
        A freshly cloned, unfitted estimator (modified in place)
    seed : np.random.SeedSequence
        The child seed that belongs to this estimator
    """
    get_params = getattr(estimator, "get_params", None)
    set_params = getattr(estimator, "set_params", None)
    if not callable(get_params) or not callable(set_params):
        return
    unset = sorted(
        name
        for name, value in get_params().items()
        if value is None and (name == "random_state" or name.endswith("__random_state"))
    )
    if not unset:
        return
    seeds = seed.generate_state(len(unset))  # uint32; the shift keeps 31 bits
    set_params(**{name: int(value) >> 1 for name, value in zip(unset, seeds)})


class TimeSeriesBagger:
    """
    Generic bagging wrapper for any model with fit/predict interface.

    Implements Bootstrap AGGregatING with time-series-aware resampling
    strategies.

    Parameters
    ----------
    base_model : SupportsFitPredict
        Any model implementing fit(X, y) and predict(X)
    strategy : SupportsBootstrap
        Resampling strategy (MBB, Stationary, Feature)
    n_estimators : int, default=20
        Number of bootstrap samples/estimators
    aggregation : {"mean", "median"}, default="mean"
        How to combine predictions
    rng : numpy.random.Generator, int or None, default=None
        For reproducibility: an int gives the same ensemble at every fit, a
        Generator is drawn from at each fit, and None gives a new ensemble. One child
        seed drives the bootstrap samples; each estimator gets its own child
        seed, which sets every ``random_state`` parameter of the cloned base
        model that is None (scikit-learn parameter protocol, nested
        parameters included). A ``random_state`` you set on the base model
        is kept, so all estimators then share it. A base model that draws
        random numbers without exposing a ``random_state`` parameter is not
        made reproducible.

    Attributes
    ----------
    estimators_ : list[SupportsFitPredict]
        Fitted estimators (after fit)
    strategy_ : SupportsBootstrap
        This bagger's own copy of ``strategy``, taken after it generated the
        bootstrap samples (after fit). ``predict`` reads the copy, so fitting
        another bagger with the same ``strategy`` object does not change this
        bagger's predictions.
    is_fitted : bool
        Whether the bagger has been fitted

    Examples
    --------
    >>> import numpy as np
    >>> from temporalcv.bagging import TimeSeriesBagger, MovingBlockBootstrap
    >>> from sklearn.linear_model import Ridge
    >>>
    >>> rng = np.random.default_rng(0)
    >>> X_train = rng.standard_normal((100, 3))
    >>> y_train = X_train[:, 0] + 0.1 * rng.standard_normal(100)
    >>> X_test = rng.standard_normal((10, 3))
    >>>
    >>> bagger = TimeSeriesBagger(
    ...     Ridge(alpha=1.0),
    ...     strategy=MovingBlockBootstrap(block_length=10),
    ...     n_estimators=50,
    ...     rng=42,
    ... )
    >>> _ = bagger.fit(X_train, y_train)
    >>> predictions = bagger.predict(X_test)
    >>> predictions.shape
    (10,)

    References
    ----------
    - Bergmeir, Hyndman & Benitez (2016). "Bagging exponential smoothing"
    - Kunsch (1989). "The Jackknife and Bootstrap for General Stationary"

    See Also
    --------
    create_block_bagger : Factory function for block bootstrap.
    create_stationary_bagger : Factory function for stationary bootstrap.
    BootstrapUncertainty : Alternative uncertainty quantification.
    """

    # The old name of rng, until 3.0.0 (ADR 0003, decision 4)
    random_state = RenamedAttribute("random_state", "rng")

    @renamed_keywords(random_state="rng")
    @keyword_only_after(1)
    def __init__(
        self,
        base_model: SupportsFitPredict,
        strategy: SupportsBootstrap,
        n_estimators: int = 20,
        aggregation: Literal["mean", "median"] = "mean",
        rng: np.random.Generator | int | None = None,
    ):
        if n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators}")
        check_option("aggregation", aggregation, ("mean", "median"))
        # Refused here and again at fit, where numpy.random.SeedSequence refuses it
        refuse_random_state(rng)

        self.base_model = base_model
        self.strategy = strategy
        self.n_estimators = n_estimators
        self.aggregation = aggregation
        self.rng = rng
        self.estimators_: list[SupportsFitPredict] = []
        self.strategy_: SupportsBootstrap | None = None
        self._fitted = False

    def __setstate__(self, state: dict[str, Any]) -> None:
        # A bagger pickled by 2.5.0 holds its seed under random_state
        self.__dict__.update(renamed_state(state, random_state="rng"))

    @property
    def is_fitted(self) -> bool:
        """Whether the bagger has been fitted."""
        return self._fitted

    def fit(self, X: ArrayLike, y: ArrayLike) -> TimeSeriesBagger:
        """
        Fit n_estimators on bootstrap samples.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (n_samples, n_features)
        y : np.ndarray
            Target series (n_samples,)

        Returns
        -------
        TimeSeriesBagger
            Fitted bagger (self)

        Raises
        ------
        ValueError
            If X and y have mismatched lengths or are empty
        TypeError
            If the strategy cannot be deep-copied
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if len(X) != len(y):
            raise ValueError(f"X and y length mismatch: {len(X)} vs {len(y)}")
        if len(X) == 0:
            raise ValueError("Cannot fit on empty data")

        # Use SeedSequence for reproducible per-estimator seeds
        ss = seed_sequence(self.rng)
        child_seeds = ss.spawn(self.n_estimators + 1)

        # First child seed for bootstrap sample generation
        rng = np.random.default_rng(child_seeds[0])
        samples = self.strategy.generate_samples(X, y, self.n_estimators, rng)

        # Keep this bagger's own copy of the strategy's fitted state (for example
        # FeatureBagging's feature subsets). predict() reads the copy, so a later
        # fit of another bagger that shares the strategy object cannot change it.
        try:
            fitted_strategy = copy.deepcopy(self.strategy)
        except Exception as exc:
            raise TypeError(
                f"TimeSeriesBagger keeps its own copy of the strategy's fitted state, "
                f"but {type(self.strategy).__name__} cannot be deep-copied: {exc}"
            ) from exc

        # Fit estimators: estimator i is seeded from child seed i + 1
        estimators: list[SupportsFitPredict] = []
        for i, (X_boot, y_boot) in enumerate(samples):
            estimator = _clone_model(self.base_model)
            _seed_estimator(estimator, child_seeds[i + 1])
            estimator.fit(X_boot, y_boot)
            estimators.append(estimator)

        # Assigned together, so a fit that raises leaves an earlier fit intact
        self.estimators_ = estimators
        self.strategy_ = fitted_strategy
        self._fitted = True
        return self

    def _fitted_strategy(self) -> SupportsBootstrap:
        """Return this bagger's copy of the strategy; raise RuntimeError if not fitted."""
        if not self._fitted or self.strategy_ is None:
            raise RuntimeError("TimeSeriesBagger must be fitted before predict. Call fit() first.")
        return self.strategy_

    def predict(self, X: ArrayLike) -> np.ndarray:
        """
        Aggregate predictions across all estimators.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix

        Returns
        -------
        np.ndarray
            Aggregated predictions
        """
        strategy = self._fitted_strategy()
        X = np.asarray(X)

        # Use the fitted strategy's transform_for_predict for each estimator
        # (critical for feature bagging!)
        predictions = np.array(
            [
                est.predict(strategy.transform_for_predict(X, i))
                for i, est in enumerate(self.estimators_)
            ]
        )

        if self.aggregation == "mean":
            result: np.ndarray = np.mean(predictions, axis=0)
            return result
        result_median: np.ndarray = np.median(predictions, axis=0)
        return result_median

    def _get_all_predictions(self, X: ArrayLike) -> np.ndarray:
        """
        Get predictions from all estimators.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix

        Returns
        -------
        np.ndarray
            Shape (n_estimators, n_samples) array of predictions
        """
        strategy = self._fitted_strategy()
        X = np.asarray(X)
        all_preds: np.ndarray = np.array(
            [
                est.predict(strategy.transform_for_predict(X, i))
                for i, est in enumerate(self.estimators_)
            ]
        )
        return all_preds

    def predict_with_uncertainty(self, X: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (mean, std) across estimators for uncertainty quantification.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (mean_predictions, std_predictions)
        """
        predictions = self._get_all_predictions(X)
        return np.mean(predictions, axis=0), np.std(predictions, axis=0)

    @keyword_only_after(1)
    def predict_interval(
        self, X: ArrayLike, alpha: float = 0.05
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return (mean, lower, upper) prediction interval.

        Uses empirical quantiles across bootstrap estimates.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix
        alpha : float, default=0.05
            Significance level (default: 0.05 for 95% CI)

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            (mean, lower_bound, upper_bound)
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")

        predictions = self._get_all_predictions(X)
        mean = np.mean(predictions, axis=0)
        lower = np.percentile(predictions, 100 * alpha / 2, axis=0)
        upper = np.percentile(predictions, 100 * (1 - alpha / 2), axis=0)
        return mean, lower, upper

    def __repr__(self) -> str:
        return (
            f"TimeSeriesBagger("
            f"base_model={self.base_model!r}, "
            f"strategy={self.strategy.__class__.__name__}, "
            f"n_estimators={self.n_estimators})"
        )


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    "SupportsFitPredict",
    "BootstrapStrategy",
    "TimeSeriesBagger",
]
