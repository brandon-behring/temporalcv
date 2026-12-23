"""
How NestedWalkForwardCV selects its parameters: scores that are not finite (#187), and
parameter values that are estimators (#188).

Every inner validation fold and every outer test fold of NestedWalkForwardCV holds one row
(``test_size=1``). With 500 rows, three outer folds and one step of horizon, the outer test
rows are 497, 498 and 499, trained on rows up to 495, 496 and 497; the inner validation rows of
an outer fold are its last three training rows, each trained on the rows up to two before it.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from temporalcv import NestedWalkForwardCV


def _issue_data() -> tuple[np.ndarray, np.ndarray]:
    """The case of #187 and #188: 500 rows, y = X @ [1, -2, 0.5] + N(0, 0.5**2)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 3))
    return X, X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0.0, 0.5, 500)


class _Constant(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """Predicts ``value`` everywhere."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def fit(self, X: np.ndarray, y: np.ndarray) -> _Constant:
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.value)


def _nan_above_five(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Minus the absolute error, and NaN for a prediction above 5."""
    return math.nan if y_pred[0] > 5 else -abs(float(y_true[0] - y_pred[0]))


def _search(**kwargs: Any) -> NestedWalkForwardCV:
    options: dict[str, Any] = {"n_outer_splits": 3, "n_inner_splits": 3, "horizon": 1}
    return NestedWalkForwardCV(**{**options, **kwargs})


class TestScoringR2:
    """#187: R² is not defined on one row, and the search returned the first candidate."""

    def test_r2_is_refused(self) -> None:
        """Release 2.5.0 picked alpha 1000, the first and worst, in every fold."""
        X, y = _issue_data()
        search = _search(estimator=Ridge(), param_grid={"alpha": [1000.0, 0.01, 1.0]}, scoring="r2")

        with pytest.raises(ValueError, match='scoring="r2" is not defined here'):
            search.fit(X, y)

    def test_mean_squared_error_never_selects_the_worst(self) -> None:
        """The acceptance of #187: alpha 0.01 or 1.0, never 1000, whose inner mean is lowest."""
        X, y = _issue_data()
        search = _search(estimator=Ridge(), param_grid={"alpha": [1000.0, 0.01, 1.0]})

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            search.fit(X, y)

        assert all(p["alpha"] in (0.01, 1.0) for p in search.best_params_per_fold_)
        for details in search.cv_results_["inner_cv_results"]:
            means = [r["mean_score"] for r in details["results"]]
            assert np.all(np.isfinite(means))
            assert means[0] == min(means)


class TestScoresThatAreNotFinite:
    """#187: np.argmax ranks NaN first, so one NaN mean won the search in silence."""

    def test_a_candidate_with_a_nan_mean_is_not_selected(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.standard_normal((120, 2))
        y = 1.0 + 0.1 * rng.standard_normal(120)
        search = _search(
            estimator=_Constant(), param_grid={"value": [10.0, 1.0, 3.0]}, scoring=_nan_above_five
        )

        with pytest.warns(UserWarning, match=r"1 of 3 parameter combinations .* not selected"):
            search.fit(X, y)

        assert search.best_params_per_fold_ == [{"value": 1.0}] * 3

    def test_no_candidate_with_a_finite_mean_raises(self) -> None:
        rng = np.random.default_rng(2)
        X = rng.standard_normal((120, 2))
        y = rng.standard_normal(120)
        search = _search(
            estimator=_Constant(), param_grid={"value": [10.0, 20.0]}, scoring=_nan_above_five
        )

        with pytest.raises(ValueError, match="No parameter combination has a finite mean"):
            search.fit(X, y)

    def test_an_outer_score_that_is_not_finite_warns(self) -> None:
        """Row 499 is the last outer test row and in no inner validation fold."""
        rng = np.random.default_rng(3)
        X = rng.standard_normal((500, 2))
        y = 0.1 * rng.standard_normal(500)
        y[499] = 100.0

        def nan_above_fifty(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            return math.nan if y_true[0] > 50 else -abs(float(y_true[0] - y_pred[0]))

        search = _search(estimator=Ridge(), param_grid={"alpha": [1.0]}, scoring=nan_above_fifty)

        with pytest.warns(UserWarning, match=r"not finite on outer test folds \[2\] of 3"):
            search.fit(X, y)

        assert math.isnan(search.mean_outer_score_)


class TestGridValuesAreCopied:
    """#188: an estimator given as a grid value was one object, fitted by every fit in turn."""

    @staticmethod
    def _fit(y: np.ndarray, X: np.ndarray, model: SGDRegressor) -> NestedWalkForwardCV:
        search = _search(estimator=Pipeline([("model", Ridge())]), param_grid={"model": [model]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SGDRegressor stops before it converges
            return search.fit(X, y)

    def test_a_later_target_leaves_earlier_validation_scores_alone(self) -> None:
        """
        Row 495 is first used by the first outer fold's outer fit. The second outer fold's
        first inner validation is row 494, fitted on rows up to 492. On 2.5.0, with
        warm_start=True, adding 5 to y[495] changed that score from -0.4185917396 to
        -0.4184888409, because the first outer fit's state was its starting point. Now it is
        -0.4507776933 either way, the score of the first outer fold's fit on the same rows.
        """
        X, y = _issue_data()
        shifted = y.copy()
        shifted[495] += 5.0

        def model() -> SGDRegressor:
            return SGDRegressor(warm_start=True, max_iter=5, tol=None, random_state=0)

        before = self._fit(y, X, model())
        after = self._fit(shifted, X, model())

        def inner_scores(search: NestedWalkForwardCV, outer_fold: int) -> list[float]:
            details = search.cv_results_["inner_cv_results"][outer_fold]
            return [float(s) for s in details["results"][0]["scores"]]

        row_494 = inner_scores(before, 1)[0]
        assert inner_scores(after, 1)[0] == row_494
        assert inner_scores(before, 0)[1] == row_494  # the same rows, fitted from scratch
        assert row_494 == pytest.approx(-0.4507776933, abs=1e-9)

    def test_the_grid_value_itself_is_never_fitted(self) -> None:
        X, y = _issue_data()
        model = SGDRegressor(warm_start=True, max_iter=5, tol=None, random_state=0)

        search = self._fit(y, X, model)

        with pytest.raises(NotFittedError):
            check_is_fitted(model)
        assert search.best_params_ == {"model": model}
        check_is_fitted(search.best_estimator_)
