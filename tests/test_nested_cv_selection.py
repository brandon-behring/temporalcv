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
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning, NotFittedError
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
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


class _Offsets(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """Predicts the sum of ``offsets``, a list: a parameter value that cannot be hashed."""

    def __init__(self, offsets: Any = (0.0,)) -> None:
        self.offsets = offsets

    def fit(self, X: np.ndarray, y: np.ndarray) -> _Offsets:
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), float(sum(self.offsets)))


class _Uncopyable(list):  # type: ignore[type-arg]
    """A list that refuses to be deep-copied, as an object holding a lock does."""

    def __deepcopy__(self, memo: dict[int, Any]) -> _Uncopyable:
        raise TypeError("cannot pickle '_thread.lock' object")


def _nan_above_five(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Minus the absolute error, and NaN for a prediction above 5."""
    return math.nan if y_pred[0] > 5 else -abs(float(y_true[0] - y_pred[0]))


def _near_one(seed: int, n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Targets near 1: of the constant forecasts, 1 is the best."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 2)), 1.0 + 0.1 * rng.standard_normal(n)


def _search(**kwargs: Any) -> NestedWalkForwardCV:
    options: dict[str, Any] = {"n_outer_splits": 3, "n_inner_splits": 3, "horizon": 1}
    return NestedWalkForwardCV(**{**options, **kwargs})


class TestScoringR2:
    """#187: R² is not defined on one row, and the search returned the first candidate."""

    @pytest.mark.parametrize("scoring", ["r2", r2_score], ids=["string", "callable"])
    def test_r2_is_refused_before_any_fit(self, scoring: Any) -> None:
        """Release 2.5.0 picked alpha 1000, the first and worst, in every fold."""
        with pytest.raises(ValueError, match='scoring="r2" is not defined here'):
            _search(estimator=Ridge(), param_grid={"alpha": [1000.0, 0.01, 1.0]}, scoring=scoring)

    def test_r2_set_after_construction_is_refused_by_fit(self) -> None:
        X, y = _issue_data()
        search = _search(estimator=Ridge(), param_grid={"alpha": [1.0]})
        search.scoring = "r2"

        with pytest.raises(ValueError, match='scoring="r2" is not defined here'):
            search.fit(X, y)

    def test_an_unknown_scoring_is_refused_before_any_fit(self) -> None:
        with pytest.raises(ValueError, match="Unknown scoring: 'accuracy'"):
            _search(estimator=Ridge(), param_grid={"alpha": [1.0]}, scoring="accuracy")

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
        """The best finite candidate comes last, so taking the first finite one would fail."""
        X, y = _near_one(1)
        search = _search(
            estimator=_Constant(), param_grid={"value": [10.0, 3.0, 1.0]}, scoring=_nan_above_five
        )

        with pytest.warns(UserWarning, match=r"1 of 3 parameter combinations .* not selected") as w:
            search.fit(X, y)

        assert search.best_params_per_fold_ == [{"value": 1.0}] * 3
        left_out = [str(r.message) for r in w if "not selected" in str(r.message)]
        assert [m.split(":")[0] for m in left_out] == [f"Outer fold {k}" for k in range(3)]
        assert all("0: {'value': 10.0}" in m for m in left_out)
        assert all(r.filename == __file__ for r in w if "not selected" in str(r.message))

    @pytest.mark.parametrize("infinity", [math.inf, -math.inf], ids=["inf", "-inf"])
    def test_an_infinite_mean_is_not_selected(self, infinity: float) -> None:
        """np.argmax would take +inf, a score no forecast earns."""
        X, y = _near_one(4)

        def scorer(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            return infinity if y_pred[0] > 5 else -abs(float(y_true[0] - y_pred[0]))

        search = _search(estimator=_Constant(), param_grid={"value": [10.0, 1.0]}, scoring=scorer)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with np.errstate(all="raise"), pytest.warns(UserWarning, match="not selected"):
                search.fit(X, y)

        assert search.best_params_per_fold_ == [{"value": 1.0}] * 3

    def test_one_nan_among_the_inner_folds_leaves_the_candidate_out(self) -> None:
        """
        Row 115 is an inner validation row of every outer fold, and only there does the scorer
        give NaN, for the forecast 3. Left out, 3 never wins; with NaN first, as np.argmax ranks
        it, or with the NaN ignored, as np.nanmean would, 3 would win every fold.
        """
        X, y = _near_one(5)
        y[115] = 50.0

        def scorer(y_true: np.ndarray, y_pred: np.ndarray) -> float:
            if y_true[0] > 40 and y_pred[0] > 2:
                return math.nan
            return -abs(float(y_true[0] - y_pred[0]))

        search = _search(estimator=_Constant(), param_grid={"value": [3.0, 1.0]}, scoring=scorer)

        with pytest.warns(UserWarning, match="not selected"):
            search.fit(X, y)

        assert search.best_params_per_fold_ == [{"value": 1.0}] * 3
        for details in search.cv_results_["inner_cv_results"]:
            scores_of_three = details["results"][0]["scores"]
            assert sum(math.isnan(s) for s in scores_of_three) == 1

    def test_no_candidate_with_a_finite_mean_raises(self) -> None:
        rng = np.random.default_rng(2)
        X = rng.standard_normal((120, 2))
        y = rng.standard_normal(120)
        search = _search(
            estimator=_Constant(), param_grid={"value": [10.0, 20.0]}, scoring=_nan_above_five
        )

        with pytest.raises(ValueError, match="Outer fold 0: no parameter combination has a finite"):
            search.fit(X, y)

    def test_an_empty_grid_is_refused(self) -> None:
        X, y = _near_one(6)
        search = _search(estimator=_Constant(), param_grid={"value": []})

        with pytest.raises(ValueError, match="no parameter combination"):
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

        with pytest.warns(UserWarning, match=r"outer scores of folds \[2\] of 3 are not finite"):
            search.fit(X, y)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert math.isnan(search.mean_outer_score_)
            assert math.isnan(search.std_outer_score_)


class TestScoresInTheirOwnType:
    """A scorer may return Decimal or np.longdouble: the means are compared as they are."""

    def test_decimal_scores_are_accepted(self) -> None:
        X, y = _near_one(7)

        def scorer(y_true: np.ndarray, y_pred: np.ndarray) -> Decimal:
            return -abs(Decimal(repr(float(y_true[0]))) - Decimal(repr(float(y_pred[0]))))

        search = _search(estimator=_Constant(), param_grid={"value": [3.0, 1.0]}, scoring=scorer)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            search.fit(X, y)

        assert search.best_params_per_fold_ == [{"value": 1.0}] * 3
        assert all(isinstance(s, Decimal) for s in search.outer_scores_)
        assert isinstance(search.cv_results_["mean_outer_score"], Decimal)
        assert math.isfinite(search.mean_outer_score_)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps,
        reason="np.longdouble is no wider than float64 here",
    )
    def test_longdouble_means_are_not_rounded_to_float64(self) -> None:
        """1 + 2**-60 and 1 + 2**-59 are one float64; as long doubles the second is larger."""
        X, y = _near_one(8)
        step = np.longdouble(2.0) ** -60

        def scorer(y_true: np.ndarray, y_pred: np.ndarray) -> np.longdouble:
            return np.longdouble(1) + (2 * step if y_pred[0] < 2 else step)

        search = _search(estimator=_Constant(), param_grid={"value": [3.0, 1.0]}, scoring=scorer)
        search.fit(X, y)

        assert search.best_params_per_fold_ == [{"value": 1.0}] * 3


class TestGridValuesAreCopied:
    """#188: an estimator given as a grid value was one object, fitted by every fit in turn."""

    @staticmethod
    def _model() -> SGDRegressor:
        return SGDRegressor(warm_start=True, max_iter=5, tol=None, random_state=0)

    @staticmethod
    def _fit(X: np.ndarray, y: np.ndarray, model: SGDRegressor) -> NestedWalkForwardCV:
        search = _search(estimator=Pipeline([("model", Ridge())]), param_grid={"model": [model]})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.simplefilter("ignore", ConvergenceWarning)  # five passes, on purpose
            return search.fit(X, y)

    def test_a_later_target_leaves_earlier_validation_scores_alone(self) -> None:
        """
        Row 495 is first used by the first outer fold's outer fit. The second outer fold's
        first inner validation is row 494, fitted on rows up to 492. On 2.5.0, with
        warm_start=True, adding 5 to y[495] changed that score from -0.4185917396 to
        -0.4184888409, because the first outer fit's state was its starting point. Now it is
        the score of a fresh model fitted on rows 0 to 492, whatever y[495] is.
        """
        X, y = _issue_data()
        shifted = y.copy()
        shifted[495] += 5.0

        before = self._fit(X, y, self._model())
        after = self._fit(X, shifted, self._model())

        def inner_scores(search: NestedWalkForwardCV, outer_fold: int) -> list[float]:
            details = search.cv_results_["inner_cv_results"][outer_fold]
            return [float(s) for s in details["results"][0]["scores"]]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fresh = self._model().fit(X[:493], y[:493])
        expected = -mean_squared_error(y[494:495], fresh.predict(X[494:495]))

        row_494 = inner_scores(before, 1)[0]
        assert row_494 == expected
        assert inner_scores(after, 1)[0] == expected
        assert inner_scores(before, 0)[1] == expected  # the same rows, in the first outer fold

    def test_the_grid_value_itself_is_never_fitted(self) -> None:
        X, y = _issue_data()
        model = self._model()

        search = self._fit(X, y, model)

        with pytest.raises(NotFittedError):
            check_is_fitted(model)
        assert search.best_params_ == {"model": model}
        check_is_fitted(search.best_estimator_)


class TestGridValuesThatCannotBeHashedOrCopied:
    """The outer folds vote on the index of a value that cannot be hashed; copies must exist."""

    def test_a_list_as_a_grid_value_is_voted_on_by_index(self) -> None:
        """On 2.5.0 the vote hashed every value, and a list failed it after every fit."""
        X, y = _near_one(9)
        three, one = [1.0, 2.0], [0.5, 0.5]
        search = _search(estimator=_Offsets(), param_grid={"offsets": [three, one]})

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            search.fit(X, y)

        assert search.best_params_ == {"offsets": one}
        assert search.best_params_per_fold_ == [{"offsets": one}] * 3
        assert search.best_estimator_.offsets == one
        assert search.best_estimator_.offsets is not one  # a copy of the value

    def test_equal_values_drawn_twice_pool_their_votes(self) -> None:
        """
        A randomized search over a list draws with replacement. Equal values are one candidate
        for the vote, as on 2.5.0, whichever of their indices an outer fold selects.
        """
        X, y = _near_one(10)
        search = NestedWalkForwardCV(
            _Constant(),
            param_distributions={"value": [1.0, 3.0]},
            n_iter=6,
            n_outer_splits=3,
            n_inner_splits=3,
            random_state=0,
        )
        search.fit(X, y)

        drawn = [p["value"] for p in search.cv_results_["param_combinations"]]
        assert drawn.count(1.0) >= 2
        assert search.best_params_ == {"value": 1.0}
        assert search.cv_results_["params_stability"] == 1.0

    def test_a_value_that_cannot_be_copied_raises_naming_it(self) -> None:
        X, y = _near_one(11)
        search = _search(estimator=_Offsets(), param_grid={"offsets": [_Uncopyable([1.0])]})

        with pytest.raises(TypeError, match="Cannot copy the value of 'offsets', a _Uncopyable"):
            search.fit(X, y)
