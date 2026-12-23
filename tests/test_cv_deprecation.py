"""
ADR 0003, decision 5: one walk-forward splitter (#165).

``TimeSeriesCrossValidator`` warns with the ``WalkForwardCV`` call that yields its folds, and
``WalkForwardCV`` warns when ``test_size`` is left unset, whose default becomes
``n_samples // (n_splits + 1)`` in temporalcv 3.0.0.
"""

from __future__ import annotations

import itertools
import re
import warnings
from collections import Counter

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from temporalcv.cv import TimeSeriesCrossValidator, WalkForwardCV

_CALL = re.compile(r"Use (WalkForwardCV\([^)]*\)), which yields the same folds")

# Rows, splits, test sizes, gaps, purges, minimum training sizes, window types: the grid of the
# ADR's check (60, 97 and 200 rows; 2, 3 and 5 splits; test sizes unset, 1, 7 and 12), widened
# with one split, longer gaps and purges. 1,728 settings.
_GRID = list(
    itertools.product(
        (60, 97, 200),
        (1, 2, 3, 5),
        (None, 1, 7, 12),
        (0, 3, 12),
        (0, 2),
        (None, 5, 30),
        (True, False),
    )
)


def _folds(cv: object, n_samples: int) -> list[tuple[list[int], list[int]]]:
    return [(a.tolist(), b.tolist()) for a, b in cv.split(np.zeros((n_samples, 1)))]  # type: ignore[attr-defined]


def _old_folds_and_call(
    n_samples: int, **settings: object
) -> tuple[list[tuple[list[int], list[int]]] | ValueError, str | None]:
    """The old class's folds (or its error) and the call its one warning names."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cv = TimeSeriesCrossValidator(**settings)  # type: ignore[arg-type]
        try:
            folds: list[tuple[list[int], list[int]]] | ValueError = _folds(cv, n_samples)
        except ValueError as error:
            folds = error
    messages = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert len(messages) == 1, messages
    assert "TimeSeriesCrossValidator is deprecated" in messages[0]
    assert "3.0.0" in messages[0]
    match = _CALL.search(messages[0])
    return folds, match.group(1) if match else None


def _new(call: str) -> WalkForwardCV:
    cv = eval(call, {"__builtins__": {}}, {"WalkForwardCV": WalkForwardCV})  # noqa: S307
    assert isinstance(cv, WalkForwardCV)
    return cv


class TestTimeSeriesCrossValidatorWarning:
    """The warning's call yields the same folds wherever the old class yields any."""

    def test_the_named_call_yields_the_same_folds(self) -> None:
        outcomes: Counter[str] = Counter()
        for n, k, t, g, p, m, expanding in _GRID:
            setting = {
                "n_splits": k,
                "gap": g,
                "purge_length": p,
                "test_size": t,
                "expanding": expanding,
                "min_train_size": m,
            }
            folds, call = _old_folds_and_call(n, **setting)
            if not isinstance(folds, ValueError):
                assert call is not None, (n, setting)
                assert _folds(_new(call), n) == folds, (n, setting, call)
                outcomes["same folds"] += 1
                continue
            if call is None:
                outcomes["the old class raises; no call matches"] += 1
                continue
            try:
                _folds(_new(call), n)
            except ValueError:
                outcomes["both raise"] += 1
                continue
            # Only the old class's aggregate size check, kept for min_train_size=None,
            # refuses data whose folds exist; its own docstring says a long gap can fail it.
            assert m is None and "Not enough samples" in str(folds), (n, setting, call)
            outcomes["only the old class raises"] += 1
        assert sum(outcomes.values()) == len(_GRID) == 1728
        assert outcomes["same folds"] >= 1000, outcomes

    def test_warned_once_at_construction_when_the_call_is_known(self) -> None:
        with pytest.warns(FutureWarning, match=re.escape("Use WalkForwardCV(n_splits=3, ")):
            cv = TimeSeriesCrossValidator(n_splits=3, gap=2, purge_length=1, test_size=10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            list(cv.split(np.zeros((100, 1))))  # no second warning

    def test_warned_at_split_when_the_call_depends_on_the_rows(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cv = TimeSeriesCrossValidator(n_splits=4, gap=2)  # test_size depends on the rows
        expected = (
            "Use WalkForwardCV(n_splits=4, extra_gap=2, test_size=20), which yields the same "
            "folds on these 100 rows."
        )
        with pytest.warns(FutureWarning, match=re.escape(expected)):
            list(cv.split(np.zeros((100, 1))))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            list(cv.split(np.zeros((100, 1))))  # once per object

    def test_a_sliding_window_without_a_size_is_named_at_split(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cv = TimeSeriesCrossValidator(n_splits=4, gap=2, test_size=20, expanding=False)
        expected = 'WalkForwardCV(n_splits=4, window_type="sliding", window_size=18, extra_gap=2'
        with pytest.warns(FutureWarning, match=re.escape(expected)):
            list(cv.split(np.zeros((100, 1))))

    def test_no_call_where_no_window_fits(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cv = TimeSeriesCrossValidator(n_splits=5, gap=50, expanding=False)
        with pytest.warns(FutureWarning, match=r"Use WalkForwardCV\.$"), pytest.raises(ValueError):
            list(cv.split(np.zeros((60, 1))))


class TestWalkForwardCVDefaultTestSize:
    """Leaving test_size unset keeps one-row folds and warns; 3.0.0 changes the default."""

    def test_unset_warns_and_keeps_one_row(self) -> None:
        with pytest.warns(FutureWarning, match="Pass test_size=1 to keep one-row folds"):
            cv = WalkForwardCV(n_splits=3)
        assert cv.test_size == 1
        assert all(len(test) == 1 for _, test in cv.split(np.zeros((50, 1))))

    @pytest.mark.parametrize("test_size", [1, 5, None])
    def test_given_does_not_warn(self, test_size: int | None) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cv = WalkForwardCV(n_splits=3, test_size=test_size)
            list(cv.split(np.zeros((50, 1))))
        assert cv.test_size == test_size

    @pytest.mark.parametrize("n_samples", [8, 50, 97, 200])
    @pytest.mark.parametrize("n_splits", [2, 3, 5])  # TimeSeriesSplit needs two or more
    def test_none_is_scikit_learns_default(self, n_samples: int, n_splits: int) -> None:
        """test_size=None gives the folds of TimeSeriesSplit: n_samples // (n_splits + 1) rows."""
        if n_samples // (n_splits + 1) < 1:
            pytest.skip("no row per fold")
        ours = _folds(WalkForwardCV(n_splits=n_splits, test_size=None), n_samples)
        theirs = _folds(TimeSeriesSplit(n_splits=n_splits), n_samples)
        assert ours == theirs

    def test_none_with_too_few_rows_raises(self) -> None:
        cv = WalkForwardCV(n_splits=5, test_size=None)
        with pytest.raises(ValueError, match=r"n_samples // \(n_splits \+ 1\) = 5 // 6 = 0"):
            list(cv.split(np.zeros((5, 1))))

    def test_none_scores_r2_where_one_row_cannot(self) -> None:
        """The reason for the new default (05 CVG-07): R² of a one-row fold is NaN."""
        rng = np.random.default_rng(165)
        X = rng.standard_normal((120, 2))
        y = X @ np.array([1.0, -0.5]) + 0.1 * rng.standard_normal(120)
        one_row = cross_val_score(Ridge(), X, y, cv=WalkForwardCV(n_splits=3, test_size=1))
        default_3 = cross_val_score(Ridge(), X, y, cv=WalkForwardCV(n_splits=3, test_size=None))
        assert np.all(np.isnan(one_row))
        assert np.all(np.isfinite(default_3))

    @pytest.mark.parametrize("test_size", [0, -1])
    def test_invalid_sizes_raise(self, test_size: int) -> None:
        with pytest.raises(ValueError, match="test_size must be >= 1"):
            WalkForwardCV(test_size=test_size)
