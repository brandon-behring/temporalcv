"""
A splitter yields the folds it was asked for, at the sizes it was asked for, or raises.

2.4.0 warned and left every fold as it was. 2.5.0 raises ``ValueError`` naming the
fold and the size, and ``TimeSeriesCrossValidator(expanding=False)`` slides (issue
#62; audit 2026-12-08, rows 13 and 14, evidence ``splitters/e15_walkforward.py`` and
``resolve/r6b_sliding_grid.py``). Each test that names 2.4.1 values fails on 2.4.1.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from temporalcv import TimeSeriesCrossValidator, WalkForwardCV
from temporalcv.cv import NestedWalkForwardCV
from temporalcv.diagnostics import gap_sensitivity_analysis

# TimeSeriesCrossValidator is deprecated (ADR 0003, decision 5) and tested here until its removal in
# 3.0.0; tests/test_cv_deprecation.py tests its warning.
pytestmark = pytest.mark.filterwarnings(
    "ignore:TimeSeriesCrossValidator is deprecated:FutureWarning"
)

Folds = list[tuple[np.ndarray, np.ndarray]]


def _rows(n: int) -> np.ndarray:
    return np.zeros((n, 1))


def _split(cv: WalkForwardCV | TimeSeriesCrossValidator, n: int) -> Folds:
    """Return the folds; a warning raised while splitting is an error, but for the deprecation."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "TimeSeriesCrossValidator is deprecated", FutureWarning)
        return list(cv.split(_rows(n)))


def _bounds(folds: Folds) -> list[tuple[int, int, int]]:
    """(first training row, last training row, training length) of each fold."""
    return [(int(train[0]), int(train[-1]), len(train)) for train, _ in folds]


# =============================================================================
# TimeSeriesCrossValidator
# =============================================================================

# n, n_splits, gap, purge_length, test_size, min_train_size: the audit's grid.
_TSCV_GRID = list(
    itertools.product(
        (60, 100, 120, 125, 300, 1000),
        (2, 3, 5, 10),
        (0, 2, 10),
        (0, 3),
        (None, 5, 20),
        (None, 5, 10, 30, 60),
    )
)


Config = tuple[int, int, int, int, int | None, int | None]


def _tscv(config: Config, *, expanding: bool) -> TimeSeriesCrossValidator:
    _, k, gap, purge, test_size, min_train = config
    return TimeSeriesCrossValidator(
        n_splits=k,
        gap=gap,
        purge_length=purge,
        test_size=test_size,
        min_train_size=min_train,
        expanding=expanding,
    )


def _first_train_rows(n: int, k: int, gap: int, purge: int, test_size: int | None) -> int:
    """Rows before the first test window's gap and purge."""
    size = test_size if test_size is not None else n // (k + 1)
    return n - k * size - gap - purge


def _tscv_fits(config: Config) -> bool:
    """Whether the documented size rules admit the configuration, in either window mode.

    Written from the docstring, not from the code: fold 0 must hold
    ``min_train_size`` rows; without one it must hold a row, and the data must
    hold ``n // (n_splits + 1)`` rows, the gap, the purge and one test window.
    """
    n, k, gap, purge, test_size, min_train = config
    first = _first_train_rows(n, k, gap, purge, test_size)
    if min_train is not None:
        return first >= min_train
    size = test_size if test_size is not None else n // (k + 1)
    return first >= 1 and n >= n // (k + 1) + gap + purge + size


class TestTimeSeriesCrossValidatorSliding:
    """``expanding=False``: one training length, and a start that moves."""

    def test_construction_is_silent(self) -> None:
        """2.4.0 and 2.4.1 warned here that the window did not slide."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            TimeSeriesCrossValidator(expanding=False)

    def test_default_window_is_the_first_fold_of_the_expanding_splitter(self) -> None:
        """Without ``min_train_size`` the length is ``n // (n_splits + 1)``."""
        expanding = _split(TimeSeriesCrossValidator(n_splits=5), 120)
        sliding = _split(TimeSeriesCrossValidator(n_splits=5, expanding=False), 120)

        assert _bounds(expanding) == [
            (0, 19, 20),
            (0, 39, 40),
            (0, 59, 60),
            (0, 79, 80),
            (0, 99, 100),
        ]
        # 2.4.1 returned the expanding folds here: the start stayed at row 0.
        assert _bounds(sliding) == [
            (0, 19, 20),
            (20, 39, 20),
            (40, 59, 20),
            (60, 79, 20),
            (80, 99, 20),
        ]

    def test_default_window_shrinks_to_what_the_first_fold_holds(self) -> None:
        """A gap leaves fold 0 fewer rows than the default; every fold takes that many."""
        folds = _split(TimeSeriesCrossValidator(n_splits=5, gap=8, expanding=False), 120)
        assert _bounds(folds) == [
            (0, 11, 12),
            (20, 31, 12),
            (40, 51, 12),
            (60, 71, 12),
            (80, 91, 12),
        ]

    def test_grid(self) -> None:
        """Fixed length, start moving by ``test_size``, the expanding splitter's test windows.

        1,616 configurations of the audit's grid fit and 544 do not. In 2.4.1 the
        start moved in none of those that fit.
        """
        fitted = 0
        for config in _TSCV_GRID:
            n, k, gap, purge, test_size, min_train = config
            if not _tscv_fits(config):
                # The size rules decide, not the splitter; both modes refuse.
                for expanding_mode in (True, False):
                    with pytest.raises(ValueError):
                        _split(_tscv(config, expanding=expanding_mode), n)
                continue
            fitted += 1
            sliding = _split(_tscv(config, expanding=False), n)
            expanding = _split(_tscv(config, expanding=True), n)
            size = test_size if test_size is not None else n // (k + 1)
            first = _first_train_rows(n, k, gap, purge, test_size)
            window = min_train if min_train is not None else min(n // (k + 1), first)
            label = repr(config)

            assert len(sliding) == k, label
            assert [len(train) for train, _ in sliding] == [window] * k, label
            starts = [int(train[0]) for train, _ in sliding]
            assert starts == [first - window + i * size for i in range(k)], label
            for (train, test), (train_exp, test_exp) in zip(sliding, expanding, strict=True):
                assert test.tolist() == test_exp.tolist(), label
                # Same end as the expanding window: gap + purge rows before the test window.
                assert train[-1] == train_exp[-1], label
                assert test[0] - train[-1] - 1 == gap + purge, label
                assert np.array_equal(train, np.arange(train[0], train[-1] + 1)), label

        assert (fitted, len(_TSCV_GRID) - fitted) == (1616, 544)


class TestTimeSeriesCrossValidatorMinimum:
    """``min_train_size`` is a minimum that holds, in both window modes."""

    @pytest.mark.parametrize("expanding", [True, False])
    def test_fold_shorter_than_min_train_size_raises(self, expanding: bool) -> None:
        """2.4.1 yielded training lengths [20, 40, 60, 80, 100] here, with a warning."""
        cv = TimeSeriesCrossValidator(n_splits=5, min_train_size=30, expanding=expanding)
        with pytest.raises(ValueError) as excinfo:
            _split(cv, 120)

        message = str(excinfo.value)
        assert "Fold 0 can train on only 20 samples" in message
        assert "min_train_size=30" in message
        # The automatic test size grows with the sample count, so the message names
        # the test size and no sample count: 130 samples would not do (see below).
        assert "n_samples // (n_splits + 1) = 20 rows" in message
        assert "Need at least" not in message

    def test_the_bound_is_exact_for_a_stated_test_size(self) -> None:
        """With ``test_size=20``, 130 samples hold the five folds and 129 do not."""
        cv = TimeSeriesCrossValidator(n_splits=5, test_size=20, min_train_size=30)
        assert _bounds(_split(cv, 130))[0] == (0, 29, 30)
        with pytest.raises(ValueError, match="only 29 samples.*Need at least 130 samples"):
            _split(cv, 129)

    def test_more_samples_do_not_always_help_an_automatic_test_size(self) -> None:
        """155 samples fit ``min_train_size=30`` with five automatic folds; 156 do not."""
        cv = TimeSeriesCrossValidator(n_splits=5, min_train_size=30)
        assert _bounds(_split(cv, 155))[0] == (0, 29, 30)  # test windows of 25 rows
        with pytest.raises(ValueError, match="only 26 samples.*= 26 rows; set test_size"):
            _split(cv, 156)  # test windows of 26 rows
        with pytest.raises(ValueError, match="only 25 samples"):
            _split(cv, 130)

    def test_min_train_size_that_is_met_is_silent(self) -> None:
        folds = _split(TimeSeriesCrossValidator(n_splits=5, min_train_size=20), 120)
        assert [len(train) for train, _ in folds] == [20, 40, 60, 80, 100]

    def test_sliding_window_has_the_stated_length(self) -> None:
        """A length given by the caller is the length of every fold."""
        cv = TimeSeriesCrossValidator(n_splits=5, min_train_size=15, expanding=False)
        assert _bounds(_split(cv, 120)) == [
            (5, 19, 15),
            (25, 39, 15),
            (45, 59, 15),
            (65, 79, 15),
            (85, 99, 15),
        ]

    @pytest.mark.parametrize("expanding", [True, False])
    def test_without_a_minimum_the_original_size_check_still_applies(self, expanding: bool) -> None:
        """``min_train_size=None`` keeps the check on n // (n_splits + 1) rows, gap and one test.

        100 samples, three one-row test windows and a gap of 90 leave fold 0 seven
        rows, but the check asks for 25 + 90 + 1 = 116 samples. A stated minimum
        replaces it with the check on fold 0.
        """
        kwargs = {"n_splits": 3, "test_size": 1, "gap": 90, "expanding": expanding}
        with pytest.raises(ValueError, match="Need at least 116 samples"):
            _split(TimeSeriesCrossValidator(**kwargs), 100)  # type: ignore[arg-type]

        folds = _split(TimeSeriesCrossValidator(min_train_size=5, **kwargs), 100)  # type: ignore[arg-type]
        expected = [(0, 7), (0, 8), (0, 9)] if expanding else [(2, 5), (3, 5), (4, 5)]
        assert [(int(train[0]), len(train)) for train, _ in folds] == expected

    @pytest.mark.parametrize("value", [0, -3])
    def test_min_train_size_below_one_is_refused(self, value: int) -> None:
        with pytest.raises(ValueError, match="min_train_size must be >= 1"):
            TimeSeriesCrossValidator(min_train_size=value)

    def test_no_fold_is_shorter_than_a_stated_minimum(self) -> None:
        """On the grid: folds exist exactly when fold 0 can hold the minimum."""
        held = refused = 0
        for config in _TSCV_GRID:
            n, k, gap, purge, test_size, min_train = config
            if min_train is None:
                continue
            cv = _tscv(config, expanding=True)
            if _first_train_rows(n, k, gap, purge, test_size) >= min_train:
                assert min(len(train) for train, _ in _split(cv, n)) >= min_train, repr(cv)
                held += 1
            else:
                with pytest.raises(ValueError):
                    _split(cv, n)
                refused += 1
        assert held > 1000
        assert refused > 400


# =============================================================================
# WalkForwardCV
# =============================================================================

# n, n_splits, horizon, extra_gap, test_size, (window_type, window_size)
_WF_GRID = list(
    itertools.product(
        (5, 13, 30, 60, 100, 200),
        (1, 3, 5, 10),
        (None, 3),
        (0, 10),
        (1, 5, 20),
        (("expanding", None), ("expanding", 50), ("sliding", 10), ("sliding", 50)),
    )
)


class TestWalkForwardCV:
    """``n_splits`` and, for an expanding window, ``window_size``."""

    def test_fewer_folds_than_n_splits_raises(self) -> None:
        """2.4.1 yielded 5 of the 10 folds here, with a warning."""
        cv = WalkForwardCV(n_splits=10, window_type="sliding", window_size=50, test_size=10)
        with pytest.raises(ValueError) as excinfo:
            _split(cv, 100)

        message = str(excinfo.value)
        assert "Not enough samples (100) for 10 splits" in message
        assert "Fold 0 would train on 0 samples" in message
        assert "window_size=50" in message
        assert "Need at least 150 samples" in message

    def test_the_fold_count_bound_is_exact(self) -> None:
        cv = WalkForwardCV(n_splits=10, window_type="sliding", window_size=50, test_size=10)
        folds = _split(cv, 150)
        assert len(folds) == 10
        assert _bounds(folds)[0] == (0, 49, 50)
        with pytest.raises(ValueError, match="Need at least 150 samples"):
            _split(cv, 149)

    def test_expanding_fold_shorter_than_window_size_raises(self) -> None:
        """2.4.1 yielded training lengths [50, 60, 70, 80, 90] here, with a warning."""
        cv = WalkForwardCV(n_splits=5, window_size=80, test_size=10)
        with pytest.raises(ValueError) as excinfo:
            _split(cv, 100)

        message = str(excinfo.value)
        assert "Fold 0 would train on 50 samples" in message
        assert "at least window_size=80 samples" in message
        assert "Need at least 130 samples" in message

    def test_the_window_size_bound_is_exact(self) -> None:
        cv = WalkForwardCV(n_splits=5, window_size=80, test_size=10)
        assert [len(train) for train, _ in _split(cv, 130)] == [80, 90, 100, 110, 120]
        with pytest.raises(ValueError, match="Fold 0 would train on 79 samples"):
            _split(cv, 129)

    def test_expanding_without_window_size_needs_one_training_row(self) -> None:
        """2.4.1 yielded 4 of the 5 folds for 20 samples, and 2 of 3 for 3 samples."""
        with pytest.raises(
            ValueError, match="Fold 0 would train on 0 samples and needs at least 1"
        ):
            _split(WalkForwardCV(n_splits=5, test_size=4), 20)
        with pytest.raises(ValueError, match="Need at least 4 samples"):
            _split(WalkForwardCV(n_splits=3, test_size=1), 3)
        assert len(_split(WalkForwardCV(n_splits=5, test_size=4), 21)) == 5
        assert len(_split(WalkForwardCV(n_splits=3, test_size=1), 4)) == 3

    def test_get_n_splits_agrees_with_split(self) -> None:
        """``get_n_splits(X)`` returned 5 for this configuration in 2.4.1."""
        cv = WalkForwardCV(n_splits=10, window_type="sliding", window_size=50, test_size=10)
        assert cv.get_n_splits() == 10
        assert cv.get_n_splits(_rows(150)) == 10
        with pytest.raises(ValueError, match="Cannot compute n_splits.*Need at least 150 samples"):
            cv.get_n_splits(_rows(100))
        assert cv.get_n_splits(_rows(100), strict=False) == 0

    def test_grid(self) -> None:
        """Folds exist exactly when fold 0 fits, and then there are ``n_splits`` of them."""
        fitted = raised = 0
        for n, k, horizon, extra_gap, test_size, (window_type, window_size) in _WF_GRID:
            cv = WalkForwardCV(
                n_splits=k,
                horizon=horizon,
                extra_gap=extra_gap,
                test_size=test_size,
                window_type=window_type,  # type: ignore[arg-type]
                window_size=window_size,
            )
            total_gap = (horizon or 0) + extra_gap
            first_train_rows = n - total_gap - k * test_size
            needed = window_size if window_size is not None else 1

            if first_train_rows < needed:
                with pytest.raises(ValueError, match=r"Fold 0 would train on \d+ samples"):
                    _split(cv, n)
                raised += 1
                continue

            fitted += 1
            folds = _split(cv, n)
            assert len(folds) == k == cv.get_n_splits(_rows(n)), repr(cv)
            lengths = [len(train) for train, _ in folds]
            if window_type == "sliding":
                assert lengths == [window_size] * k, repr(cv)
            else:
                assert lengths == [first_train_rows + i * test_size for i in range(k)], repr(cv)
                assert all(train[0] == 0 for train, _ in folds), repr(cv)
            for i, (train, test) in enumerate(folds):
                assert len(test) == test_size, repr(cv)
                assert test[-1] == n - 1 - (k - 1 - i) * test_size, repr(cv)
                assert test[0] - train[-1] - 1 == total_gap, repr(cv)

        assert (fitted, raised) == (472, 680)

    def test_expanding_folds_equal_scikit_learn(self) -> None:
        """Same folds as ``TimeSeriesSplit(n_splits, test_size, gap)``, same refusals.

        scikit-learn raises where 2.4.1 yielded fewer folds than ``n_splits``
        (658 configurations of the audit's grid).
        """
        same = both_raise = 0
        grid = itertools.product(
            (5, 13, 20, 30, 60, 100, 257), (2, 3, 5, 10), (0, 1, 10), (1, 4, 20)
        )
        for n, k, gap, test_size in grid:
            cv = WalkForwardCV(n_splits=k, extra_gap=gap, test_size=test_size)
            reference = TimeSeriesSplit(n_splits=k, test_size=test_size, gap=gap)
            try:
                expected = [(tr.tolist(), te.tolist()) for tr, te in reference.split(_rows(n))]
            except ValueError:
                with pytest.raises(ValueError):
                    _split(cv, n)
                both_raise += 1
                continue
            assert [(tr.tolist(), te.tolist()) for tr, te in _split(cv, n)] == expected, repr(cv)
            same += 1
        assert (same, both_raise) == (145, 107)

    def test_numpy_integer_parameters_give_the_same_folds(self) -> None:
        """Narrow NumPy integers do not wrap in the size arithmetic."""
        plain = WalkForwardCV(n_splits=3, test_size=5, extra_gap=2, window_size=10)
        typed = WalkForwardCV(
            n_splits=np.int16(3),  # type: ignore[arg-type]
            test_size=np.int64(5),  # type: ignore[arg-type]
            extra_gap=np.int8(2),  # type: ignore[arg-type]
            window_size=np.int32(10),  # type: ignore[arg-type]
        )
        as_lists = [
            [(tr.tolist(), te.tolist()) for tr, te in _split(cv, 60)] for cv in (plain, typed)
        ]
        assert as_lists[0] == as_lists[1]

        # 200 * 200 is 40,000, which is -25,536 in int16. The message states the true need.
        wrapping = WalkForwardCV(n_splits=np.int16(200), test_size=np.int16(200))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Need at least 40001 samples"):
            _split(wrapping, 1000)


# =============================================================================
# Callers of WalkForwardCV inside the package
# =============================================================================


def _regression(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 2))
    return X, X[:, 0] + rng.normal(size=n)


def _nested(**kwargs: object) -> NestedWalkForwardCV:
    return NestedWalkForwardCV(
        estimator=Ridge(),
        param_grid={"alpha": [0.01, 100.0]},
        n_outer_splits=3,
        n_inner_splits=5,
        **kwargs,  # type: ignore[arg-type]
    )


def _inner_cv_warnings(model: NestedWalkForwardCV, n: int) -> list[str]:
    X, y = _regression(n)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    return [str(w.message) for w in caught if str(w.message).startswith("Inner CV")]


def _inner_folds_scored(model: NestedWalkForwardCV) -> list[int]:
    """Inner folds each outer fold scored, checked against the scores recorded per candidate."""
    records = model.get_result().inner_cv_results
    assert len(records) == 3  # one per outer fold
    for record in records:
        assert "warning" not in record  # a search, not the fallback
        assert [r["params"] for r in record["results"]] == [{"alpha": 0.01}, {"alpha": 100.0}]
        assert {len(r["scores"]) for r in record["results"]} == {record["n_inner_splits"]}
    return [record["n_inner_splits"] for record in records]


class TestNestedInnerSearch:
    """The inner search asks ``WalkForwardCV`` for the folds that fit, and says how many."""

    @pytest.mark.parametrize(
        ("horizon", "extra_gap", "window_size"),
        [(np.uint8(120), 0, 254), (1, np.uint8(119), 254), (120, 0, np.uint8(254))],
    )
    def test_unsigned_row_counts_in_expanding_windows(
        self, horizon: int, extra_gap: int, window_size: int
    ) -> None:
        """The first outer fold holds 377 rows, leaving 377 - 120 - 254 inner folds."""
        model = _nested(horizon=horizon, extra_gap=extra_gap, window_size=window_size)
        _inner_cv_warnings(model, 500)

        assert _inner_folds_scored(model) == [3, 4, 5]

    def test_unsigned_gap_cannot_wrap_a_short_sliding_window(self) -> None:
        """No inner fold fits when the gap takes the entire window."""
        model = _nested(window_type="sliding", window_size=120, horizon=np.uint8(120))
        messages = _inner_cv_warnings(model, 500)

        assert (
            messages == ["Inner CV has only 0 splits. Returning first parameter combination."] * 3
        )

    @pytest.mark.parametrize("name", ["horizon", "extra_gap", "window_size"])
    @pytest.mark.parametrize("value", [True, np.bool_(False), 1.5, np.timedelta64(1, "D")])
    def test_non_integer_row_count_names_the_parameter(self, name: str, value: object) -> None:
        with pytest.raises((TypeError, ValueError), match=name):
            _nested(**{name: value})

    def test_inner_search_runs_on_the_folds_that_fit(self) -> None:
        """Ten samples: the first outer fold trains on 6 rows, which hold 4 inner folds.

        2.4.1 searched on those 4 folds without saying so. A ``WalkForwardCV`` that
        raises for 5 would turn the search into the first-combination fallback.
        """
        model = _nested()
        messages = _inner_cv_warnings(model, 10)

        assert [m.split(":")[0] for m in messages] == ["Inner CV uses 4 of the 5 folds requested"]
        assert "6 samples" in messages[0]
        assert _inner_folds_scored(model) == [4, 5, 5]

    def test_inner_folds_respect_the_window_size_minimum(self) -> None:
        """``window_size=100`` with 107 samples: 2, 3 and 4 inner folds of at least 100 rows.

        2.4.1 ran five inner folds on each outer fold, some training on fewer than
        the 100 rows stated as the minimum.
        """
        model = _nested(window_size=100)
        messages = _inner_cv_warnings(model, 107)

        assert [m.split(" folds")[0] for m in messages] == [
            "Inner CV uses 2 of the 5",
            "Inner CV uses 3 of the 5",
            "Inner CV uses 4 of the 5",
        ]
        assert _inner_folds_scored(model) == [2, 3, 4]

    def test_enough_data_is_silent(self) -> None:
        model = _nested()
        assert _inner_cv_warnings(model, 200) == []
        assert _inner_folds_scored(model) == [5, 5, 5]

    def test_sliding_outer_window_allows_inner_search(self) -> None:
        model = _nested(window_type="sliding", window_size=50)
        assert _inner_cv_warnings(model, 200) == []
        assert _inner_folds_scored(model) == [5, 5, 5]

    @pytest.mark.parametrize(("size", "splits"), [(2, 0), (3, 1)])
    def test_fewer_than_two_inner_folds_falls_back_as_before(self, size: int, splits: int) -> None:
        """Reserve one training row and a one-row gap before counting validation rows."""
        model = _nested(window_type="sliding", window_size=size)
        messages = _inner_cv_warnings(model, 200)

        assert (
            messages
            == [f"Inner CV has only {splits} splits. Returning first parameter combination."] * 3
        )
        assert model.best_params_per_fold_ == [{"alpha": 0.01}] * 3
        assert [d.get("warning") for d in model.get_result().inner_cv_results] == [
            "insufficient_inner_splits"
        ] * 3

    @pytest.mark.parametrize(("size", "fitting"), [(4, 0), (5, 1), (6, 2), (7, 3)])
    def test_sliding_window_at_the_boundary_with_a_gap_of_three(
        self, size: int, fitting: int
    ) -> None:
        """Horizon 2 and extra_gap 1: a window of ``size`` rows holds ``size - 4`` inner folds.

        Each inner fold needs one training row, the gap of 3 and one validation row, so the
        boundary moves with the whole gap. Three folds are requested.
        """
        model = NestedWalkForwardCV(
            estimator=Ridge(),
            param_grid={"alpha": [0.01, 100.0]},
            n_outer_splits=3,
            n_inner_splits=3,
            horizon=2,
            extra_gap=1,
            window_type="sliding",
            window_size=size,
        )
        messages = _inner_cv_warnings(model, 200)

        if fitting < 2:
            assert (
                messages
                == [f"Inner CV has only {fitting} splits. Returning first parameter combination."]
                * 3
            )
            return
        if fitting < 3:
            assert [m.split(":")[0] for m in messages] == [
                f"Inner CV uses {fitting} of the 3 folds requested"
            ] * 3
            assert f"an outer training fold of {size} samples" in messages[0]
            assert "minimum inner training rows=1)" in messages[0]
        else:
            assert messages == []
        assert _inner_folds_scored(model) == [fitting] * 3


class TestGapSensitivity:
    def test_a_gap_that_holds_fewer_folds_is_not_scored(self) -> None:
        """60 samples, 5 folds: a gap of 56 holds 3 folds. 2.4.1 scored those 3 (MAE 1.0096)."""
        X, y = _regression(60)
        result = gap_sensitivity_analysis(Ridge(), X, y, gap_range=[0, 54, 56], n_splits=5)

        assert result.metrics[:2].tolist() == pytest.approx([0.871707, 1.197370], abs=1e-6)
        assert np.isnan(result.metrics[2])
