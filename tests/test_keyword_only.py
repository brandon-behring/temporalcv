"""
The decorator of ADR 0003, decision 2: a positional call beyond the prefix warns and keeps its result.

Its application to the public API is tested in ``test_keyword_only_api.py``.
"""

from __future__ import annotations

import inspect
import sys
import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, clone

from temporalcv._keyword_only import PREFIX_ATTRIBUTE, keyword_only_after
from tests._keyword_calls import by_keyword


@keyword_only_after(0)
def paired(predictions: Any, actuals: Any, weight: float = 1.0) -> float:
    return float(weight * np.mean(np.abs(np.asarray(predictions) - np.asarray(actuals))))


@keyword_only_after(1)
def with_data(series: Any, max_lag: int = 3, regression: str = "c") -> tuple[Any, int, str]:
    return series, max_lag, regression


class Splitter(BaseEstimator):  # type: ignore[misc]
    @keyword_only_after(1)
    def __init__(self, n_splits: int = 5, window_type: str = "expanding", gap: int = 0) -> None:
        self.n_splits = n_splits
        self.window_type = window_type
        self.gap = gap

    @keyword_only_after(0)
    def calibrate(self, predictions: Any, actuals: Any) -> float:
        return paired(predictions=predictions, actuals=actuals)

    @classmethod
    @keyword_only_after(0)
    def from_pair(cls, n_splits: int, gap: int) -> Splitter:
        return cls(n_splits, gap=gap)


def _caught(call: Any) -> tuple[Any, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, caught


def _messages(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]


A, B = [1.0, 2.0, 4.0], [1.5, 2.0, 3.0]


def test_a_positional_call_warns_with_the_keyword_call_and_keeps_its_result() -> None:
    result, caught = _caught(lambda: paired(A, B, 2.0))

    assert result == paired(predictions=A, actuals=B, weight=2.0)
    assert _messages(caught) == [
        "Passing predictions, actuals, weight to paired by position is deprecated and will "
        "raise TypeError in temporalcv 3.0.0. Pass them by keyword: "
        "paired(predictions=..., actuals=..., weight=...)."
    ]
    assert caught[0].category is FutureWarning


def test_a_keyword_call_does_not_warn() -> None:
    _, caught = _caught(lambda: paired(predictions=A, actuals=B, weight=2.0))

    assert _messages(caught) == []


def test_the_prefix_stays_positional_and_the_message_names_only_what_was_passed() -> None:
    assert _messages(_caught(lambda: with_data(A))[1]) == []
    assert _messages(_caught(lambda: with_data(A, regression="ct"))[1]) == []

    result, caught = _caught(lambda: with_data(A, 5, regression="ct"))

    assert result == (A, 5, "ct")
    assert _messages(caught) == [
        "Passing max_lag to with_data by position is deprecated and will raise TypeError in "
        "temporalcv 3.0.0. Pass it by keyword: with_data(series, max_lag=...)."
    ]


def test_a_method_does_not_count_self_and_is_named_with_its_class() -> None:
    splitter = Splitter(5)

    result, caught = _caught(lambda: splitter.calibrate(A, B))

    assert result == splitter.calibrate(predictions=A, actuals=B)
    assert _messages(caught) == [
        "Passing predictions, actuals to Splitter.calibrate by position is deprecated and will "
        "raise TypeError in temporalcv 3.0.0. Pass them by keyword: "
        "calibrate(predictions=..., actuals=...)."
    ]


def test_a_constructor_is_named_by_its_class() -> None:
    assert _messages(_caught(lambda: Splitter(3))[1]) == []

    splitter, caught = _caught(lambda: Splitter(3, "sliding"))

    assert (splitter.n_splits, splitter.window_type) == (3, "sliding")
    assert _messages(caught) == [
        "Passing window_type to Splitter by position is deprecated and will raise TypeError in "
        "temporalcv 3.0.0. Pass it by keyword: Splitter(n_splits, window_type=...)."
    ]


def test_a_class_method_does_not_count_cls() -> None:
    splitter, caught = _caught(lambda: Splitter.from_pair(4, 2))

    assert (splitter.n_splits, splitter.gap) == (4, 2)
    assert _messages(caught) == [
        "Passing n_splits, gap to Splitter.from_pair by position is deprecated and will raise "
        "TypeError in temporalcv 3.0.0. Pass them by keyword: from_pair(n_splits=..., gap=...)."
    ]


def test_the_signature_and_the_prefix_are_kept() -> None:
    assert str(inspect.signature(with_data)) == (
        "(series: 'Any', max_lag: 'int' = 3, regression: 'str' = 'c') -> 'tuple[Any, int, str]'"
    )
    assert getattr(with_data, PREFIX_ATTRIBUTE) == 1
    assert getattr(Splitter.__init__, PREFIX_ATTRIBUTE) == 1
    assert with_data.__name__ == "with_data"


def test_scikit_learn_reads_the_parameters_through_the_decorator() -> None:
    splitter = Splitter(4, window_type="sliding", gap=2)

    copy, caught = _caught(lambda: clone(splitter))

    assert splitter.get_params() == {"n_splits": 4, "window_type": "sliding", "gap": 2}
    assert copy.get_params() == splitter.get_params()
    assert _messages(caught) == []


def test_the_warning_names_the_callers_line() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call_line = sys._getframe().f_lineno + 1
        paired(A, B)

    assert [(w.filename, w.lineno) for w in caught] == [(__file__, call_line)]


def test_an_error_of_the_call_is_raised_after_the_warning() -> None:
    with (
        pytest.warns(FutureWarning, match="Passing predictions, actuals, weight"),
        pytest.raises(ValueError, match="could not be broadcast"),
    ):
        paired(A, B[:2], 2.0)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: paired(A, B, 1.0, 2.0), "takes from 2 to 3 positional arguments"),
        (lambda: with_data(A, 5, max_lag=5), "multiple values for argument 'max_lag'"),
        (lambda: with_data(A, 5, lags=5), "unexpected keyword argument 'lags'"),
        (lambda: paired(A), "missing 1 required positional argument: 'actuals'"),
    ],
    ids=["an argument too many", "an argument twice", "an unknown keyword", "a missing argument"],
)
def test_a_call_that_does_not_bind_raises_its_type_error_without_the_warning(
    call: Any, message: str
) -> None:
    """The call fails with or without the decorator: a warning about 3.0.0 would add nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match=message):
            call()


@pytest.mark.parametrize("count", [-1, 1.0, True, "1"])
def test_a_count_that_is_not_a_non_negative_integer_raises(count: Any) -> None:
    with pytest.raises(TypeError, match="count must be a non-negative integer"):
        keyword_only_after(count)


def test_a_prefix_that_leaves_nothing_keyword_only_raises() -> None:
    def single(series: Any) -> Any:
        return series

    with pytest.raises(ValueError, match="makes none of them keyword-only"):
        keyword_only_after(1)(single)


def test_a_function_that_takes_args_raises() -> None:
    def varargs(*values: Any) -> Any:
        return values

    with pytest.raises(TypeError, match=r"takes \*args"):
        keyword_only_after(0)(varargs)


def test_a_prefix_shorter_than_the_positional_only_parameters_raises() -> None:
    def positional_only(series: Any, lags: int, /, alpha: float = 0.05) -> Any:
        return series, lags, alpha

    with pytest.raises(ValueError, match="takes 2 parameters by position only"):
        keyword_only_after(1)(positional_only)
    assert getattr(keyword_only_after(2)(positional_only), PREFIX_ATTRIBUTE) == 2


@pytest.mark.parametrize("wrap", [staticmethod, classmethod])
def test_the_decorator_goes_below_staticmethod_and_classmethod(wrap: Any) -> None:
    """Above them it would replace the descriptor by a function that receives the instance."""

    def method(cls: Any, values: Any, factor: float = 2.0) -> Any:
        return values, factor

    with pytest.raises(TypeError, match="goes below @classmethod and @staticmethod"):
        keyword_only_after(1)(wrap(method))


def test_a_function_is_decorated_once() -> None:
    with pytest.raises(TypeError, match="is decorated already"):
        keyword_only_after(1)(with_data)


def test_a_function_outside_a_class_has_no_receiver() -> None:
    """``cls`` is the receiver of a method only: a function's first parameter counts."""

    def build(cls: Any, size: int = 3) -> Any:
        return cls, size

    decorated = keyword_only_after(1)(build)
    with pytest.warns(FutureWarning, match=r"Passing size to .*build by position"):
        assert decorated(list, 4) == (list, 4)


def test_the_test_helper_reads_the_attribute_the_decorator_writes() -> None:
    """``by_keyword`` spells the name itself, so that it outlives this module in 3.0.0."""
    from tests import _keyword_calls

    assert _keyword_calls._PREFIX == PREFIX_ATTRIBUTE


# ---------------------------------------------------------------------------------------
# The test helper by_keyword
# ---------------------------------------------------------------------------------------


def test_the_helper_passes_by_name_what_follows_the_prefix() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert by_keyword(paired, A, B, 2.0) == paired(predictions=A, actuals=B, weight=2.0)
        series, max_lag, regression = by_keyword(with_data, A, 5, "ct")
        splitter = by_keyword(Splitter, 3, "sliding")
    assert series is A and (max_lag, regression) == (5, "ct")
    assert (splitter.n_splits, splitter.window_type) == (3, "sliding")


def test_the_helper_reads_an_undecorated_signature_as_in_3_0_0() -> None:
    def three_zero(values: Any, *, factor: float = 2.0, offset: float = 0.0) -> Any:
        return values, factor, offset

    assert by_keyword(three_zero, 1, 3.0, 4.0) == (1, 3.0, 4.0)


def test_the_helper_keeps_positional_only_parameters_in_their_place() -> None:
    def plain(x: Any, /, y: int = 1, *, z: int = 2) -> Any:
        return x, y, z

    def decorated(x: Any, /, y: int = 1, z: int = 2) -> Any:
        return x, y, z

    assert by_keyword(plain, 10, 20) == (10, 20, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert by_keyword(keyword_only_after(1)(decorated), 10, 20, 30) == (10, 20, 30)


def test_the_helper_passes_by_position_to_a_callable_that_takes_args() -> None:
    def gather(first: Any, *rest: Any, key: int = 0) -> Any:
        return first, rest, key

    assert by_keyword(gather, 1, 2, 3, key=4) == (1, (2, 3), 4)


def test_the_helper_refuses_more_arguments_than_the_signature_names() -> None:
    with pytest.raises(TypeError, match="takes 3 arguments, 4 given"):
        by_keyword(paired, A, B, 1.0, 2.0)
