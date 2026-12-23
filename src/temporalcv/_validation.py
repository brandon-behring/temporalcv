"""Input checks shared by the validation gates, the guardrails and the metrics."""

from __future__ import annotations

import copy
import math
import numbers
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.base import clone


class _Deprecated:
    """The default of a deprecated argument, so that passing ``None`` still warns."""

    def __repr__(self) -> str:
        return "<deprecated>"


DEPRECATED: Any = _Deprecated()


def require_finite(**inputs: Any) -> None:
    """
    Raise ``ValueError`` naming the first input that holds a NaN or an infinity.

    Every comparison with NaN is false, so a gate that only asks "is this too good?"
    answers "no" and passes. A value that cannot be judged has to be refused instead.
    """
    for name, value in inputs.items():
        values = np.asarray(value, dtype=float)
        if np.isfinite(values).all():
            continue
        if values.ndim == 0:
            raise ValueError(f"{name} must be a finite number, got {value}.")
        kind = "NaN" if np.isnan(values).any() else "infinite"
        raise ValueError(
            f"{name} contains {kind} values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )


def require_not_nan(**inputs: float) -> None:
    """
    Raise ``ValueError`` naming the first threshold that is NaN.

    An infinite threshold is allowed: it switches a check off on purpose.
    """
    for name, value in inputs.items():
        if np.isnan(value):
            raise ValueError(f"{name} must be a number, got {value}.")


def checked_threshold(value: object, name: str) -> float:
    """
    ``value`` as a float, after checking that it is a real number, finite and at least 0.

    A NaN threshold is neither above nor below any value, and an infinite one classes every
    value as flat: both would give an answer without a warning. The sign and the range are
    checked on ``value`` itself, before it is rounded to a float: a negative number that rounds
    to ``-0.0`` is refused, and so is an integer or a fraction beyond the largest float, even
    one that would round down to it. The float is checked again, for a number whose
    ``__float__`` does not agree with its comparisons. ``-0.0`` is returned as ``0.0``.

    Parameters
    ----------
    value : object
        The threshold given: a real number (``int``, ``float``, ``fractions.Fraction`` or a
        NumPy number, but not a boolean or a ``numpy.timedelta64``; ``decimal.Decimal`` is not
        a ``numbers.Real``).
    name : str
        The name of the parameter, for the messages.

    Returns
    -------
    float
        The threshold, finite and at least 0.

    Raises
    ------
    TypeError
        If ``value`` is not a real number, or is a boolean or a duration.
    ValueError
        If ``value`` is negative, NaN, infinite, or beyond the largest float.

    Examples
    --------
    >>> import sys
    >>> checked_threshold(0.25, "move_threshold")
    0.25
    >>> checked_threshold(-0.1, "threshold")
    Traceback (most recent call last):
        ...
    ValueError: threshold must be non-negative, got -0.1.
    >>> checked_threshold(float("nan"), "threshold")
    Traceback (most recent call last):
        ...
    ValueError: threshold must be a finite number, got nan.
    >>> checked_threshold(True, "move_threshold")
    Traceback (most recent call last):
        ...
    TypeError: move_threshold must be a real number, got bool.
    >>> checked_threshold(int(sys.float_info.max) + 1, "threshold")
    Traceback (most recent call last):
        ...
    ValueError: threshold must be a finite number, got a value beyond the largest float.
    """
    # numpy.timedelta64 is a numpy.signedinteger, and so a numbers.Real, but a duration.
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    # Compared before any conversion. A value that is not a float is not shown as itself: an
    # integer of more than 4300 digits has no str(). NumPy compares its floats in their own
    # width, in which the largest Python float overflows: one of 64 bits or fewer is compared
    # as the Python float that holds it exactly.
    if isinstance(value, np.floating) and np.finfo(value.dtype).bits <= 64:
        value = float(value)
    if value != value:
        raise ValueError(f"{name} must be a finite number, got nan.")
    if value == math.inf or value == -math.inf:  # abs() would overflow at a NumPy integer's least
        raise ValueError(f"{name} must be a finite number, got {float(value)}.")
    if value < 0:
        if value < -sys.float_info.max:
            shown = "a value below the lowest float"
        elif float(value) == 0.0:
            shown = "a negative value that rounds to -0.0"
        else:
            shown = str(float(value))
        raise ValueError(f"{name} must be non-negative, got {shown}.")
    if not value <= sys.float_info.max:  # numbers.Real declares < and <=; NaN is refused above
        raise ValueError(f"{name} must be a finite number, got a value beyond the largest float.")
    try:
        threshold = float(value)
    except OverflowError:
        raise ValueError(
            f"{name} must be a finite number, got a value beyond the largest float."
        ) from None
    if not (math.isfinite(threshold) and threshold >= 0.0):
        raise ValueError(
            f"{name} must be a finite number and non-negative, got {threshold} from its "
            f"conversion to float, though it compared as one: {type(value).__name__} disagrees "
            "with itself."
        )
    return 0.0 if threshold == 0.0 else threshold


def check_option(name: str, value: object, allowed: tuple[str, ...]) -> None:
    """
    Raise ``ValueError`` unless ``value`` is one of the ``allowed`` strings.

    The message names the parameter, the accepted values and the value received.
    """
    if not isinstance(value, str) or value not in allowed:
        accepted = ", ".join(repr(a) for a in allowed)
        raise ValueError(f"{name} must be one of {accepted}; got {value!r}.")


def as_vector(
    values: Any,
    name: str,
    *,
    allow_empty: bool = False,
    allow_nan: bool = False,
) -> NDArray[np.float64]:
    """
    Return ``values`` as a one-dimensional float array, or raise ``ValueError`` naming it.

    A metric is a mean over paired observations. A column of ``n`` predictions
    broadcasts against ``n`` flat actuals into an ``n`` by ``n`` matrix, an empty
    array has no mean, and every comparison with NaN is false. Each of those
    inputs used to return a number that described nothing.

    Parameters
    ----------
    values : array-like
        The input to convert.
    name : str
        The name used for the input in the error message.
    allow_empty : bool, default False
        Accept an array of length zero. For functions that return one value per
        element, where an empty input has an empty answer.
    allow_nan : bool, default False
        Accept NaN. For functions that return one value per element and pass a
        missing value through to the same position of the result.

    Raises
    ------
    ValueError
        If the input is not one-dimensional, or is empty or holds NaN where
        that is not allowed.
    """
    vector: NDArray[np.float64] = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {vector.shape}")
    if vector.size == 0 and not allow_empty:
        raise ValueError(f"{name} cannot be empty")
    if not allow_nan and np.isnan(vector).any():
        raise ValueError(
            f"{name} contains NaN values. Clean data before processing. "
            "Use np.nan_to_num() or dropna() to handle missing values."
        )
    return vector


def require_same_length(**arrays: NDArray[Any]) -> None:
    """
    Raise ``ValueError`` unless every array has the length of the first one.

    The message names each array with its length.
    """
    lengths = {name: len(array) for name, array in arrays.items()}
    if len(set(lengths.values())) > 1:
        got = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(f"Array lengths must match. Got {got}")


class InvalidOptionError(ValueError, TypeError):
    """
    An invalid option of a parameter that raised ``TypeError`` through 2.5.0.

    A ``ValueError``, as every invalid option of the library raises, and a ``TypeError``,
    which ``block_length`` of the block bootstrap raised through 2.5.0 for a value that was
    neither an integer nor ``"auto"``: code that catches either goes on working.
    ``check_option_or`` raises it only where its caller asks for it.

    Examples
    --------
    >>> issubclass(InvalidOptionError, ValueError), issubclass(InvalidOptionError, TypeError)
    (True, True)
    """


def check_option_or(
    name: str,
    value: object,
    allowed: tuple[str, ...],
    otherwise: str,
    types: tuple[type, ...] = (),
    *,
    error: type[ValueError] = ValueError,
) -> None:
    """
    Check a parameter that takes a keyword or a value of another type.

    Such as ``"auto"`` or an integer. A string must be one of ``allowed``. A
    value that is not a string must be an instance of ``types``; with no
    ``types`` it is left for the caller to check. A ``bool`` is not taken for a
    number, nor a ``numpy.timedelta64``, which NumPy counts among its integers,
    unless ``types`` names them. ``otherwise`` names the other type in the message.

    Raises
    ------
    ValueError
        Naming the parameter, the accepted keywords and the other type. It is
        ``error``, a ``ValueError`` or a subclass: ``InvalidOptionError`` for a
        parameter that raised ``TypeError`` through 2.5.0.

    Examples
    --------
    >>> check_option_or("block_length", 5, ("auto",), "an integer", (int,))
    >>> check_option_or("block_length", True, ("auto",), "an integer", (int,))
    Traceback (most recent call last):
    ...
    ValueError: block_length must be 'auto' or an integer; got True.
    """
    if isinstance(value, str):
        valid = value in allowed
    else:
        excluded = tuple(kind for kind in (bool, np.timedelta64) if kind not in types)
        valid = not types or (isinstance(value, types) and not isinstance(value, excluded))
    if not valid:
        accepted = ", ".join(repr(a) for a in allowed)
        raise error(f"{name} must be {accepted} or {otherwise}; got {value!r}.")


def fresh_copy(model: Any) -> Any:
    """
    An unfitted copy of ``model``, so that no fit changes the caller's object.

    ``sklearn.base.clone`` for an estimator; ``copy.deepcopy`` for an object
    without ``get_params``. A model that can be neither cloned nor copied
    raises ``TypeError``: fitting the caller's object fold after fold would
    carry state from one fit into the next.
    """
    try:
        return clone(model)
    except TypeError:
        pass
    try:
        return copy.deepcopy(model)
    except Exception as exc:
        raise TypeError(
            f"Cannot make a fresh copy of a {type(model).__name__}: sklearn.base.clone and "
            f"copy.deepcopy both failed ({type(exc).__name__}: {exc}). Each fold is fitted on "
            f"its own copy; give the model get_params/set_params or make it deep-copyable."
        ) from exc
