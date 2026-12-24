"""
Positional calls that temporalcv 3.0.0 refuses warn until then (ADR 0003, decision 2).

From 3.0.0 a public function, constructor or method takes by position only its leading data;
every other parameter is keyword-only. Appendices B and B2 of the ADR give each prefix. Until
3.0.0, ``keyword_only_after`` records the prefix and warns when a call passes more by position.
It forwards the call unchanged, so the result is the one the call gave before. A call that does
not bind to the signature (an argument too many, missing or given twice, or an unknown keyword)
raises its ``TypeError`` without the warning.
scikit-learn moved to keyword-only arguments the same way between its releases 0.23 and 1.0.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable
from typing import Any, TypeVar, cast

from temporalcv._stacklevel import find_stack_level

_F = TypeVar("_F", bound=Callable[..., Any])

# The attribute of a decorated function that holds its prefix, for the tests and the
# documentation scan.
PREFIX_ATTRIBUTE = "_positional_prefix"

_POSITIONAL_KINDS = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)


def keyword_only_after(count: int) -> Callable[[_F], _F]:
    """
    Warn when a call passes more than the first ``count`` parameters by position.

    Parameters
    ----------
    count : int
        The parameters that stay positional in 3.0.0, not counting ``self`` or ``cls``. The
        first parameter is taken as a method's receiver when it has one of those names and the
        function is defined in a class body; no other is.

    Returns
    -------
    Callable
        A decorator for a function or method, applied below ``classmethod`` or
        ``staticmethod`` when there is one.
        The decorated callable keeps its signature and its result; a positional call beyond
        the prefix gives a ``FutureWarning`` that names the parameters and the keyword call.

    Raises
    ------
    TypeError
        When the callable takes ``*args``, is a ``classmethod`` or ``staticmethod`` object (the
        decorator goes below them), or is decorated already; or when ``count`` is not a
        non-negative integer.
    ValueError
        When ``count`` leaves no parameter to make keyword-only, or is smaller than the number
        of positional-only parameters, which cannot be passed by keyword.

    Examples
    --------
    >>> import warnings
    >>> @keyword_only_after(1)
    ... def scale(values, factor=2.0):
    ...     return [v * factor for v in values]
    >>> scale([1.0], factor=3.0)
    [3.0]
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     scale([1.0], 3.0)
    [3.0]
    >>> print(caught[0].message)
    Passing factor to scale by position is deprecated and will raise TypeError in \
temporalcv 3.0.0. Pass it by keyword: scale(values, factor=...).
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise TypeError(f"count must be a non-negative integer, got {count!r}")

    def decorate(function: _F) -> _F:
        if isinstance(function, (classmethod, staticmethod)):
            raise TypeError(
                "keyword_only_after goes below @classmethod and @staticmethod, on the function"
            )
        if hasattr(function, PREFIX_ATTRIBUTE):
            raise TypeError(f"{function.__qualname__} is decorated already")
        signature = inspect.signature(function)
        parameters = list(signature.parameters.values())
        if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
            raise TypeError(f"{function.__qualname__} takes *args: its calls cannot be checked")
        bound_first = _takes_receiver(function, parameters)
        offset = 1 if bound_first else 0
        slots = [p.name for p in parameters[offset:] if p.kind in _POSITIONAL_KINDS]
        if count >= len(slots):
            raise ValueError(
                f"{function.__qualname__} has {len(slots)} positional parameters: a prefix of "
                f"{count} makes none of them keyword-only"
            )
        only = sum(p.kind is inspect.Parameter.POSITIONAL_ONLY for p in parameters[offset:])
        if count < only:
            raise ValueError(
                f"{function.__qualname__} takes {only} parameters by position only: a prefix of "
                f"{count} would ask for one of them by keyword"
            )
        name, short = _names(function, bound_first)
        limit = offset + count

        @functools.wraps(function)
        def warning_on_position(*args: Any, **kwargs: Any) -> Any:
            # A call that does not bind raises its TypeError below, without the warning.
            if len(args) > limit and _binds(signature, args, kwargs):
                passed = slots[count : len(args) - offset]
                warnings.warn(
                    _message(name, short, slots[:count], passed),
                    FutureWarning,
                    stacklevel=find_stack_level(),
                )
            return function(*args, **kwargs)

        setattr(warning_on_position, PREFIX_ATTRIBUTE, count)
        return cast(_F, warning_on_position)

    return decorate


def _takes_receiver(function: Callable[..., Any], parameters: list[inspect.Parameter]) -> bool:
    """Whether the first parameter is the receiver of a method: ``self`` or ``cls`` in a class."""
    if not parameters or parameters[0].name not in ("self", "cls"):
        return False
    if parameters[0].kind not in _POSITIONAL_KINDS:
        return False
    enclosing = function.__qualname__.rpartition(".")[0]
    return bool(enclosing) and not enclosing.endswith("<locals>")


def _binds(signature: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    try:
        signature.bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def _names(function: Callable[..., Any], bound_first: bool) -> tuple[str, str]:
    """The callable's name for the warning, and the name of the call it shows."""
    qualname = function.__qualname__
    if not bound_first:
        return qualname, qualname
    owner, _, method = qualname.rpartition(".")
    if method == "__init__":
        return owner, owner
    return qualname, method


def _message(name: str, short: str, kept: list[str], passed: list[str]) -> str:
    pronoun = "it" if len(passed) == 1 else "them"
    call = ", ".join([*kept, *(f"{p}=..." for p in passed)])
    return (
        f"Passing {', '.join(passed)} to {name} by position is deprecated and will raise "
        f"TypeError in temporalcv 3.0.0. Pass {pronoun} by keyword: {short}({call})."
    )
