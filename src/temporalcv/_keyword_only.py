"""
Positional calls that temporalcv 3.0.0 refuses warn until then (ADR 0003, decision 2).

From 3.0.0 a public function, constructor or method takes by position only its leading data;
every other parameter is keyword-only. Appendices B and B2 of the ADR give each prefix. Until
3.0.0, ``keyword_only_after`` records the prefix and warns when a call passes more by position.
It forwards the call unchanged, so the result is the one the call gave before. A call with more
positional arguments than the signature takes raises ``TypeError`` without the warning.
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
        The parameters that stay positional in 3.0.0, not counting ``self`` or ``cls``.

    Returns
    -------
    Callable
        A decorator for a function or method (under ``classmethod``, when there is one).
        The decorated callable keeps its signature and its result; a positional call beyond
        the prefix gives a ``FutureWarning`` that names the parameters and the keyword call.

    Raises
    ------
    TypeError
        When the callable takes ``*args``, or ``count`` is not a non-negative integer.
    ValueError
        When ``count`` leaves no parameter to make keyword-only.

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
        parameters = list(inspect.signature(function).parameters.values())
        if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
            raise TypeError(f"{function.__qualname__} takes *args: its calls cannot be checked")
        bound_first = bool(parameters) and parameters[0].name in ("self", "cls")
        offset = 1 if bound_first else 0
        slots = [p.name for p in parameters[offset:] if p.kind in _POSITIONAL_KINDS]
        if count >= len(slots):
            raise ValueError(
                f"{function.__qualname__} has {len(slots)} positional parameters: a prefix of "
                f"{count} makes none of them keyword-only"
            )
        name, short = _names(function, bound_first)
        limit, most = offset + count, offset + len(slots)

        @functools.wraps(function)
        def warning_on_position(*args: Any, **kwargs: Any) -> Any:
            # More than the signature takes raises TypeError below, with or without a warning.
            if limit < len(args) <= most:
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
