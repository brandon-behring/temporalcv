"""
Call a callable of temporalcv with every argument past its positional prefix by keyword.

ADR 0003 (decision 2) makes each parameter after a callable's leading data keyword-only in
3.0.0. A test that holds its arrays in a tuple, or applies one table of cases to several
callables, calls through :func:`by_keyword`: the arguments keep the order of the signature,
and those past the prefix go by name. A warning raised in the call names the line of this
module, so a test of where a warning points calls the callable itself.
"""

from __future__ import annotations

import inspect
from typing import Any

_PREFIX = "_positional_prefix"  # temporalcv._keyword_only.PREFIX_ATTRIBUTE
_POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
_IN_ORDER = (*_POSITIONAL, inspect.Parameter.KEYWORD_ONLY)


def by_keyword(function: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Call ``function(*args, **kwargs)``, with each argument of ``args`` past the prefix by name.

    ``function`` is a function, a class or a bound method. The prefix is the one the keyword-only
    decorator records; without the decorator (3.0.0), it is the number of parameters that can
    still be given by position. A positional-only parameter stays positional, and a callable
    that takes ``*args`` gets every argument by position, since its extra arguments have no name.

    Examples
    --------
    >>> import numpy as np
    >>> from temporalcv.metrics import compute_mae
    >>> by_keyword(compute_mae, np.array([1.0, 2.0]), np.array([1.0, 4.0]))
    1.0
    """
    parameters = list(inspect.signature(function).parameters.values())
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
        return function(*args, **kwargs)
    target = function.__init__ if inspect.isclass(function) else function
    prefix = getattr(target, _PREFIX, None)
    if not isinstance(prefix, int) or isinstance(prefix, bool):
        prefix = sum(p.kind in _POSITIONAL for p in parameters)
    prefix = max(prefix, sum(p.kind is inspect.Parameter.POSITIONAL_ONLY for p in parameters))
    in_order = [p for p in parameters if p.kind in _IN_ORDER]
    if len(args) > len(in_order):
        raise TypeError(f"{function!r} takes {len(in_order)} arguments, {len(args)} given")
    named = {p.name: value for p, value in zip(in_order[prefix:], args[prefix:])}
    return function(*args[:prefix], **named, **kwargs)
