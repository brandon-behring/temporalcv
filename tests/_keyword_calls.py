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
_BY_NAME = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


def by_keyword(function: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Call ``function(*args, **kwargs)``, with each argument of ``args`` past the prefix by name.

    The prefix is the one the keyword-only decorator records; without the decorator (3.0.0),
    it is the number of parameters that can still be given by position.

    Examples
    --------
    >>> import numpy as np
    >>> from temporalcv import compute_mae
    >>> by_keyword(compute_mae, np.array([1.0, 2.0]), np.array([1.0, 4.0]))
    1.0
    """
    parameters = [p for p in inspect.signature(function).parameters.values() if p.kind in _BY_NAME]
    target = function.__init__ if inspect.isclass(function) else function
    prefix = getattr(target, _PREFIX, None)
    if prefix is None:
        prefix = sum(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters)
    if len(args) > len(parameters):
        raise TypeError(f"{function!r} takes {len(parameters)} arguments, {len(args)} given")
    named = {p.name: value for p, value in zip(parameters[prefix:], args[prefix:])}
    return function(*args[:prefix], **named, **kwargs)
