"""
The names that ADR 0003 retires (decisions 3 and 4), accepted with a warning until 3.0.0.

``renamed_keywords(h="horizon")`` lets a callable whose parameter was renamed take the old
keyword through 2.7.0: the call warns with a ``FutureWarning`` at the caller's line and runs as
if the new keyword had been passed. Passing both names raises ``TypeError``, as SPEC 7
prescribes. The signature shows the new names only, so ``help()``, ``inspect.signature`` and
the record of signatures name the canon.

``RenamedField("h", "horizon")`` keeps a result's old field as a property that warns and reads
the new one ("Result fields and stored keys" in decision 4); ``RenamedAttribute`` does the same
for an estimator's attribute, which can also be set. ``renamed_fields(h="horizon")`` does both
for a result type: the old name is a property that warns and a keyword of the constructor that
warns, so that a result built with the old name is not a break without a warning (decision D2).

In 3.0.0 both go, with the old names.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import warnings
from collections.abc import Callable
from typing import Any, TypeVar, cast

from temporalcv._keyword_only import _binds, _names, _takes_receiver
from temporalcv._stacklevel import find_stack_level

_F = TypeVar("_F", bound=Callable[..., Any])
_C = TypeVar("_C", bound=type)

# The attribute that holds a callable's old keywords, mapped to their new names. The
# documentation scan reads it to report an old keyword in the pages.
RENAMED_ATTRIBUTE = "_renamed_keywords"

# The seed names of decision 3, whose message says what ``rng`` accepts
_SEED_NAMES = frozenset({"random_state", "seed"})


def renamed_keywords(**old_to_new: str) -> Callable[[_F], _F]:
    """
    Accept each old keyword in place of its new name, with a ``FutureWarning``.

    Parameters
    ----------
    **old_to_new : str
        Each old name, mapped to the parameter that replaces it

    Returns
    -------
    Callable
        A decorator. It goes above ``keyword_only_after``, and below ``@classmethod`` or
        ``@staticmethod``.

    Raises
    ------
    TypeError
        If the decorator is applied to a ``classmethod`` or ``staticmethod`` object, or to a
        function that has its renamed keywords already
    ValueError
        If a new name is not a parameter that can be passed by keyword, or an old name still is
        a parameter

    Notes
    -----
    A call that does not bind once the old names are replaced raises the function's own
    ``TypeError``, without the warning. The warning is a ``FutureWarning``, which Python shows to
    end users by default (ADR 0003, decision 3).

    Examples
    --------
    >>> import warnings
    >>> @renamed_keywords(h="horizon")
    ... def ahead(*, horizon=1):
    ...     return horizon
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     ahead(h=4)
    4
    >>> print(caught[0].message)
    ahead(h=...) is deprecated and will be removed in temporalcv 3.0.0. The parameter is named horizon: pass horizon=...
    """

    def decorate(function: _F) -> _F:
        if isinstance(function, (classmethod, staticmethod)):
            raise TypeError(
                "renamed_keywords goes below @classmethod and @staticmethod, on the function"
            )
        if hasattr(function, RENAMED_ATTRIBUTE):
            raise TypeError(f"{function.__qualname__} has its renamed keywords already")
        signature = inspect.signature(function)
        by_keyword = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        for old, new in old_to_new.items():
            parameter = signature.parameters.get(new)
            if parameter is None or parameter.kind not in by_keyword:
                raise ValueError(f"{function.__qualname__} takes no parameter {new} by keyword")
            if old in signature.parameters:
                raise ValueError(f"{function.__qualname__} still has a parameter {old}")
        parameters = list(signature.parameters.values())
        name, _ = _names(function, _takes_receiver(function, parameters))

        @functools.wraps(function)
        def warning_on_old_keyword(*args: Any, **kwargs: Any) -> Any:
            old = [key for key in kwargs if key in old_to_new]
            if old:
                both = [key for key in old if old_to_new[key] in kwargs]
                if both:
                    pairs = "; ".join(f"{key} and {old_to_new[key]}" for key in both)
                    raise TypeError(
                        f"{name} got {pairs}, two names of one parameter: pass "
                        f"{', '.join(old_to_new[key] for key in both)} only"
                    )
                kwargs = {old_to_new.get(key, key): value for key, value in kwargs.items()}
                # A call that does not bind raises its TypeError below, without the warning.
                if _binds(signature, args, kwargs):
                    for key in old:
                        warnings.warn(
                            _message(name, key, old_to_new[key]),
                            FutureWarning,
                            stacklevel=find_stack_level(),
                        )
            return function(*args, **kwargs)

        setattr(warning_on_old_keyword, RENAMED_ATTRIBUTE, dict(old_to_new))
        return cast(_F, warning_on_old_keyword)

    return decorate


def _message(name: str, old: str, new: str) -> str:
    head = f"{name}({old}=...) is deprecated and will be removed in temporalcv 3.0.0."
    if old in _SEED_NAMES:
        return f"{head} Use {new}=..., which accepts the same integers and also a numpy.random.Generator."
    return f"{head} The parameter is named {new}: pass {new}=..."


class RenamedField(property):
    """
    A result's old field: a property that warns and reads the field that replaced it.

    Parameters
    ----------
    old : str
        The old name, under which the property is set on the class
    new : str
        The field it reads

    Examples
    --------
    >>> import dataclasses, warnings
    >>> @dataclasses.dataclass(frozen=True)
    ... class Result:
    ...     horizon: int
    ...     h = RenamedField("h", "horizon")
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     Result(horizon=3).h
    3
    >>> print(caught[0].message)
    Result.h is deprecated and will be removed in temporalcv 3.0.0. The field is named horizon: read horizon
    """

    def __init__(self, old: str, new: str) -> None:
        self.old = old
        self.new = new

        def read(instance: Any) -> Any:
            warnings.warn(
                f"{type(instance).__name__}.{old} is deprecated and will be removed in "
                f"temporalcv 3.0.0. The field is named {new}: read {new}",
                FutureWarning,
                stacklevel=find_stack_level(),
            )
            return getattr(instance, new)

        super().__init__(read, doc=f"Deprecated name of ``{new}``; it leaves in temporalcv 3.0.0.")


class RenamedAttribute(property):
    """
    An estimator's old attribute: a property that warns, and reads or sets the attribute that
    replaced it ("An estimator's attribute follows its parameter", decision 4).

    Parameters
    ----------
    old : str
        The old name, under which the property is set on the class
    new : str
        The attribute it reads and sets
    """

    def __init__(self, old: str, new: str) -> None:
        self.old = old
        self.new = new

        def warn(instance: Any) -> None:
            warnings.warn(
                f"{type(instance).__name__}.{old} is deprecated and will be removed in "
                f"temporalcv 3.0.0. The attribute is named {new}: use {new}",
                FutureWarning,
                stacklevel=find_stack_level(),
            )

        def read(instance: Any) -> Any:
            warn(instance)
            return getattr(instance, new)

        def write(instance: Any, value: Any) -> None:
            warn(instance)
            setattr(instance, new, value)

        super().__init__(read, write, doc=f"Deprecated name of ``{new}``; it leaves in 3.0.0.")


def renamed_fields(**old_to_new: str) -> Callable[[_C], _C]:
    """
    Keep each old field name of a result type until 3.0.0.

    The old name reads the new field with a warning (``RenamedField``) and is a keyword of the
    constructor that warns (``renamed_keywords``). The field keeps its place, so a positional
    construction and a result pickled by 2.5.0, whose state is its values in field order, are
    unaffected.

    Parameters
    ----------
    **old_to_new : str
        Each old name, mapped to the field that replaces it

    Returns
    -------
    Callable
        A class decorator. It goes above ``@dataclass``.

    Raises
    ------
    TypeError
        If the class is not a dataclass
    ValueError
        If a new name is not a field, or an old name still is one

    Examples
    --------
    >>> import dataclasses, warnings
    >>> @renamed_fields(h="horizon")
    ... @dataclasses.dataclass(frozen=True)
    ... class Result:
    ...     horizon: int
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     Result(h=3) == Result(horizon=3)
    True
    >>> print(caught[0].message)
    Result(h=...) is deprecated and will be removed in temporalcv 3.0.0. The parameter is named horizon: pass horizon=...
    """

    def decorate(cls: _C) -> _C:
        if not dataclasses.is_dataclass(cls):
            raise TypeError(f"renamed_fields goes above @dataclass: {cls.__name__} is no dataclass")
        fields = {field.name for field in dataclasses.fields(cls)}
        for old, new in old_to_new.items():
            if new not in fields:
                raise ValueError(f"{cls.__name__} has no field {new}")
            if old in fields:
                raise ValueError(f"{cls.__name__} still has a field {old}")
            setattr(cls, old, RenamedField(old, new))
        # setattr: mypy refuses an assignment to a method
        setattr(cls, "__init__", renamed_keywords(**old_to_new)(vars(cls)["__init__"]))  # noqa: B010
        return cls

    return decorate
