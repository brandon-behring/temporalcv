"""
The names that ADR 0003 retires (decisions 3 and 4), accepted with a warning until 3.0.0.

``renamed_keywords(h="horizon")`` lets a callable whose parameter was renamed take the old
keyword through 2.7.0: the call warns with a ``FutureWarning`` at the caller's line and runs as
if the new keyword had been passed. Passing both names raises ``TypeError``, as SPEC 7
prescribes. The signature shows the new names only, so ``help()``, ``inspect.signature``, the
record of signatures and type checkers name the canon.

``RenamedField("h", "horizon")`` keeps a result's old field as a property that warns and reads
the new one ("Result fields and stored keys" in decision 4); ``RenamedAttribute`` does the same
for an estimator's attribute, which can also be set and deleted. ``renamed_fields(h="horizon")``
does both for a result type: the old name is a property that warns and a keyword of the
constructor that warns, so that a result built with the old name is not a break without a
warning (decision D2). ``renamed_state`` gives a pickle written before a rename the new names.

In 3.0.0 all of them go, with the old names.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import sys
import warnings
from collections.abc import Callable, Mapping
from types import FrameType
from typing import Any, TypeVar, cast

from temporalcv._keyword_only import _binds, _names, _takes_receiver
from temporalcv._stacklevel import COPIERS, find_stack_level

_F = TypeVar("_F", bound=Callable[..., Any])
_C = TypeVar("_C", bound=type)

# The attribute that holds a callable's old keywords, mapped to their new names. The
# documentation scan reads it to report an old keyword in the pages.
RENAMED_ATTRIBUTE = "_renamed_keywords"

# The attribute that holds a result type's old field names, mapped to their new names.
# result_to_dict reads it to write each old key.
RENAMED_FIELDS = "_renamed_fields"

# The seed names of decision 3, whose message says what ``rng`` accepts
_SEED_NAMES = frozenset({"random_state", "seed"})


def _distinct(old_to_new: Mapping[str, str], owner: str) -> None:
    """Refuse two old names of one new name: a call could pass both, and one would be lost."""
    targets = list(old_to_new.values())
    shared = sorted({new for new in targets if targets.count(new) > 1})
    if shared:
        raise ValueError(
            f"{owner} maps two old names to {', '.join(shared)}: a call could pass both, and "
            "one value would be lost"
        )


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
        If a new name is not a parameter that can be passed by keyword, an old name still is
        a parameter, or two old names map to one parameter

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
        _distinct(old_to_new, function.__qualname__)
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
        return (
            f"{head} Use {new}=..., which accepts the same integers and also a "
            "numpy.random.Generator."
        )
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

    Raises
    ------
    ValueError
        If the two names are one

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
        if old == new:
            raise ValueError(f"RenamedField({old!r}, {new!r}) gives one name twice")
        self.old = old
        self.new = new

        def read(instance: Any) -> Any:
            # Read first: a lookup that fails raises without the warning
            value = getattr(instance, new)
            warnings.warn(
                f"{type(instance).__name__}.{old} is deprecated and will be removed in "
                f"temporalcv 3.0.0. The field is named {new}: read {new}",
                FutureWarning,
                stacklevel=find_stack_level(),
            )
            return value

        super().__init__(read, doc=f"Deprecated name of ``{new}``; it leaves in temporalcv 3.0.0.")


class RenamedAttribute(property):
    """
    An estimator's old attribute: a property that warns, and reads, sets or deletes the attribute
    that replaced it ("An estimator's attribute follows its parameter", decision 4).

    A class with one also needs a ``__setstate__`` that passes its state through
    :func:`renamed_state`: a pickle written before the rename holds the old name.

    Parameters
    ----------
    old : str
        The old name, under which the property is set on the class
    new : str
        The attribute it reads, sets and deletes

    Raises
    ------
    ValueError
        If the two names are one

    Examples
    --------
    >>> import warnings
    >>> class Model:
    ...     random_state = RenamedAttribute("random_state", "rng")
    ...     def __init__(self, rng=None):
    ...         self.rng = rng
    >>> model = Model(rng=3)
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     model.random_state = 5
    >>> model.rng
    5
    >>> print(caught[0].message)
    Model.random_state is deprecated and will be removed in temporalcv 3.0.0. The attribute is named rng: use rng
    """

    def __init__(self, old: str, new: str) -> None:
        if old == new:
            raise ValueError(f"RenamedAttribute({old!r}, {new!r}) gives one name twice")
        self.old = old
        self.new = new

        def warn(instance: Any) -> None:
            warnings.warn(
                f"{type(instance).__name__}.{old} is deprecated and will be removed in "
                f"temporalcv 3.0.0. The attribute is named {new}: use {new}",
                FutureWarning,
                stacklevel=find_stack_level(),
            )

        # Each acts first: one that fails raises without the warning
        def read(instance: Any) -> Any:
            value = getattr(instance, new)
            warn(instance)
            return value

        def write(instance: Any, value: Any) -> None:
            setattr(instance, new, value)
            warn(instance)

        def delete(instance: Any) -> None:
            delattr(instance, new)
            warn(instance)

        super().__init__(
            read, write, delete, doc=f"Deprecated name of ``{new}``; it leaves in 3.0.0."
        )


def renamed_state(state: Mapping[str, Any], **old_to_new: str) -> dict[str, Any]:
    """
    An instance's pickled state, with each old attribute name replaced by its new one.

    A pickle written before the rename (by 2.5.0) holds the old name. The class's
    ``RenamedAttribute`` hides that entry, and the instance would have no attribute under the
    new name: the class's ``__setstate__`` passes the state through this function.

    Parameters
    ----------
    state : Mapping
        The instance's ``__dict__``, as pickled
    **old_to_new : str
        Each old name, mapped to the attribute that replaces it

    Returns
    -------
    dict
        The state under the new names. An entry under a new name is kept, and the old one is
        dropped.

    Examples
    --------
    >>> renamed_state({"random_state": 3, "n_estimators": 5}, random_state="rng")
    {'n_estimators': 5, 'rng': 3}
    """
    renamed = dict(state)
    for old, new in old_to_new.items():
        if old in renamed:
            value = renamed.pop(old)
            renamed.setdefault(new, value)
    return renamed


def renamed_fields(**old_to_new: str) -> Callable[[_C], _C]:
    """
    Keep each old field name of a result type until 3.0.0.

    The old name reads the new field with a warning (``RenamedField``) and is a keyword of the
    constructor that warns (``renamed_keywords``), also in ``dataclasses.replace``. The field
    keeps its place, so a positional construction and a result pickled by 2.5.0 are unaffected:
    a frozen dataclass with slots pickles its values in field order, which is why the decorator
    takes no other kind.

    Two calls give the constructor both names without a contradiction, and are accepted:

    - ``dataclasses.replace(result, h=3)`` passes each field it was not given, read from
      ``result``; the old name is no field, so it passes ``horizon`` as well. The old name is
      the change, and it warns at the line that called ``replace``.
    - ``Result(**payload)``, where ``payload`` is ``result.to_dict()`` without
      ``schema_version``, holds both keys with one value: ``to_dict`` writes both until 3.0.0.

    Both names with two values raise ``TypeError``.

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
        If the class is not a frozen dataclass with slots, or has no ``__init__`` of its own
    ValueError
        If a new name is not a field, an old name still is one or names an attribute of the
        class, or two old names map to one field

    Examples
    --------
    >>> import dataclasses, warnings
    >>> @renamed_fields(h="horizon")
    ... @dataclasses.dataclass(frozen=True, slots=True)
    ... class Result:
    ...     horizon: int
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     Result(h=3) == Result(horizon=3)
    True
    >>> print(caught[0].message)
    Result(h=...) is deprecated and will be removed in temporalcv 3.0.0. The parameter is named horizon: pass horizon=...
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     dataclasses.replace(Result(horizon=3), h=4)
    Result(horizon=4)
    >>> len(caught)
    1
    """

    def decorate(cls: _C) -> _C:
        name = cls.__name__
        # The check narrows its argument's type: a name of its own keeps cls the class it is
        dataclass: type = cls
        if not dataclasses.is_dataclass(dataclass):
            raise TypeError(f"renamed_fields goes above @dataclass: {name} is no dataclass")
        params = vars(cls).get("__dataclass_params__")
        if params is None or not params.frozen or "__slots__" not in vars(cls):
            raise TypeError(
                f"renamed_fields takes a frozen dataclass with slots, whose pickle holds its "
                f"values in field order: {name} is not one"
            )
        if "__init__" not in vars(cls):
            raise TypeError(f"{name} has no __init__ of its own to take the old names")
        _distinct(old_to_new, name)
        fields = {field.name for field in dataclasses.fields(dataclass)}
        for old, new in old_to_new.items():
            if new not in fields:
                raise ValueError(f"{name} has no field {new}")
            if old in fields:
                raise ValueError(f"{name} still has a field {old}")
            if hasattr(cls, old):
                raise ValueError(f"{name} has an attribute {old} already")
        # Everything is checked before the class changes
        init = renamed_keywords(**old_to_new)(vars(cls)["__init__"])
        for old, new in old_to_new.items():
            setattr(cls, old, RenamedField(old, new))
        setattr(cls, RENAMED_FIELDS, dict(old_to_new))
        # setattr: mypy refuses an assignment to a method
        setattr(cls, "__init__", _constructor(init, name, old_to_new))  # noqa: B010
        return cls

    return decorate


def _constructor(
    init: Callable[..., None], name: str, old_to_new: Mapping[str, str]
) -> Callable[..., None]:
    """``init``, which takes the old names, with the two calls of ``renamed_fields`` accepted."""
    signature = inspect.signature(init)

    @functools.wraps(init)
    def constructor(self: Any, *args: Any, **kwargs: Any) -> None:
        caller = sys._getframe(1)
        copying = caller.f_globals.get("__name__") in COPIERS
        replaced: list[str] = []
        for old, new in old_to_new.items():
            if old not in kwargs or new not in kwargs:
                continue
            if copying and _read_from_original(caller, new, kwargs[new]):
                kwargs[new] = kwargs.pop(old)
                replaced.append(old)
            elif _same(kwargs[old], kwargs[new]):
                del kwargs[old]
        if replaced and _binds(signature, (self, *args), kwargs):
            for old in replaced:
                warnings.warn(
                    _message(name, old, old_to_new[old]),
                    FutureWarning,
                    stacklevel=find_stack_level(),
                )
        init(self, *args, **kwargs)

    return constructor


def _read_from_original(frame: FrameType, new: str, value: object) -> bool:
    """
    Whether ``replace``, running in ``frame``, read ``value`` from the instance it copies.

    The instance is ``obj`` in ``dataclasses.replace`` up to Python 3.12, and ``self`` in its
    ``_replace`` from 3.13.
    """
    local = frame.f_locals
    original = local.get("obj", local.get("self"))
    return original is not None and getattr(original, new, None) is value


def _same(first: object, second: object) -> bool:
    """Whether two values are one: equal, or both NaN, as a NaN p-value is."""
    if first is second:
        return True
    try:
        return bool(first == second) or (first != first and second != second)
    except (TypeError, ValueError):  # an array has no single truth value
        return False
