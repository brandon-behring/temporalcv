"""
The seed argument of ADR 0003, decision 3: ``rng``, which takes ``None``, an int or a
``numpy.random.Generator``.

A callable turns its ``rng`` into a generator once, with :func:`generator`. An integer gives the
numbers it gave under the old names ``random_state`` and ``seed``.

A ``numpy.random.RandomState`` is refused from temporalcv 3.0.0, on every NumPy version
(decision 3, item 4): recent NumPy converts it without a word, to a stream that differs from its
own. Until then it is handled as before, with a ``FutureWarning`` that names the fix (decision
D2): a callable that converted it with ``numpy.random.default_rng`` still does, and one that
handed it to arch still does. Where NumPy refuses it, as NumPy 1.22 does in ``default_rng`` and
every version does in ``SeedSequence``, the ``TypeError`` names the fix.
"""

from __future__ import annotations

import numbers
import warnings
from typing import Any, cast

import numpy as np

from temporalcv._stacklevel import find_stack_level

# What ``rng`` accepts (decision 3, item 1)
RNGLike = np.random.Generator | int | None

_FIX = "pass the int seed, or numpy.random.default_rng(seed)"


def _refusal(name: str) -> TypeError:
    return TypeError(
        f"{name} takes None, an int or a numpy.random.Generator, not a "
        f"numpy.random.RandomState: {_FIX}"
    )


def refuse_random_state(rng: object, name: str = "rng") -> None:
    """
    Raise ``TypeError`` if ``rng`` is a ``numpy.random.RandomState``.

    For a callable that never accepted one: its ``TypeError`` now names the fix.

    Parameters
    ----------
    rng : object
        The seed argument as given
    name : str, default="rng"
        The parameter's name, for the message

    Raises
    ------
    TypeError
        If ``rng`` is a ``numpy.random.RandomState``
    """
    if isinstance(rng, np.random.RandomState):
        raise _refusal(name)


def warn_random_state(rng: object) -> None:
    """
    Warn that a ``numpy.random.RandomState`` seed is refused from temporalcv 3.0.0.

    Parameters
    ----------
    rng : object
        The seed argument as given; anything but a ``RandomState`` passes without a word
    """
    if isinstance(rng, np.random.RandomState):
        warnings.warn(
            "A numpy.random.RandomState seed is deprecated and will raise TypeError in "
            f"temporalcv 3.0.0: {_FIX}",
            FutureWarning,
            stacklevel=find_stack_level(),
        )


def generator(rng: RNGLike, name: str = "rng") -> np.random.Generator:
    """
    The generator of a seed argument: ``numpy.random.default_rng(rng)``.

    Parameters
    ----------
    rng : numpy.random.Generator, int or None
        A generator is returned as it is, so the caller's draws advance it. A
        ``numpy.random.RandomState`` warns, and is converted as before where NumPy converts it.
    name : str, default="rng"
        The parameter's name, for the message of a refused argument

    Returns
    -------
    numpy.random.Generator

    Raises
    ------
    TypeError
        If ``rng`` is a ``numpy.random.RandomState`` and NumPy refuses to convert it

    Examples
    --------
    >>> bool(generator(7).integers(100) == generator(7).integers(100))
    True
    >>> stream = generator(None)
    >>> generator(stream) is stream
    True
    """
    given: object = rng
    if isinstance(given, np.random.RandomState):
        try:
            converted = np.random.default_rng(cast(Any, given))
        except TypeError:
            raise _refusal(name) from None
        warn_random_state(given)
        return converted
    return np.random.default_rng(rng)


def seed_sequence(rng: RNGLike) -> np.random.SeedSequence:
    """
    A ``numpy.random.SeedSequence`` for a seed argument, to spawn independent streams from.

    An int or ``None`` gives ``SeedSequence(rng)``, the sequence the old ``random_state`` gave.
    Anything else is turned into a generator, which supplies the entropy: its draws advance it.

    Parameters
    ----------
    rng : numpy.random.Generator, int or None

    Returns
    -------
    numpy.random.SeedSequence

    Raises
    ------
    TypeError
        If ``rng`` is a ``numpy.random.RandomState``, which ``SeedSequence`` never accepted
    """
    refuse_random_state(rng)
    if rng is None or isinstance(rng, numbers.Integral):
        return np.random.SeedSequence(None if rng is None else int(rng))
    entropy = np.random.default_rng(rng).integers(0, 2**63, size=4)
    return np.random.SeedSequence([int(value) for value in entropy])
