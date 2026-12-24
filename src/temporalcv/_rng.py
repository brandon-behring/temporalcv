"""
The seed argument of ADR 0003, decision 3: ``rng``, which takes ``None``, an int or a
``numpy.random.Generator``.

A callable turns its ``rng`` into a generator once, with :func:`generator`. An integer gives the
numbers it gave under the old names ``random_state`` and ``seed`` (item 7). A callable that
seeded two stages from the integer, such as a simulation and then a bootstrap, still does
(:func:`next_stage_seed`); one that hands ``rng`` to arch checks it first (:func:`check_seed`).

``True`` and ``False`` are refused: NumPy takes them for the seeds 1 and 0, and no caller means
that. A seed that NumPy refuses raises NumPy's error, with the parameter's name in front.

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


def _refuse_bool(rng: object, name: str) -> None:
    if isinstance(rng, (bool, np.bool_)):
        raise TypeError(f"{name} takes None, an int or a numpy.random.Generator, not a bool")


def _named(error: Exception, name: str) -> Exception:
    """NumPy's error about a seed, with the parameter's name in front."""
    return type(error)(f"{name}: {error}")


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

    Examples
    --------
    >>> refuse_random_state(7)
    >>> refuse_random_state(np.random.RandomState(7))
    Traceback (most recent call last):
    ...
    TypeError: rng takes None, an int or a numpy.random.Generator, not a numpy.random.RandomState: pass the int seed, or numpy.random.default_rng(seed)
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

    Examples
    --------
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_random_state(np.random.RandomState(7))
    >>> print(caught[0].message)
    A numpy.random.RandomState seed is deprecated and will raise TypeError in temporalcv 3.0.0: pass the int seed, or numpy.random.default_rng(seed)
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
        If ``rng`` is a bool, is a ``numpy.random.RandomState`` that NumPy refuses to convert,
        or is of a type that NumPy refuses
    ValueError
        If NumPy refuses the value, as it refuses a negative int

    Examples
    --------
    >>> bool(generator(7).integers(100) == generator(7).integers(100))
    True
    >>> stream = generator(None)
    >>> generator(stream) is stream
    True
    >>> generator(True)
    Traceback (most recent call last):
    ...
    TypeError: rng takes None, an int or a numpy.random.Generator, not a bool
    """
    given: object = rng
    _refuse_bool(given, name)
    if isinstance(given, np.random.RandomState):
        try:
            converted = np.random.default_rng(cast(Any, given))
        except TypeError:
            raise _refusal(name) from None
        warn_random_state(given)
        return converted
    try:
        return np.random.default_rng(rng)
    except (TypeError, ValueError) as error:
        raise _named(error, name) from None


def check_seed(rng: object, name: str = "rng") -> None:
    """
    Check a seed that is handed on as it is, without drawing from it.

    It refuses what :func:`generator` refuses, and warns for a ``numpy.random.RandomState``. For
    a callable that passes ``rng`` to arch, which seeds an int with ``numpy.random.default_rng``
    and draws from a ``RandomState`` itself, as it did in 2.5.0.

    Parameters
    ----------
    rng : object
        The seed argument as given
    name : str, default="rng"
        The parameter's name, for the message of a refused argument

    Raises
    ------
    TypeError, ValueError
        As :func:`generator` raises them
    """
    if isinstance(rng, np.random.RandomState):
        warn_random_state(rng)
    else:
        generator(cast(RNGLike, rng), name)


def next_stage_seed(rng: object, stream: np.random.Generator) -> np.random.Generator | int | None:
    """
    The seed of a callable's second stage, such as a bootstrap after a simulation.

    An int or ``None`` seeds the second stage afresh, as both stages were seeded under the old
    name, so an int gives the numbers it gave (decision 3, item 7). A Generator, or a
    ``RandomState`` converted to one, is ``stream`` itself, which the first stage has advanced:
    the ``RandomState`` then warns once, not at each stage.

    Parameters
    ----------
    rng : object
        The seed argument as given
    stream : numpy.random.Generator
        ``generator(rng)``, which the first stage drew from

    Returns
    -------
    numpy.random.Generator, int or None

    Examples
    --------
    >>> stream = generator(5)
    >>> next_stage_seed(5, stream)
    5
    >>> next_stage_seed(stream, stream) is stream
    True
    """
    if rng is None or isinstance(rng, numbers.Integral):
        return cast("int | None", rng)
    return stream


def seed_sequence(rng: RNGLike, name: str = "rng") -> np.random.SeedSequence:
    """
    A ``numpy.random.SeedSequence`` for a seed argument, to spawn independent streams from.

    A Generator supplies the entropy: four draws, which advance it. Anything else goes to
    ``SeedSequence`` as it is, as the old ``random_state`` went, so an int, ``None`` or a
    sequence of ints gives the sequence it gave.

    Parameters
    ----------
    rng : numpy.random.Generator, int or None
    name : str, default="rng"
        The parameter's name, for the message of a refused argument

    Returns
    -------
    numpy.random.SeedSequence

    Raises
    ------
    TypeError
        If ``rng`` is a bool, a ``numpy.random.RandomState``, which ``SeedSequence`` never
        accepted, or of a type that ``SeedSequence`` refuses
    ValueError
        If ``SeedSequence`` refuses the value, as it refuses a negative int

    Examples
    --------
    >>> seed_sequence(7).entropy
    7
    >>> before = np.random.SeedSequence([1, 2]).generate_state(2)
    >>> bool((seed_sequence([1, 2]).generate_state(2) == before).all())
    True
    """
    given: object = rng
    _refuse_bool(given, name)
    refuse_random_state(given, name)
    if isinstance(given, np.random.Generator):
        entropy = given.integers(0, 2**63, size=4)
        return np.random.SeedSequence([int(value) for value in entropy])
    try:
        return np.random.SeedSequence(cast(Any, given))
    except (TypeError, ValueError) as error:
        raise _named(error, name) from None
