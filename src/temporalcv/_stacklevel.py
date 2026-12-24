"""The line of the caller's code that a warning of temporalcv names."""

from __future__ import annotations

import os
import sys
from types import FrameType

_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep

# The modules of the standard library that call the package back for their caller:
# ``dataclasses.replace`` and ``copy.replace`` build an instance again through its constructor,
# and ``copy.copy`` and ``copy.deepcopy`` call ``__reduce_ex__``, ``__deepcopy__`` and
# ``__setstate__``
COPIERS = frozenset({"copy", "dataclasses"})


def find_stack_level() -> int:
    """
    The ``stacklevel`` at which a warning names the first line outside temporalcv.

    Pass it to ``warnings.warn`` from any function of the package, however deep the call:
    ``warnings.warn(message, FutureWarning, stacklevel=find_stack_level())``. The frames of
    the package between the warning and the caller's code (the public function, the helpers
    it calls, a decorator's wrapper) are skipped, so the warning names the line that called
    into temporalcv. So are the frames of ``copy`` and ``dataclasses``, which call the package
    back for their caller: a warning raised while ``dataclasses.replace(result, h=3)`` builds
    the new result names the line that called ``replace``. A fixed ``stacklevel`` names a line
    of the package whenever the public function is called from inside the package or through a
    wrapper. pandas does the same (``pandas.util._exceptions.find_stack_level``).

    Returns
    -------
    int
        1 names the function that warns; each frame of the package above it adds one.
    """
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and (
        frame.f_code.co_filename.startswith(_PACKAGE) or frame.f_globals.get("__name__") in COPIERS
    ):
        frame = frame.f_back
        level += 1
    return level
