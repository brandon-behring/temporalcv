"""The line of the caller's code that a warning of temporalcv names."""

from __future__ import annotations

import os
import sys
from types import FrameType

_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


def find_stack_level() -> int:
    """
    The ``stacklevel`` at which a warning names the first line outside temporalcv.

    Pass it to ``warnings.warn`` from any function of the package, however deep the call:
    ``warnings.warn(message, FutureWarning, stacklevel=find_stack_level())``. The frames of
    the package between the warning and the caller's code (the public function, the helpers
    it calls, a decorator's wrapper) are skipped, so the warning names the line that called
    into temporalcv. A fixed ``stacklevel`` names a line of the package whenever the public
    function is called from inside the package or through a wrapper. pandas does the same
    (``pandas.util._exceptions.find_stack_level``).

    Returns
    -------
    int
        1 names the function that warns; each frame of the package above it adds one.
    """
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        frame = frame.f_back
        level += 1
    return level
