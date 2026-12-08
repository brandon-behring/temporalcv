"""Exact integer helpers for sample-size heuristics."""


def floor_cuberoot(n: int) -> int:
    """Return the largest integer whose cube is at most the nonnegative n.

    Exact for every nonnegative integer, unlike ``int(n ** (1 / 3))``, which
    falls one short at perfect cubes such as 64 (``64 ** (1 / 3)`` is
    ``3.9999999999999996`` in floating point).

    Raises
    ------
    ValueError
        If ``n`` is negative.
    """
    n = int(n)
    if n < 0:
        raise ValueError(f"n must be nonnegative, got {n}")
    # hi cubed exceeds n; lo cubed does not. Keep that invariant until adjacent.
    lo, hi = 0, 1 << ((n.bit_length() + 2) // 3)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**3 <= n:
            lo = mid
        else:
            hi = mid
    return lo
