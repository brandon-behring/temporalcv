"""Exact integer helpers for sample-size heuristics."""


def floor_cuberoot(n: int) -> int:
    """Return the largest integer whose cube is at most the nonnegative n."""
    n = int(n)
    # hi cubed exceeds n; lo cubed does not. Keep that invariant until adjacent.
    lo, hi = 0, 1 << ((n.bit_length() + 2) // 3)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**3 <= n:
            lo = mid
        else:
            hi = mid
    return lo
