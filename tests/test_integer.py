"""Tests for the exact integer cube root used by automatic bandwidth and block-length rules."""

from __future__ import annotations

import numpy as np
import pytest

from temporalcv._integer import floor_cuberoot


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, 0),
        (1, 1),
        (7, 1),
        (8, 2),
        (26, 2),
        (27, 3),
        (63, 3),
        (64, 4),
        (124, 4),
        (125, 5),
        (999, 9),
        (1000, 10),
        (1001, 10),
    ],
)
def test_floor_cuberoot_small_values(n: int, expected: int) -> None:
    assert floor_cuberoot(n) == expected


def test_floor_cuberoot_matches_definition_exhaustively() -> None:
    """r**3 <= n < (r + 1)**3 for every n up to 20,000 (covers 27 perfect cubes)."""
    for n in range(20_001):
        r = floor_cuberoot(n)
        assert r**3 <= n < (r + 1) ** 3


@pytest.mark.parametrize("k", [10**5, 2**21 + 1, 10**10])
def test_floor_cuberoot_large_perfect_cubes_and_neighbours(k: int) -> None:
    """Exact where float cube roots lose precision."""
    assert floor_cuberoot(k**3) == k
    assert floor_cuberoot(k**3 - 1) == k - 1
    assert floor_cuberoot(k**3 + 1) == k


def test_floor_cuberoot_accepts_numpy_integers() -> None:
    assert floor_cuberoot(np.int64(64)) == 4


def test_floor_cuberoot_rejects_negative_input() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        floor_cuberoot(-1)
