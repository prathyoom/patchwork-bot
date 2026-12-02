"""Bounded immutable geometry caches shared by both genetic scorers."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..rules import orient

BASE_SHAPE_CACHE_SIZE = 512
ORIENTED_SHAPE_CACHE_SIZE = 4096


@lru_cache(maxsize=ORIENTED_SHAPE_CACHE_SIZE)
def oriented_shape(shape: tuple[str, ...], orientation: int) -> tuple[str, ...]:
    return orient(shape, orientation)


@lru_cache(maxsize=BASE_SHAPE_CACHE_SIZE)
def unique_oriented_shapes(shape: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    seen: list[tuple[str, ...]] = []
    for orientation in range(8):
        candidate = oriented_shape(shape, orientation)
        if candidate not in seen:
            seen.append(candidate)
    return tuple(seen)


@lru_cache(maxsize=ORIENTED_SHAPE_CACHE_SIZE)
def shape_cells(shape: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    return tuple(
        (x, y)
        for y, row in enumerate(shape)
        for x, cell in enumerate(row)
        if cell == "#"
    )


@lru_cache(maxsize=ORIENTED_SHAPE_CACHE_SIZE)
def intrinsic_difficulty(shape: tuple[str, ...]) -> float:
    cells = shape_cells(shape)
    area = len(cells)
    box = len(shape) * len(shape[0])
    occupied = frozenset(cells)
    perimeter = sum(
        (nx, ny) not in occupied
        for x, y in cells
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
    )
    return float(
        np.clip(
            0.5 * (1 - area / max(1, box))
            + 0.5 * perimeter / max(1, area * 4),
            0.0,
            1.0,
        )
    )


def place_proven_legal(
    board: np.ndarray, shape: tuple[str, ...], x: int, y: int
) -> np.ndarray:
    """Copy and place a shape previously validated by the engine legal list."""

    result = board.copy()
    for column_offset, row_offset in shape_cells(shape):
        result[y + row_offset, x + column_offset] = 1
    return result


__all__ = [
    "BASE_SHAPE_CACHE_SIZE",
    "ORIENTED_SHAPE_CACHE_SIZE",
    "intrinsic_difficulty",
    "oriented_shape",
    "place_proven_legal",
    "shape_cells",
    "unique_oriented_shapes",
]
