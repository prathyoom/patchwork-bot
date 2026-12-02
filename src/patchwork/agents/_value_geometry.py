"""Immutable geometry primitives for the state-value evaluator.

The engine remains authoritative for legality.  These helpers only describe
legal placements that have already been generated from the catalogue shapes.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..rules import BOARD_SIZE
from ._genetic_geometry import shape_cells, unique_oriented_shapes

BOARD_CELLS = BOARD_SIZE * BOARD_SIZE
FULL_BOARD_MASK = (1 << BOARD_CELLS) - 1


def popcount(value: int) -> int:
    """Python 3.9-compatible population count."""

    return bin(value).count("1")


def board_mask(board: np.ndarray) -> int:
    """Return an immutable row-major occupancy mask for a 9x9 board."""

    if board.shape != (BOARD_SIZE, BOARD_SIZE):
        raise ValueError(f"expected a {BOARD_SIZE}x{BOARD_SIZE} board")
    mask = 0
    occupied = np.flatnonzero(board.reshape(-1))
    for index in occupied:
        mask |= 1 << int(index)
    return mask


@lru_cache(maxsize=8192)
def placement_masks(shape: tuple[str, ...]) -> tuple[int, ...]:
    """Return every distinct in-board placement mask for a shape."""

    result: list[int] = []
    for oriented in unique_oriented_shapes(shape):
        height, width = len(oriented), len(oriented[0])
        cells = shape_cells(oriented)
        for y in range(BOARD_SIZE - height + 1):
            for x in range(BOARD_SIZE - width + 1):
                mask = 0
                for dx, dy in cells:
                    mask |= 1 << ((y + dy) * BOARD_SIZE + x + dx)
                result.append(mask)
    return tuple(result)


@lru_cache(maxsize=8192)
def fit_statistics(occupied: int, shape: tuple[str, ...]) -> tuple[int, int]:
    """Return (number of legal placements, union of coverable cells)."""

    placements = placement_masks(shape)
    legal = [mask for mask in placements if not occupied & mask]
    union = 0
    for mask in legal:
        union |= mask
    return len(legal), union


@lru_cache(maxsize=4096)
def empty_components(occupied: int) -> tuple[int, int, int, int]:
    """Return components, small-hole penalty, singletons, and largest region."""

    empty = (~occupied) & FULL_BOARD_MASK
    seen = 0
    components = 0
    small_penalty = 0
    singletons = 0
    largest = 0
    for index in range(BOARD_CELLS):
        bit = 1 << index
        if not empty & bit or seen & bit:
            continue
        components += 1
        stack = [index]
        seen |= bit
        size = 0
        while stack:
            current = stack.pop()
            size += 1
            x, y = current % BOARD_SIZE, current // BOARD_SIZE
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE:
                    neighbour = 1 << (ny * BOARD_SIZE + nx)
                    if empty & neighbour and not seen & neighbour:
                        seen |= neighbour
                        stack.append(ny * BOARD_SIZE + nx)
        largest = max(largest, size)
        if size == 1:
            singletons += 1
        small_penalty += max(0, 4 - size)
    return components, small_penalty, singletons, largest


@lru_cache(maxsize=4096)
def seven_by_seven_statistics(occupied: int) -> tuple[int, int]:
    """Return the fewest missing cells in a 7x7 window and full-window count."""

    best_missing = BOARD_CELLS
    full_windows = 0
    for y in range(BOARD_SIZE - 6):
        for x in range(BOARD_SIZE - 6):
            window = 0
            for row in range(7):
                window |= ((1 << 7) << ((y + row) * BOARD_SIZE + x))
            missing = popcount(window & ~occupied)
            best_missing = min(best_missing, missing)
            if missing == 0:
                full_windows += 1
    return best_missing, full_windows


__all__ = [
    "BOARD_CELLS",
    "FULL_BOARD_MASK",
    "board_mask",
    "empty_components",
    "fit_statistics",
    "placement_masks",
    "popcount",
    "seven_by_seven_statistics",
]
