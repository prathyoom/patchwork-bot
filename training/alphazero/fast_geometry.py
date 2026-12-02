"""Bitboard-based legality for search, kept separate from the rule engine."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from patchwork.actions import (
    ADVANCE_ACTION,
    SPECIAL_ACTION_START,
    BuyPatchAction,
)
from patchwork.game import PatchworkGame
from patchwork.rules import BOARD_SIZE, market_choices, orient
from patchwork.state import GamePhase


def board_mask(board: np.ndarray) -> int:
    """Pack a 9x9 occupancy array into one lossless 81-bit integer."""

    packed = np.packbits(
        np.asarray(board, dtype=np.uint8).reshape(BOARD_SIZE * BOARD_SIZE),
        bitorder="little",
    )
    return int.from_bytes(packed.tobytes(), byteorder="little", signed=False)


@lru_cache(maxsize=1024)
def placement_masks(shape: tuple[str, ...]) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    """Precompute (x, y, occupancy mask) for every orientation and anchor."""

    by_orientation: list[tuple[tuple[int, int, int], ...]] = []
    for orientation in range(8):
        oriented = orient(shape, orientation)
        height, width = len(oriented), len(oriented[0])
        placements: list[tuple[int, int, int]] = []
        for y in range(BOARD_SIZE - height + 1):
            for x in range(BOARD_SIZE - width + 1):
                mask = 0
                for dy, row in enumerate(oriented):
                    for dx, cell in enumerate(row):
                        if cell == "#":
                            mask |= 1 << ((y + dy) * BOARD_SIZE + x + dx)
                placements.append((x, y, mask))
        by_orientation.append(tuple(placements))
    return tuple(by_orientation)


def legal_actions(game: PatchworkGame) -> list[int]:
    """Generate engine-equivalent legal IDs without per-cell NumPy checks.

    Action order deliberately matches ``PatchworkGame.legal_actions`` so
    differential parity checks can compare complete lists, not just sets.
    """

    state = game._require_state()
    if state.terminated:
        return []
    player = state.players[state.active_player]
    occupied = board_mask(player.board)
    if state.phase is GamePhase.SPECIAL_PLACEMENT:
        return [
            SPECIAL_ACTION_START + cell
            for cell in range(BOARD_SIZE * BOARD_SIZE)
            if not (occupied & (1 << cell))
        ]

    result = [ADVANCE_ACTION]
    for market_offset, patch_id in enumerate(market_choices(state)):
        patch = game.patches[patch_id]
        if player.buttons < patch.cost:
            continue
        for orientation, placements in enumerate(placement_masks(patch.shape)):
            for x, y, placement in placements:
                if occupied & placement:
                    continue
                result.append(
                    1 + ((market_offset * 8 + orientation) * 81 + y * 9 + x)
                )
    return result


def assert_legality_parity(game: PatchworkGame) -> None:
    expected = game.legal_actions()
    actual = legal_actions(game)
    if actual != expected:
        expected_set, actual_set = set(expected), set(actual)
        raise AssertionError(
            "fast legal-action order/content differs from the engine: "
            f"missing={sorted(expected_set - actual_set)[:8]}, "
            f"extra={sorted(actual_set - expected_set)[:8]}, "
            f"order_equal={actual_set == expected_set}"
        )

