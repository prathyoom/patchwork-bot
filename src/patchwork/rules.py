"""Pure Patchwork geometry and rule helpers."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .state import GameState

BOARD_SIZE = 9
TIME_TRACK_END = 53
INCOME_SPACES = (5, 11, 17, 23, 29, 35, 41, 47, 53)
SPECIAL_PATCH_SPACES = (20, 26, 32, 44, 50)
STARTING_BUTTONS = 5
SEVEN_BY_SEVEN_BONUS = 7


def rotate(shape: tuple[str, ...], turns: int) -> tuple[str, ...]:
    result = shape
    for _ in range(turns % 4):
        result = tuple(
            "".join(row[i] for row in result[::-1]) for i in range(len(result[0]))
        )
    return result


def orient(shape: tuple[str, ...], orientation: int) -> tuple[str, ...]:
    if not 0 <= orientation < 8:
        raise ValueError("orientation must be in [0, 8)")
    if orientation >= 4:
        shape = tuple(row[::-1] for row in shape)
    return rotate(shape, orientation % 4)


def unique_orientations(shape: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    seen: list[tuple[str, ...]] = []
    for orientation in range(8):
        candidate = orient(shape, orientation)
        if candidate not in seen:
            seen.append(candidate)
    return tuple(seen)


def fits(board: np.ndarray, shape: tuple[str, ...], x: int, y: int) -> bool:
    height, width = len(shape), len(shape[0])
    if x < 0 or y < 0 or x + width > BOARD_SIZE or y + height > BOARD_SIZE:
        return False
    return all(
        cell != "#" or board[y + row_offset, x + column_offset] == 0
        for row_offset, row in enumerate(shape)
        for column_offset, cell in enumerate(row)
    )


def place(board: np.ndarray, shape: tuple[str, ...], x: int, y: int) -> None:
    if not fits(board, shape, x, y):
        raise ValueError("shape does not fit at the requested cell")
    for row_offset, row in enumerate(shape):
        for column_offset, cell in enumerate(row):
            if cell == "#":
                board[y + row_offset, x + column_offset] = 1


def market_choices(state: GameState) -> list[int]:
    if not state.market:
        return []
    return [
        state.market[(state.neutral_index + offset) % len(state.market)]
        for offset in range(min(3, len(state.market)))
    ]


def crossed_markers(
    start: int, destination: int, markers: Iterable[int]
) -> tuple[int, ...]:
    return tuple(marker for marker in markers if start < marker <= destination)


def advance_time(
    state: GameState,
    player: int,
    destination: int,
    *,
    grant_advance_buttons: bool = False,
) -> tuple[int, ...]:
    """Move a token and return the special marker indexes reached.

    Action A (advance) awards one button for every space moved.  Patch
    movement uses the same helper but must not receive that award, hence the
    explicit opt-in flag.
    """
    participant = state.players[player]
    start = participant.time
    destination = min(TIME_TRACK_END, max(start, destination))
    if grant_advance_buttons:
        participant.buttons += destination - start
    for marker in crossed_markers(start, destination, INCOME_SPACES):
        participant.buttons += participant.income
    reached: list[int] = []
    for index, marker in enumerate(SPECIAL_PATCH_SPACES):
        if state.special_remaining[index] and start < marker <= destination:
            state.special_remaining[index] = False
            reached.append(index)
    participant.time = destination
    return tuple(reached)


def record_finish(state: GameState, player: int) -> None:
    """Record the order in which players reach the final time space."""
    if (
        state.players[player].time >= TIME_TRACK_END
        and player not in state.finish_order
    ):
        state.finish_order.append(player)


def has_seven_by_seven(board: np.ndarray) -> bool:
    for y in range(BOARD_SIZE - 6):
        for x in range(BOARD_SIZE - 6):
            if board[y : y + 7, x : x + 7].all():
                return True
    return False


def update_bonus(state: GameState, player: int) -> None:
    if state.bonus_owner is None and has_seven_by_seven(state.players[player].board):
        state.bonus_owner = player


def choose_next_player(state: GameState) -> None:
    if state.players[0].time < state.players[1].time:
        state.active_player = 0
    elif state.players[1].time < state.players[0].time:
        state.active_player = 1
    else:
        state.active_player = 1 - state.last_mover


def score(state: GameState, player: int) -> int:
    participant = state.players[player]
    empty_cells = BOARD_SIZE * BOARD_SIZE - participant.board.sum()
    result = participant.buttons - 2 * int(empty_cells)
    if state.bonus_owner == player:
        result += SEVEN_BY_SEVEN_BONUS
    return int(result)


def scores(state: GameState) -> tuple[int, int]:
    return score(state, 0), score(state, 1)
