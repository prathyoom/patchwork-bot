"""Typed actions and the stable discrete action encoding."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Union

BOARD_SIZE = 9
ORIENTATIONS = 8
MARKET_CHOICES = 3
CELLS = BOARD_SIZE * BOARD_SIZE
ADVANCE_ACTION = 0
BUY_ACTIONS = MARKET_CHOICES * ORIENTATIONS * CELLS
SPECIAL_ACTION_START = 1 + BUY_ACTIONS
ACTION_COUNT = SPECIAL_ACTION_START + CELLS


@dataclass(frozen=True)
class AdvanceAction:
    pass


@dataclass(frozen=True)
class BuyPatchAction:
    market_offset: int
    orientation: int
    x: int
    y: int


@dataclass(frozen=True)
class PlaceSpecialPatchAction:
    x: int
    y: int


Action = Union[AdvanceAction, BuyPatchAction, PlaceSpecialPatchAction]


def _check_cell(x: int, y: int) -> None:
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        raise ValueError(
            f"cell ({x}, {y}) is outside the {BOARD_SIZE}x{BOARD_SIZE} board"
        )


def _encode_buy_patch(action: BuyPatchAction) -> int:
    if not 0 <= action.market_offset < MARKET_CHOICES:
        raise ValueError("market_offset must be in [0, 3)")
    if not 0 <= action.orientation < ORIENTATIONS:
        raise ValueError(f"orientation must be in [0, {ORIENTATIONS})")

    _check_cell(action.x, action.y)
    orientation_index = action.market_offset * ORIENTATIONS + action.orientation
    cell_index = action.y * BOARD_SIZE + action.x

    return 1 + orientation_index * CELLS + cell_index


def encode_action(action: Action) -> int:
    if isinstance(action, AdvanceAction):
        return ADVANCE_ACTION
    if isinstance(action, BuyPatchAction):
        return _encode_buy_patch(action)
    if isinstance(action, PlaceSpecialPatchAction):
        _check_cell(action.x, action.y)
        return SPECIAL_ACTION_START + action.y * BOARD_SIZE + action.x
    raise TypeError(f"unsupported action type: {type(action)!r}")


def decode_action(value: int) -> Action:
    if not isinstance(value, Integral) or not 0 <= value < ACTION_COUNT:
        raise ValueError(f"action must be an integer in [0, {ACTION_COUNT})")
    action_value = int(value)
    if action_value == ADVANCE_ACTION:
        return AdvanceAction()
    if action_value < SPECIAL_ACTION_START:
        buy_action_value = action_value - 1
        orientation_offset, cell_index = divmod(buy_action_value, CELLS)
        market_offset, orientation = divmod(orientation_offset, ORIENTATIONS)
        y, x = divmod(cell_index, BOARD_SIZE)
        return BuyPatchAction(market_offset, orientation, x, y)

    y, x = divmod(action_value - SPECIAL_ACTION_START, BOARD_SIZE)
    return PlaceSpecialPatchAction(x, y)
