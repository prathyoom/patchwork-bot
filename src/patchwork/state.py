"""Framework-independent state objects for a Patchwork game."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


@dataclass(frozen=True)
class Patch:
    """A purchasable patch in the patch circle."""

    id: int
    cost: int
    time: int
    income: int
    shape: tuple[str, ...]
    name: str = ""

    @property
    def area(self) -> int:
        return sum(row.count("#") for row in self.shape)


@dataclass
class PlayerState:
    """Mutable resources and quilt board for one player."""

    board: np.ndarray = field(default_factory=lambda: np.zeros((9, 9), dtype=np.int8))
    buttons: int = 5
    income: int = 0
    time: int = 0

    def clone(self) -> PlayerState:
        return PlayerState(self.board.copy(), self.buttons, self.income, self.time)


class GamePhase(str, Enum):
    NORMAL = "normal"
    SPECIAL_PLACEMENT = "special_placement"
    TERMINAL = "terminal"


@dataclass
class GameState:
    """Complete mutable game state; NumPy arrays are owned by this instance."""

    players: list[PlayerState]
    market: list[int]
    neutral_index: int = 0
    active_player: int = 0
    last_mover: int = 1
    phase: GamePhase = GamePhase.NORMAL
    special_remaining: list[bool] = field(default_factory=lambda: [True] * 5)
    pending_special: int = 0
    bonus_owner: int | None = None
    turn_count: int = 0
    finish_order: list[int] = field(default_factory=list)

    def clone(self) -> GameState:
        return GameState(
            players=[player.clone() for player in self.players],
            market=list(self.market),
            neutral_index=self.neutral_index,
            active_player=self.active_player,
            last_mover=self.last_mover,
            phase=self.phase,
            special_remaining=list(self.special_remaining),
            pending_special=self.pending_special,
            bonus_owner=self.bonus_owner,
            turn_count=self.turn_count,
            finish_order=list(self.finish_order),
        )

    @property
    def terminated(self) -> bool:
        return self.phase is GamePhase.TERMINAL
