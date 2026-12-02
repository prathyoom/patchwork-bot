"""Gymnasium adapter around :class:`patchwork.game.PatchworkGame`."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .actions import ACTION_COUNT
from .catalog import PATCHES
from .game import PatchworkGame
from .rules import (
    BOARD_SIZE,
    SPECIAL_PATCH_SPACES,
    TIME_TRACK_END,
    market_choices,
    orient,
)
from .state import GameState, Patch


class PatchworkEnv(gym.Env[dict[str, np.ndarray], int]):
    """Two-player self-play environment with acting-player observations.

    Player zero of every returned board/resource tensor is the player who acts
    next; player one is their opponent. Terminal reward is the acting player's
    final score minus the opponent's score. The absolute scores and winner are
    available in ``info``.
    """

    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["ansi"],
        "render_fps": 4,
    }
    ACTION_COUNT: ClassVar[int] = ACTION_COUNT

    def __init__(
        self,
        *,
        patches: tuple[Patch, ...] = PATCHES,
        render_mode: str | None = None,
        shuffle_patches: bool = False,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.shuffle_patches = shuffle_patches
        self.game = PatchworkGame(patches=tuple(patches))
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = spaces.Dict(
            {
                "boards": spaces.Box(
                    0,
                    1,
                    shape=(2, BOARD_SIZE, BOARD_SIZE),
                    dtype=np.int8,
                ),
                "buttons": spaces.Box(-200, 500, shape=(2,), dtype=np.int16),
                "positions": spaces.Box(
                    0,
                    TIME_TRACK_END,
                    shape=(2,),
                    dtype=np.int8,
                ),
                "income": spaces.Box(0, 100, shape=(2,), dtype=np.int16),
                "current_player": spaces.Discrete(2),
                "market": spaces.Box(
                    -1,
                    len(self.game.patches) - 1,
                    shape=(3,),
                    dtype=np.int16,
                ),
                "patch_features": spaces.Box(0, 100, shape=(3, 4), dtype=np.int16),
                "market_shapes": spaces.Box(
                    0,
                    1,
                    shape=(3, 5, 5),
                    dtype=np.int8,
                ),
                "special_patches": spaces.Box(
                    0,
                    1,
                    shape=(len(SPECIAL_PATCH_SPACES),),
                    dtype=np.int8,
                ),
                "bonus_owner": spaces.Discrete(3),
                "phase": spaces.Discrete(3),
            }
        )

    # Compatibility conveniences for the original prototype.
    @property
    def boards(self) -> np.ndarray:
        return np.stack([player.board for player in self.game._require_state().players])

    @property
    def buttons(self) -> np.ndarray:
        return np.asarray(
            [player.buttons for player in self.game._require_state().players],
            dtype=np.int16,
        )

    @property
    def positions(self) -> np.ndarray:
        return np.asarray(
            [player.time for player in self.game._require_state().players],
            dtype=np.int8,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        shuffle = self.shuffle_patches or bool(
            (options or {}).get("shuffle_patches", False)
        )
        self.game.reset(seed=seed, shuffle_patches=shuffle)
        return self._observation(), {
            "action_mask": self.action_masks(),
            "current_player": self._absolute_player(),
        }

    def action_masks(self) -> np.ndarray:
        return self.game.action_mask()

    # Keep the name used by the prototype and by some mask-aware wrappers.
    def action_mask(self) -> np.ndarray:
        return self.action_masks()

    def step(self, action: int):
        transition = self.game.step(int(action))
        terminated = transition.terminated
        info = dict(transition.info)
        info["action_mask"] = self.action_masks()
        info["current_player"] = self._absolute_player()
        if transition.info.get("scores") is not None:
            info["scores"] = transition.info["scores"]
        return self._observation(), transition.reward, terminated, False, info

    def _absolute_player(self) -> int:
        return self.game._require_state().active_player

    def _relative_bonus_owner(self, active_player: int) -> int:
        bonus_owner = self.game._require_state().bonus_owner
        if bonus_owner is None:
            return 2
        return 0 if bonus_owner == active_player else 1

    def _market_observation(
        self,
        state: GameState,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        patch_ids = market_choices(state)
        market = np.full(3, -1, dtype=np.int16)
        features = np.zeros((3, 4), dtype=np.int16)
        shapes = np.zeros((3, 5, 5), dtype=np.int8)

        for slot, patch_id in enumerate(patch_ids):
            patch = self.game.patches[patch_id]
            market[slot] = patch_id
            features[slot] = (patch.cost, patch.time, patch.income, patch.area)
            shape = orient(patch.shape, 0)
            for row_index, row in enumerate(shape[:5]):
                for column_index, cell in enumerate(row[:5]):
                    shapes[slot, row_index, column_index] = int(cell == "#")

        return market, features, shapes

    def _observation(self) -> dict[str, np.ndarray]:
        state = self.game._require_state()
        active_player = state.active_player
        player_order = (active_player, 1 - active_player)
        players = [state.players[index] for index in player_order]
        market, features, shapes = self._market_observation(state)
        phase = {"normal": 0, "special_placement": 1, "terminal": 2}[state.phase.value]

        return {
            "boards": np.stack([player.board for player in players]).astype(
                np.int8,
                copy=True,
            ),
            "buttons": np.asarray(
                [player.buttons for player in players], dtype=np.int16
            ),
            "positions": np.asarray([player.time for player in players], dtype=np.int8),
            "income": np.asarray([player.income for player in players], dtype=np.int16),
            "current_player": np.int64(0),
            "market": market,
            "patch_features": features,
            "market_shapes": shapes,
            "special_patches": np.asarray(
                [not remaining for remaining in state.special_remaining],
                dtype=np.int8,
            ),
            "bonus_owner": np.int64(self._relative_bonus_owner(active_player)),
            "phase": np.int64(phase),
        }

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        state = self.game._require_state()
        lines = [f"phase={state.phase.value} active_player={state.active_player}"]
        for index, player in enumerate(state.players):
            lines.append(
                f"Player {index}: buttons={player.buttons} time={player.time} "
                f"income={player.income}"
            )
            lines.extend(
                "".join("#" if cell else "." for cell in row) for row in player.board
            )
        return "\n".join(lines)
