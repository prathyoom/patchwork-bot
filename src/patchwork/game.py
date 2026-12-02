"""Deterministic Patchwork state machine, independent of Gymnasium."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from .actions import (
    ACTION_COUNT,
    ADVANCE_ACTION,
    Action,
    AdvanceAction,
    BuyPatchAction,
    PlaceSpecialPatchAction,
    decode_action,
    encode_action,
)
from .catalog import PATCHES
from .rules import (
    BOARD_SIZE,
    advance_time,
    choose_next_player,
    fits,
    market_choices,
    place,
    record_finish,
    score,
    scores,
    update_bonus,
)
from .state import GamePhase, GameState, Patch, PlayerState


@dataclass(frozen=True)
class Transition:
    """Result of one valid game action."""

    reward: float
    terminated: bool
    info: dict[str, Any]


class PatchworkGame:
    """Rules engine for a two-player game.

    The engine uses absolute player IDs. Consumers that need an acting-player
    view can reorder the state at their observation boundary.
    """

    def __init__(self, *, patches: tuple[Patch, ...] = PATCHES):
        if len(patches) < 3:
            raise ValueError("Patchwork requires at least three patches")
        self.patches = tuple(patches)
        self.state: GameState | None = None
        self.rng: np.random.Generator | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        shuffle_patches: bool = False,
    ) -> GameState:
        self.rng = np.random.default_rng(seed)
        market = list(range(len(self.patches)))
        if shuffle_patches:
            self.rng.shuffle(market)
        smallest_position = min(
            range(len(market)), key=lambda position: self.patches[market[position]].area
        )
        self.state = GameState(
            players=[PlayerState(), PlayerState()],
            market=market,
            # The neutral pawn starts between the smallest patch and the next
            # patch, so the first three choices begin immediately after it.
            neutral_index=(smallest_position + 1) % len(market),
        )
        return self.state

    def _require_state(self) -> GameState:
        if self.state is None:
            raise RuntimeError("reset() must be called before using the game")
        return self.state

    def legal_actions(self) -> list[int]:
        state = self._require_state()
        if state.terminated:
            return []
        if state.phase is GamePhase.SPECIAL_PLACEMENT:
            board = state.players[state.active_player].board
            return [
                encode_action(PlaceSpecialPatchAction(x, y))
                for y in range(BOARD_SIZE)
                for x in range(BOARD_SIZE)
                if board[y, x] == 0
            ]

        actions = [ADVANCE_ACTION]
        player = state.players[state.active_player]
        for offset, patch_id in enumerate(market_choices(state)):
            patch = self.patches[patch_id]
            if player.buttons < patch.cost:
                continue
            for orientation in range(8):
                shape = self._orientation(patch, orientation)
                height, width = len(shape), len(shape[0])
                for y in range(BOARD_SIZE - height + 1):
                    for x in range(BOARD_SIZE - width + 1):
                        if fits(player.board, shape, x, y):
                            actions.append(
                                encode_action(BuyPatchAction(offset, orientation, x, y))
                            )
        return actions

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(ACTION_COUNT, dtype=np.int8)
        for action in self.legal_actions():
            mask[action] = 1
        return mask

    def step(self, action: int | Action) -> Transition:
        return self._step(action, validate=True)

    def step_known_legal(self, action: int | Action) -> Transition:
        """Apply an action already returned by ``legal_actions``.

        Search can avoid regenerating the complete legal-action list between
        generation and transition. Normal callers should use ``step``, which
        keeps the public legality check enabled.
        """

        return self._step(action, validate=False)

    def _step(self, action: int | Action, *, validate: bool) -> Transition:
        state = self._require_state()
        if state.terminated:
            raise RuntimeError("episode has terminated; call reset()")
        encoded = int(action) if isinstance(action, Integral) else encode_action(action)
        if validate and encoded not in self.legal_actions():
            raise ValueError(f"illegal action {encoded} in phase {state.phase.value}")
        action_obj = decode_action(encoded)
        actor = state.active_player
        if isinstance(action_obj, AdvanceAction):
            self._advance(actor)
        elif isinstance(action_obj, BuyPatchAction):
            self._buy(actor, action_obj)
        elif isinstance(action_obj, PlaceSpecialPatchAction):
            self._place_special(actor, action_obj)
        else:  # pragma: no cover - decode_action is exhaustive
            raise TypeError(type(action_obj))
        state.turn_count += 1
        if state.phase is GamePhase.NORMAL:
            if all(player.time >= 53 for player in state.players):
                state.phase = GamePhase.TERMINAL
            else:
                state.last_mover = actor
                choose_next_player(state)
        terminated = state.terminated
        final_scores = scores(state) if terminated else None
        # Reward is from the perspective of the player who initiated this
        # transition, including the final special-placement sub-action.
        reward = (
            float(score(state, actor) - score(state, 1 - actor)) if terminated else 0.0
        )
        info: dict[str, Any] = {"actor": actor, "scores": final_scores}
        if terminated:
            first_player_score, second_player_score = final_scores
            if first_player_score > second_player_score:
                info["winner"] = 0
            elif second_player_score > first_player_score:
                info["winner"] = 1
            else:
                info["winner"] = state.finish_order[0] if state.finish_order else None
        return Transition(reward, terminated, info)

    def _orientation(self, patch: Patch, orientation: int) -> tuple[str, ...]:
        from .rules import orient

        return orient(patch.shape, orientation)

    def _advance(self, player: int) -> None:
        state = self._require_state()
        other_time = state.players[1 - player].time
        destination = other_time + 1
        reached = advance_time(state, player, destination, grant_advance_buttons=True)
        record_finish(state, player)
        empty_cells = int((state.players[player].board == 0).sum())
        state.pending_special += min(len(reached), empty_cells)
        if state.pending_special:
            state.phase = GamePhase.SPECIAL_PLACEMENT

    def _buy(self, player: int, action: BuyPatchAction) -> None:
        state = self._require_state()
        choices = market_choices(state)
        patch_id = choices[action.market_offset]
        patch = self.patches[patch_id]
        participant = state.players[player]
        shape = self._orientation(patch, action.orientation)
        if participant.buttons < patch.cost or not fits(
            participant.board,
            shape,
            action.x,
            action.y,
        ):
            raise ValueError("patch is unaffordable or does not fit")
        place(participant.board, shape, action.x, action.y)
        participant.buttons -= patch.cost
        participant.income += patch.income
        selected = (state.neutral_index + action.market_offset) % len(state.market)
        state.market.pop(selected)
        state.neutral_index = selected % len(state.market) if state.market else 0
        reached = advance_time(state, player, participant.time + patch.time)
        record_finish(state, player)
        empty_cells = int((participant.board == 0).sum())
        state.pending_special += min(len(reached), empty_cells)
        update_bonus(state, player)
        if state.pending_special:
            state.phase = GamePhase.SPECIAL_PLACEMENT

    def _place_special(self, player: int, action: PlaceSpecialPatchAction) -> None:
        state = self._require_state()
        board = state.players[player].board
        if board[action.y, action.x]:
            raise ValueError("special patch must be placed on an empty cell")
        board[action.y, action.x] = 1
        state.pending_special -= 1
        update_bonus(state, player)
        if state.pending_special == 0:
            state.phase = GamePhase.NORMAL

    def scores(self) -> tuple[int, int]:
        return scores(self._require_state())

    def clone(self) -> PatchworkGame:
        other = PatchworkGame(patches=self.patches)
        if self.state is not None:
            other.state = self.state.clone()
        return other
