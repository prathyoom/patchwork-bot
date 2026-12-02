"""Lossless actor-relative states and fixed-shape model inputs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from patchwork.actions import ACTION_COUNT
from patchwork.game import PatchworkGame
from patchwork.state import GamePhase, GameState, Patch, PlayerState

from . import SCHEMA_VERSION
from .fast_geometry import legal_actions


BOARD_SIZE = 9
PATCH_SHAPE_SIDE = 5
PATCH_FEATURES = 4 + PATCH_SHAPE_SIDE * PATCH_SHAPE_SIDE


def _patch_payload(patch: Patch) -> dict[str, Any]:
    return {
        "id": int(patch.id),
        "cost": int(patch.cost),
        "time": int(patch.time),
        "income": int(patch.income),
        "shape": list(patch.shape),
        "name": patch.name,
    }


def _catalogue_hash(patches: Sequence[Patch]) -> str:
    payload = [_patch_payload(patch) for patch in patches]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _scalar_features(state: GameState, actor: int, patch_count: int) -> np.ndarray:
    me, other = state.players[actor], state.players[1 - actor]
    phase = (state.phase is GamePhase.NORMAL, state.phase is GamePhase.SPECIAL_PLACEMENT,
             state.phase is GamePhase.TERMINAL)
    bonus = (state.bonus_owner == actor, state.bonus_owner == 1 - actor,
             state.bonus_owner is None)
    last_mover = (state.last_mover == actor, state.last_mover == 1 - actor)
    finish = list(state.finish_order[:2])
    finish_features = []
    for rank in range(2):
        player = finish[rank] if rank < len(finish) else None
        finish_features.extend((float(player == actor), float(player == 1 - actor),
                                float(player is None)))
    values = [
        me.buttons / 100.0, me.income / 10.0, me.time / 53.0,
        other.buttons / 100.0, other.income / 10.0, other.time / 53.0,
        state.neutral_index / max(1, patch_count), len(state.market) / max(1, patch_count),
        state.pending_special / 5.0,
        *[float(value) for value in state.special_remaining],
        *[float(value) for value in phase],
        *[float(value) for value in bonus],
        *[float(value) for value in last_mover],
        *finish_features,
        state.turn_count / 100.0,
    ]
    return np.asarray(values, dtype=np.float32)


def _catalogue_features(patches: Sequence[Patch]) -> np.ndarray:
    result = np.zeros((len(patches), PATCH_FEATURES), dtype=np.float32)
    for index, patch in enumerate(patches):
        height, width = len(patch.shape), len(patch.shape[0])
        if height > PATCH_SHAPE_SIDE or width > PATCH_SHAPE_SIDE:
            raise ValueError("catalogue patch shape exceeds 5x5 model feature limit")
        result[index, :4] = (
            patch.cost / 20.0, patch.time / 10.0, patch.income / 5.0,
            patch.area / 25.0,
        )
        for y, row in enumerate(patch.shape):
            for x, cell in enumerate(row):
                result[index, 4 + y * PATCH_SHAPE_SIDE + x] = float(cell == "#")
    return result


def _exact_payload(game: PatchworkGame) -> dict[str, Any]:
    state = game._require_state()
    return {
        "players": [
            {
                "board": player.board.astype(np.uint8, copy=False).reshape(-1).tolist(),
                "buttons": int(player.buttons),
                "income": int(player.income),
                "time": int(player.time),
            }
            for player in state.players
        ],
        "market": [int(value) for value in state.market],
        "neutral_index": int(state.neutral_index),
        "active_player": int(state.active_player),
        "last_mover": int(state.last_mover),
        "phase": state.phase.value,
        "special_remaining": [bool(value) for value in state.special_remaining],
        "pending_special": int(state.pending_special),
        "bonus_owner": state.bonus_owner,
        "turn_count": int(state.turn_count),
        "finish_order": [int(value) for value in state.finish_order],
    }


@dataclass(frozen=True)
class EncodedState:
    """Canonical model tensors plus a lossless engine-state representation."""

    boards: np.ndarray
    scalars: np.ndarray
    market_ids: np.ndarray
    market_features: np.ndarray
    action_mask: np.ndarray
    exact_state: dict[str, Any]
    catalogue: tuple[dict[str, Any], ...]
    catalogue_sha256: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "exact_state": self.exact_state,
            "catalogue": list(self.catalogue),
            "catalogue_sha256": self.catalogue_sha256,
            "legal_actions": np.flatnonzero(self.action_mask).astype(int).tolist(),
        }


def encode_game(
    game: PatchworkGame,
    *,
    actions: Sequence[int] | None = None,
) -> EncodedState:
    """Encode the complete state from the active player's point of view."""

    state = game._require_state()
    if len(state.players) != 2:
        raise ValueError("AlphaZero encoding expects exactly two players")
    actor = state.active_player
    boards = np.stack(
        (state.players[actor].board, state.players[1 - actor].board)
    ).astype(np.uint8, copy=True)
    market_ids = np.zeros((len(game.patches) + 1,), dtype=np.int16)
    catalogue_features = _catalogue_features(game.patches)
    market_features = np.zeros(
        (len(game.patches) + 1, PATCH_FEATURES), dtype=np.float32
    )
    for index, patch_index in enumerate(state.market):
        market_ids[index] = patch_index + 1  # zero is reserved for padding
        market_features[index] = catalogue_features[patch_index]
    legal = list(actions) if actions is not None else legal_actions(game)
    if any(not 0 <= int(action) < ACTION_COUNT for action in legal):
        raise ValueError("legal action ID falls outside the fixed action space")
    action_mask = np.zeros((ACTION_COUNT,), dtype=np.bool_)
    action_mask[np.asarray(legal, dtype=np.int64)] = True
    catalogue = tuple(_patch_payload(patch) for patch in game.patches)
    return EncodedState(
        boards=boards,
        scalars=_scalar_features(state, actor, len(game.patches)),
        market_ids=market_ids,
        market_features=market_features,
        action_mask=action_mask,
        exact_state=_exact_payload(game),
        catalogue=catalogue,
        catalogue_sha256=_catalogue_hash(game.patches),
    )


def restore_game(payload: dict[str, Any]) -> PatchworkGame:
    """Rebuild an authoritative engine instance from a replay payload."""

    if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError("unsupported encoded-state schema version")
    catalog_payload = payload.get("catalogue")
    if not isinstance(catalog_payload, list):
        raise ValueError("replay state is missing its patch catalogue")
    patches = tuple(
        Patch(
            id=int(item["id"]), cost=int(item["cost"]), time=int(item["time"]),
            income=int(item["income"]), shape=tuple(item["shape"]),
            name=str(item.get("name", "")),
        )
        for item in catalog_payload
    )
    if _catalogue_hash(patches) != payload.get("catalogue_sha256"):
        raise ValueError("replay patch catalogue hash does not match its contents")
    data = payload["exact_state"]
    players = []
    for item in data["players"]:
        board = np.asarray(item["board"], dtype=np.int8)
        if board.size != BOARD_SIZE * BOARD_SIZE or np.any((board != 0) & (board != 1)):
            raise ValueError("replay board must contain exactly 81 binary cells")
        players.append(
            PlayerState(
                board=board.reshape((BOARD_SIZE, BOARD_SIZE)).copy(),
                buttons=int(item["buttons"]), income=int(item["income"]),
                time=int(item["time"]),
            )
        )
    game = PatchworkGame(patches=patches)
    game.state = GameState(
        players=players,
        market=[int(value) for value in data["market"]],
        neutral_index=int(data["neutral_index"]),
        active_player=int(data["active_player"]),
        last_mover=int(data["last_mover"]),
        phase=GamePhase(data["phase"]),
        special_remaining=[bool(value) for value in data["special_remaining"]],
        pending_special=int(data["pending_special"]),
        bonus_owner=None if data["bonus_owner"] is None else int(data["bonus_owner"]),
        turn_count=int(data["turn_count"]),
        finish_order=[int(value) for value in data["finish_order"]],
    )
    expected = payload.get("legal_actions")
    if expected is not None and legal_actions(game) != [int(value) for value in expected]:
        raise ValueError("replayed legal-action mask differs from the saved mask")
    return game
