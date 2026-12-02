"""Convert engine state and transitions into browser-safe JSON structures."""

from __future__ import annotations

from typing import Any

from ..actions import (
    AdvanceAction,
    BuyPatchAction,
    PlaceSpecialPatchAction,
    decode_action,
)
from ..game import PatchworkGame
from ..rules import (
    INCOME_SPACES,
    SPECIAL_PATCH_SPACES,
    TIME_TRACK_END,
    market_choices,
    score,
    scores,
)
from ..state import GamePhase, GameState


def _player(
    game: PatchworkGame,
    state: GameState,
    player_id: int,
    human_player: int,
) -> dict[str, Any]:
    participant = state.players[player_id]
    return {
        "id": player_id,
        "role": "human" if player_id == human_player else "ai",
        "board": participant.board.astype(int).tolist(),
        "buttons": participant.buttons,
        "income": participant.income,
        "time": participant.time,
        "scorePreview": score(state, player_id),
    }


def _patch(game: PatchworkGame, patch_id: int, slot: int) -> dict[str, Any]:
    patch = game.patches[patch_id]
    return {
        "slot": slot,
        "patchId": patch.id,
        "name": patch.name or f"patch-{patch.id}",
        "cost": patch.cost,
        "time": patch.time,
        "income": patch.income,
        "area": patch.area,
        "canonicalShape": list(patch.shape),
        "orientations": list(range(8)),
    }


def _ordered_market(state: GameState) -> list[int]:
    """Return every remaining patch in clockwise order from the neutral pawn."""
    if not state.market:
        return []
    return [
        state.market[(state.neutral_index + offset) % len(state.market)]
        for offset in range(len(state.market))
    ]


def _advance_preview(state: GameState) -> dict[str, Any]:
    active_player = state.active_player
    current_time = state.players[active_player].time
    destination_time = min(
        TIME_TRACK_END,
        state.players[1 - active_player].time + 1,
    )
    crossed_income = [
        marker for marker in INCOME_SPACES if current_time < marker <= destination_time
    ]
    crossed_special = [
        index
        for index, marker in enumerate(SPECIAL_PATCH_SPACES)
        if state.special_remaining[index] and current_time < marker <= destination_time
    ]

    return {
        "fromTime": current_time,
        "toTime": destination_time,
        "steps": max(0, destination_time - current_time),
        "crossedIncome": crossed_income,
        "crossedSpecial": crossed_special,
    }


def legal_actions(game: PatchworkGame) -> dict[str, Any]:
    """Return structured legal actions for UI controls."""
    buy_actions: dict[str, dict[str, Any]] = {}
    special_patch_actions: list[dict[str, int]] = []
    can_advance = False

    for encoded_action in game.legal_actions():
        action = decode_action(encoded_action)
        if isinstance(action, AdvanceAction):
            can_advance = True
        elif isinstance(action, BuyPatchAction):
            market_offset = str(action.market_offset)
            orientation = str(action.orientation)
            market_actions = buy_actions.setdefault(
                market_offset,
                {"marketOffset": action.market_offset, "orientations": {}},
            )
            market_actions["orientations"].setdefault(orientation, []).append(
                {"x": action.x, "y": action.y}
            )
        elif isinstance(action, PlaceSpecialPatchAction):
            special_patch_actions.append({"x": action.x, "y": action.y})

    state = game._require_state()
    advance_preview = None
    if can_advance and state.phase is GamePhase.NORMAL:
        advance_preview = _advance_preview(state)

    return {
        "advance": can_advance,
        "advancePreview": advance_preview,
        "buy": list(buy_actions.values()),
        "placeSpecial": special_patch_actions,
    }


def _score_breakdown(state: GameState, player_id: int) -> dict[str, int]:
    participant = state.players[player_id]
    empty_penalty = -2 * int(81 - participant.board.sum())
    bonus = 7 if state.bonus_owner == player_id else 0

    return {
        "buttons": participant.buttons,
        "emptyPenalty": empty_penalty,
        "bonus": bonus,
        "total": participant.buttons + empty_penalty + bonus,
    }


def _winner(state: GameState, terminal_scores: tuple[int, int] | None) -> int | None:
    if terminal_scores is None:
        return None
    if terminal_scores[0] > terminal_scores[1]:
        return 0
    if terminal_scores[1] > terminal_scores[0]:
        return 1
    if state.finish_order:
        return state.finish_order[0]
    return None


def serialize_state(
    game: PatchworkGame,
    game_id: str,
    human_player: int,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    state = game._require_state()
    choices = market_choices(state)
    ordered_market = _ordered_market(state)
    terminal_scores = scores(state) if state.terminated else None

    return {
        "gameId": game_id,
        "phase": state.phase.value,
        "activePlayer": state.active_player,
        "humanPlayer": human_player,
        "turnCount": state.turn_count,
        "players": [
            _player(game, state, player_id, human_player) for player_id in range(2)
        ],
        "market": [
            _patch(game, patch_id, slot) for slot, patch_id in enumerate(choices, 1)
        ],
        "upcomingPatches": [
            _patch(game, patch_id, position)
            for position, patch_id in enumerate(ordered_market[3:], 4)
        ],
        "remainingPatchCount": len(state.market),
        "specialPatches": [
            {"index": index, "claimed": not remaining}
            for index, remaining in enumerate(state.special_remaining)
        ],
        "bonusOwner": state.bonus_owner,
        "finishOrder": list(state.finish_order),
        "legalActions": legal_actions(game),
        "events": events or [],
        "terminal": state.terminated,
        "scores": list(terminal_scores) if terminal_scores is not None else None,
        "scoreBreakdown": [
            _score_breakdown(state, player_id) for player_id in range(2)
        ],
        "winner": _winner(state, terminal_scores),
    }


def _request_field(request: Any, field_name: str) -> Any:
    if hasattr(request, field_name):
        return getattr(request, field_name)
    return request[field_name]


def action_to_engine(request: Any):
    action_type = _request_field(request, "type")
    if action_type == "advance":
        return AdvanceAction()
    if action_type == "buy_patch":
        return BuyPatchAction(
            _request_field(request, "marketOffset"),
            _request_field(request, "orientation"),
            _request_field(request, "x"),
            _request_field(request, "y"),
        )
    return PlaceSpecialPatchAction(
        _request_field(request, "x"),
        _request_field(request, "y"),
    )


def _advance_event(
    game: PatchworkGame,
    before: GameState,
    actor: int,
) -> dict[str, Any]:
    after_player = game._require_state().players[actor]
    previous_player = before.players[actor]
    button_delta = after_player.buttons - previous_player.buttons

    return {
        "type": "advance",
        "message": f"Player {actor + 1} advanced to time {after_player.time} (+{button_delta} buttons).",
        "fromTime": previous_player.time,
        "toTime": after_player.time,
        "buttonDelta": button_delta,
    }


def _buy_patch_event(
    game: PatchworkGame,
    before: GameState,
    action: BuyPatchAction,
    actor: int,
) -> dict[str, Any]:
    choices = market_choices(before)
    patch = game.patches[choices[action.market_offset]]

    return {
        "type": "buy_patch",
        "patchId": patch.id,
        "marketOffset": action.market_offset,
        "orientation": action.orientation,
        "x": action.x,
        "y": action.y,
        "message": (
            f"Player {actor + 1} bought {patch.name or f'patch-{patch.id}'} "
            f"at ({action.x + 1}, {action.y + 1})."
        ),
    }


def _special_patch_event(action: PlaceSpecialPatchAction, actor: int) -> dict[str, Any]:
    return {
        "type": "place_special",
        "x": action.x,
        "y": action.y,
        "message": (
            f"Player {actor + 1} placed a special patch at ({action.x + 1}, {action.y + 1})."
        ),
    }


def transition_event(
    game: PatchworkGame,
    before: GameState,
    action: int,
    actor: int,
    source: str,
) -> dict[str, Any]:
    decoded_action = decode_action(action)
    event: dict[str, Any] = {"actor": actor, "source": source, "action": action}

    if isinstance(decoded_action, AdvanceAction):
        event.update(_advance_event(game, before, actor))
    elif isinstance(decoded_action, BuyPatchAction):
        event.update(_buy_patch_event(game, before, decoded_action, actor))
    else:
        event.update(_special_patch_event(decoded_action, actor))

    return event
