"""Exhaustive minimax for small Patchwork endgames.

This is a proof-producing reference solver, not a full-game search engine.
It returns a move only after every reachable continuation has been evaluated.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from ..game import PatchworkGame


class SolveLimitExceeded(RuntimeError):
    """The position was not solved within the requested resource limits."""


@dataclass(frozen=True)
class ExactResult:
    action: int | None
    winner: int | None
    score_difference: int
    states: int
    cache_hits: int


def _state_key(game: PatchworkGame) -> tuple[object, ...]:
    state = game._require_state()
    return (
        tuple((player.board.tobytes(), player.buttons, player.income, player.time)
              for player in state.players),
        tuple(state.market),
        state.neutral_index,
        state.active_player,
        state.last_mover,
        state.phase,
        tuple(state.special_remaining),
        state.pending_special,
        state.bonus_owner,
        tuple(state.finish_order),
    )


def _terminal_utility(game: PatchworkGame, perspective: int) -> tuple[int, int]:
    state = game._require_state()
    scores = game.scores()
    difference = scores[perspective] - scores[1 - perspective]
    if difference:
        winner = perspective if difference > 0 else 1 - perspective
    else:
        winner = state.finish_order[0] if state.finish_order else None
    outcome = 0 if winner is None else 1 if winner == perspective else -1
    return outcome, difference


def solve_endgame(
    game: PatchworkGame,
    *,
    max_states: int = 10_000,
    max_seconds: float | None = None,
) -> ExactResult:
    """Return the optimal action for the current player, or raise on limits.

    Winning takes priority over score margin; margin breaks ties among equally
    winning (or losing) lines. An incomplete search never returns a guess.
    """

    if max_states <= 0 or max_seconds is not None and max_seconds <= 0:
        raise ValueError("resource limits must be positive")
    root = game._require_state()
    perspective = root.active_player
    deadline = None if max_seconds is None else perf_counter() + max_seconds
    cache: dict[tuple[object, ...], tuple[int, int]] = {}
    hits = 0

    def value(position: PatchworkGame) -> tuple[int, int]:
        nonlocal hits
        if deadline is not None and perf_counter() >= deadline:
            raise SolveLimitExceeded("time limit reached before proof completed")
        key = _state_key(position)
        if key in cache:
            hits += 1
            return cache[key]
        if len(cache) >= max_states:
            raise SolveLimitExceeded("state limit reached before proof completed")
        state = position._require_state()
        if state.terminated:
            result = _terminal_utility(position, perspective)
        else:
            actions = position.legal_actions()
            if not actions:
                raise RuntimeError("nonterminal position has no legal actions")
            values = []
            for action in actions:
                child = position.clone()
                child.step(action)
                values.append(value(child))
            result = max(values) if state.active_player == perspective else min(values)
        cache[key] = result
        return result

    if root.terminated:
        outcome, margin = value(game)
        action = None
    else:
        best: tuple[int, int] | None = None
        action = None
        for candidate in game.legal_actions():
            child = game.clone()
            child.step(candidate)
            current = value(child)
            if best is None or current > best:
                best, action = current, candidate
        assert best is not None
        outcome, margin = best
    winner = None if outcome == 0 else perspective if outcome > 0 else 1 - perspective
    return ExactResult(action, winner, margin, len(cache), hits)


__all__ = ["ExactResult", "SolveLimitExceeded", "solve_endgame"]
