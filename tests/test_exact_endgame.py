import numpy as np
import pytest

from patchwork.actions import ADVANCE_ACTION, BuyPatchAction, decode_action
from patchwork.agents import SolveLimitExceeded, solve_endgame
from patchwork.game import PatchworkGame
from patchwork.state import Patch


def _late_game() -> PatchworkGame:
    patches = tuple(Patch(id=index, cost=0, time=1, income=0, shape=("#",)) for index in range(3))
    game = PatchworkGame(patches=patches)
    state = game.reset()
    for player in state.players:
        player.board[:] = 1
        player.board[0, 0] = 0
    state.players[0].time = 52
    state.players[1].time = 53
    state.players[0].buttons = 0
    state.players[1].buttons = 1
    state.finish_order = [1]
    return game


def test_exact_solver_finds_winning_patch_and_preserves_input() -> None:
    game = _late_game()
    original = game._require_state().clone()

    result = solve_endgame(game, max_states=100)

    assert isinstance(decode_action(result.action), BuyPatchAction)
    assert result.winner == 0
    assert result.score_difference == 8  # One cell plus the first 7x7 bonus.
    assert result.states > 0
    np.testing.assert_array_equal(game._require_state().players[0].board, original.players[0].board)
    assert game._require_state().players[0].time == 52


def test_exact_solver_finds_forced_advance() -> None:
    game = _late_game()
    game._require_state().players[0].board[:] = 1

    result = solve_endgame(game, max_states=100)

    assert result.action == ADVANCE_ACTION
    assert result.winner == 0


def test_exact_solver_never_returns_partial_guess() -> None:
    game = _late_game()

    with pytest.raises(SolveLimitExceeded):
        solve_endgame(game, max_states=1)


def test_exact_solver_respects_finish_order_tiebreak() -> None:
    game = _late_game()
    state = game._require_state()
    state.players[0].time = 53
    state.players[0].buttons = 1
    state.phase = type(state.phase).TERMINAL

    result = solve_endgame(game)

    assert result.action is None
    assert result.winner == 1
    assert result.score_difference == 0
