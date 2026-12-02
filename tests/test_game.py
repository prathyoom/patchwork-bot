import numpy as np
import pytest

from patchwork import AdvanceAction, BuyPatchAction, PATCHES, PatchworkGame
from patchwork.rules import (
    advance_time,
    fits,
    has_seven_by_seven,
    market_choices,
    unique_orientations,
)


def test_game_reset_and_clone_are_independent():
    game = PatchworkGame()
    state = game.reset(seed=5, shuffle_patches=True)
    clone = game.clone()
    clone.state.players[0].board[0, 0] = 1
    assert state.players[0].board[0, 0] == 0


def test_advance_moves_a_player_in_front_of_opponent():
    game = PatchworkGame()
    state = game.reset()
    transition = game.step(AdvanceAction())
    assert state.players[0].time == 1
    assert state.players[1].time == 0
    assert transition.reward == 0
    assert state.active_player == 1


def test_advance_awards_one_button_per_space_moved():
    game = PatchworkGame()
    state = game.reset()
    state.players[1].time = 3
    before = state.players[0].buttons

    game.step(AdvanceAction())

    assert state.players[0].time == 4
    assert state.players[0].buttons == before + 4


def test_advance_adds_income_when_crossing_an_income_marker():
    game = PatchworkGame()
    state = game.reset()
    state.players[0].time = 4
    state.players[0].income = 2
    state.players[1].time = 5
    before = state.players[0].buttons

    game.step(AdvanceAction())

    # Two actual spaces plus two buttons of patch income at space 5.
    assert state.players[0].time == 6
    assert state.players[0].buttons == before + 4


def test_patch_time_movement_does_not_award_advance_buttons():
    game = PatchworkGame()
    state = game.reset()
    before = state.players[0].buttons

    advance_time(state, 0, 4)

    assert state.players[0].time == 4
    assert state.players[0].buttons == before


def test_initial_neutral_token_skips_smallest_patch():
    game = PatchworkGame()
    state = game.reset()

    assert min(game.patches, key=lambda patch: patch.area).id not in market_choices(
        state
    )


def test_bundled_catalogue_matches_documented_source_values():
    assert len(PATCHES) == 33
    assert PATCHES[0].id == 21
    assert PATCHES[0].cost == 2
    assert PATCHES[0].time == 1
    assert PATCHES[0].income == 0
    assert PATCHES[0].shape == ("##",)
    assert PATCHES[-1].id == 81
    assert PATCHES[-1].shape == (".##.", "####", ".##.")


def test_tied_final_score_uses_finish_order():
    game = PatchworkGame()
    state = game.reset()
    state.players[0].time = 52
    state.players[1].time = 53
    state.players[0].buttons = 0
    state.players[1].buttons = 1
    state.finish_order.append(1)

    transition = game.step(AdvanceAction())

    assert transition.terminated
    assert transition.info["scores"][0] == transition.info["scores"][1]
    assert transition.info["winner"] == 1


def test_orientation_and_placement_helpers():
    shape = ("##.", ".##")
    assert len(unique_orientations(shape)) >= 2
    board = np.zeros((9, 9), dtype=np.int8)
    assert fits(board, shape, 0, 0)
    assert not fits(board, shape, 8, 8)


def test_illegal_action_does_not_mutate_state():
    game = PatchworkGame()
    game.reset()
    before = game.state.clone()
    with pytest.raises(ValueError):
        game.step(BuyPatchAction(0, 0, 8, 8))
    np.testing.assert_array_equal(game.state.players[0].board, before.players[0].board)
    assert game.state.players[0].buttons == before.players[0].buttons


def test_special_placement_is_a_pending_phase():
    game = PatchworkGame()
    state = game.reset()
    state.players[1].time = 19
    game.step(AdvanceAction())
    assert state.pending_special == 1
    assert state.phase.value == "special_placement"
    game.step(game.legal_actions()[0])
    assert state.pending_special == 0
    assert int(state.players[0].board.sum()) == 1


def test_seven_by_seven_detection():
    board = np.ones((9, 9), dtype=np.int8)
    assert has_seven_by_seven(board)
