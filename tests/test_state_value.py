import numpy as np

from patchwork.agents import (
    FEATURE_NAMES,
    StateValueConfig,
    evaluate_state,
    exact_baseline,
    feature_vector,
)
from patchwork.agents._value_geometry import (
    board_mask,
    empty_components,
    fit_statistics,
    placement_masks,
    popcount,
)
from patchwork.agents.mcts_agent import MCTSAgent, MCTSConfig
from patchwork.game import PatchworkGame
from patchwork.rules import INCOME_SPACES, score, unique_orientations


def test_bitboard_fit_counts_match_engine_for_unique_orientations():
    game = PatchworkGame()
    state = game.reset(seed=17, shuffle_patches=True)
    board = state.players[0].board
    board[0, 0] = 1
    occupied = board_mask(board)
    patch = game.patches[state.market[0]]

    expected = 0
    for shape in unique_orientations(patch.shape):
        height, width = len(shape), len(shape[0])
        for y in range(9 - height + 1):
            for x in range(9 - width + 1):
                from patchwork.rules import fits

                expected += int(fits(board, shape, x, y))
    actual, coverable = fit_statistics(occupied, patch.shape)

    assert actual == expected
    assert coverable & occupied == 0
    assert all(not occupied & mask for mask in placement_masks(patch.shape) if not occupied & mask)


def test_empty_component_cache_reports_simple_geometry():
    board = np.ones((9, 9), dtype=np.int8)
    board[0, 0] = 0
    board[8, 8] = 0
    components, small_penalty, singletons, largest = empty_components(board_mask(board))

    assert (components, small_penalty, singletons, largest) == (2, 6, 2, 1)
    assert popcount(board_mask(board)) == 79


def test_exact_baseline_includes_only_income_markers_still_ahead():
    game = PatchworkGame()
    state = game.reset()
    participant = state.players[0]
    participant.buttons = 10
    participant.income = 3
    participant.time = 12

    expected = score(state, 0) + 3 * sum(marker > 12 for marker in INCOME_SPACES)
    assert exact_baseline(game, 0) == expected


def test_value_is_perspective_antisymmetric_and_read_only():
    game = PatchworkGame()
    game.reset(seed=23, shuffle_patches=True)
    before = game._require_state().clone()
    estimate0 = evaluate_state(game, 0, explain=True)
    estimate1 = evaluate_state(game, 1)

    assert estimate0.predicted_margin == -estimate1.predicted_margin
    assert estimate0.bounded_value == -estimate1.bounded_value
    assert tuple(estimate0.contributions) == FEATURE_NAMES
    assert len(feature_vector(game, 0)) == len(FEATURE_NAMES)
    np.testing.assert_array_equal(game._require_state().players[0].board, before.players[0].board)
    assert game._require_state().market == before.market


def test_terminal_value_uses_exact_margin_and_zero_residual():
    game = PatchworkGame()
    state = game.reset()
    state.phase = type(state.phase).TERMINAL
    state.players[0].buttons = 20
    state.players[1].buttons = 10
    estimate = evaluate_state(game, 0)

    assert estimate.residuals == (0.0, 0.0)
    assert estimate.predicted_margin == estimate.baselines[0] - estimate.baselines[1]
    assert estimate.bounded_value == 1.0


def test_terminal_tie_uses_finish_order_for_bounded_value():
    game = PatchworkGame()
    state = game.reset()
    state.phase = type(state.phase).TERMINAL
    state.finish_order[:] = [1, 0]
    state.players[0].buttons = state.players[1].buttons

    assert evaluate_state(game, 0).bounded_value == -1.0
    assert evaluate_state(game, 1).bounded_value == 1.0


def test_state_value_mcts_mode_returns_legal_action():
    game = PatchworkGame()
    game.reset(seed=31, shuffle_patches=True)
    agent = MCTSAgent(
        MCTSConfig(
            simulations=2,
            beam_width=1,
            rollout_depth=1,
            max_move_seconds=2.0,
            seed=5,
            value_model="state_value",
        )
    )

    action = agent.select_action(game)

    assert action in game.legal_actions()


def test_state_value_mcts_ranks_special_successors():
    game = PatchworkGame()
    state = game.reset()
    state.phase = type(state.phase).SPECIAL_PLACEMENT
    state.pending_special = 1
    agent = MCTSAgent(
        MCTSConfig(simulations=1, max_move_seconds=2.0, value_model="state_value")
    )

    action = agent.select_action(game)

    assert action in game.legal_actions()
    assert agent.last_explanation["value_model"] == "state_value"
    assert agent.last_explanation["special_value_complete"] is True


def test_value_config_rejects_wrong_schema():
    try:
        StateValueConfig(weights=(1.0,))
    except ValueError as error:
        assert "weights" in str(error)
    else:  # pragma: no cover - assertion makes the failure explicit
        raise AssertionError("short value schema must be rejected")
