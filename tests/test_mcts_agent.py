import math

import numpy as np
import pytest

from patchwork.actions import ADVANCE_ACTION, decode_action
from patchwork.agents import MCTSAgent, MCTSConfig
from patchwork.game import PatchworkGame


def test_mcts_returns_legal_action_and_records_search() -> None:
    game = PatchworkGame()
    game.reset(seed=7, shuffle_patches=True)
    agent = MCTSAgent(MCTSConfig(simulations=3, beam_width=1, rollout_depth=1, max_move_seconds=2.0, seed=9))

    action = agent.select_action(game)

    assert action in game.legal_actions()
    assert agent.last_explanation is not None
    assert 1 <= agent.last_explanation["simulations"] <= 3


def test_mcts_is_reproducible_for_same_seed() -> None:
    first = PatchworkGame()
    second = PatchworkGame()
    first.reset(seed=11, shuffle_patches=True)
    second.reset(seed=11, shuffle_patches=True)
    config = MCTSConfig(simulations=2, beam_width=1, rollout_depth=0, max_move_seconds=2.0, seed=4)

    assert MCTSAgent(config).select_action(first) == MCTSAgent(config).select_action(second)


@pytest.mark.parametrize(
    "field,value",
    [
        ("simulations", 0),
        ("beam_width", 0),
        ("exploration", -1),
        ("rollout_depth", -1),
        ("max_move_seconds", 0),
        ("exploration", math.inf),
        ("rollout_policy", "unknown"),
        ("value_model", "unknown"),
    ],
)
def test_mcts_rejects_invalid_config(field: str, value: float) -> None:
    kwargs = {field: value}
    with pytest.raises(ValueError):
        MCTSConfig(**kwargs)


def test_mcts_does_not_mutate_caller_state() -> None:
    game = PatchworkGame()
    before = game.reset(seed=31, shuffle_patches=True).clone()

    MCTSAgent(MCTSConfig(simulations=3, rollout_depth=1, seed=8)).select_action(game)

    state = game._require_state()
    assert state.market == before.market
    assert state.active_player == before.active_player
    np.testing.assert_array_equal(state.players[0].board, before.players[0].board)


def test_terminal_value_respects_finish_order_on_tied_score() -> None:
    game = PatchworkGame()
    state = game.reset()
    state.players[0].time = 53
    state.players[1].time = 53
    state.players[0].buttons = state.players[1].buttons
    state.finish_order = [1, 0]
    state.phase = type(state.phase).TERMINAL
    agent = MCTSAgent()

    assert agent._leaf_value(game, 0) < 0
    assert agent._leaf_value(game, 1) > 0


def test_special_placement_uses_ranked_legal_action_and_records_timing() -> None:
    game = PatchworkGame()
    state = game.reset()
    state.phase = type(state.phase).SPECIAL_PLACEMENT
    state.pending_special = 1
    state.players[0].board[0, 0] = 1
    agent = MCTSAgent(MCTSConfig(simulations=1))

    selected = agent.select_action(game)

    assert selected in game.legal_actions()
    placed = decode_action(selected)
    assert (placed.x, placed.y) in {(1, 0), (0, 1)}
    assert agent.last_explanation["phase"] == "special_placement"


def test_rollout_guidance_does_not_assume_advance_is_best(monkeypatch) -> None:
    game = PatchworkGame()
    game.reset(seed=0, shuffle_patches=True)
    agent = MCTSAgent(MCTSConfig(simulations=1, rollout_depth=1, seed=1))
    preferred = next(action for action in agent._actions(game) if action != ADVANCE_ACTION)
    seen: list[int] = []
    original_step = PatchworkGame.step

    def recording_step(self, action):
        seen.append(action)
        return original_step(self, action)

    monkeypatch.setattr(PatchworkGame, "step", recording_step)
    agent._rollout(game, 0, math.inf)

    assert seen[0] != ADVANCE_ACTION
