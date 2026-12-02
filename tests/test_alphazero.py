import json

import numpy as np
import pytest

from patchwork.actions import BuyPatchAction, encode_action
from patchwork.game import PatchworkGame

from training.alphazero.config import SearchConfig, seed_partition
from training.alphazero.encoding import encode_game, restore_game
from training.alphazero.fast_geometry import assert_legality_parity
from training.alphazero.puct import PUCTSearch
from training.alphazero.replay import BoundedReplayCache, ReplayStore
from training.alphazero.trainer import _policy_target_for_example, _training_examples


def _uniform_evaluator(state):
    prior = np.zeros(2026, dtype=np.float32)
    legal = np.flatnonzero(state.action_mask)
    prior[legal] = 1.0 / len(legal)
    return prior, 0.25


def test_fast_legality_and_transition_match_engine_across_complete_game():
    game = PatchworkGame()
    game.reset(seed=12038, shuffle_patches=True)
    rng = np.random.default_rng(88)

    for _ in range(100):
        assert_legality_parity(game)
        legal = game.legal_actions()
        if not legal:
            break
        action = int(rng.choice(legal))
        checked, known = game.clone(), game.clone()
        expected = checked.step(action)
        actual = known.step_known_legal(action)
        assert actual == expected
        assert encode_game(known).to_payload() == encode_game(checked).to_payload()
        game = known
        if game._require_state().terminated:
            break

    assert game._require_state().terminated


def test_actor_relative_encoding_round_trips_every_engine_field():
    game = PatchworkGame()
    state = game.reset(seed=9, shuffle_patches=True)
    state.players[0].board[0, 0] = 1
    state.players[1].board[8, 8] = 1
    state.players[0].buttons = 31
    state.players[1].income = 3
    state.neutral_index = 8
    state.pending_special = 2
    state.special_remaining[1] = False
    state.bonus_owner = 1
    state.finish_order = [1, 0]
    state.turn_count = 57
    state.active_player = 1

    encoded = encode_game(game)
    assert encoded.boards.shape == (2, 9, 9)
    assert encoded.boards[0, 8, 8] == 1
    assert encoded.boards[1, 0, 0] == 1
    assert encoded.market_ids.shape[0] == len(game.patches) + 1
    assert np.array_equal(encoded.action_mask, game.action_mask().astype(bool))
    payload = encoded.to_payload()
    restored = restore_game(payload)
    assert encode_game(restored).to_payload() == payload
    assert restored._require_state().market == state.market
    assert restored._require_state().neutral_index == state.neutral_index
    assert restored._require_state().finish_order == [1, 0]


@pytest.mark.parametrize(
    "action,opponent_time,expected_root_value",
    [
        (encode_action(BuyPatchAction(0, 0, 0, 0)), 10, 0.25),
        (0, 10, -0.25),
    ],
)
def test_puct_flips_value_only_when_active_player_changes(
    action, opponent_time, expected_root_value
):
    game = PatchworkGame()
    state = game.reset(seed=0, shuffle_patches=False)
    state.players[1].time = opponent_time
    state.active_player = 0
    assert action in game.legal_actions()

    def prefer_target(encoded):
        prior = np.zeros(2026, dtype=np.float32)
        selected = action if encoded.action_mask[action] else int(np.flatnonzero(encoded.action_mask)[0])
        prior[selected] = 1.0
        return prior, 0.25

    result = PUCTSearch(
        prefer_target,
        SearchConfig(simulations=1, dirichlet_fraction=0.0),
        seed=5,
    ).search(game)
    assert result.selected_action == action
    assert result.root_value == pytest.approx(expected_root_value)


def test_puct_merges_equivalent_actions_and_maps_visits_back_to_legal_ids():
    game = PatchworkGame()
    game.reset(seed=0, shuffle_patches=False)
    horizontal = encode_action(BuyPatchAction(0, 0, 0, 0))
    rotated = encode_action(BuyPatchAction(0, 2, 0, 0))
    legal = game.legal_actions()
    assert horizontal in legal and rotated in legal

    def symmetric_prior(encoded):
        prior = np.zeros(2026, dtype=np.float32)
        if encoded.action_mask[horizontal]:
            prior[horizontal] = 0.5
        if encoded.action_mask[rotated]:
            prior[rotated] = 0.5
        if not prior.any():
            prior[int(np.flatnonzero(encoded.action_mask)[0])] = 1.0
        return prior, 0.0

    result = PUCTSearch(
        symmetric_prior,
        SearchConfig(simulations=2, dirichlet_fraction=0.0),
        seed=2,
    ).search(game)
    assert result.merged_equivalent_actions == 1
    assert sum(result.visit_counts.values()) == 2
    assert set(result.visit_counts) <= set(legal)
    assert result.visit_counts[horizontal] == 1
    assert result.visit_counts[rotated] == 1


def test_root_noise_updates_the_priors_used_for_expansion():
    game = PatchworkGame()
    game.reset(seed=0, shuffle_patches=False)
    search = PUCTSearch(_uniform_evaluator, SearchConfig(simulations=1), seed=91)
    root = search._new_node(game)
    search._evaluate(root)
    search._add_root_noise(root)

    assert sum(root.prior_by_action.values()) == pytest.approx(1.0)
    for index, action in enumerate(root.legal):
        assert root.prior_by_action[action] == pytest.approx(root.priors[index])
    assert len(set(root.prior_by_action.values())) > 1


def test_exploratory_replay_trains_on_teacher_action_not_random_action():
    example = {
        "exploratory_legal_action": True,
        "teacher_action": 17,
        "chosen_action": 800,
        "policy": [[800, 1.0]],
    }
    assert _policy_target_for_example(example) == [[17, 1.0]]

    normal = {"exploratory_legal_action": False, "policy": [[3, 0.25], [9, 0.75]]}
    assert _policy_target_for_example(normal) == normal["policy"]

    current = {
        "exploratory_legal_action": True,
        "policy_target_source": "mcts_visits",
        "teacher_action": 17,
        "chosen_action": 800,
        "policy": [[17, 0.7], [23, 0.3]],
    }
    assert _policy_target_for_example(current) == current["policy"]


def test_geometry_teacher_replay_is_oversampled_only_in_training_split(tmp_path):
    store = ReplayStore(tmp_path / "replay")
    base = {
        "schema_version": 1,
        "seed_partition": "training",
        "examples": [{"state": {"id": 1}, "policy": [[1, 1.0]]}],
    }
    geometry_train = {**base, "seed": 31001, "game_id": "geom-train",
                      "model_version": "geometry-state-value-mcts-v1"}
    genetic_train = {**base, "seed": 31002, "game_id": "genetic-train",
                     "model_version": "frozen-genetic-mcts-bootstrap-v1"}
    geometry_validation = {**base, "seed": 31000, "game_id": "geom-validation",
                           "model_version": "geometry-state-value-mcts-v1"}
    for record in (geometry_train, genetic_train, geometry_validation):
        store.write_game(record["game_id"], record)

    train, validation = _training_examples(
        tmp_path / "replay", 1_000_000, seed=5, geometry_teacher_repeats=3
    )

    assert len(train) == 4
    assert len(validation) == 1
    assert train.games_loaded == 2
    assert validation.games_loaded == 1


def test_replay_is_atomic_and_recent_cache_is_byte_bounded(tmp_path):
    store = ReplayStore(tmp_path / "replay")
    record = {
        "schema_version": 1,
        "game_id": "az-smoke-game",
        "examples": [{"state": {"small": True}, "value": 1.0}],
    }
    path = store.write_game("az-smoke-game", record)
    assert path.exists()
    assert list(store.iter_games()) == [record]
    assert store.completed_game_ids() == {"az-smoke-game"}
    with pytest.raises(FileExistsError):
        store.write_game("az-smoke-game", record)

    cache = BoundedReplayCache(max_bytes=2000, seed=4)
    cache.add({"id": 1, "payload": "a" * 300})
    cache.add({"id": 2, "payload": "b" * 300})
    assert cache.bytes_used <= 2000
    assert len(cache.sample(1)) == 1


def test_seed_registry_keeps_existing_profile_seeds_out_of_training():
    assert seed_partition(30000) == "training"
    assert seed_partition(41999) == "development"
    assert seed_partition(50000) == "promotion"
    for reused in (12000, 12038, 12049, 12050):
        with pytest.raises(ValueError):
            seed_partition(reused)
