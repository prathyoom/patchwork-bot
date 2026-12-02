"""Self-play collection and frozen-agent imitation bootstrap."""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
import hashlib

import numpy as np

from patchwork.agents.genetic_agent import GeneticAgent
from patchwork.agents.mcts_agent import MCTSAgent, MCTS_ELITE_CONFIG
from patchwork.agents.state_value import load_state_value_config
from patchwork.game import PatchworkGame

from . import SCHEMA_VERSION
from .config import SearchConfig, seed_partition
from .encoding import encode_game
from .fast_geometry import legal_actions
from .puct import PUCTSearch
from .replay import ReplayStore


def make_model_config(seed: int = 0) -> dict[str, int]:
    game = PatchworkGame()
    game.reset(seed=0, shuffle_patches=False)
    encoded = encode_game(game)
    return {
        "market_slots": int(encoded.market_ids.shape[0]),
        "scalar_count": int(encoded.scalars.shape[0]),
        "market_feature_count": int(encoded.market_features.shape[1]),
        "action_count": int(encoded.action_mask.shape[0]),
        "embedding_dim": 8,
        "board_dim": 96,
        "hidden_dim": 256,
        "seed": int(seed),
    }


class TorchEvaluator:
    """Callable PUCT adapter; one active model copy is pinned per worker."""

    def __init__(self, model, device: str = "cpu"):
        from .torch_model import policy_value

        self.model = model
        self.device = device
        self._policy_value = policy_value

    def __call__(self, state):
        prior, value, _ = self._policy_value(self.model, state, device=self.device)
        return prior, value


def _outcome(game: PatchworkGame) -> tuple[int | None, tuple[int, int]]:
    state = game._require_state()
    scores = game.scores()
    if scores[0] > scores[1]:
        return 0, scores
    if scores[1] > scores[0]:
        return 1, scores
    return (state.finish_order[0] if state.finish_order else None), scores


def _finish_examples(
    examples: list[dict[str, Any]],
    winner: int | None,
    scores: tuple[int, int],
) -> None:
    for item in examples:
        actor = int(item["actor"])
        item["value"] = 0.0 if winner is None else (1.0 if winner == actor else -1.0)
        margin = scores[actor] - scores[1 - actor]
        item["score_margin"] = float(np.clip(margin / 100.0, -1.0, 1.0))


def _choose_from_visits(result, temperature: float, rng: np.random.Generator) -> tuple[int, dict[int, float]]:
    policy = result.policy(temperature)
    actions = np.asarray(list(policy), dtype=np.int64)
    probabilities = np.asarray([policy[int(action)] for action in actions], dtype=np.float64)
    probabilities /= probabilities.sum()
    chosen = int(rng.choice(actions, p=probabilities))
    return chosen, policy


def collect_selfplay_game(
    seed: int,
    evaluator,
    replay: ReplayStore,
    *,
    search_config: SearchConfig | None = None,
    model_version: str,
    model_hash: str,
    cancel_file: str | Path | None = None,
) -> dict[str, Any]:
    """Play one current-model self-play game and persist it atomically."""

    split = seed_partition(seed)
    if split != "training":
        raise ValueError("self-play collection may consume training seeds only")
    game = PatchworkGame()
    game.reset(seed=seed, shuffle_patches=True)
    config = search_config or SearchConfig()
    search = PUCTSearch(evaluator, config, seed=seed ^ 0x5A17)
    rng = np.random.default_rng(seed ^ 0xA501)
    examples: list[dict[str, Any]] = []
    actions_played: list[int] = []
    while not game._require_state().terminated:
        if cancel_file is not None and Path(cancel_file).exists():
            raise InterruptedError("self-play game stopped before terminal labels were available")
        if len(actions_played) >= 512:
            raise RuntimeError("self-play exceeded the 512-action safety bound")
        actor = game._require_state().active_player
        encoded = encode_game(game)
        result = search.search(game, root_noise=True)
        temperature = (
            config.temperature
            if game._require_state().turn_count < config.temperature_moves
            else 0.0
        )
        action, policy = _choose_from_visits(result, temperature, rng)
        examples.append(
            {
                "state": encoded.to_payload(),
                "actor": actor,
                "root_visits": [[int(a), int(n)] for a, n in sorted(result.visit_counts.items())],
                "policy": [[int(a), float(p)] for a, p in sorted(policy.items())],
                "chosen_action": action,
                "model_version": model_version,
                "search_version": "puct-progressive-widening-v1",
                "search_simulations": result.completed_simulations,
                "ply": len(actions_played),
            }
        )
        if not encoded.action_mask[action]:
            raise AssertionError("PUCT selected an illegal action")
        game.step_known_legal(action)
        actions_played.append(action)
    winner, scores = _outcome(game)
    _finish_examples(examples, winner, scores)
    game_id = f"az-selfplay-{seed}-{model_hash[:12]}"
    record = {
        "schema_version": SCHEMA_VERSION,
        "game_id": game_id,
        "seed": seed,
        "seed_partition": split,
        "patch_order": "shuffled",
        "model_version": model_version,
        "model_sha256": model_hash,
        "search_config": asdict(config),
        "winner": winner,
        "scores": list(scores),
        "actions": actions_played,
        "examples": examples,
        "finished_at_unix": time.time(),
    }
    replay.write_game(game_id, record)
    return {"game_id": game_id, "seed": seed, "winner": winner,
            "score_difference": scores[0] - scores[1], "positions": len(examples)}


def collect_bootstrap_game(
    seed: int,
    replay: ReplayStore,
    *,
    mcts_seat: int,
    mcts_seed: int,
    exploration_rate: float = 0.10,
    model_version: str = "frozen-genetic-mcts-bootstrap-v1",
    cancel_file: str | Path | None = None,
) -> dict[str, Any] | None:
    """Record a complete Genetic-vs-MCTS demonstration with legal exploration."""

    if seed_partition(seed) != "training":
        raise ValueError("bootstrap data may consume training seeds only")
    if mcts_seat not in (0, 1) or not 0 <= exploration_rate <= 1:
        raise ValueError("bootstrap seat or legal-exploration rate is invalid")
    game = PatchworkGame()
    game.reset(seed=seed, shuffle_patches=True)
    mcts_config = replace(MCTS_ELITE_CONFIG, seed=mcts_seed)
    agents = [GeneticAgent(), GeneticAgent()]
    agents[mcts_seat] = MCTSAgent(mcts_config)
    rng = np.random.default_rng(seed ^ 0xA50B)
    examples: list[dict[str, Any]] = []
    actions_played: list[int] = []
    while not game._require_state().terminated:
        if cancel_file is not None and Path(cancel_file).exists():
            return None
        if len(actions_played) >= 512:
            raise RuntimeError("bootstrap game exceeded the 512-action safety bound")
        actor = game._require_state().active_player
        legal = legal_actions(game)
        encoded = encode_game(game, actions=legal)
        teacher = agents[actor]
        proposed = int(teacher.select_action(game))
        if proposed not in legal:
            raise AssertionError("frozen teacher selected an illegal action")
        explored = bool(rng.random() < exploration_rate)
        action = int(rng.choice(legal)) if explored else proposed
        visits_payload: dict[str, int] = {}
        if isinstance(teacher, MCTSAgent):
            explanation = teacher.last_explanation or {}
            visits_payload = {
                str(key): int(value)
                for key, value in dict(explanation.get("visits", {})).items()
                if int(value) > 0
            }
        if visits_payload:
            visits = {int(key): value for key, value in visits_payload.items()}
            total = float(sum(visits.values()))
            policy = {key: value / total for key, value in visits.items()}
        else:
            # Exploration changes the action actually played, not what the
            # policy head should learn to prefer. Keep the teacher target.
            policy = {proposed: 1.0}
            visits = {proposed: 1}
        examples.append(
            {
                "state": encoded.to_payload(),
                "actor": actor,
                "root_visits": [[int(a), int(n)] for a, n in sorted(visits.items())],
                "policy": [[int(a), float(p)] for a, p in sorted(policy.items())],
                "policy_target_source": (
                    "mcts_visits" if isinstance(teacher, MCTSAgent) and visits_payload
                    else "teacher_action"
                ),
                "chosen_action": action,
                "teacher_action": proposed,
                "teacher": "mcts" if actor == mcts_seat else "genetic",
                "exploratory_legal_action": explored,
                "model_version": model_version,
                "search_version": "frozen-mcts-v1" if actor == mcts_seat else "genetic-v1",
                "ply": len(actions_played),
            }
        )
        game.step_known_legal(action)
        actions_played.append(action)
    winner, scores = _outcome(game)
    _finish_examples(examples, winner, scores)
    game_id = f"az-bootstrap-{seed}-seat{mcts_seat}"
    record = {
        "schema_version": SCHEMA_VERSION,
        "game_id": game_id,
        "seed": seed,
        "seed_partition": "training",
        "patch_order": "shuffled",
        "model_version": model_version,
        "teacher_pool": ["genetic-champion", "mcts-balanced"],
        "mcts_seat": mcts_seat,
        "mcts_seed": mcts_seed,
        "legal_exploration_rate": exploration_rate,
        "winner": winner,
        "scores": list(scores),
        "actions": actions_played,
        "examples": examples,
        "finished_at_unix": time.time(),
    }
    replay.write_game(game_id, record)
    return {"game_id": game_id, "seed": seed, "winner": winner,
            "score_difference": scores[mcts_seat] - scores[1 - mcts_seat],
            "positions": len(examples)}


def collect_geometry_selfplay_game(
    seed: int,
    replay: ReplayStore,
    *,
    mcts_seed: int,
    value_artifact: str | Path | None = None,
    cancel_file: str | Path | None = None,
) -> dict[str, Any] | None:
    """Record a geometry-value MCTS self-play game with visit-policy targets."""

    if seed_partition(seed) != "training":
        raise ValueError("geometry self-play may consume training seeds only")
    root = Path(__file__).resolve().parents[2]
    artifact = Path(value_artifact) if value_artifact else (
        root / "experiments/mcts/state-value-default-20260924.json"
    )
    value_config = load_state_value_config(artifact)
    artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
    base_config = replace(
        MCTS_ELITE_CONFIG, value_model="state_value", seed=mcts_seed
    )
    other_config = replace(
        base_config, seed=mcts_seed ^ 0x6D2B79F5
    )
    agents = [
        MCTSAgent(base_config, value_config=value_config),
        MCTSAgent(other_config, value_config=value_config),
    ]
    game = PatchworkGame()
    game.reset(seed=seed, shuffle_patches=True)
    rng = np.random.default_rng(seed ^ 0xA2E0)
    examples: list[dict[str, Any]] = []
    actions_played: list[int] = []
    while not game._require_state().terminated:
        if cancel_file is not None and Path(cancel_file).exists():
            return None
        if len(actions_played) >= 512:
            raise RuntimeError("geometry self-play exceeded the 512-action safety bound")
        state = game._require_state()
        actor = state.active_player
        legal = game.legal_actions()
        encoded = encode_game(game, actions=legal)
        teacher = agents[actor]
        proposed = int(teacher.select_action(game))
        if proposed not in legal:
            raise AssertionError("geometry MCTS selected an illegal action")
        explanation = teacher.last_explanation or {}
        visits = {
            int(action): int(count)
            for action, count in dict(explanation.get("visits", {})).items()
            if int(count) > 0 and int(action) in legal
        }
        if visits:
            temperature = 1.0 if state.turn_count < 12 else 0.0
            if temperature == 0.0:
                action = max(visits, key=lambda item: (visits[item], -item))
                policy = {key: count / sum(visits.values()) for key, count in visits.items()}
            else:
                weights = np.asarray(list(visits.values()), dtype=np.float64)
                weights /= weights.sum()
                keys = np.asarray(list(visits), dtype=np.int64)
                action = int(rng.choice(keys, p=weights))
                policy = {key: count / sum(visits.values()) for key, count in visits.items()}
            target_source = "mcts_visits"
        else:
            action = proposed
            visits = {proposed: 1}
            policy = {proposed: 1.0}
            target_source = "teacher_action"
        examples.append(
            {
                "state": encoded.to_payload(),
                "actor": actor,
                "root_visits": [[int(a), int(n)] for a, n in sorted(visits.items())],
                "policy": [[int(a), float(p)] for a, p in sorted(policy.items())],
                "policy_target_source": target_source,
                "chosen_action": action,
                "teacher_action": proposed,
                "teacher": "geometry_mcts",
                "exploratory_legal_action": action != proposed,
                "model_version": "geometry-state-value-mcts-v1",
                "search_version": "geometry-mcts-v1",
                "search_simulations": int(explanation.get("simulations", 0)),
                "ply": len(actions_played),
            }
        )
        game.step_known_legal(action)
        actions_played.append(action)
    winner, scores = _outcome(game)
    _finish_examples(examples, winner, scores)
    game_id = f"az-geometry-selfplay-v1-{seed}"
    record = {
        "schema_version": SCHEMA_VERSION,
        "game_id": game_id,
        "seed": seed,
        "seed_partition": "training",
        "patch_order": "shuffled",
        "model_version": "geometry-state-value-mcts-v1",
        "model_sha256": artifact_hash,
        "teacher_pool": ["geometry-state-value-mcts-seat0", "geometry-state-value-mcts-seat1"],
        "search_config": asdict(base_config),
        "winner": winner,
        "scores": list(scores),
        "actions": actions_played,
        "examples": examples,
        "finished_at_unix": time.time(),
    }
    replay.write_game(game_id, record)
    return {
        "game_id": game_id,
        "seed": seed,
        "winner": winner,
        "score_difference": scores[0] - scores[1],
        "positions": len(examples),
    }
