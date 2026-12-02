"""Collect replayable positions and final labels for state-value fitting.

The collector records prefixes and seed provenance, not mutable NumPy boards.
Each record can therefore be independently rebuilt by the fitting script.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patchwork.agents import GeneticAgent, MCTSAgent, MCTSConfig  # noqa: E402
from patchwork.game import PatchworkGame  # noqa: E402


def _select(policy: str, game: PatchworkGame, rng: np.random.Generator, agents: list[object]) -> int:
    legal = game.legal_actions()
    if policy == "random":
        return int(rng.choice(legal))
    actor = game._require_state().active_player
    return int(agents[actor].select_action(game))


def collect(games: int, seed_start: int, stride: int, policy: str) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for game_number in range(games):
        seed = seed_start + game_number
        game = PatchworkGame()
        game.reset(seed=seed, shuffle_patches=True)
        rng = np.random.default_rng(70_000 + seed)
        if policy == "genetic":
            agents: list[object] = [GeneticAgent(), GeneticAgent()]
        elif policy == "mcts":
            agents = [MCTSAgent(MCTSConfig(simulations=12, beam_width=2, rollout_depth=2, max_move_seconds=0.2, seed=seed * 2 + seat, value_model="state_value")) for seat in (0, 1)]
        else:
            agents = []
        prefix: list[int] = []
        game_record_start = len(records)
        while not game._require_state().terminated:
            state = game._require_state()
            if state.phase.value == "normal" and state.turn_count % stride == 0:
                records.append({
                    "schema": 1,
                    "seed": seed,
                    "prefix": list(prefix),
                    "actor": state.active_player,
                    "turn_count": state.turn_count,
                    "policy": policy,
                    "game_number": game_number,
                })
            action = _select(policy, game, rng, agents)
            prefix.append(action)
            game.step(action)
        final_scores = list(game.scores())
        for record in records[game_record_start:]:
            record["final_scores"] = final_scores
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=20_000)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--policy", choices=("random", "genetic", "mcts"), default="genetic")
    args = parser.parse_args()
    if args.games <= 0 or args.stride <= 0:
        parser.error("--games and --stride must be positive")
    records = collect(args.games, args.seed_start, args.stride, args.policy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps({"records": len(records), "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
