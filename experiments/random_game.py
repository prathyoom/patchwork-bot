"""Play one visible seeded game with two random agents.

Run from the repository root after installation:

    python experiments/random_game.py --seed 7 --show-board
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow this script to run directly from a source checkout.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchwork import PatchworkEnv
from patchwork.agents import RandomAgent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show-board", action="store_true")
    parser.add_argument(
        "--shuffle", action="store_true", help="shuffle the patch circle"
    )
    args = parser.parse_args()

    env = PatchworkEnv(shuffle_patches=args.shuffle, render_mode="ansi")
    agents = [RandomAgent(args.seed), RandomAgent(args.seed + 1)]
    _, info = env.reset(seed=args.seed)
    turns = 0

    while True:
        actor = int(info["current_player"])
        legal_actions = np.flatnonzero(info["action_mask"])
        action = agents[actor].select_action(info["action_mask"])
        _, _, terminated, truncated, info = env.step(action)
        turns += 1
        print(
            f"turn={turns:03d} player={actor} action={action} legal={len(legal_actions)}"
        )
        if args.show_board:
            print(env.render())
        if terminated or truncated:
            print(f"finished after {turns} turns")
            print(f"scores={info['scores']} winner={info.get('winner')}")
            break


if __name__ == "__main__":
    main()
