"""Small mask-aware PPO training entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from patchwork import PatchworkEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("experiments/ppo"))
    args = parser.parse_args()
    try:
        from sb3_contrib import MaskablePPO
    except ImportError as exc:
        raise SystemExit(
            "Install training dependencies with: pip install -e '.[training]'"
        ) from exc
    env = PatchworkEnv(shuffle_patches=True)
    args.output.mkdir(parents=True, exist_ok=True)
    model = MaskablePPO("MultiInputPolicy", env, verbose=1, seed=args.seed)
    model.learn(total_timesteps=args.timesteps)
    model.save(args.output / "model")
    env.close()


if __name__ == "__main__":
    main()
