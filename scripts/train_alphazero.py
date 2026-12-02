"""Train the masked AlphaZero policy/value network from saved replay."""

import argparse
import json
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

from alphazero.trainer import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-root", type=Path, default=Path("experiments/alphazero/replay-v1"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "mps", "mlx"), default="mlx")
    parser.add_argument("--batch-size", type=int, choices=(64, 128, 256), default=128)
    parser.add_argument("--max-hours", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--cache-gb", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--margin-weight", type=float, default=0.0)
    args = parser.parse_args()
    result = train(
        replay_root=args.replay_root,
        run_dir=args.run_dir,
        backend=args.backend,
        batch_size=args.batch_size,
        max_hours=args.max_hours,
        max_steps=args.max_steps,
        checkpoint_every=args.checkpoint_every,
        cache_gb=args.cache_gb,
        seed=args.seed,
        resume=args.resume,
        margin_weight=args.margin_weight,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

