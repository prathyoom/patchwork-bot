"""Collect resumable frozen Genetic/MCTS demonstrations for AlphaZero."""

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

from alphazero.bootstrap_runner import main


if __name__ == "__main__":
    main()

