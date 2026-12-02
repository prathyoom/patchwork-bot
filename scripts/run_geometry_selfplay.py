"""Collect AlphaZero replay from the strongest measured frozen local teacher."""

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

from alphazero.geometry_selfplay_runner import main


if __name__ == "__main__":
    main()
