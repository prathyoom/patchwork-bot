"""Run the isolated native Python 3.12 AlphaZero backend comparison."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from alphazero.benchmark import main


if __name__ == "__main__":
    main()

