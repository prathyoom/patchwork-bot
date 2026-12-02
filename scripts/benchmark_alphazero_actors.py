"""Run the bounded 4/6/8 CPU actor sweep in the isolated Python 3.12 env."""

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

from alphazero.benchmark_actors import main


if __name__ == "__main__":
    main()

