# Patchwork AlphaZero execution

The game engine remains on the native Python 3.9 environment. Model work uses
a separate native Python 3.12 environment with pinned NumPy, Gymnasium,
PyTorch, and MLX dependencies.

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r training/alphazero/requirements.txt
```

Run scripts from the repository root with `PYTHONPATH=src:training`. Keep one
BLAS/OpenMP thread per worker. Long jobs should use `caffeinate -i`, a wall
clock limit no greater than six hours, and a run directory with atomic status
and checkpoint files.

The refreshed 2026-09-24 M4 Pro screen measured 0.058 ms p50 for CPU
single-position policy/value inference, 1.53 ms for PyTorch MPS, and 0.390 ms
for MLX GPU. CPU remains the search backend because these small, single-state
evaluations do not amortize accelerator overhead. For batch-128 training, MLX
processed about 110k examples/s versus 59k on single-thread Torch CPU; the
one-step replay smoke also completed on MLX and restored its optimizer state.
These are microbenchmarks and pipeline checks, not strength evidence.

The frozen five-phase corpus contains 961 legal opening actions, 327 midgame
actions, 60 special-placement actions, 177 late-game actions, and 21 near-end
actions. Fast bitboard legal generation took 0.034–0.059 ms p50 in the opening
and midgame fixtures versus 0.67–1.02 ms for engine legality. A cloned checked
transition cost 0.68–1.01 ms; `step_known_legal` cost 0.005 ms after search
already produced a validated legal action. Cloning itself was about 0.001 ms,
so the profile did not justify a second compact state engine. Fixed 64-simulation
PUCT took 10.2–33.2 ms p50 across the five fixtures, and every selected action
was legal. CPU/MPS and CPU/MLX prior/value differences stayed below 1.5e-8.

The 60-second-per-setting 4/6/8 actor calibration measured about 690k, 1.01M,
and 1.34M positions/hour, respectively, with decision p95 around 29–31 ms and
peak aggregate worker RSS of 0.93, 1.37, and 1.82 GB. Eight actors gave the
highest measured throughput at 97% parallel efficiency versus four actors; the
longer bootstrap throughput run records whether this rate is sustained.

The scripts implement these steps:

1. `scripts/benchmark_alphazero.py` compares synchronized CPU, PyTorch MPS,
   and MLX inference/training, checks cross-backend numerical parity, stores
   replayable opening/middle/special/late/endgame fixtures, profiles engine
   operations, and times 16/32/64/128-simulation PUCT.
2. `scripts/benchmark_alphazero_actors.py` measures 4, 6, and 8 one-thread CPU
   actors for positions/hour, move p95, RSS, memory pressure, swap, and
   sustained-throughput change. Do not default to all 14 cores.
3. `scripts/run_alphazero_bootstrap.py` records complete frozen Genetic/MCTS
   games in the training partition, with 10% legal-action exploration.
4. `scripts/train_alphazero.py` trains masked policy/value targets from replay
   and saves atomic, resumable checkpoints. `mlx` is the initial GPU-training
   option; `cpu` is the simpler fallback.
5. `scripts/run_alphazero_selfplay.py` collects complete current-model games
   from training seeds only. `scripts/evaluate_alphazero.py` runs both seats on
   development market seeds against one frozen opponent per run.

For the 2026-09-25 recovery cycle, `scripts/run_geometry_selfplay.py` records
visit-policy targets and terminal outcomes from the frozen geometry-value MCTS
agent, which scored 81.5% paired match points against Genetic over 200 fresh
development markets. It samples root visits during the first 12 turns and then
plays the maximum-visit action. New geometry-teacher positions are sampled at
three times the rate of older bootstrap positions; validation positions remain
unweighted and whole market seeds with `seed % 10 == 0` are held out.

```sh
caffeinate -i env PYTHONPATH=src:training .venv/bin/python \
  scripts/run_geometry_selfplay.py \
  --run-dir experiments/alphazero/geometry-selfplay-400-20260925 \
  --games 400 --workers 8 --start-seed 31000 --max-hours 0.75
```

Train from the resulting shared replay with the validation-monitored trainer.
Check `validation.json` at each checkpoint and use paired matches to select a
checkpoint; lower supervised loss alone is not a strength promotion.
The completed 400-game batch did not produce a competitive learned checkpoint;
see `ALPHAZERO_RECOVERY_PLAN_20260925.md` for validation curves and paired
results. Geometry-value MCTS remains the measured local incumbent.

Seed bands are frozen in
`experiments/alphazero/protocol-20260924/seed_registry.json`: training
`[30000,40000)`, development `[40000,42000)`, and promotion `[50000,51000)`.
The 12,000-series MCTS development markets are profile-only and must not be
used for new strength claims. Standard market order has its own evaluation
stratum and is not treated as many independent shuffled markets.

The local AlphaZero scripts are intentionally separate from the live UI agent.
Only a checkpoint that passes the declared paired development and untouched
promotion gates should be exposed as a UI opponent.
