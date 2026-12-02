# Patchwork RL

This repository contains a two-player Patchwork rules engine and a Gymnasium
adapter designed for masked-action reinforcement learning and self-play.

## Install and test

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

Install PPO tooling when needed:

```bash
python -m pip install -e '.[training]'
```

## Quick start

```python
import numpy as np
from patchwork import PatchworkEnv

env = PatchworkEnv(shuffle_patches=True)
observation, info = env.reset(seed=7)
while True:
    legal = np.flatnonzero(info["action_mask"])
    observation, reward, terminated, truncated, info = env.step(int(legal[0]))
    if terminated or truncated:
        print(info["scores"], reward)
        break
```

`PatchworkGame` in `src/patchwork/game.py` owns the framework-independent state
transitions. `PatchworkEnv` is only the Gymnasium adapter. The acting player is
always observation index 0; the opponent is index 1. `info["current_player"]`
retains the absolute player ID.

The fixed `Discrete(2026)` action space is split into:

- action `0`: advance to the space immediately in front of the opponent and
  receive one button for each actual space moved (plus any crossed income);
- 1,944 buy-and-place actions: three market offsets, eight orientations, and 81
  board cells;
- 81 special-patch placement actions, enabled only during a pending special
  placement phase.

`info["action_mask"]` and `env.action_masks()` identify legal actions. Typed
actions and conversion helpers live in `patchwork.actions`:

```python
from patchwork import BuyPatchAction, encode_action
action = encode_action(BuyPatchAction(market_offset=0, orientation=0, x=0, y=0))
```

Rewards are zero during play. At termination the transition's reward is the
acting player's final score minus the opponent's score; absolute scores and the
winner are included in `info`. A compatibility import remains available as
`from patchwork_rl import PatchworkEnv`, but new code should use `patchwork`.

The bundled 33-piece catalogue is isolated in `patchwork.catalog`. Its values
and shapes are transcribed from the reference implementation documented in
`tiles.md`; they are not independently verified against a particular published
edition. Replace it with an edition-verified catalogue for exact physical-game
fidelity without changing the engine API.
`PatchworkEnv(patches=...)` and `PatchworkGame(patches=...)` accept custom
catalogues for tests and curricula.

## Baselines, evaluation, and training

```bash
# 10 seeds x 2 seats x 2 patch orders = 40 games
python evaluation/evaluate.py --agent-a random --agent-b heuristic --pairs 10

# Promotion runs draw from a fixed 1,000-seed set kept separate from tuning.
python evaluation/evaluate.py --agent-a random --agent-b heuristic \
  --pairs 1000 --held-out --output experiments/baseline-evaluation.json

# Run every currently available rung of the benchmark ladder.
python evaluation/evaluate.py --agent-a heuristic --pairs 10 --benchmark-suite

python training/train_ppo.py --timesteps 10000 --output experiments/ppo
```

Evaluation is paired: each seed is played with both seat assignments. Standard
and seeded-shuffled patch orders are evaluated separately and together. The JSON
report includes wins/losses/draws, a Wilson win-rate confidence interval, score
difference statistics and a histogram, seat splits, decision counts and timing
percentiles, and illegal-action forfeits.

`RandomAgent` is seeded and mask-aware. `HeuristicAgent` is currently a
deterministic first-legal-action placeholder, ready to be replaced with a real
board heuristic. Generated checkpoints and logs under `experiments/` are ignored
by version control.

The browser also includes `GeneticAgent`, a deterministic state-aware heuristic
whose default weights come from the latest coevolution champion in
`experiments/coevolution/smoke-20260917/champion.json`. Set
`PATCHWORK_GENETIC_GENOME` to a compatible `champion.json` or `final.json` path
to play with another saved genome.

## Play against the random agent

You can manually validate the game by playing one side against `RandomAgent`:

```bash
python3 experiments/human_vs_random.py --seed 7
```

Use `advance`, `buy SLOT ORIENTATION X Y`, and `place X Y` when prompted. The
script displays both boards, resources, the market, and the AI's decoded move.
Type `help`, `board`, `market`, `preview SLOT ORIENTATION`, or `quit` for the
additional commands. Coordinates are `(x, y)` with both values from 0 through 8.
Use `--human-player 1` to let the AI open the game.

## Browser UI

The browser UI is a React/Vite client backed by the same Python game engine.
Install the optional backend dependencies:

```bash
python3 -m pip install -e '.[ui]'
```

In one terminal, start the API:

```bash
python3 scripts/run_ui.py
```

In another terminal, install and start the frontend:

```bash
cd ui
npm install
npm run dev
```

Open the Vite URL shown in the terminal, usually `http://localhost:5173`.
Select your seat, choose the opponent agent and a seed, click a patch card,
rotate/flip it, and click one of the highlighted legal cells. The API validates
every move and runs the selected agent until control returns to you. The
interface also handles advancing, special 1x1-patch placement, the time track,
the 7x7 bonus, game events, and final score breakdowns. Browser board labels use
human-friendly coordinates 1–9; the API converts them to the engine's internal
zero-based coordinates.

For a production-style local run, build the frontend first:

```bash
cd ui
npm run build
cd ..
python3 scripts/run_ui.py
```

The FastAPI server serves `ui/dist` automatically when that directory exists.
