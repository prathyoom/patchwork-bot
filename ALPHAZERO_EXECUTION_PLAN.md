# AlphaZero-style Patchwork agent: execution plan

Status: initial execution reached milestone 5 and stopped at the failed
development strength gate, 2026-09-24. The 2026-09-25 recovery experiments
also did not promote a learned checkpoint. Geometry-value MCTS remains the
strongest measured local agent and is selectable in the UI. Current evidence
and next steps: `ALPHAZERO_RECOVERY_PLAN_20260925.md`.
Primary reference: Silver et al., [*Mastering Chess and Shogi by Self-Play with a
General Reinforcement Learning Algorithm*](https://arxiv.org/abs/1712.01815).
The proposed system is AlphaZero-style: it uses the paper's policy/value network,
search-improved policy targets, terminal outcome targets, and repeated self-play.
Patchwork-specific architecture and compute settings below are hypotheses to
measure, not parameters copied from the paper.

## Execution record (2026-09-24)

- **Protocol frozen:** configuration/schema, immutable manifests, source
  fingerprints, baseline report, and non-overlapping seed bands are saved under
  `experiments/alphazero/protocol-20260924/`. This checkout has no Git revision
  available; run manifests record source SHA-256 hashes instead.
- **Hardware/backend selection:** the M4 Pro has 10 performance + 4 efficiency
  CPU cores, 20 GPU cores, and 48 GB unified memory. An isolated native Python
  3.12.13 environment uses PyTorch 2.11.0 and MLX 0.32.2; the Python 3.9 engine
  environment remains separate. Single-state inference p50 was 0.058 ms on
  Torch CPU, 1.53 ms on MPS, and 0.390 ms on MLX. Batch-128 training measured
  58.9k examples/s on Torch CPU and 110.1k on MLX. CPU inference + MLX training
  was selected.
- **Search substrate:** fixtures cover opening (961 legal actions), middle
  (327), special placement (60), late (177), and near terminal (21). Fast
  bitboard legality measured 0.034–0.059 ms p50 in opening/middle versus
  0.67–1.02 ms for engine legality. Clone cost was 0.001 ms; a known-legal
  transition cost 0.005 ms versus 0.68–1.01 ms for a checked transition.
  Fixed 64-simulation PUCT returned legal actions across all five fixtures.
  CPU/MPS and CPU/MLX prior/value differences stayed below 1.5e-8.
- **Actor calibration:** 4/6/8 one-thread workers reached 690k/1.01M/1.34M
  positions/hour at roughly 97% parallel efficiency for 6 and 8 workers.
  Eight actors had 31.3 ms decision p95 and 1.82 GB peak aggregate RSS.
- **Pipeline smoke:** two teacher games, an MLX update, optimizer-state resume,
  one self-play game, and two seat-swapped evaluation games completed with no
  illegal actions. The two-game smoke result is not strength evidence.
- **Sustained collection:** the 30-minute, eight-worker bootstrap run persisted
  965 complete games and 39,633 positions during this run. It averaged 1,924
  games/hour and 79.2k positions/hour; aggregate RSS peaked near 409 MB. The
  wall-clock cap canceled unfinished games; complete replay records remain
  saved.
- **Bootstrap fit:** 10,000 optimizer updates over a 39,759-position replay
  cache completed in 13m51s on MLX, with final loss 0.985 and 625 MB peak RSS.
- **Strength gate:** against the frozen Genetic champion, the checkpoint scored
  0.20 paired match points across 25 development markets (95% interval
  0.10–0.30), with mean score margin −17.54, decision p95 917 ms, and zero
  illegal actions. The policy-only ablation scored 0.04 points (95% interval
  0.00–0.10). The required above-0.50 lower bound was not met. The next two-hour
  pilot, six-hour training, promotion test, and learned-checkpoint UI
  deployment were therefore not started. A competitive-checkpoint ETA is not
  estimable until the generalization gap is diagnosed.
- **Dashboard:** `experiments/alphazero/protocol-20260924/progress-dashboard.html`
  summarizes progress, machine usage, gate status, conditional ETAs, and links
  to run records.

## Goal and success definition

Build the strongest practical Patchwork agent we can support on the available
machine. “Best” means a reproducible improvement at a declared time control
against the frozen genetic champion, legacy and geometry MCTS, previous learned
checkpoints, and a diverse opponent pool. Optimize match outcome first and score
margin second. A learned agent cannot establish mathematically perfect play;
only exhaustive search or equivalent proof can do that for a particular state.
The small exact endgame solver remains a reference for positions it can finish.

Initial target: legal play, zero state/mask/perspective errors, positive paired
held-out advantage against the strongest existing agent, and p95 decision time
at most one second on the target machine. If training search at that latency is
too weak, keep a separate stronger, slower analysis time control and report it
separately. Do not change the time control after opening promotion results.

## Current baseline and constraints

- `PatchworkGame` is the authoritative simulator. `GameState` includes two
  boards, resources and time, full ordered circular market, neutral index,
  phase, special patches, bonus ownership, turn data, and finish order.
- The action space has 2,026 IDs: Advance, three market choices times eight
  orientations times 81 cells, and 81 special placements. Only a subset is legal.
  Symmetric orientations can yield duplicate successor states.
- Existing MCTS permanently restricts normal actions to Advance plus three
  placements per market choice, uses heuristic rollouts and a hand-weighted
  value, and often reaches its 0.9-second deadline. In the 50-market development
  screen, geometry-value MCTS won 79/100 versus the genetic champion, but its
  first move averaged only 6.02 simulations among 885 legal actions. This is
  development evidence, not a learned-policy result.
- The legacy MCTS completed 2,000 games on seeds 11000-11999. Those seeds and
  the genetic promotion range 10000-10999 are already examined. Geometry's
  12000-12049 development seeds are also examined. None is a fresh final test
  for the new learned agent.
- This Python environment currently has NumPy and Gymnasium, but neither
  PyTorch nor MLX. Select and benchmark a framework in the implementation
  stage; do not assume GPU/MPS inference is faster for this small model.
- Cap each local training/evaluation job at six hours, with checkpoints,
  resumability, `caffeinate`, a hard wall-clock stop, and progress/ETA. A full
  research program may require several such jobs; no single run is assumed to
  match the paper's TPU-scale training.

### M4 Pro execution profile and hardware-specific design

The local machine was verified on 2026-09-24 as an M4 Pro MacBook Pro with
**10 performance CPU cores, 4 efficiency CPU cores, 20 GPU cores, and 48 GB
unified memory**. The active engine `python3` is native Python 3.9.6. Model
work was installed in a separate native arm64 Python 3.12.13 environment with
pinned PyTorch 2.11.0 and MLX 0.32.2, leaving the working engine environment
unchanged.

A one-position `cProfile` diagnostic on opening seed 12038 reached only two
simulations within about 0.97 seconds, with profiling overhead. About 0.88 s
of cumulative time was in the GA shortlist and 0.81 s in its repeated
`_empty_components` flood fill across candidate placements. This is one
perturbed sample, not a throughput estimate, but it identifies an immediate
CPU target. Optimize geometry/shortlisting and legal-action generation before
adding GPU inference to this Python search loop. Preserve exact action and
successor parity against the existing engine and genetic scorer.

Use the CPUs for independent game-tree traversal and state construction.
Benchmark **4, 6, and 8 actor processes** first; give each process one BLAS/
OpenMP thread and measure total positions/hour, per-move p95, efficiency-core
effects, thermal slowdown, and memory pressure. Do not assume 14 workers is
faster because four cores are efficiency cores and all workers share memory
bandwidth with the GPU. Pin one model version for each self-play game.

For the GPU, compare **CPU, PyTorch MPS, and MLX** on the same small network,
same input, legal masks, and numerical tolerance. Benchmark batch sizes
1/8/32/128 for inference and 64/128/256 for training. Time GPU operations only
after synchronization (`torch.mps.synchronize()` or `mx.eval()`), warm up first,
and include queueing/encoding/transfer cost in end-to-end game throughput.
Small single-state inference may favor CPU despite the 20-core GPU. If GPU
batching wins, use one inference service that batches leaf requests from actors
with a measured maximum queue delay; avoid one model/GPU context per worker.
Compare alternating self-play collection and training with concurrent use of
the shared GPU, and keep whichever completes more validated positions and
updates per hour. Do not use the GPU to accelerate Python move enumeration.

Use disk-backed, chunked replay files and a bounded RAM sampling cache.
Begin with a target **under 32 GB total working set** for all workers, model,
and replay cache, leaving room for macOS; treat 36 GB as an investigation
threshold rather than an allocation goal. Monitor system memory pressure,
swap growth, worker RSS, model allocator memory, and thermal throttling during
a sustained pilot. Reduce actor count, batch size, or cache size if swap grows
or throughput falls. Keep checkpoints atomic and resumable.

Official backend references: [PyTorch on Mac](https://developer.apple.com/metal/pytorch/),
[PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html),
[MLX installation](https://ml-explore.github.io/mlx/build/html/install.html), and
[MLX unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html).

## Translate the paper into Patchwork

The paper trains a network `f_theta(s) -> (p, v)`. Search uses `p` to prefer
promising legal moves and `v` to evaluate leaf states. Root visit counts form
the improved policy target `pi`; the final game outcome forms `z` from the
recorded player's perspective. The core loss is value error plus policy
cross-entropy and regularization. Self-play repeatedly generates data with the
current model, trains a new model, and evaluates it. The paper used 800 search
simulations per training move and substantial TPU capacity; this plan will
calibrate Patchwork budgets rather than transplant that number.

Patchwork adaptations that need explicit tests:

1. A player may act again after their own move. At each search edge, convert
   child values to the parent's perspective **only if the active player
   changes**. Special placements can be an immediate continuation by the same
   player. Terminal outcome follows engine scores and finish-order tie-break.
2. Network input must expose both 9x9 boards, buttons, income, time positions,
   the **complete ordered remaining market** and neutral location, catalogue
   patch attributes/shapes, active player, phase, pending/remaining specials,
   bonus owner, and finish order. Use a canonical actor-relative encoding but
   retain enough information to reconstruct the authoritative state. The
   current Gym environment observation shows only the next three patches and
   cannot be used unchanged.
3. A simple first policy head emits 2,026 logits, then masks illegal IDs to
   negative infinity before softmax. Evaluate a structured head (market choice,
   orientation, location, Advance, special cell) only if profiling or learning
   shows a need. Any canonicalization of symmetric actions must preserve an
   exact mapping back to legal IDs and equivalent successor behavior.
4. The primary value head predicts `z in {-1, 0, +1}` from the actor's view.
   An auxiliary normalized final-score-margin head may help learning, but its
   weight must be ablated and it must never silently replace the win objective.
5. PUCT uses a prior over **all legal actions**. The genetic scorer can
   initialize or distill a prior, but it must not permanently hide low-ranked
   legal moves. Root-only exploration noise and stochastic visit-count action
   selection apply during training; evaluation uses deterministic root visits
   and no exploration noise. If full expansion is too expensive, use progressive
   widening with a documented schedule and eventual legal-action coverage.

## Milestones and gates

### 0. Freeze rules, data partitions, and baselines

Deliver: `training/alphazero/` configuration schema, immutable experiment
manifest, seed registry, and a fixed baseline report. Record source/model/genome
hashes, hardware, runtime, PRNG seeds, opponent versions, patch catalogue hash,
and decision time controls. Reserve fresh ranges before use: e.g. 30000-39999
for training, 40000-41999 for development, and 50000-50999 for final promotion.
The specific ranges can change only before data collection; both seats of one
market and every variant of that market stay in the same partition. Standard
unshuffled order gets a separate evaluation stratum, not many “independent”
seeds of the same order.

Gate: verify saved baseline manifests and replay records; pass engine legality, score, tie-break,
special phase, consecutive-turn, cloning, and replay tests. Document any rule
differences from physical Patchwork before claiming game-level strength.

### 1. Measure and accelerate the search substrate

Build a corpus of replayable early/middle/late positions, including special
placement and near-terminal states. Profile legal-action generation, step,
clone, state encoding, network inference, and 16/32/64/128-simulation searches.
Report cold/warm p50/p95, states/s, completed simulations per decision, memory,
and deadline overruns. Profile CPU and available accelerator paths before
choosing one. Optimize authoritative transitions or introduce a parity-tested
fast search state only where a profile proves the return. Preserve exact
legality and scoring; use the exact endgame solver as an oracle where it finishes.

Gate: a fixed-simulation PUCT prototype returns legal actions and correct
backups on synthetic trees and real states. The selected inference/search tier
must fit the declared self-play and interactive budgets. If it does not, improve
the substrate before training a larger model.

Start by replacing per-placement flood fills in the **new search path** with
parity-tested bitboard/cached occupancy descriptors, and eliminate repeated
equivalent successor work. Then benchmark whether a compact immutable search
state beats repeated `PatchworkGame.clone()` without changing rules. Keep the
frozen genetic opponent and historical MCTS implementation unchanged for fair
comparison. Commit a before/after fixture corpus, source fingerprints, and
representative whole-game throughput, not just microbenchmarks.

### 2. Implement and validate the policy/value network

Start with a small model: spatial board encoder plus embeddings/features for
the ordered market and scalar economy/turn state, producing masked policy and
actor-relative value. Compare at least a compact flat-head version and a
cheap structured-policy version only if the latter is justified by a measured
bottleneck. Test board rotations/reflections as augmentation only after proving
the transformed action IDs, patch shapes, and all rules are equivalent.

Train a supervised *bootstrap* on complete games from the frozen genetic and
MCTS agents. Policy labels are their selected legal actions or MCTS visits;
value labels are final outcomes from each recorded actor's perspective. Split
by whole market seed and game, never by position. Include some broader legal
exploration so imitation does not permanently inherit the genetic shortlist.
This stage initializes the network; imitation accuracy is not a strength claim.

Gate: finite outputs and gradients, masks sum to one over legal actions, no
illegal probability, correct actor-perspective labels, replayable checkpoints,
and held-out-development policy/value curves broken down by game phase. Run
small head-to-head tests against frozen baselines before moving to self-play.

### 3. Implement PUCT and search targets

At each node, evaluate the network once, cache its legal prior and value, then
select edges by exploitation plus a prior-weighted exploration bonus. Back up
values through consecutive turns correctly. Persist root visit counts as a
sparse legal-action distribution. Reuse the tree after a played move only after
state identity and memory behavior are verified. Do not use random rollout
values once the learned value is enabled unless separately ablated.

The initial selection form is `Q(s,a) + c_puct * P(s,a) * sqrt(sum_b N(s,b)) /
(1 + N(s,a))`. Define `Q` consistently from the player acting at node `s`;
convert a child's value when the actor changes. Tune `c_puct` and root noise on
development data, including special-placement states and large opening masks.

Run deterministic search tests on two- and three-ply constructed games,
symmetry fixtures, special placements, and exact-solved endgames. Compare fixed
simulation counts and equal wall-clock time against existing MCTS. Measure how
often an action outside the old genetic shortlist wins the search.

Gate: search improves a frozen network's paired development result at the
declared time control, or the extra cost has a diagnosed cause and a revised
budget. More simulations alone are not an exit criterion.

### 4. Close the self-play loop

Each game records, for every decision, the actor-relative encoded state,
legal-action IDs, root visit counts, chosen action, model/search versions, seed,
and action prefix or equivalent replay proof. After termination, attach the
engine winner `z` and final margin from each recorded actor's perspective.
Train the network on `(state, pi, z)` with value MSE and masked policy
cross-entropy; sample by game or phase so long games do not dominate. Keep a
versioned replay buffer and a mix of recent and older positions. Mix opponents
from recent checkpoints and frozen baselines as an anti-collapse experiment,
while tracking pure current-model self-play separately.

Use a small smoke cycle first (end-to-end collection, training, checkpoint,
resume, evaluation), then pilot budgets selected by measured throughput.
Tune search simulations, root noise, temperature schedule, data window, batch
size, and training-to-self-play ratio on development seeds only. No resignation
until it is proven not to corrupt labels; complete games are the default.
Every run writes a heartbeat, percent, games/positions, throughput, ETA, loss,
model version, memory, and stop reason; interruption preserves completed games.

Gate: a full bounded cycle runs without illegal actions, NaNs, label inversions,
duplicate records, or partition leakage; at least one checkpoint improves
against its predecessor in a paired development match. If several checkpoints
only improve training loss, inspect value calibration, coverage, and self-play
diversity before scaling compute.

Pilot schedule: run a 10-minute end-to-end smoke with only pipeline assertions,
then a 30-minute throughput run. Use its measured games/hour and positions/hour
to predeclare a two-hour pilot count and checkpoint cadence. Expand to a
six-hour training job only when the pilot produces valid data and a measurable
strength signal. Runs remain resumable; job length is not a claim of sufficient
training. Use 25-50 paired development markets for frequent checkpoint screens
and at least 200 fresh development pairs for finalist selection, subject to a
pre-run power/runtime check.

### 5. Tune strength and select one finalist

On development markets, ablate the network versus hand value, learned policy
versus GA prior, no search versus PUCT, full legal versus widening, and margin
auxiliary versus win-only. Match wall-clock time and opponent/seeds; publish
simulation counts, action coverage, win rate, score margin, p95 latency, and
confidence intervals. Include frozen genetic, both existing MCTS variants,
previous learned checkpoints, and a small policy-diverse league. Select one
checkpoint and its exact inference/search configuration before final testing.

Gate: the finalist beats the strongest frozen baseline on complete paired
development matches at the target time control, with zero illegal actions and
acceptable latency. A training-curve peak is not the selection rule.

### 6. Fresh held-out promotion and deployment

Run both seats on each untouched promotion market and report paired-bootstrap
95% intervals over market seeds, seat splits, match points, score margin,
latency, simulations, and illegal actions. Target 1,000 fresh seed pairs for
the finalist versus the strongest frozen baseline; calibrate runtime first and
use resumable sub-six-hour chunks if necessary. Predeclare a smaller feasible
target only before opening results. The promotion rule is a lower 95% bound
above 50% match points **and** above zero score margin versus that baseline,
with zero illegal actions and the p95 latency target met. Test standard order
and other opponent types as robustness checks. Results used to retune the model
become development data; the next promotion needs new untouched seeds.

Only then expose the learned agent as the default UI opponent, retaining the
frozen champion and rollback. Verify a complete manual game, consecutive
turns, special placements, and finished-game scoring through the UI.

## Failure responses and decision points

| Observation | Response |
| --- | --- |
| Early search expands too few actions | Profile, speed up transitions/inference, or use tested progressive widening; do not assume the paper's 800 simulations fit. |
| Policy imitates the GA but cannot surpass it | Increase legal-action exploration, use search visits and self-play outcomes, inspect out-of-shortlist wins. |
| Value loss improves but play does not | Audit perspective and masks, calibrate by phase, compare against exact endgames and actual paired games. |
| Self-play collapses to repetitive weak policies | Keep older positions/checkpoints, opponent diversity, controlled root exploration, and rollback to the last validated checkpoint. |
| Accelerator overhead dominates | Use the measured faster inference path, batching or a smaller model; defer architecture growth. |
| Strong agent misses one-second latency | Report it as a slower analysis agent, and distill/search-reduce separately for interactive play. |
| Held-out gate fails | Retain incumbent; inspect losses only after moving those seeds into development and registering a new holdout. |

## First implementation slice

Create a standalone `training/alphazero` package containing (1) a lossless
actor-relative state encoder and action mask, (2) replay round-trip fixtures,
(3) a parity-tested fast geometry/search path, (4) a minimal policy/value
model, and (5) a benchmark that compares CPU/MPS/MLX inference and reachable
PUCT simulations on frozen positions. Do not launch a long self-play run until
this slice passes the correctness and throughput gates.

## References and distinctions

- [AlphaZero paper](https://arxiv.org/pdf/1712.01815), especially the
  policy/value/self-play loss and Methods action masking, root noise, and
  deterministic evaluation sections. The paper's hardware and simulation
  counts are reference points, not local performance promises.
- [AlphaGo Zero paper](https://www.nature.com/articles/nature24270) for the
  precursor to policy/value-guided self-play search.
- Project-specific modules: `src/patchwork/game.py`, `state.py`, `actions.py`,
  `agents/mcts_agent.py`, `agents/exact_endgame.py`,
  `experiments/mcts/value-geometry-100-20260924/`, and
  `experiments/mcts/heldout-balanced-20260918/`.
