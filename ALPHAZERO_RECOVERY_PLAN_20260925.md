# Patchwork AI strength recovery plan — 2026-09-25

## Objective and scope

Build the strongest **measured** Patchwork agent we can support, with a one-second
interactive time control and an optional, separately ranked analysis time control.
The authoritative target is this repository's game engine until its rules are
checked against physical Patchwork. A "world's best" claim requires results
against strong external agents or a recognized public benchmark; local wins alone
cannot establish it.

This is the follow-up to `ALPHAZERO_EXECUTION_PLAN.md`. The learned checkpoint
failed the development gate. Its two-hour pilot, long self-play job, and
promotion test remain gated. The frozen geometry-value MCTS is a separate,
playable local incumbent; its result does not count as an AlphaZero promotion.
Keep the existing checkpoints, replay, source hashes, and opponents intact.

## Historical evidence at the decision point

| Evidence | What it says |
| --- | --- |
| `experiments/alphazero/development-screen-20260924/final.json` | Learned PUCT: 10 wins, 40 losses over 25 seat-swapped development markets; 0.20 paired match points, −17.54 mean score margin, 917 ms decision p95, zero illegal actions. |
| `experiments/alphazero/policy-only-screen-20260924/final.json` | The same network with one simulation scored 0.04; search helps substantially but does not make it competitive. |
| `experiments/mcts/value-geometry-100-20260924/final.json` | Geometry-value MCTS scored 0.79 against the genetic opponent over 50 development markets. This is a stronger local teacher/candidate, but a different examined seed set and not a direct match against learned PUCT. |
| Bootstrap replay and fit | 966 complete games, 39,759 positions, 10,001 total optimizer updates on a static cache. 3,918 positions took exploratory legal moves; their policy target is the randomly chosen action. There are no held-out prediction or calibration curves in the trainer. |
| Development decision records | First candidate search value is positive in 31 of its 40 eventual losses. Early moves average about 777 legal actions, 1,814 completed simulations, and 88 root actions with visits. This warrants value-calibration and action-coverage tests; it does not by itself prove a sign bug. |

Two code findings require direct tests: `collect_bootstrap_game` uses a one-hot
policy target for random exploratory moves, and `_add_root_noise` changes root
ranking without updating `prior_by_action`, which `_expand_one` uses for PUCT.
The latter affects future noisy self-play; evaluation runs without root noise,
so it does not explain the current 0.20 result on its own. The flat 2,026-logit
policy head and small replay set are plausible learning bottlenecks, not yet
proven causes. More simulations or more optimizer steps alone are not a remedy.

## 2026-09-25 execution update

The recovery pass made and tested these changes:

- Root Dirichlet noise now updates the edge priors used by PUCT, not only the
  root ranking.
- Exploratory bootstrap moves keep the teacher distribution as the policy
  target; old replay without target provenance falls back to the saved teacher
  action.
- Training and validation split by complete market seed (`seed % 10 == 0` is
  validation). Validation logs policy cross-entropy/top-1 and value
  MAE/MSE/sign accuracy at each checkpoint. Geometry-teacher examples receive
  three-times replay sampling weight in training only.
- Geometry MCTS is selectable in the normal UI as “MCTS · geometry value.”
  This is the measured incumbent while learned checkpoints remain unpromoted.

Focused regression checks passed (45 Python tests and the production UI build).
A manual browser game used seed 7, selected “MCTS · geometry value,” submitted a
legal first move, and confirmed the opponent bought a patch and returned control
with updated market and board state.

The fresh geometry-teacher collection completed 400 games and 17,097 positions
in 24.5 minutes. The augmented replay contained 1,228 games and 82,114 cached
training positions. The fresh MLX fit stopped at 2,952 updates after several
held-out regressions. Its best policy cross-entropy was 2.463 at step 1,500;
value MAE continued to improve to 0.729 at step 2,500 while policy loss and
value MSE worsened. This split signal made checkpoint selection by loss alone
unsafe.

Paired development screens used the same 25 fresh shuffled-market seeds for
the step-500 and step-2,500 checkpoints against Genetic, then another 25 fresh
seeds for step 2,500 against geometry MCTS:

| Candidate and opponent | Paired points (95% interval) | Wins–losses | Mean score margin | Decision p95 | Illegal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Augmented step 500 vs Genetic | 0.20 [0.10, 0.32] | 10–40 | −14.44 | 918 ms | 0 |
| Augmented step 2,500 vs Genetic | 0.28 [0.16, 0.40] | 14–36 | −12.54 | 918 ms | 0 |
| Augmented step 2,500 vs geometry MCTS | 0.12 [0.04, 0.22] | 6–44 | −13.60 | 918 ms | 0 |

Geometry MCTS remains the strongest measured local agent: 326–74 over 200
fresh paired development markets against Genetic (0.815 paired points, 95%
interval [0.7775, 0.85], +8.94 mean score margin, 922 ms p95, zero illegal
actions). This is development evidence, not promotion or an external
“world's best” result. The untouched 50000–50999 promotion seeds remain closed.

**Decision:** the geometry-teacher batch did not make learned PUCT competitive.
Keep geometry MCTS as the local playable choice. Do not scale self-play or open
promotion seeds. The next learned-agent experiment should change the
representation and value target, not just add optimizer steps:

1. Add a shared legal-action scorer using patch, placement/resulting-board,
   market, resource/time, and special-placement features. Preserve complete
   legal-action coverage and deduplicate equivalent successors consistently.
2. Compare terminal outcome value with an exact current-score/income baseline
   plus a learned opportunity residual. Audit actor perspective and value
   calibration by phase before using it for search.
3. At matched one-second budgets, ablate learned versus geometry policy priors
   and learned versus hybrid value. Require a paired development gain against
   both Genetic and geometry MCTS before another self-play cycle.

## Stage 1 — Reproduce and audit the failed checkpoint

1. Freeze the failed checkpoint, replay, exact search configuration, genetic and
   geometry baselines, engine/catalogue hashes, and examined seeds in a new
   immutable diagnostic manifest. Preserve the 50000–50999 promotion range.
2. Replay representative wins and losses. Compare final scores, legal masks,
   active-player perspective, consecutive turns, pending special placements,
   neutral marker, market order, tie-breaks, action IDs, and equivalent actions
   against the authoritative engine. Test small exact-solved endgames as oracles.
3. Add invariant tests for PUCT root-noise normalization and propagation,
   actor-aware backup, repeated-state merging, visit redistribution, deadline
   behavior, and visit-target legality. Measure the noisy and noise-free paths.
4. Split *training-range* bootstrap games by whole market seed for diagnostic
   training/validation sets. Report policy cross-entropy, teacher-action top-k
   recall, value error/calibration, and outcome/margin prediction by game phase,
   teacher, legal-action count, seat, and move number. Compare train versus
   validation curves and checkpoints across training steps. Keep development
   markets for playing-strength decisions, not gradient updates.
5. On saved development games, compare root value to actual outcomes and locate
   the first large decision divergence versus the genetic and geometry agents.
   Record candidate rank, prior mass, visit count, available alternatives, and
   search depth. Use these as case studies, not a new tuning set for labels.

**Gate:** reproducible checkpoint and game replay; all search/label invariants
pass; a short diagnostic report identifies whether policy, value, search, or
multiple components are failing. Any discovered rules or perspective bug is
fixed and regression-tested before model tuning.

## Stage 2 — Repair the policy/data path and build a strong teacher

1. Fix root noise so the actual expanded edge prior and PUCT score use the
   perturbed root distribution. Test normalization and deterministic replay.
   Reassess Dirichlet concentration for the large variable legal set; measure
   effective exploration rather than copying a Go constant.
2. For bootstrap exploration, retain the exploratory transitions and outcome
   labels, but train the policy on the teacher distribution for that state or
   exclude that position from policy loss. Never reward the random action as
   an expert choice. Keep target provenance and allow separate loss weights.
3. Collect new paired-seat teacher games using the strongest *frozen* local
   geometry agent, plus genetic and legacy MCTS for diversity. Preserve full
   legal masks, teacher choice/visits, search budget, chosen move, final outcome,
   and market seed. Keep each market in one split. Audit class and phase balance.
4. Benchmark simple policy baselines on the same replay: legal-uniform,
   genetic-prior, geometry-teacher imitation, and the current flat network.
   Do not let accuracy on easy forced moves dominate reporting.

**Gate:** a repaired policy improves market-disjoint validation metrics on
nontrivial choices and clears a paired development screen against the frozen
genetic opponent. If it cannot, proceed to Stage 3 without scaling collection.

## Stage 3 — Improve the representation and search, one variable at a time

1. Compare the flat action head with a legal-action scorer that explicitly
   represents the chosen patch, orientation/placement, resulting board shape,
   resource/time effects, market context, and special-patch phase. Score all
   legal actions or use a measured hierarchical selector with eventual legal
   coverage. Deduplicate equivalent successors consistently for priors and
   training targets. Keep a small, fast network first.
2. Compare terminal-outcome value with an exact-accounting-plus-learned-residual
   value, and with a geometry-value hybrid. The exact component uses current
   score and remaining income markers; the residual captures market and board
   opportunity. Do not equate genetic action scores with state win probability.
3. Ablate policy, value, and search independently at matched wall time:
   learned versus genetic/geometry prior, learned versus geometry value,
   full legal versus widening, and no-search versus PUCT. Report root action
   coverage, teacher/exact move rank, completed simulations, depth, p95 latency,
   and paired results. Correct optimistic or poorly calibrated values before
   increasing search budget.
4. Try [Gumbel-style root action selection](https://openreview.net/pdf?id=bERaNdoegnO)
   only if policy quality and the action
   coverage study show that the current PUCT/widening schedule wastes a small
   budget. It is an experiment with its own matched-time ablation, not a default
   replacement.

**Gate:** one version beats the best frozen local agent on a meaningful paired
development screen at the one-second control, with zero illegal actions and
p95 decision time at most one second. If a slower version alone wins, retain it
as an analysis agent and continue a separate interactive track.

## Stage 4 — Close the self-play loop only after a competitive base exists

1. Run a complete 10-minute smoke, then a 30-minute sustained pilot. Use
   current-model search visits and terminal actor-relative outcomes, with
   exploration noise and temperature confined to training. Pin one model per
   game. Include a controlled fraction of games against frozen strong agents
   and prior checkpoints to detect collapse; keep pure self-play separately.
2. Use a game/market-aware replay sampler with recent and older data. Log
   policy/value validation, calibration, opponent mix, draw/win/score trends,
   action diversity, phase balance, memory, and position throughput. Evaluate
   each candidate against its parent and the frozen geometry agent before it
   becomes the next generator.
3. Permit a two-hour pilot and later six-hour resumable jobs only after the
   previous gate shows a real paired strength gain. Keep `caffeinate`, a hard
   wall-clock stop no greater than six hours per job, atomic records, progress
   percentage, throughput, ETA, checkpoint hashes, and a local dashboard.

**Gate:** repeated cycles improve paired play against the parent and frozen
geometry agent, not just training loss. Stop and diagnose any collapse or
replay/label corruption.

## Stage 5 — Selection and credible strength claim

1. Predeclare the final model, code hash, search budget, time control, opponent
   versions, and seed sets. Use short 25–50-pair development screens to reject
   poor candidates, then at least 200 fresh development market pairs for a
   finalist against genetic, geometry MCTS, earlier learned versions, and a
   policy-diverse pool. Report both seats and seed-paired intervals.
2. Open the untouched 50000–50999 promotion markets once for that finalist.
   Target 1,000 seat-swapped pairs in resumable jobs, subject to a pre-run
   runtime/power check. Promotion needs the paired 95% lower bound above 0.50
   match points and above zero score margin against the strongest frozen local
   agent, zero illegal moves, and the declared latency gate. Register a new
   holdout after any retuning on opened promotion results.
3. For a public "world's best" claim, identify independent Patchwork engines
   or a public competition with compatible rules and time controls, and run
   independently reproducible matches. Until then say "strongest measured in
   this repository under the declared protocol." Offer the promoted agent in
   normal game setup, retain the previous agents and rollback, and manually
   verify a complete UI game.

## Decisions requested from the owner

The plan can begin with the existing assumptions. Before committing to large
runs or a public strength claim, choose:

1. **Primary time control:** default is at most one second per move for normal
   play, with a separate slower analysis agent if it wins more.
2. **Total compute budget:** default is the local M4 Pro only, up to six hours
   per individual job; specify the total number of machine-hours or whether
   rented/cloud compute is acceptable.
3. **Claim target:** default is strongest measured against this repository's
   agents under its current rules. A cross-platform/world claim needs agreed
   external opponents and confirmation of physical-rule parity.

These choices affect scaling and final claims. The completed local recovery
work used the defaults above; no additional input is needed for a bounded
architecture prototype. Confirm compute scope and external-opponent/rule
parity before any cloud spend, large training campaign, or public strength
claim.
