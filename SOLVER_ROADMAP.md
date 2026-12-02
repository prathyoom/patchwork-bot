# Toward optimal Patchwork play

The detailed self-play implementation and evaluation gates are in
[`ALPHAZERO_EXECUTION_PLAN.md`](ALPHAZERO_EXECUTION_PLAN.md).

## Two different targets

**Provably optimal play** requires solving every legal continuation from the
starting position, or an equivalent mathematical proof. A high win rate against
the genetic agent cannot establish this. The starting market is shuffled, so
optimal play may still lose from some market/seat positions.

**Strong practical play** means winning reliably against a diverse opponent
pool at an acceptable move latency. Learned policy/value-guided search is the
main path to this target; it does not certify perfect play.

## Current evidence and bottleneck

The 2026-09-24 development screen used 50 shuffled markets and both seats.
Geometry-value MCTS won 79/100 against the genetic agent, versus 67/100 for
legacy MCTS. Its first move faced a mean of 885 legal actions but completed a
mean of 6.02 simulations within the 0.9-second move budget. The search's GA
shortlist permanently removes all but advance plus three placements per market
choice. The value weights are hand-set, not fitted from game outcomes.

## Build order

1. **Exact reference for small endgames.** `solve_endgame` exhaustively searches
   all legal moves with minimax and transposition caching. It chooses a move only
   when every continuation was evaluated. It prioritizes win/loss, then final
   score margin. A state or time limit raises `SolveLimitExceeded`; this is not
   an opening solver. Extend its tests with real late-game positions and use its
   labels to check approximate search and value estimates.
2. **Make search spend time on useful branches.** Profile legal move generation,
   cloning, scoring, and value evaluation. Deduplicate equivalent placements
   where provably safe. Replace permanent GA pruning with a policy prior plus
   progressive action admission, so every legal action can eventually be
   searched. Keep the opponent turn and consecutive-turn semantics exact.
3. **Train a policy/value model from completed games.** Encode both boards,
   resources, time, complete ordered patch market, phase, specials, bonus, and
   active player. Use legal-action masks. Seed policy learning with genetic and
   MCTS decisions, but use final outcomes and score margins for value targets;
   GA action scores are not state values.
4. **Use model-guided self-play search.** PUCT search uses the learned policy as
   a prior and the learned value at leaves. Train from search visit counts and
   terminal outcomes, then repeat against a pool of past versions. This is an
   AlphaZero-style direction, not a guarantee of exact play.
5. **Evaluate at fixed compute.** Compare against genetic, legacy MCTS, and
   previous checkpoints on fresh paired-seat markets. Report win rate, margin,
   latency, legal errors, and uncertainty. Keep development and held-out markets
   separate. Promote only after a fresh held-out result.

PPO is a secondary experiment for a fast standalone policy. The current
`training/train_ppo.py` controls both players through one environment and the
observation exposes only the next three market patches; it is not a fair test of
a single learned agent against the genetic champion. PPO also provides no
optimality certificate. Repair its opponent wrapper and observation before
using it as a comparison.
