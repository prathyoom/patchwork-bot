# Patchwork state-value model for MCTS

Date: 2026-09-21. Status: implementation plan, not an executed experiment.

## Objective and scope

Build a fast, explainable evaluator of a complete position that estimates final
score advantage for MCTS. Include both boards, buttons, income, time, ordered
market, turn ownership, leather patches, and the 7×7 race. Demonstrate stronger
play under equal end-to-end move-time budgets before replacing the playable model.

Implement exact accounting first, then geometry and market features, then fit
residual values. Measure search changes separately. A neural network and full
packing solver are outside the initial scope. The earlier genetic training plan
is preserved in `GENETIC_COEVOLUTION_PLAN_20260917.md`; `MCTS_PLAN.md` provides
historical MCTS context. Creating this document does not launch training.

## Implementation status (2026-09-21)

The first vertical slice is implemented and validated:

- `state_value.py` provides the versioned exact baseline, deterministic residual
  features, bounded utility, explanations, JSON artifact loading, and read-only
  evaluation. `value_model="state_value"` is opt-in in `MCTSConfig`; legacy
  MCTS remains the default.
- `_value_geometry.py` provides cached 81-bit occupancy masks, distinct shape
  placement masks, fit/coverage statistics, component descriptors, and 7×7
  descriptors. Its fit counts are checked against engine geometry.
- `benchmark_state_value.py`, `collect_value_positions.py`, and
  `fit_state_value.py` provide replayable fixtures, seed-based fitting splits,
  regularized residual fitting, artifact export, and latency reporting.
- `run_mcts_elite.py` accepts `--candidates state_value --value-artifact PATH`
  and records the artifact hash in the manifest. This path has completed a
  paired two-game smoke run. It is not promotion evidence.
- In the opt-in state-value mode, root special placements now evaluate legal
  successor states within the move deadline and retain the existing contact
  heuristic as a deterministic fallback. Legacy special ranking is unchanged.
- Focused contracts and the repository suite pass: 80 tests. The benchmark
  smoke measured about 4.4 ms per evaluator call on six early/middle/late
  fixtures after cache warm-up; this is an engineering smoke measurement, not
  a release gate. The current repository total is 81 tests after the special
  placement contract was added.

The remaining unchecked work is deliberate: larger policy-diverse position
collection, fitted-artifact prediction reports with sufficient held-out seeds,
special-placement value search, diverse shortlist ablations, and fresh paired
promotion evaluation. No candidate has been promoted by this implementation.

## Verified current implementation

- `src/patchwork/state.py` contains both player states, circular market and neutral
  index, active player, last mover, phase, remaining/pending specials, bonus owner,
  turn count, and finish order.
- `rules.py` defines score as buttons minus twice empty cells plus the earned
  seven-point bonus. Income markers end at time 53.
- `game.py` adds purchased income before paying crossed income markers. Advance
  awards buttons for actual movement, clipped at the end of the time track.
- `agents/mcts_agent.py` evaluates nonterminal leaves using score difference,
  0.55 times remaining income difference, hole penalties, and a small time term,
  then applies tanh with scale 18. Backups use the root player's perspective.
- Genetic-guided shortlists restrict search. Root special placements bypass MCTS
  and use a contact heuristic. Evaluate improvements to these independently.
- `_genetic_geometry.py` has reusable orientation/shape caches; `genetic_agent.py`
  has component and next-three-patch fit helpers. Preserve legacy scorer behavior.
- `scripts/run_mcts_elite.py` needs model-artifact and MCTS-opponent support for
  this comparison. Its hard-coded historical holdout range is not automatically
  an unused test set.

## 1. Mathematical contract

For player p, use an exact baseline in final-score units:

```text
B(s,p) = buttons - 2 * empty_cells + earned_bonus
       + income * count(income markers strictly after player.time)

R(s,p) = expected remaining improvement over B(s,p)
S_hat(s,p) = B(s,p) + R(s,p)
D_hat(s,p) = S_hat(s,p) - S_hat(s,1-p)
```

Existing income will be collected during a completed game under these rules.
Count it at full weight. The residual estimates additional filled cells, future
purchase costs, income from future purchases, Advance receipts, and an unclaimed
bonus. It is policy-dependent, not an optimal-play value or guaranteed bound.

Accounting invariants:

- Read constants from the rules module rather than duplicating marker lists.
- Paying existing income transfers future payouts into buttons without changing B.
- A purchase of area A, cost C, and income I changes B by `2*A - C + I*N`, before
  new bonus/special-placement gains. N counts markers after the pre-purchase time,
  including markers crossed on this move. Verify using engine transitions.
- Advance changes B by actual movement buttons. Placing a leather patch adds two
  points, plus seven if it newly earns the bonus.
- Empty cells are already penalized. Geometry estimates recoverable space; do not
  subtract another exact two points per cell that cannot be filled.
- Earned bonuses belong only in B; future bonus estimates vanish once claimed.
- Pending specials belong to the current actor and are future gains until placed.
  Keep them separate from placed leather patches and unclaimed race opportunities.
- Terminal residuals are zero. Use engine winner and finish-order tie-break rules.

Start with shared player-relative weights: `R(s,p) = w · features(s,p)`, where
features can inspect both players. Subtract the two estimates for antisymmetry.
Never fit free coefficients for the exact baseline terms.

Use a separate bounded-utility adapter. First retain the current terminal utility
and nonterminal scale to isolate leaf changes. The current terminal margin bonus
is a preference for margin, not pure win probability. Later test tanh(D_hat/tau)
with development-calibrated positive tau and exact terminal ±1 as a separate
variant. Recalibrate exploration if utility scale changes. Phase-dependent
uncertainty is optional and must be validated.

## 2. Feature specification

Document each feature's definition, units, clipping/scaling, runtime cost, and
explanation label. Initial hand weights are provisional.

| Group | Features and interpretation |
| --- | --- |
| Opportunity | Own/opponent remaining time, marker count, distance to next payout, active player; time enables actions rather than providing fixed points |
| Geometry | Empty-component sizes, singletons, small cavities, narrow cells/corridors, largest empty region |
| Shape compatibility | Fit/no-fit and capped distinct placement counts for every remaining patch on each board, using all unique orientations |
| Coverage | Union of empty cells coverable by remaining regular patches; uncovered cells require specials or remain empty |
| Flexibility | Diversity of useful fitting patches and saturated/log placement counts, avoiding unlimited reward for equivalent placements |
| Economy | Affordable useful choices, cost shortfalls, imminent funding, possible Advance receipts |
| Market access | Circular offset from neutral token, next-three membership, opponent fit and affordability; distant patches are uncertain opportunities |
| Tempo | Affordable moves retaining the turn, time gap, end-track movement clipping; use actual engine tie rules |
| Specials | Pending count, unclaimed markers, relative reachability, repairable holes; separate certain pending gains from speculative race gains |
| 7×7 race | Missing and uncovered cells in all nine windows, feasible completion opportunities, and opponent progress |

Zero regular-patch coverage proves a cell cannot be filled by a future regular
patch: occupancy only increases and market patches disappear. Nonzero coverage
is merely optimistic possibility. Individually fitting placements can overlap;
do not sum their benefits as if all can be purchased and placed together.

A small cavity matching an accessible patch can be better than a larger cavity
that nothing fits. A leather placement completing 7×7 can beat filling the most
enclosed singleton. Include explicit fixtures for these cases.

Limit initial interactions to fillability × remaining time, affordability ×
active-player status, repairability × special access, and bonus progress ×
opponent progress. Future-action features must vanish when those actions are
impossible, including a finished player with no pending specials.

Defer bounded greedy packing or local packing search until profiling and ablation
show a need. Never describe an approximate packing estimate as optimal.

## 3. Proposed implementation

- `src/patchwork/agents/state_value.py`: configuration, exact baseline, feature
  extraction, residual prediction, utility conversion, explanations.
- `src/patchwork/agents/_value_geometry.py`: bitboard descriptors, fit and coverage
  primitives; reuse existing shape helpers without changing legacy semantics.
- `tests/test_state_value.py`, `tests/test_value_geometry.py`: behavior contracts.
- `scripts/benchmark_state_value.py`: frozen-state prediction/latency report.
- `scripts/collect_value_positions.py`: replayable training-position collection.
- `scripts/fit_state_value.py`: regularized fitting and versioned artifact export.

API sketch:

```python
evaluate_state(game, perspective, config, *, explain=False) -> ValueEstimate
# predicted_margin, bounded_value, optional named contributions
```

The hot path avoids verbose dictionaries. Explanations show both baselines,
residual contributions, margin, utility transform, model/feature version, and
approximation mode. Evaluation must be finite, deterministic, and read-only.
Add opt-in evaluator configuration to MCTSConfig and retain the legacy evaluator.
Reject incompatible artifacts, missing features, or nonfinite weights clearly.

## 4. Performance design

- Encode occupancy as an 81-bit Python integer. Precompute legal-shape placement
  masks by catalogue; deduplicate symmetric placements for feature counting.
- Compare mask results with engine fits/placements before relying on them. Do not
  change action IDs or legacy shortlist slots as part of this optimization.
- Cache board-only geometry by immutable occupancy; fits also require a shape or
  catalogue fingerprint. Do not cache by mutable object identity or patch ID alone.
- Bound caches and keep economics/market access separate. A full-value cache, if
  added, must include all relevant state and model version; prefer smaller caches.
- Profile cold/warm latency, memory, cache hits, feature time, completed simulations,
  and whole-move deadline overruns, including initialization and fallback paths.
- If full-market features are too expensive, use a frozen explicit approximation
  mode. Do not silently vary feature meaning as the deadline approaches.
- Check deadlines between bounded expensive operations and keep a legal fallback.

Provisional targets: evaluator time ≤10% of matched legacy simulation time on the
frozen fixture set; p95 whole decisions ≤1 second on the target machine with the
existing 0.90-second search budget. Report p99/max and overruns. These are measured
engineering gates, not guarantees.

## 5. Milestones and exit gates

### A. Exact evaluator and baseline

- [ ] Freeze existing model/search configuration and source fingerprints.
- [ ] Save replayable development positions covering early/middle/late games,
  special phases, and endings; retain action histories and seed provenance.
- [ ] Implement exact baseline, provisional cheap residual, explanation API,
  and opt-in leaf integration without changing pruning or rollout behavior.
- [ ] Pass accounting, terminal, perspective, and state-isolation tests.

Exit: runnable, inspectable evaluator with legacy behavior still available.

### B. Geometry and access

- [ ] Implement verified bitboard geometry, fit masks, and coverage.
- [ ] Add economy/access, tempo, specials, and bonus features incrementally.
- [ ] Profile each group; defer costly or redundant features.
- [ ] Demonstrate equal-area boards distinguished by actual remaining shapes,
  and disappearance of opportunity when the relevant patch leaves the market.

Exit: documented features, correctness evidence, measured per-group cost.

### C. Residual fitting

- [ ] Collect completed games from a versioned mix of frozen genetic/current MCTS
  policies and limited legal exploration. Log policy and search budget.
- [ ] Label states with final_score[p] minus B(state,p), plus final margin/winner.
  Labels describe the continuation policy; they do not establish optimal value.
- [ ] Split by market seed/game family before fitting. Both seats, all positions,
  repeated continuations, and symmetry variants stay in one partition.
- [ ] Stratify phase sampling and weight games so longer games do not dominate.
- [ ] Fit standardized regularized linear residuals and the limited interactions.
  Fit normalizers on training data only; use NumPy if sufficient.
- [ ] Report held-out development margin MAE/RMSE and winner accuracy by phase.
  Report probability calibration only if actually fitting win probabilities.
- [ ] Compare exact-accounting-only, hand-weighted, and fitted baselines. Inspect
  impossible-opportunity cases and contribution breakdowns before gameplay tests.

Exit: versioned artifact and prediction report; prediction improvement alone
is not evidence of stronger MCTS play.

### D. Controlled search changes

- [ ] Compare old/new leaf values with identical shortlist, rollout, utility
  convention, simulation cap, and wall-clock budget.
- [ ] Separately evaluate root special successors with the new value function.
  Handle multiple pending specials with bounded search, not Cartesian expansion.
- [ ] Separately test a bounded diverse shortlist covering existing top placements,
  cavity repair, 7×7 progress, and flexibility. Deduplicate and retain legal Advance.
- [ ] Ablate additions independently and in combination. Keep root selection and
  backup conventions fixed unless explicitly testing a separate candidate.
- [ ] Tune changed utility/exploration scales on development data only.

Exit: attributable strength/latency evidence for each change.

### E. Evaluation and release

- [ ] Extend runner for frozen MCTS opponents, artifact hashes, feature modes,
  evaluator telemetry, and matched end-to-end budgets.
- [ ] Run correctness smoke games, calibration, then paired-seat development
  comparisons against existing MCTS and the frozen genetic agent.
- [ ] Freeze one candidate before opening a fresh holdout.
- [ ] Complete the protocol below or label results inconclusive.
- [ ] Retain rollback. If exposing a pre-promotion version, label it experimental
  in the main opponent selector. Verify a complete manual game, repeated turns,
  special placements, terminal results, and responsive thinking/error states.

Exit: reproducible artifacts and evidence-qualified playable release status.

## 6. Required validation

Test mathematical and gameplay behavior, not copies of implementation formulas:

1. Payout conservation; multi-marker purchase; purchased income paid immediately;
   clipped Advance and purchases near time 53.
2. Terminal/tied-score finish order; negation under perspective swap; equivalent
   predictions under consistent relabeling of players.
3. Rotation/reflection invariance; empty/full boards, singleton/corridor/edge
   cavities; bitboard fits and coverage matching engine-derived results.
4. Exact cavity match present versus absent from market; overlapping fit options
   not treated as additive packing guarantees.
5. Different income timing/market order with identical boards/buttons; insufficient
   funds; competing opponent access; a finished player.
6. Pending specials at time 53, multiple specials, and bonus-completing placements.
   Engine phase, not token position alone, determines termination.
7. No duplicate bonus/empty-cell accounting and no future bonus after it is claimed.
8. Consecutive turns and tied time positions follow actual active-player rules.
9. Cached/uncached equivalence across markets/catalogues; caller state unchanged.
10. Legal deadline fallbacks. Deterministic decision tests use nonbinding deadlines;
    wall-clock-limited runs are hardware-sensitive, not bitwise reproducible.

Run targeted tests per milestone and the full repository suite for integration.
Use PYTHONPYCACHEPREFIX=/private/tmp/patchwork-pycache in this environment.
Run UI checks when UI code changes. This document-only change requires no game
suite or training run.

## 7. Experiment protocol and promotion

Before substantial execution, persist a manifest containing source/model/opponent
hashes, feature schema, budgets, worker count, hardware, seed partitions, maximum
wall time, stopping rule, and metrics. Inspect historical manifests before choosing
seeds. Old promotion ranges and interrupted holdouts are not automatically fresh.
Replace the runner's hard-coded seed-range restriction through an explicit new
registration; reject overlaps with training/tuning seeds.

Primary matchup: candidate versus frozen current MCTS, identical market seeds
in both seats and equal per-move wall time. Secondary: frozen genetic opponent.
Matched-simulation tests are diagnostics. Report engine match points, score
margin, seat/opponent splits, illegal actions, p50/p95/p99/max latency, overruns,
and simulations. Bootstrap whole market-seed pairs, not correlated individual games.

Proposed gates, finalized before holdout:

- Zero illegal actions or unresolved correctness failures.
- Primary matchup: 95% paired interval lower bound above 50% match points and
  above zero mean score margin.
- Genetic non-regression: predeclare an acceptable margin (proposed five percentage
  points in match points versus old MCTS); evaluate both on common paired markets
  and report uncertainty on their difference.
- Meet declared interactive latency targets and disclose maximum overruns.
- Determine sample size from development pair variance and the smallest meaningful
  improvement, then freeze it. Incomplete or statistically inconclusive results
  retain the baseline; smoke results never establish promotion.

Do not select candidates or stop upon significance by repeatedly inspecting
holdout outcomes. Retuning after holdout makes those seeds development data;
use a fresh confirmation partition afterward.

Long runs need measured-throughput planning, a hard wall-clock cap, and shutdown/
export reserve. Use caffeinate on macOS. Persist percent complete, completed/total
pairs, throughput, elapsed time, ETA, deadline remaining, and heartbeat. Preserve
resumable records and label interrupted evidence explicitly.

## Completion checklist

- [ ] Exact accounting and documented residual feature contract.
- [ ] Fast evaluator with readable contribution breakdowns.
- [ ] Versioned weights, normalizers, partitions, and reproducible reports.
- [ ] Separate evidence for leaf, special-placement, and shortlist changes.
- [ ] Correctness, latency, paired gameplay, and manual integration gates recorded.
- [ ] Explicit promoted, experimental, failed, or inconclusive status and rollback.
