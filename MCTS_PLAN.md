# Patchwork MCTS plan

Updated: 2026-09-18. The implementation, calibration, development screen, UI
integration, and a partial holdout were executed. The holdout was intentionally
stopped at the user's request before promotion.

## Objective

Build a practical Monte Carlo Tree Search opponent that improves on a frozen
GeneticAgent baseline at a usable decision latency. Keep each local experiment
within six hours, including worker shutdown and result export. A small candidate
screen selects configurations for further evaluation; it does not establish a
new champion.

## Current implementation and evidence

Implemented:

- `src/patchwork/agents/mcts_agent.py`: adversarial UCT with cloned game states,
  genetic placement shortlists, shallow stochastic rollouts, and a heuristic
  leaf value. Values use the root player's perspective; selection uses the
  actual active player, allowing consecutive turns by the same player.
- `scripts/run_mcts_elite.py`: three fixed configurations, shared shuffled market
  seeds, both seats, process workers, atomic status snapshots, and final results.
- `scripts/monitor_mcts.py`: local dashboard with completion percentage, game
  counts, ETA, standings, and last update time. Throughput is in status JSON but
  is not rendered. The `current` field describes the most recently completed
  game, not all active worker jobs.
- `tests/test_mcts_agent.py`: two tests covering legal action/search reporting and
  same-seed action reproducibility on small searches. These do not establish
  full-game correctness, deadline behavior, or strength. Tests were inspected,
  not rerun for this documentation update.

The recorded screen in
[`experiments/mcts/elite-20260918/final.json`](experiments/mcts/elite-20260918/final.json)
completed **12/12 games (100%) in 58.97 seconds**, about 12.2 games/minute with
three workers. Each candidate played market seeds **2400 and 2401** from both
seats. Recorded results:

| Candidate | W-D-L | Match points | Mean score difference | Mean decision time |
| --- | --- | --- | --- | --- |
| balanced | 4-0-0 | 100% | +8.75 | 541 ms |
| fast | 3-0-1 | 75% | +13.25 | 329 ms |
| deep | 3-0-1 | 75% | +3.25 | 852 ms |

Decision times above are averages of per-game means, not latency percentiles.
`balanced` and `fast` were exported as provisional elites. Two market seeds per
candidate are insufficient for promotion or reliable runtime extrapolation.

The run metadata identifies its opponent only as `GeneticAgent default genome`.
The current loader defaults to `experiments/coevolution/smoke-20260917/champion.json`,
with an environment override and bundled fallback. The exact resolved genome
was not saved in this run, so these results must not be attributed to a different
or newer coevolution champion.

### Existing candidate parameters

| Candidate | Simulations | Exploration | Placements per market choice | Rollout steps | Soft move budget |
| --- | --- | --- | --- | --- | --- |
| fast | 12 | 0.70 | 2 | 3 | 0.65 s |
| balanced | 24 | 1.15 | 3 | 5 | 0.85 s |
| deep | 36 | 1.55 | 4 | 7 | 1.10 s |

Beam width applies per available market choice, not to the whole action set:
normal nodes can retain advance plus up to three times the beam width in purchase
placements. Rollout depth counts engine steps, including special placements.

## Priority 1: Correctness and reliable experiment control

Complete these gates before increasing the experiment size.

1. **Correct the rollout preference.** `GeneticAgent._shortlist()` puts advance
   first and then groups placements by market offset. The rollout chooses
   `actions[0]` with 72% probability, so its preferred action is advance whenever
   available, not the best genetic action. Explicitly rank the retained legal
   actions or use a documented genetic rollout policy. Compare the corrected
   policy with the existing one on development seeds at matched compute budgets.
2. **Align terminal outcomes.** The runner currently treats equal scores as draws,
   while the engine resolves score ties using finish order. Use the terminal
   transition's winner in match scoring. Make terminal search values agree with
   that winner and document how score margin contributes. Keep all stored values
   in root-player perspective and retain actual-player selection signs.
3. **Cover special placements and state isolation.** Current MCTS takes the first
   legal special placement without searching alternatives. Establish this as an
   explicit baseline, then compare a small geometry-ranked shortlist. Test
   consecutive turns, special-placement ownership, finish-order ties, terminal
   states, forced advance, legal fallback, and unchanged caller state after search.
4. **Make time limits measurable.** The move timer starts after root shortlisting;
   expensive selection, expansion, and fallback can overrun it. Time the entire
   decision and check remaining time before expensive operations. Record actual
   overruns and simulation counts; describe the move budget as soft unless an
   enforced end-to-end bound is demonstrated. Validate finite, valid configuration
   values, including time budget, exploration, and rollout depth.
5. **Stop workers at the experiment deadline.** `shutdown(wait=False,
   cancel_futures=True)` does not stop running jobs. Add cooperative cancellation
   and a bounded terminate/join fallback. Handle Ctrl+C and worker exceptions,
   preserve completed records, and export an explicit stop reason. Test this with
   deliberately slow jobs and verify no workers remain after shutdown.
6. **Persist reproducible, resumable evidence.** Save immutable job IDs, market and
   agent seeds, resolved guide/opponent genomes and hashes, source hashes or commit,
   environment, worker count, and all search parameters. Persist each completed
   game, resume without duplication, and use a fresh directory for each experiment.
   Schedule candidates in interleaved seed/seat blocks so a cutoff is less biased.

Acceptance: targeted regression tests pass, complete smoke games have zero illegal
actions, cancellation preserves results and stops workers, and fixed-simulation
searches reproduce with the time cap nonbinding. Fixed random seeds alone do not
make wall-clock-limited searches reproducible.

## Priority 2: Measure search quality and cost

Instrument normal and special decisions separately. Record mean/p50/p95/max
latency, completed simulations, expanded root actions, deadline hits, legal-action
counts, and time spent shortlisting, cloning, and rolling out. The current files
cannot establish these distributions.

Use development states spanning early, middle, and late play to compare:

- Corrected rollout policy versus the current advance-biased policy.
- Existing leaf estimate versus an estimate using remaining income opportunities
  and board geometry. Keep score/value scales explicit when tuning exploration.
- Fixed beams versus progressive widening, which can admit additional placements
  as visits grow instead of permanently excluding them.
- First-legal versus ranked special placements.

Change one factor at a time. Compare strength at equal wall-clock budgets as well
as fixed simulation counts; more simulations are useful only if they improve
play. Profile before optimizing and require action/value parity for changes
intended solely to improve speed. Tree reuse and caching follow only if profiles
justify them and state identity includes all rule-relevant fields.

## Priority 3: Staged evaluation and promotion

1. **Calibration:** after correctness fixes, rerun all three configurations on at
   least 10 fresh development seeds, both seats (60 games). Keep 2400–2401 as
   historical screen seeds. Freeze and record the baseline and guide genomes.
2. **Development screen:** target 100 shared development seed pairs per candidate
   if calibration supports the budget. Rank by match points, then mean score
   difference, then latency. Compare only complete paired games on the same seed
   set; show incomplete games separately. Retain at most two finalists.
3. **Freeze:** select one promotion candidate using development results, freeze
   its parameters and sources, and register the evaluation seeds and decision
   rule before opening promotion results.
4. **Held-out gate:** reserve `evaluation/evaluate.py`'s `HELD_OUT_SEEDS`
   (10000–10999) for promotion, after checking prior use. Target all 1000 market
   seeds from both seats (2000 games against the frozen baseline). If any seeds
   have already influenced tuning, register a fresh disjoint holdout instead.
   Use the same terminal-winner convention as the engine. Report match points,
   score margins, per-seat results, and 95% confidence intervals resampling whole
   seed pairs. Require the lower interval bound for match points to exceed 50%
   and the lower bound for mean score difference to exceed zero. If the time
   budget prevents sufficient evidence, record the result as inconclusive.
5. **Practical gate:** proposed interactive target is p95 end-to-end decision time
   at or below one second on the intended machine, with max latency and deadline
   overruns disclosed. Verify standard and shuffled market orders and secondary
   baselines; do not claim general superiority from a single opponent matchup.

A top-two finish or two completed games grants only screen eligibility. It is
not a promotion criterion. Keep the existing champion if any gate fails. If
held-out findings are used to retune, treat those seeds as development data for
subsequent promotion attempts.

### Six-hour budget and monitoring

Reserve at least 10% of the six-hour wall-clock budget for variability, shutdown,
and export. After calibration, estimate feasible complete seed pairs using
observed throughput at the intended worker count; do not extrapolate the old
59-second smoke run into a guaranteed full evaluation. Reduce the planned scope
before launching if it does not fit, and label reduced evidence accordingly.

Show percent complete, completed/total pairs and games, throughput, elapsed time,
ETA, deadline remaining, active jobs, latest completion, and stale heartbeat age.
Keep provisional standings distinct from completed promotion evidence. Heartbeats
must update while long games are running. On macOS, `caffeinate` can wrap a future
run; neither the runner nor saved run metadata establishes that it was used for
the historical screen.

## Priority 4: Playable integration

After correctness and latency gates, expose the frozen MCTS configurations in the
backend agent registry and the main game setup opponent selector. Label any
unpromoted configuration experimental. Preserve existing agents and a manual
play path. Verify a complete browser game, consecutive turns, special placements,
and responsive thinking/error states. MCTS is currently exported by the Python
agents package but has no MCTS wiring in the web backend or UI.

## Deliverables and completion criteria

- Correctness/deadline regression coverage and a reliable resumable runner.
- Immutable experiment manifests, per-game records, and latency/search telemetry.
- Development comparison report with explicit completed versus planned work.
- Held-out promotion report with pair-aware uncertainty and a pass, fail, or
  inconclusive decision; no automatic replacement based on smoke results.
- Selectable, manually verified MCTS opponent with an explicit configuration label.

This update records the existing experiment and the next implementation gates.

## Execution status

- Repository validation after the MCTS changes: **71 tests passed**, Python
  compilation passed, and the UI typecheck/build passed.
- Corrected rollout calibration: 60/60 games. The full-guide rollout was too
  expensive and did not beat the genetic baseline; the ranked quick rollout was
  retained after its 18-game smoke and 60-game calibration showed better
  strength/latency.
- Development screen: 400/400 games over 100 shuffled market seed pairs, with
  both seats. `balanced` ranked first by the predeclared rule: 138–62, 69% match
  points, +6.81 mean score difference, 62.5–75.5% paired bootstrap interval,
  +4.42 lower score-difference bound, 932 ms p95, and zero illegal actions.
  `fast` was second at 67% points and 686 ms p95. `deep` was excluded for a
  1.03 s calibration p95.
- The frozen configuration is recorded in
  `experiments/mcts/development-20260918-v2/selection.json` and exported as
  `MCTS_ELITE_CONFIG`: 96 simulations, exploration 1.15, beam width 3,
  five-step quick rollouts, and a 0.90-second move budget.
- Fresh holdout seeds were registered as 11000–11999 because 10000–10999 had
  already been used by the genetic champion promotion run. The holdout started
  with 2,000 scheduled games and was cleanly interrupted after **840 games**;
  its `final.json` is marked `interrupted`, so it is incomplete evidence and
  produced no promoted candidate.
- `random`, `genetic`, and the frozen MCTS elite are now selectable in the main
  setup UI. The local game was manually started against MCTS from the setup
  dropdown and reached a playable human turn. The backend verification server
  is available at `http://127.0.0.1:8001/` in the current session.

The development winner is the best available MCTS version for play. It is a
frozen development champion, not a statistically promoted replacement for the
genetic production champion because the holdout was stopped before completion.
