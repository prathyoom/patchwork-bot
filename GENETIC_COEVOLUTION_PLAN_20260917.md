# Patchwork training and coevolution plan

## Goal and deliverables

Evolve a population of genetic agents through competition, preserve several
strong strategies, and select robust finalists on fresh shuffled markets.
Return a best overall candidate, several strong alternatives, and a matchup
matrix showing their strengths and weaknesses. Do not describe the result as
globally optimal: it is the best measured set under the chosen budgets.

This document supersedes the earlier training schedule. It is a plan only.
The conceptual scorer is described in GENETIC_HEURISTIC.md; the corrected
follow-up contract below is authoritative for this experiment.

Deliverables:

- Reproducible league trainer with percentage completion, throughput, and ETA.
- Versioned genomes, frozen agent designs, full match records, resumable runs.
- Ranked finalists with confidence intervals, opponent splits, and latency.
- Evidence for or against live placement and immediate follow-up features.
- Exported agent configurations loadable for inspection and play.

## Current implementation and prerequisites

Audit date: 2026-09-17. This section describes inspected code, not verified
acceptance. `scripts/train_genetic.py` now has agent-vs-agent jobs, per-game
records, engine-winner outcomes, per-game clipping, bounded spawned workers,
generation checkpoints and a validation tournament. These are partial
implementations, not evidence that the full protocol below is ready.

Remaining launch blockers:

1. Training and play duplicate `Genome`, feature extraction and `GeneticAgent`
   in the runner and `src/patchwork/agents/genetic_agent.py`. Require identical
   decisions/contributions for identical inputs; consolidate to one scorer.
2. Checkpoints omit in-flight stage schedules and completed task IDs. Match
   records are appended after an entire generation. The interruption handler
   saves `start_generation` with potentially advanced population/RNG state.
   This cannot establish exact mid-generation recovery or duplicate-free credit.
3. Progress waits for completed futures without a timed heartbeat; a stalled
   game can suppress updates. Retrying on the same broken pool is not pool
   recovery. Check wall-clock enforcement during tasks and shutdown as well.
4. Archive admission currently appends top-ranked genomes and truncates to 12;
   the common challenge panel and protected specialist policy remain work.
5. Group aggregation currently averages games, not opponent means. Equal game
   counts hide the difference; uneven/deduplicated schedules must remain fair.
6. Validation currently ranks a blended points/margin fitness, whereas this
   plan requires points first and margin only as a tie-break. Cluster bootstrap,
   the independent promotion phase and predeclared promotion thresholds require
   implementation and acceptance evidence.
7. Test seed boundaries, RNG identity, resume compatibility, numeric thread
   limits inside spawned workers, and complete source/dependency fingerprints.
   Setting environment variables alone does not verify actual thread pools.
8. Lock terminal utility, income accounting, feature scales and shortlist
   behavior before training. The current beam is three placements per tile,
   special placement is first-legal, and future fits cover next market choices.
   Richer geometry and opponent search are not implemented.

The geometry-only follow-up fix is present in both scorer copies. Preserve it:
an unchanged follow-up board must not receive an artificial future-fit penalty.
Old pilot results and bundled champions are exploratory until reevaluated.

Correctness changes establish a new scorer version. Previous genomes may seed
the population, but must be reevaluated; previous fitness is not carried over.

## Foundational logic: what evolution actually learns

This is a fixed, hand-designed move evaluator with eight tunable numbers, not
a neural network or a search over complete game strategies. The engine supplies
legal actions and exact cloned transitions. The policy scores a shortlist and
chooses its highest-scoring action. Evolution searches the weight space using
finished games as feedback; it does not learn the rules or change the features.

The current immediate heuristic is:

```text
H = squares_added / 9
  - cost_weight * purchase_cost / 10
  - time_weight * actual_time_moved / 10
  + income_weight * change_in_remaining_income_potential
  + placement_weight * change_in_board_quality / 10
  - placement_weight * intrinsic_ratio * intrinsic_difficulty
  + immediate_buttons_weight * actual_receipts / 10
  + bonus_weight * newly_claimed_7x7_bonus
```

Income potential is `income * remaining_income_markers / 9`. Receipts are
`buttons_after - buttons_before + purchase_cost`, so spending is separated from
income/Advance payments. Crossing a marker consumes future income potential
while paying actual buttons. The two evolved weights need not value these
equally; this is a learned preference, not exact final-score accounting.

Current board quality penalizes empty connected components, small components
and single-cell holes, with a future-fit term at the root. Future fits use the
next three market choices and capped placement counts per unique orientation.
Before/after markets can differ: this measures board and market opportunity,
not purely damage to geometry. Dividing features by constants rescales them;
it does not guarantee every feature lies in [0,1]. Freeze actual definitions
and ranges in the scorer version.

The policy cheaply ranks placements, keeps at most three per available tile
plus Advance, then simulates those actions. If the same player still owns the
next normal turn after special placements, add a weighted best second-action
score. Only the second action's placement feature is geometry-only; its
economics are still included. There is no opponent response search and no
third-action search. The best move discarded by the beam cannot be recovered
by tuning the final weights.

Example: A has immediate value 0.4 and guarantees a follow-up worth 0.8;
B has immediate value 0.9 and yields the turn. With follow-up weight 0.75,
A scores 1.0 and B scores 0.9. These are heuristic units, not win probabilities
or exact game points. The second move is replanned when actually reached.

The outer loop is: freeze population and opponents -> play paired games ->
compute fitness -> keep elites -> select parents -> blend and mutate weights
-> add immigrants -> reevaluate. Crossover combines existing preferences;
mutation and immigrants explore new ones. Fixing the area weight at one removes
one arbitrary common scale, but different genomes can still choose identical
moves. Behavioral diversity therefore matters more than numeric distance.

Our assumptions are testable: these features contain useful strategic signal,
a shallow shortlist is adequate, and training opponents/markets predict fresh
matchups. Evolution can exploit scorer bugs, pruning biases and weak opponents.
Passing correctness tests establishes a trustworthy experiment; held-out
comparisons and retrained ablations establish whether it produced stronger play.
Neither establishes global optimality.

## Scorer contract

Keep squares as the fixed scale anchor at weight 1. Evolve eight parameters:

| Parameter | Initial bounds |
| --- | --- |
| Button cost, time, income, placement, immediate buttons, bonus | [0,4] each |
| Intrinsic shape ratio | [0,0.1] |
| Immediate follow-up weight | [0,1] |

Intrinsic shape weight equals placement weight times intrinsic ratio. These
bounds encode our prior preference for board-dependent fit; successful training
does not independently prove that preference.

The action evaluator uses normalized economic/board changes:

```text
score(s, a) = immediate_score(s, a)
           + I(same player gets next normal turn)
             * followup_weight
             * best_geometry_only_followup_score(s_after_a)
```

Resolve mandatory special placements before checking whose normal turn comes
next. Search only one extra normal action initially. Include Advance in both
levels. Never assume turns alternate.

Use identical components on both sides of each feature delta. Immediate root
placement value may include future fits; the cheaper follow-up uses geometry
on both sides. Explain these different evaluation modes in saved traces.

Keep feature scaling and definitions fixed throughout a run. Validate receipt
and income-potential accounting, special placement, symmetry deduplication,
terminal behavior, and clone isolation before training. Preserve deterministic
tie-breaking and ensure shortlisted moves are legal.

## Separate weight evolution from design experiments

First train one fixed agent design. All agents in that population share the
same features, shortlist rules, and search budget; only genome weights differ.

Then run separately trained design variants:

| Design | Live placement | Intrinsic prior | Immediate follow-up |
| --- | --- | --- | --- |
| Full | On | On | On |
| No follow-up | On | On | Off |
| No live placement | Off | Off | On |
| No intrinsic prior | On | Off | On |
| Economics baseline | Off | Off | Off |

Disable live placement in both final scoring and shortlist ordering for that
ablation. Disabling only its weight would leave geometry hidden in pruning.
Unavailable genes must be removed or fixed, not mutated.

Use both kinds of comparison:

- Switch off a feature in a frozen trained genome to measure immediate reliance.
- Retrain without that feature to measure how well other weights can compensate.

Train designs on the same seed schedules and fixed external opponents with
equal evaluation-game budgets. Also report training CPU time and decision
latency; equal games do not imply equal compute when search differs. Compare
search widths separately, with strength/latency curves and an optional matched
node-budget evaluation. Do not mix architecture changes into a running league.

## League structure

Default full population: 48 genomes. Each generation freezes the population,
opponent archive, all weights/designs, and its complete match schedule.

Every genome faces:

- Six contemporaries from the current population.
- Four frozen reference opponents shared by every genome.

Construct contemporary matches as six seeded perfect matchings of the
48-member population, rejecting repeated edges. Every genome then receives six
distinct rivals. Evaluate each unordered pair once with both seat assignments;
credit those game outcomes to both genomes. No duplicate reverse jobs.

Use four common reference slots:

1. RandomAgent.
2. Frozen hand-authored weighted baseline.
3. Previous champion, or a distinct corrected-pilot seed at initialization.
4. A rotating historical specialist from the archive.

Start with distinct frozen configurations if there is no archive. Record the
slots explicitly and avoid duplicate references masquerading as diversity.
Identical genomes may arise later; deduplicate work while preserving scheduled
weights in the resulting statistics.

This design balances peer competition with stable reference opponents. Because
six peers are only a sample and strengths can cycle, generation fitness is a
breeding signal rather than an absolute rating.

## Fitness and reproduction

For each opponent group compute:

```text
points = mean(win=1, draw=0.5, loss=0)
margin = mean(0.5 + 0.5 * clip(score_difference / 50, -1, 1))
group_fitness = 0.75 * points + 0.25 * margin

breeding_fitness = 0.5 * peer_group_fitness
                 + 0.5 * reference_group_fitness
```

Weight opponents equally within their group. More games against a reference
must not silently increase its importance. Illegal actions disqualify the
candidate; worker failures are retried/diagnosed rather than counted as losses.

Create each next generation as:

- Five elites: three highest breeding fitness plus two qualified diverse agents.
- Thirty-nine offspring from tournament selection of size three.
- Four new random immigrants.

Use arithmetic crossover and per-gene mutation probability 0.2. Initial
Gaussian mutation standard deviation is 0.1 of the gene range; use a small,
configured full-range reset probability. Enforce bounds and the fixed area
anchor. Never select parents based on completion order.

Measure diversity using action choices on a frozen training-only set of early,
middle, and late board states. Prefer disagreement on decisions over raw
weight distance, which can exaggerate behaviorally equivalent genomes.
Require diversity elites to fall within 0.05 breeding-fitness points of the
fifth-ranked candidate; if none qualify, fill with fitness-ranked agents.

Save parent IDs, mutation settings, RNG state, and lineage. Reevaluate every
elite on the next schedule. Repeat the experiment with three evolution RNG
seeds before attributing improvements to a design.

## Hall of fame and cycles

Maintain up to 12 frozen archive agents. Include past champions and agents with
distinct competitive matchup profiles. New archive entries are admitted only
after a common training-seed challenge panel, not merely a high generation score.

Every five generations, evaluate up to four candidates against all archive
members on eight fresh training seeds with both seats. Include the incumbent
among candidates. Cap this panel at 4 * 12 * 8 * 2 = 768 games.

Preserve useful counter-strategies even when they are not highest by average
win rate. When the archive is full, remove redundant behavior/matchup profiles,
retaining the incumbent and agents that expose a major weakness in it.
Freeze the archive during each generation and challenge panel.

Publish the head-to-head matrix. A beats B beats C beats A is informative;
do not force that pattern into a claim that one agent dominates all others.
Elo may be shown as a secondary display, but selection uses observed group
performance and final common-opponent comparisons.

## Seed discipline

Use actual recorded market seeds in these non-overlapping ranges:

- Training: [0,8000).
- Selection/validation: [8000,10000).
- Held-out promotion: [10000,11000).

The RNG seed for breeding is separate from these market seeds. Reject overlap
and accidental transformations that move a market seed outside its partition.
Agents must never read the seed or RNG state used to construct the market.

Use common shuffled markets for comparable matches and swap seats on every
seed. For a stochastic opponent, carry its RNG stream with its identity across
the seat swap. Worker identity and completion order never affect RNG streams.

Keep deterministic standard-order games as a separate regression set: one seat
pair per matchup. Repeating those games under different nominal seeds does not
create independent evidence and must not inflate training fitness.

Archive challenge boards and diversity probes use training data. Validation
can select finalists but never enters breeding fitness. The held-out set is
used only after freezing the final candidates and evaluation protocol.

## Budgets and bounded launch

Start with a smoke league of 8 genomes, 2 generations, 2 contemporary opponents,
2 fixed references, and 2 shuffled seeds per pairing:

- Peer games per generation: (8 * 2 / 2) * 2 * 2 = 32.
- Reference games per generation: 8 * 2 * 2 * 2 = 64.
- Two-generation total: 192 games.

Then run a pilot: 12 genomes, 5 generations, 4 contemporary opponents,
4 references, 4 seeds. That is 192 peer + 384 reference games per generation,
or 2,880 games before any archive/validation panels.

Full default: 48 genomes, 20 generations, 6 contemporaries, 4 references,
4 shuffled seeds per match:

| Work | Games per generation |
| --- | ---: |
| Contemporary league: 144 pairs * 4 seeds * 2 seats | 1,152 |
| Common references: 48 * 4 opponents * 4 seeds * 2 seats | 1,536 |
| Total | 2,688 |

Twenty generations cost 53,760 games plus archive panels. Four maximum-size
archive panels add 3,072 games. Each design and each independent evolution run
has its own budget; five designs times three runs would cost 806,400 base games
before panels and finals. Stage that expansion after pilot evidence.

Expose a wall-clock cap as well as generation/game limits. A stopped run is
budget-exhausted or interrupted, not converged. No fixed number of generations
proves optimality. Fix stopping rules before the run; never stop because the
held-out score looks favorable.

## Final tournament and selecting top variants

Collect at most eight distinct candidates from the champions, qualified
specialists, and independently trained designs. Use the same fresh validation
schedule for all candidates:

- Full round-robin: 28 pairs * 32 shuffled seeds * 2 seats = 1,792 games.
- Shared reference panel: 8 candidates * 4 references * 32 seeds * 2 seats
  = 2,048 games.
- Total selection suite: 3,840 games, plus separate standard-order regressions.

Rank by equal-weight peer/reference match points, then mean clipped margin.
Also report worst-opponent performance; call it uncertain when sample sizes
are small. Export the top three distinct candidates, their matchup matrix,
per-seat results, score distributions, and decision latency.

Bootstrap over whole shuffled market seeds, retaining both seats and matchups
within each resampled cluster. This respects paired dependence. Account for
finalist selection by using the independent promotion set for the final claim.

Freeze the top three and evaluate them on the 1,000 promotion seeds against the
same four frozen references: 3 * 4 * 1000 * 2 = 24,000 games. Declare the
primary candidate and comparisons beforehand. Report all three rather than
silently choosing whichever gets the luckiest held-out result.

A new champion requires a positive paired improvement over the incumbent with
a confidence interval above zero, no material predeclared reference regression,
zero illegal moves, and acceptable latency. If the paired improvement interval includes zero, report an
unresolved comparison and retain multiple candidates rather than forcing a win.

## M4 Pro execution and progress display

Do not assume an M4 MacBook is the previously inspected M4 Pro with 14 CPU
cores and 48 GiB RAM. Record this machine's chip, CPU count, RAM, macOS, Python
architecture and power mode first. Start with four persistent spawned processes
and benchmark 4, 6, 8, 10, and 12 (only where hardware permits) on actual
genetic-vs-genetic matches. These can cost more than matches against RandomAgent.

One coordinator owns schedules, aggregation, breeding, and artifacts. Workers
run games serially with one numeric compute thread; do not nest pools for
placements. Set backend-specific thread limits before numerical imports.
Keep caches bounded and local. Initial aggregate process-memory target: 8 GiB.

Use one paired seed per task initially for responsive progress; batch 2–4
pairs if dispatch overhead is significant. Bound outstanding tasks to twice
the worker count. Stream compact per-game results, not complete game histories.
Use fixed search/node budgets for reproducibility; measure latency separately.

Display and persist progress at least every five seconds:

```text
Phase: training | generation 7/20
Generation: 1,440/2,688 games (53.6%)
Scheduled base training: 17,568/53,760 games (32.7%)
Throughput: 2.1 games/s | elapsed: 02:19:26
Estimated remaining base training: 04:47:14
Archive/validation: reported separately with their own budgets
Best current league score: ... | incumbent reference score: ...
```

The numbers above illustrate format, not measured performance. Calculate ETA
from recent sustained throughput, separately for expensive matchup types, and
show a range during warmup or when variance is high. Report stalled/in-flight
jobs even when no games finish. Refresh the terminal and status.json from the
coordinator. Show 100% only for a completed stated phase/budget.

Before launch print scheduled games and a runtime estimate from the corrected
pilot. Include archive and final-tournament estimates as separate phases.
Do not extrapolate the old four-genome smoke speedup as eight-worker scaling.

## Reproducibility and recovery

Refactor into agents/genome.py, agents/features.py, agents/genetic_agent.py and
evolution/{schedule,fitness,archive,runner,workers,checkpoint}. Keep the CLI in
scripts/train_genetic.py and preserve existing random-agent interfaces.

Artifacts under experiments/coevolution/<run-id>/:

- config.json: resolved settings, scorer/design versions, seeds and budgets.
- matches.jsonl: stable task IDs and per-game evidence.
- generations/: populations, scores, parents, archive snapshots.
- champion.json and finalists/: named weights plus required design settings.
- checkpoint.json: RNG, pending/completed tasks, stage, population and archive.
- status.json: phase, progress, elapsed time, throughput and ETA.
- validation.json and promotion.json: fixed schedules and complete summaries.

Record source/catalogue hashes and dependency versions, plus Git revision when
available. A genome file alone is insufficient to recreate an agent.

Only the coordinator writes. Atomically replace checkpoints and retain the
previous valid copy. Resume from completed task IDs; interrupted pairs rerun
without duplicate credit. Reject incompatible scorer/config versions.
Handle Ctrl+C by stopping submission, saving completed work, and closing
workers. Recover a broken pool once; repeated failures stop with evidence.

## Robust test plan and release gates

Scope: implement these tests and missing behavior before the full M4 launch.
This checklist is a required specification, not a statement that tests exist.
Keep fast deterministic tests separate from real-process integration tests and
long performance/strength experiments. Save commands, environment, exit status
and machine-readable results for every gate; a skipped gate stays unverified.

### Gate A: independent scorer and engine oracles

Use small constructed boards/catalogues with hand-computed expected results,
plus a fixed corpus of reachable early/middle/late positions. Do not obtain
expected values by calling the production helper under test.

| Case | Required assertion |
| --- | --- |
| Economic accounting | Buy and Advance with zero, one and multiple income crossings; exact buttons, area, actual capped time, remaining income and feature contributions. No purchase movement reward or duplicated receipt. |
| Geometry | Equal-area placements that create/remove holes have the expected ordering; hand-count components and future placements, including symmetric shapes and nonsequential catalogue IDs. Document orientation caps and actual scale. |
| Follow-up | Guaranteed A-then-B reverses a controlled immediate ranking; opponent turn, terminal state and follow-up weight zero suppress its contribution. Include Advance at both depths, multiple consecutive turns, and mandatory special placements. |
| Regression | Unchanged follow-up geometry gives zero placement delta for both zero and nonzero root future-fit values. Run against training and runtime scorers. |
| Terminal utility | Construct terminal buy/Advance choices with known engine scores, winners and finish-order ties. Require the agreed exact terminal objective to rank terminal alternatives correctly; document conversion when comparing terminal and nonterminal values. Never add absolute scores to incremental utility. |
| Search | Every shortlisted action is legal, Advance survives pruning, each tile has at most K branches, ties are stable, and invalid K is rejected. On tiny positions compare against exhaustive enumeration; report pruning regret, without claiming beam search is exhaustive. |
| Isolation | Selection leaves both boards, resources, market, turn/phase, special queue and engine RNG unchanged. Repeating from a clone returns identical action and non-timing explanation. |
| Genome/export | Reject wrong lengths, non-finite values and incompatible versions; declare bounds handling. Export/reload reproduces genome, design, shortlist and decisions in training and play. |

Include empty/full boards, no affordable buy, no fitting buy, scarce buttons,
last market tiles, special-marker contention and 7x7 bonus ownership. Use the
engine to construct reachable integration states; label synthetic unit fixtures.

### Gate B: fitness, schedules and evolutionary mechanics

- Replace the current symmetric clipping example: margins +100 and -25 must
  yield mean clipped margin `(1 + 0.25)/2 = 0.625`; clipping their mean would
  incorrectly yield 0.875. Check +/-50 boundaries and all-win/loss/draw cases.
- Replace the conditional tie assertion with forced equal-score fixtures for
  each engine winner, plus any supported draw. Assert candidate outcomes in
  both seats and inverted peer records. A test must fail if all ties become draws.
- Test equal opponent weighting with unequal games: one opponent at points 1
  and another at points 0 must average 0.5 regardless of their game counts.
  Missing required games block selection; errors/illegal moves cannot disappear
  from denominators or become successful fallback play.
- Across fixed schedule RNG seeds, verify smoke/pilot/full peer degrees 2/4/6,
  no self edges, no duplicate unordered edges and all seat pairs. Reject odd
  populations, invalid degree and impossible seed budgets before launching work.
  Verify physical games separately from the two candidate credits for peer games.
- Assert base training counts 192, 2,880 and 53,760. Panels/validation/promotion
  get separate counts, including fewer than eight finalists. Deduplicated
  physical jobs preserve the intended logical opponent weights.
- Boundary-test market seeds 0, 7999, 8000, 9999, 10000 and 10999; reject wrong
  partitions and 11000 for promotion. Assert actual market construction uses
  the recorded seed, streams follow identities across seats, and scheduling,
  worker count and retries do not change either stream or initial markets.
- Controlled fitness fixtures verify tournaments, arithmetic crossover,
  mutation mask/reset/bounds, immutable elites, lineage and deterministic ties.
  For full population assert 5 elites + 39 offspring + 4 immigrants = 48.
  Specify and test scaled reproduction counts for smoke/pilot populations.
- Freeze diversity probes across generations and save their hashes. Verify
  the 0.05 qualification threshold, distinct elite IDs and ranked fallback.
  Disabled genes cannot mutate or affect scoring/pruning in design ablations.
- Use a synthetic A>B>C>A result matrix to verify archive challenge admission,
  incumbent protection, capacity, specialist retention and cycle reporting.
  Test points-first finalist ranking using conflicting points/margin examples.

### Gate C: process determinism, recovery and observable failure

First use deterministic cheap jobs to inject faults, then repeat critical cases
with real engine games under macOS `spawn`. Compare canonical non-timing records
sorted by stable IDs, genome vectors, lineage, schedules and RNG/checkpoint
state. Exclude only documented timing, PID and path fields.

- Same smoke schedule with 1, 4 and 8 workers (8 only if supported) produces
  identical results and offspring. Randomized completion order has no effect.
- Interrupt during the first generation, after a completed generation, between
  the two seats, after match append but before checkpoint commit, during breeding,
  and during validation. Resume equals uninterrupted execution with each logical
  game credited exactly once. Check task RNG and schedule snapshots, not just
  final win counts. Resume of a completed phase performs no extra games.
- Inject a truncated last JSONL record and corrupt newest checkpoint; recover
  from the previous valid checkpoint and reconcile records. Reject mismatched
  scorer/catalogue/config and conflicting records with the same task ID.
- Kill a worker: recreate the pool once with deterministic requeue. Repeated
  failure stops with task/seed/error evidence. Inject an illegal action and
  confirm disqualification; infrastructure errors remain separate from losses.
- Stall a job: heartbeat/status continues at least every five seconds, queue
  never exceeds 2 * workers, and timeout/wall cap stops submission and reaches
  a declared bounded shutdown deadline. Ctrl+C must leave no orphan workers.
  Fix timeout/shutdown limits in config before this test; do not rely on sleep
  or waiting forever for executor shutdown.
- Verify persisted per-game work, phase counts and restart elapsed-time policy.
  Interrupted/budget-exhausted phases cannot report completion or convergence.
  A training cap cannot silently launch an uncapped validation tournament.

### Gate D: statistical and promotion correctness

Use synthetic seed-level results with known means and paired differences.
Bootstrap the SAME sampled seed IDs across both seats, opponents and candidates;
verify reproducibility, constant-result intervals and identical-candidate zero
differences. Never count inverted peer records as independent observations.
Label existing per-game Wilson intervals descriptive, not paired promotion CIs.

Freeze before promotion: primary candidate, incumbent configuration, equal-weight
reference points as the primary metric, two-sided 95% paired-bootstrap interval
(with a recorded bootstrap RNG seed and at least 10,000 resamples), maximum
acceptable reference regression, and numeric p95 decision-latency budget.
The incumbent must play the same reference/seed/seat panel. If it is not one of
the three finalists, add 8,000 games to the 24,000 promotion budget. Test this
count explicitly. Leave the regression/latency thresholds as required resolved
configuration fields; absence blocks promotion. For multiple confirmatory
comparisons, predeclare a multiplicity correction or label them exploratory.

Promote only when the paired improvement interval's lower bound is above zero,
reference guardrails and latency pass, and all scheduled games are accounted
for with zero illegal actions. An interval containing zero is inconclusive;
overlap between separate candidates' intervals is not the decision rule.
Promotion outputs never feed breeding or select a replacement primary candidate.

### Gate E: M4 launch rehearsal and manual acceptance

From the repository root, establish the local environment and run the existing
suite (these commands do not implement missing tests):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,ui]'
python -m pytest -q
python scripts/train_genetic.py --help
```

Once Gates A-D's applicable pre-training checks pass, run the smoke with a new
output directory. The current CLI also runs validation; 192 is training only.

```sh
python scripts/train_genetic.py --profile smoke --workers 4 --output experiments/coevolution/m4-smoke
```

After recovery acceptance, rehearse Ctrl+C and resume in a separate run directory:

```sh
python scripts/train_genetic.py --resume experiments/coevolution/m4-smoke --workers 4
```

Do not treat the current resume option as proof of safe recovery. The full
`m4-pro` profile is not authorized by passing existing tests alone. Record a
pass/fail/blocked ledger for all gates and resolve blockers before its launch.

Benchmark fixed genetic-vs-genetic pairs after warmup with at least three
repetitions per supported worker count. Use sustained pilot throughput, aggregate
parent/worker RSS, actual numeric thread pools, p50/p95/p99 decision latency,
thermal slowdown and swap pressure. Record machine/power conditions. Confirm
this is CPU multiprocessing; no GPU/MPS speedup is assumed. Choose workers from
measured throughput and memory, not the profile name. Set numeric latency and
memory limits before the pilot; reduce workers if the 8 GiB target is exceeded.

Manually inspect at least six saved decision traces: Advance, ordinary buy,
hole-sensitive placement, A-then-B combination, special placement, and terminal
choice. Show before/after board and market, shortlisted actions, each weighted
feature, immediate/continuation totals and engine turn ownership. Load the
exported agent in a real game, verify its selected moves match the saved scorer
and confirm normal UI play. A plausible-looking win is not a correctness oracle.

Run the 2,880-base-game pilot only after the smoke and recovery gates pass.
Publish actual phase budgets (including automatic validation), outcomes by
opponent/seat, failure counts, uncertainty, memory and ETA range. Then freeze
configuration for the full run. If a gate fails, preserve its minimal fixture
and artifacts, fix the defect and rerun the affected gates before expanding.

## Implementation and acceptance sequence

1. **Correctness gate.** Keep the follow-up regression. Add engine-winner tie
   tests, seed-partition checks, per-game fitness tests, terminal/special cases,
   and deterministic scorer checks. Reevaluate old genomes under the fixed
   scorer as baselines, not established champions.
2. **Match engine and schedules.** Add genetic-vs-genetic jobs, both-seat
   records, six-regular peer scheduling, reference groups, and job deduplication.
   Verify pair counts and equivalent results with 1 and 8 workers.
3. **Recovery and observability.** Implement checkpoint/resume, timed progress,
   bounded queues, failure reporting, and ETA. An interrupted/resumed smoke
   league must reproduce uninterrupted non-timing results and offspring.
4. **Smoke and pilot league.** Complete 192-game smoke, then the 2,880-game pilot.
   Benchmark costs and inspect several actual decisions and A-then-B sequences.
   Present pilot opponents, wins, margins, failure counts, and observed ETA.
5. **Full coevolution.** Run the frozen design with 48 genomes and the bounded
   schedule. Archive multiple strategies, report cycle/matchup evidence, and
   repeat with independent breeding seeds before broad design conclusions.
6. **Variants and selection.** Run feature ablations, retrain promising designs,
   execute the common finalist tournament, and export three distinct candidates.
7. **Promotion.** Freeze protocol and candidates, run untouched promotion seeds,
   report paired uncertainty and latency, and publish weights with scorer IDs.

Definition of completion: the requested run finishes or reaches its declared
budget, evidence is saved, finalists are reproducible, and the report states
what is improved, unresolved, or untested. No claim of a universally fittest
genome is made.
