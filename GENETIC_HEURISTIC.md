# Genetic Heuristic Plan

## Goal

Build an interpretable Patchwork agent whose move-scoring weights are tuned by
a genetic algorithm. The agent must choose between advancing and buying any of
the next three patches, including the orientation and board position of a
purchase. It must also recognize short combinations where buying a patch leaves
the same player active and a newly available patch can be bought immediately.

The genetic algorithm will evolve the heuristic used to choose moves. It will
not alter the rules, board size, patch catalogue, or printed patch attributes.

## Core design

At a normal turn, the agent compares complete legal actions:

```text
Advance
Buy market tile 1 + orientation + placement
Buy market tile 2 + orientation + placement
Buy market tile 3 + orientation + placement
```

An unaffordable patch, or a patch with no legal placement, contributes no buy
action. Patch selection and placement selection are one decision: the agent
must not select a patch from its printed attributes and only then discover that
it damages the current board.

For explainability, the actions can be grouped after scoring:

```text
advance value
best legal placement value for tile 1
best legal placement value for tile 2
best legal placement value for tile 3
```

The largest value wins, with deterministic tie-breaking.

## State-aware agent boundary

The current placeholder heuristic sees only an action mask. The evolved agent
will need read-only access to the current game state, the legal actions, and a
way to simulate an action on a cloned game. The engine remains authoritative
for legality, turn order, market movement, income crossings, special patches,
and scoring.

The heuristic must not duplicate game rules. It extracts features from the
before-state and the engine-produced after-state.

## Action value equation

Let `s` be the current state, `a` a complete legal action, and `s_a` the state
after resolving that action. Define the immediate value as a weighted sum of
feature changes:

```text
BaseScore(s, a) =
    w_squares            * squares_added
  - w_button_cost        * buttons_spent
  - w_time_cost          * contextual_time_cost
  + w_button_income      * projected_income_gain
  + w_placement          * live_board_quality_change
  + w_intrinsic_shape    * intrinsic_shape_quality
  + w_immediate_buttons  * immediate_buttons_gained
  + w_special_patch      * special_patch_value
  + w_market             * resulting_market_quality
  + w_tempo              * resulting_tempo
  + advance_bias         * is_advance
```

All numerical features must be normalized to comparable ranges before weights
are applied. Feature changes should be used where possible so that a two-action
continuation does not count the same accumulated board or resources twice.

The full score adds a conditional immediate-follow-up term:

```text
Score(s, a) =
    BaseScore(s, a)
  + plays_again(s, a)
      * w_followup
      * max(BaseScore(s_a, b) for b in legal_normal_actions(s_a))
```

`plays_again(s, a)` is one only when all of the following are true after the
action and any mandatory special-patch placement have been resolved:

```text
the game is not over
the game phase is NORMAL
the active player is still the player who chose a
```

Otherwise it is zero. The follow-up actions `b` include Advance and every legal
orientation and placement of the next three market patches.

`w_followup` starts within `[0, 1]`, with `0.8` as an initial seed value. It can
later be evolved. A value below one limits horizon effects from an imperfect
leaf heuristic.

## Feature definitions

### Squares added

The number of previously empty board cells filled by the action. For an
ordinary patch this is its area; for Advance it is zero; special 1x1 placement
is handled as part of resolving the action that crossed the marker.

Because every remaining empty cell costs two final points, the scorer should
also expose the exact change in current score. During experiments, care must be
taken not to count both area and score improvement as two independent copies of
the same signal unless that duplication is intentional.

### Button cost and immediate buttons

`buttons_spent` is the printed purchase price for a buy action and zero for
Advance. `immediate_buttons_gained` includes:

- one button per time space moved by Advance;
- income received from markers crossed by either kind of move;
- no per-space award for movement caused by buying a patch.

Keeping spending and immediate receipts separate makes the learned policy
auditable while allowing their net effect to be inspected.

### Contextual time cost and tempo

Printed time cost is not sufficient by itself. The same time cost can be good
or bad depending on the token positions and crossed markers. The contextual
feature includes:

- time spaces moved;
- income and special markers crossed;
- whether the player remains behind and therefore acts again;
- whether the move gives the opponent one or more likely consecutive turns;
- distance remaining to the end of the time track.

The immediate follow-up search is responsible for valuing an actual guaranteed
second action. The tempo feature is a smaller summary used at the search
horizon.

### Projected button income

Raw income is valued according to how many future income markers the player can
still cross. A first approximation is:

```text
projected_income_gain = patch_income * remaining_income_crossings
```

Later versions may discount distant crossings or account for the likely game
ending position. The same convention must be used for all genomes in an
experiment.

### Resulting market quality

Buying changes the neutral-pawn position and exposes a new set of three market
patches. Market quality summarizes:

- affordability of the resulting choices;
- their economic value;
- whether they have legal placements on the current board;
- whether the current player or opponent is likely to receive those choices.

When `plays_again` is true, exact follow-up search is the primary signal and
market quality is only a horizon estimate. The two contributions must be
checked for double counting during ablation tests.

## Live placement difficulty

Shape value is primarily board-dependent. For every hypothetical placement,
the agent evaluates the resulting board in real time.

The live board-quality calculation should include:

- isolated empty cells and small empty connected components;
- narrow gaps and awkward cavities;
- exposed occupied/empty boundary;
- compactness and contact with existing pieces;
- progress toward a filled 7x7 region;
- change in the number of viable placements for likely future patches.

The strongest dynamic measurement is future placement flexibility:

```text
future_fit_loss =
    viable future placements before the action
  - viable future placements after the action
```

A placement that fills useful space without destroying future fits should score
better than an equal-area placement that creates inaccessible holes.

### Two-pass computation

Exact future-fit analysis for every remaining patch at every legal board cell
would be unnecessarily expensive. Use two passes:

1. Compute cheap local geometry features for every legal action.
2. Run exact or sampled future-fit analysis for the best few placements of each
   market patch.

Cache calculations by board representation and patch ID where useful. Decision
time remains part of evaluation, so strength cannot come from unbounded
computation.

## Intrinsic shape difficulty

Intrinsic shape difficulty is a weak board-independent prior based on:

- occupied area divided by bounding-box area;
- perimeter-to-area ratio;
- concavity and internal gaps;
- thin or irregular extensions;
- number of unique rotations/reflections.

Live placement quality must dominate this prior. Rather than relying on
evolution to discover that constraint accidentally, parameterize it as:

```text
w_intrinsic_shape = w_placement * intrinsic_ratio
intrinsic_ratio in [0, 0.1]
```

An intrinsically awkward shape can still be the best move when it fits the
current board perfectly.

## Immediate combination search

Buying a low-time patch can leave the player behind the opponent on the time
track, so the same player may act again. The continuation term evaluates the
new market and updated board rather than merely guessing that a second move is
valuable.

Example:

```text
buy tile A
  -> tile A changes the board and neutral-pawn position
  -> player remains active
  -> tile B becomes one of the next three patches
  -> tile B is affordable and fits beside tile A
  -> tile A receives tile B's discounted continuation value
```

Search depth counts actual decisions, not alternating players. Patchwork turns
do not alternate regularly, so every simulated transition must inspect the
engine's resulting active player.

Mandatory special-patch placement is not treated as a new market turn. The
search resolves the required 1x1 placement first, then checks which player owns
the next normal turn.

### Branch control

For the first implementation, retain:

```text
Advance
best K placements for market tile 1
best K placements for market tile 2
best K placements for market tile 3
```

Start with `K = 4`, producing at most 13 normal continuation branches. Keeping
candidates per tile prevents an immediately attractive patch from occupying the
whole beam and hiding a weaker first move with a strong follow-up combination.

The first search version stops after the guaranteed same-player continuation.
A later version can add an opponent response using minimax or an explicit
opponent policy.

## Genome

The first genome contains:

```text
w_squares
w_button_cost
w_time_cost
w_button_income
w_placement
intrinsic_ratio
w_immediate_buttons
w_special_patch
w_market
w_tempo
advance_bias
w_followup
```

Weight ranges, normalization rules, and sign constraints must be explicit in
the experiment configuration. Start with the requested signals and these
action-comparison signals; do not add many speculative genes until ablations
show a need.

## Genetic algorithm

Initial operating point:

- population: 48 to 64 genomes;
- initialization: bounded random genomes plus several hand-designed seeds;
- selection: tournament selection;
- elitism: retain the best 10 percent unchanged;
- crossover: blend corresponding parent weights;
- mutation: Gaussian perturbations plus occasional larger mutations;
- diversity: prevent the population from collapsing into near-identical
  genomes.

Candidate-only coevolution is deferred initially because it can create cyclic
strategies and an unstable fitness target.

## Fitness

Each genome plays a paired, seat-swapped suite against:

- `RandomAgent`;
- a fixed hand-authored heuristic;
- the previous evolutionary champion;
- a small hall of fame of earlier champions.

Both standard and shuffled patch orders are included. A starting scalar fitness
is:

```text
fitness =
    0.75 * match_points
  + 0.25 * normalized_clipped_score_difference
```

Decision latency is a constraint and a reported metric. Genomes that exceed the
configured interactive p95 time budget should not be promoted even if they win
more games.

## Seed discipline and promotion

Use three non-overlapping groups:

1. Rotating training seeds for normal generations.
2. Validation seeds for periodic champion selection.
3. The repository's held-out promotion seeds, used only for final promotion.

Every seed is played with both seat assignments. Standard and shuffled market
orders are reported separately as well as together.

Use staged evaluation to control cost:

1. Evaluate the whole population on a small common seed batch.
2. Re-evaluate the top 20 to 25 percent on a larger batch.
3. Evaluate finalists against the complete opponent league.
4. Run held-out promotion only for a candidate that passes validation.

## Reproducibility records

For every generation champion, store:

- genome and feature-normalization configuration;
- population, crossover, mutation, and selection settings;
- game seeds and genetic RNG seed;
- opponent pool and frozen opponent versions;
- win/loss/draw counts and confidence interval;
- mean, median, and distribution of score differences;
- seat and patch-order splits;
- p50, p95, and p99 decision time;
- illegal-action and incomplete-game counts;
- code revision and catalogue identity.

Sampled decisions should include a feature-contribution breakdown so a move can
be explained as immediate value plus any follow-up value.

## Required ablations

Before claiming improvement, compare:

```text
economic features only
economic + intrinsic shape difficulty
economic + live placement difficulty
all features without immediate follow-up
all features with immediate follow-up
```

Also disable one feature at a time for the current champion. This distinguishes
meaningful learned board strategy from redundant or accidentally correlated
weights.

## Implementation sequence

### Phase 1: Scoring foundations

- Define the immutable genome/configuration object.
- Add feature normalization with documented bounds.
- Change the heuristic boundary so an agent can inspect state and legal moves.
- Produce a deterministic feature breakdown for one simulated action.
- Preserve existing random-agent and evaluation behaviour.

Acceptance: the same state and genome always produce the same selected action
and identical contribution breakdown.

### Phase 2: Complete action comparison

- Score Advance using its actual engine-produced resource and time changes.
- Score every legal purchase, orientation, and placement.
- Group results into Advance and the best placement for each market tile.
- Handle special 1x1 placements with the same live board-quality principles.

Acceptance: unaffordable or unplaceable patches are absent, and the reported
winning action is the maximum of all complete legal actions.

### Phase 3: Live placement evaluator

- Add cheap geometry features.
- Add the second-pass future-fit calculation.
- Add board/patch caching.
- Record feature timing independently from total agent time.

Acceptance: alternate placements of the same patch receive different values
when they create measurably different holes or future placement flexibility.

### Phase 4: Immediate follow-up

- Detect a genuine same-player next normal turn from the simulated engine
  state.
- Resolve mandatory special placements before applying that condition.
- Search Advance and a per-tile beam of continuation placements.
- Report immediate and continuation contributions separately.

Acceptance: a controlled position demonstrates that tile A can outrank an
immediately stronger tile because A guarantees a valuable tile B follow-up.

### Phase 5: Evolution runner

- Add population initialization, evaluation, selection, crossover, mutation,
  elitism, and checkpoint/resume.
- Use staged paired evaluation and non-held-out seeds.
- Persist machine-readable generation and champion records.

Acceptance: a short seeded run is exactly reproducible and produces a genome
that can be loaded by the heuristic agent.

### Phase 6: Promotion

- Run validation against the full opponent league.
- Run required ablations.
- Check the interactive latency budget.
- Run the held-out promotion suite once the candidate passes all earlier gates.

Acceptance: promotion is based on paired win rate, score difference, robustness
across patch orders and seats, and acceptable decision time.

## First implementation slice

Begin with Phases 1 and 2 without genetic training. A genetic algorithm should
not optimize a scorer until complete legal-action comparison, normalization,
deterministic explanations, and Advance evaluation are verified. Once that
foundation is stable, add live placement difficulty, immediate follow-up, and
finally population evolution in separate testable steps.
