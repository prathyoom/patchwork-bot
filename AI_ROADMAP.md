# Patchwork AI Roadmap

## Goal

Build increasingly capable Patchwork opponents using a progression from simple,
interpretable heuristics to search, reinforcement learning, and potentially an
AlphaZero-style policy-and-search system.

Every new agent should be measured against reproducible baselines. The goal is
not merely to make training run, but to maintain an evidence-backed strength
ladder:

```text
Random < Heuristic < Search < RL < RL/Search hybrid
```

## Current baseline

The repository already has several useful foundations:

- a deterministic, cloneable `PatchworkGame` rules engine;
- a fixed discrete action encoding with legal-action masks;
- acting-player-relative observations;
- seeded patch-order randomization;
- a `MaskablePPO` training entry point;
- baseline evaluation with alternating player seats.

However, `HeuristicAgent` is currently a placeholder that selects the first
legal action. Since action `0` is Advance, it always advances. In a preliminary
200-game evaluation against `RandomAgent`, this placeholder lost all 200 games
and averaged a score difference of -81.94 points. This is the first baseline the
new agents should beat.

## Phase 1: Establish reliable evaluation

Upgrade `evaluation/evaluate.py` before optimizing agents. A weak evaluation
system makes later training results difficult to trust.

### Metrics

Record at least:

- wins, losses, and draws;
- win rate with a confidence interval;
- mean and median score difference;
- score-difference distribution;
- results separated by player seat;
- average decisions per game;
- average and percentile decision time;
- illegal-action count;
- results for standard and shuffled patch orders.

### Paired evaluation

For every seed, play two games with the agents swapping seats. This reduces the
risk that a measured improvement is merely first-player or patch-order bias.

Maintain a fixed held-out seed set for promotion tests. Training and heuristic
weight tuning should use different seeds.

### Benchmark suite

Every candidate should be tested in the following matchups:

1. Random versus Random, as a harness sanity check.
2. Candidate versus Random.
3. Candidate versus the previous heuristic champion.
4. Candidate versus the current search champion.
5. Candidate versus a pool of frozen RL checkpoints.

An agent should only become the new champion after improving both win rate and
score difference over several thousand paired games.

## Phase 2: Implement a real heuristic agent

### Agent interface

The current agent interface only receives an action mask:

```python
select_action(action_mask)
```

A useful heuristic needs the position as well. Change the common interface to
something similar to:

```python
select_action(observation, action_mask)
```

Search agents can additionally receive a cloned `PatchworkGame`, or implement a
separate state-aware protocol. Update the evaluation harness and web session
code to use the new interface consistently.

### One-ply action scoring

For each legal action:

1. Clone the game.
2. Apply the action to the clone.
3. Extract features from the resulting state.
4. Compute a weighted value.
5. Select the highest-valued action, using deterministic tie-breaking for
   reproducible evaluation.

A starting evaluation function is:

```text
value =
    exact score change
  + future income value
  + board quality
  + seven-by-seven progress
  + resource flexibility
  + market control
  - time cost
  - board fragmentation
```

### Candidate features

Economic features:

- area filled;
- button cost per square;
- buttons remaining after purchase;
- recurring income gained;
- income multiplied by the number of remaining income crossings;
- immediate income-marker crossings;
- value of advancing, including buttons earned;
- time cost and resulting position;
- likelihood of retaining the next turn.

Board features:

- reduction in empty-cell scoring penalty;
- occupied bounding-box size;
- exposed perimeter;
- number and size of connected empty regions;
- isolated or awkward holes;
- compactness near existing pieces;
- available legal placements for likely future patches;
- progress toward one or more filled 7x7 regions;
- whether the move completes the 7x7 bonus.

Market and opponent features:

- quality of the next choices exposed to the opponent;
- denial value of taking a strong patch;
- opponent affordability;
- number and quality of the acting player's likely future choices;
- relative score, income, buttons, and time position.

### Interpretable baseline agents

Implement several small agents before combining every feature:

- `GreedyAreaAgent`: prioritizes immediate board coverage.
- `EconomyAgent`: prioritizes long-term button income and efficiency.
- `CompactnessAgent`: prioritizes clean, fillable board geometry.
- `WeightedHeuristicAgent`: combines all major features.

These agents provide useful ablations. If the combined heuristic becomes worse,
the smaller agents help identify which feature introduced the regression.

### Phase 2 promotion target

The weighted one-ply heuristic should achieve at least an 80-90% win rate
against RandomAgent before substantial RL work begins.

## Phase 3: Tune heuristic weights automatically

Keep the evaluation function's weights in a small configuration object rather
than scattering constants through the agent.

Suitable tuning methods include:

- random search;
- cross-entropy method;
- evolutionary strategies;
- Bayesian optimization if the weight count remains small.

Evaluate each candidate against a mixture of:

- RandomAgent;
- previous heuristic champions;
- other candidates from the current optimization population;
- a fixed validation suite.

Optimize a combination of win rate and score difference. Pure score-difference
optimization can reward risky play that wins less consistently, while pure win
rate discards useful information about the quality of decisive wins and losses.

Store each experiment's weights, seed set, opponent mixture, results, code
version, and runtime so successful configurations can be reproduced.

## Phase 4: Add depth-limited search

Patchwork is deterministic and the engine already supports cloning, making
lookahead a natural next step.

### Initial search algorithm

Start with a heuristic-guided beam/minimax search:

1. Enumerate legal actions.
2. Score their one-ply after-states with the tuned heuristic.
3. Keep only the best few placements for each purchasable patch.
4. Search the surviving actions for another two to four decisions.
5. Evaluate leaf states with the heuristic.

Patchwork turns do not alternate regularly. After every simulated transition,
the search must inspect `state.active_player`. It should change the utility
perspective only when control actually changes players.

### Search optimizations

Add the following incrementally:

- canonical state hashing;
- a transposition table;
- heuristic action ordering;
- configurable beam width;
- configurable depth or node budget;
- a wall-clock budget per move;
- deduplication of symmetric orientations;
- deduplication of actions that produce identical after-states;
- top-k placement pruning per market patch.

Unrestricted minimax or MCTS will be expensive because each patch may have many
legal orientations and placements. Strong placement pruning is therefore a
prerequisite for deeper search.

### Phase 4 promotion target

The search agent should beat its underlying one-ply heuristic by a statistically
meaningful margin while remaining fast enough for interactive play.

## Phase 5: Correct the environment for adversarial RL

The current PPO entry point lets one policy control both players in one
trajectory. This creates ambiguous credit assignment: the same learner chooses
actions for both competitors, while the terminal reward is expressed from the
final actor's perspective.

### Single-learning-player wrapper

Add an environment wrapper with one designated learner and one external
opponent:

```text
learner acts
    -> environment applies the move
    -> opponent acts until the learner is active again
    -> learner receives the next observation and reward
```

Patchwork may give one player consecutive actions, so the wrapper must continue
executing opponent moves until control genuinely returns to the learner or the
game terminates.

At termination, always return:

```text
learner final score - opponent final score
```

Randomize the learner's absolute seat between episodes.

### Complete the observation

The environment currently exposes the three immediately purchasable patches.
In physical Patchwork, the future circular patch order is strategically visible.
Omitting it turns a perfect-information game into an accidental partially
observable problem.

Add:

- the complete remaining circular patch order, padded to catalogue size;
- a corresponding presence mask;
- a canonical market representation starting at the neutral pawn;
- pending special-patch count;
- distances to remaining income markers;
- distances and availability of special-patch markers;
- enough turn-order state to predict who acts next.

Keep observations player-relative so one policy can train from either seat.

### Reward design

Use terminal score difference as the authoritative objective.

Optionally add potential-based reward shaping using the change in a state-value
heuristic. Potential-based shaping is preferable to arbitrary rewards for buying
patches or filling squares because arbitrary shaping can teach behavior that
does not maximize final game results.

Always compare shaped and terminal-only agents on the unshaped evaluation
metric.

## Phase 6: Train RL through a curriculum

Use flat `MaskablePPO` as the first learning baseline after the opponent wrapper
and observations are corrected.

### Opponent curriculum

Train progressively against:

1. RandomAgent.
2. Weak single-purpose heuristics.
3. The tuned weighted heuristic.
4. Shallow search.
5. A mixture of frozen RL checkpoints.

Do not train exclusively against the newest checkpoint. Sample opponents from a
pool containing several historical policies and non-RL agents. This reduces
strategy cycling and catastrophic forgetting.

### Training practices

- Randomize seats.
- Randomize patch orders for robustness.
- Periodically evaluate on the fixed held-out suite.
- Save checkpoints and optimizer configuration.
- Record opponent identity for each episode.
- Track entropy, value loss, explained variance, episode score difference, and
  matchup-specific win rates.
- Stop or roll back training when general benchmark strength declines.

## Phase 7: Improve the neural policy architecture

A flat 2,026-action multilayer perceptron is a useful baseline, but it treats
closely related placements as unrelated action IDs.

A stronger model can use:

- a CNN encoder for both 9x9 boards;
- embeddings for patch identity and circular market position;
- an MLP for buttons, income, time, phase, and marker information;
- a shared fused representation;
- a value head predicting final score difference;
- conditional masked policy heads.

A possible conditional policy is:

```text
advance or purchase
    -> market slot
    -> orientation
    -> placement cell
```

Special-patch placement can use a separate masked 81-cell head. This structured
policy should generalize spatial relationships better than one flat categorical
distribution.

### Imitation learning warm start

Generate games from the search agent and store:

- the player-relative observation;
- legal-action mask;
- selected action;
- optional search scores or visit distribution;
- final score difference.

Behaviorally clone the search policy before RL fine-tuning. This teaches basic
placement geometry and patch economy without waiting for sparse terminal rewards
to discover them from scratch.

## Phase 8: AlphaZero-style improvement

Once search, inference, data storage, and evaluation are stable, the strongest
long-term approach is likely a policy/value network combined with MCTS.

The improvement loop is:

1. Use the policy network to provide MCTS action priors.
2. Use the value network to evaluate leaf states.
3. Generate self-play games.
4. Store `(state, improved search policy, final result)` examples.
5. Retrain the policy/value network.
6. Evaluate the candidate against the current champion.
7. Promote it only after it passes the benchmark gate.

This approach is considerably more engineering-intensive than heuristic-guided
PPO. It should follow, rather than replace, the earlier baselines because those
baselines provide opponents, training data, debugging tools, and strength
measurements.

## Recommended implementation order

1. Upgrade the agent interface and evaluation metrics.
2. Implement one-ply heuristic features and small baseline agents.
3. Add unit tests for every board and economic feature.
4. Tune the combined heuristic automatically.
5. Implement pruned, depth-limited search.
6. Add the single-learning-player environment wrapper.
7. Expose the complete visible market state.
8. Train MaskablePPO against a curriculum of fixed opponents.
9. Add imitation learning from search games.
10. Build a structured spatial policy.
11. Consider policy/value-guided MCTS and iterative self-play.

## Suggested repository additions

```text
src/patchwork/agents/
    base.py
    greedy_area_agent.py
    economy_agent.py
    compactness_agent.py
    weighted_heuristic_agent.py
    search_agent.py
    policy_agent.py

src/patchwork/ai/
    features.py
    evaluation.py
    search.py
    state_hash.py

src/patchwork/wrappers/
    single_player.py

training/
    train_ppo.py
    tune_heuristic.py
    generate_imitation_data.py
    train_imitation.py
    self_play.py

evaluation/
    evaluate.py
    tournament.py
    benchmark.py

tests/
    test_ai_features.py
    test_heuristic_agents.py
    test_search_agent.py
    test_single_player_env.py
```

The exact module split can evolve, but game rules, heuristic features, search,
training, and evaluation should remain separate. The Python rules engine must
remain the authoritative source for legality, turn order, and scoring.

## Definition of success

The AI system is progressing when all of the following are true:

- results are reproducible from saved seeds and configurations;
- every promoted agent beats the previous champion on held-out paired games;
- improvements hold for both seats and shuffled patch orders;
- inference remains fast enough for the intended interface;
- no agent bypasses the engine's legality checks;
- training results can be reproduced from a checkpoint and experiment record;
- human-play results can be logged and later added to evaluation or imitation
  datasets without changing game rules.

The central principle is to build a measurable strength ladder. Heuristics make
the strategy interpretable, search provides a strong teacher, and RL is added
only after the environment and evaluation protocol can reliably distinguish a
better agent from a merely different one.
