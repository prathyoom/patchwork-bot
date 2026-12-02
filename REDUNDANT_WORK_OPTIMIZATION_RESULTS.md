# Redundant genetic-scorer optimization results

## Outcome

Implemented the bounded scorer optimizations in both `scripts/train_genetic.py`
and `src/patchwork/agents/genetic_agent.py`. On the fixed decision corpus, all
576 before/after results matched exactly and median throughput increased from
7.39 to 12.91 decisions/second (1.75x). No fitness, breeding, feature, beam,
search-depth, engine-transition, seed, UI, or explanation-schema change was
made.

This does not certify the broader coevolution protocol in `plan.md`. Full
training and promotion were not run.

## Changes retained

- Reuse the root legal-action list when building the shortlist. Standalone
  `_shortlist` calls still enumerate legality defensively, and engine `step`
  validation remains unchanged.
- Compute market choices and the unchanged board's component tuple once per
  shortlist rather than once per legal placement.
- For actions already proven legal by the supplied legal list, copy the board
  and write cached occupied coordinates without a second `fits` call. The
  default `_quick_score` path still validates unproven actions.
- Share bounded, process-local immutable geometry caches between both scorers:
  512 base shapes and 4,096 oriented shapes. Keys use complete shape tuples,
  not patch IDs or catalogue positions.
- Preserve all eight encoded orientations and shortlist aliases while caching
  their geometry. Unique orientations retain first-seen order only for the
  existing future-fit calculation.
- Stop each unique-orientation future-fit scan exactly when its independently
  capped contribution reaches 12.

The optional board-state memoization was deferred. The retained local reuse and
static caches already produced a clear improvement, while a board-byte cache
would add key construction and invalidation complexity.

## Environment

- MacBook Pro, Apple M4 Pro, 14 CPU cores (10 performance, 4 efficiency), 48 GB
- macOS 26.6.2, native arm64 Python 3.9.6, NumPy 2.0.2
- AC power; Low Power Mode disabled
- Numeric thread environment remains fixed to one thread per worker by the
  training runner
- Background load was not independently controlled or quantified

## Decision-corpus parity and timing

The corpus is recreated from fixed random legal-action prefixes for 12 shuffled
games. It contains 36 early/middle/late positions across both actors. Eight
explicit genomes and beam widths 1 and 3 produce 576 cases per scorer. Each
case records the legal list, shortlist IDs/order, quick scores, selected action,
and complete public explanation. The runner and playable scorer also agree.

| Measurement | Before | After |
| --- | ---: | ---: |
| Decisions per repetition | 72 | 72 |
| Repetition seconds | 9.750, 9.739, 9.718 | 5.579, 5.582, 5.570 |
| Median seconds | 9.739 | 5.579 |
| Decisions/second | 7.393 | 12.905 |
| Equal-work speedup | 1.00x | 1.746x |
| Exact 576-case parity | reference | passed |

Fixture hashes are identical before/after:
`19078d66bb4c2e45cf13f353f62fc4ff6e4f50d9a686b8ff59d71c6366aad262`.

The baseline benchmark process was launched before production edits, so its
loaded scorer and recorded cases/timings are the before implementation. That
process serialized after editing began, however; consequently the source-hash
fields in `before.json` reflect the optimized files and are not a valid baseline
source fingerprint. The immutable behavior cases remain the baseline oracle.
This provenance defect is reported rather than concealed.

## Eliminated calls

On the standard initial position there are 1,528 legal buy actions:

- `_empty_components`: 3,056 calls in the previous shortlist algorithm versus
  1,529 now (one unchanged-board call plus one resulting-board call per action),
  a 50.0% reduction.
- `_quick_score` placement validation: two `fits` checks per legal buy
  previously (`_quick_score`, then `place`) versus zero extra checks after the
  engine-supplied legal list has proven the action. Public/unproven calls still
  validate.
- Future-fit on the same empty board: 638 exhaustive `fits` calls versus 120
  with per-orientation saturation, an 81.2% reduction, with an exactly equal
  score of `3.3333333333333335`.

## Spawned-pool measurement

Each configuration used the same 12 shuffled games: seeds 0-5, both seats,
runner baseline genome versus the explicit bundled default. Pools were spawned,
warmed with one game per worker, and then timed on the fixed batch. All scores,
winners, outcomes, and task identities matched across worker counts.

| Workers | Steady seconds | Whole seconds | Games/s | Median decision ms | p95 decision ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.959 | 22.401 | 0.573 | 20.601 | 162.888 |
| 4 | 5.526 | 8.222 | 2.172 | 21.293 | 165.986 |
| 6 | 4.160 | 6.872 | 2.885 | 21.441 | 166.679 |
| 8 | 3.798 | 6.543 | 3.160 | 21.536 | 170.035 |
| 10 | 3.129 | 5.892 | 3.835 | 21.760 | 171.516 |
| 12 | 2.528 | 5.432 | 4.746 | 21.820 | 182.614 |

The best measured short-batch configuration was 12 workers. This is not a
recommendation for a long training run: the required 10-minute sustained runs,
thermal behavior, aggregate parent/worker RSS, and equal-worker baseline pool
sweep were not captured. Those target-Mac checks remain pending.

## Validation

- `python3 -m pytest -q`: 53 passed in 7.99 seconds.
- Targeted optimization/follow-up tests: 10 passed in 3.87 seconds.
- Python bytecode compilation passed with `PYTHONPYCACHEPREFIX` redirected to
  `/tmp` because the sandbox blocks the default macOS Python cache directory.
- Saturated future-fit tests use an independent exhaustive implementation and
  verify fewer calls for both scorers.
- Tests cover supplied-legality reuse, invalid unproven actions, cache
  cold/warm/evicted equality, custom catalogues with repeated/nonsequential IDs,
  scorer parity, and state/board/catalogue/RNG immutability.
- Existing unchanged-board follow-up, runtime session, and real-match worker
  tests pass.

The plan's separate 12-game before/after action-sequence capture was not saved
before editing and cannot be reconstructed from this checkout because it has no
Git history. The larger 576-case before/after decision oracle passed exactly,
and the after-only 12-game pool results are deterministic across all six worker
counts, but these are not represented as a substitute for that missing
full-game before artifact.

## Artifacts and commands

Final implementation SHA-256 hashes:

```text
315ad95907628a7b6c699a65186d0d656ca2e56425f79cae94c115261fbf697b  scripts/train_genetic.py
8ff71c505d0cddbe648a06750da8107a926b517bced42dea2f4ab985b5b98dea  src/patchwork/agents/genetic_agent.py
0f2dcfec4172f0b1dec53e1b7e97abdc4406470b24a0f8674d6de76a390706b6  src/patchwork/agents/_genetic_geometry.py
8437e482a9b719b500a0a5307cedce1e6cb63cdabfa6354f77f712d1e096f716  scripts/benchmark_genetic.py
f1e82fc8553fde4b975dea4ea07a6147994cc71d69c91b3d7529c4340d78eddd  tests/test_genetic_optimization.py
```

Artifacts are under `experiments/performance/redundant-work/20260917/`:

- `before.json`: immutable before cases and timings
- `after.json`: exact-parity after cases and timings
- `pool-after.json`: spawned-pool records and timings
- `profile-after.pstats` and `profile-pass.json`: separate profiled pass

Re-run the decision benchmark:

```bash
python3 scripts/benchmark_genetic.py \
  --output experiments/performance/redundant-work/local/after.json \
  --repetitions 3
```

Re-run the spawned-pool sweep:

```bash
python3 scripts/benchmark_genetic.py --games-only \
  --pool-workers 1,4,6,8,10,12 --game-repeats 1 \
  --output experiments/performance/redundant-work/local/pool.json
```

Both commands exit normally when complete. Press `Ctrl+C` for normal early
shutdown; use a distinct output directory so the immutable artifacts above are
not overwritten.
