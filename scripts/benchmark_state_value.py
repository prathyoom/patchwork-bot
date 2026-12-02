"""Benchmark the state-value evaluator on replayable early/middle/late states.

Example:
    PYTHONPYCACHEPREFIX=/private/tmp/patchwork-pycache \
      python3 scripts/benchmark_state_value.py --repetitions 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patchwork.agents.state_value import (  # noqa: E402
    VALUE_MODEL_VERSION,
    evaluate_state,
)
from patchwork.game import PatchworkGame  # noqa: E402


def _fixtures(count: int) -> list[dict[str, object]]:
    fixtures: list[dict[str, object]] = []
    for seed in range(count):
        game = PatchworkGame()
        game.reset(seed=seed, shuffle_patches=True)
        rng = np.random.default_rng(50_000 + seed)
        prefix: list[int] = []
        captured: set[str] = set()
        while not game._require_state().terminated:
            state = game._require_state()
            progress = max(player.time for player in state.players)
            label = "early" if progress < 12 else "middle" if progress < 36 else "late"
            if state.phase.value == "normal" and label not in captured:
                fixtures.append({"seed": seed, "prefix": list(prefix), "class": label})
                captured.add(label)
            legal = game.legal_actions()
            prefix.append(int(legal[int(rng.integers(len(legal)))]))
            game.step(prefix[-1])
    return fixtures


def _rebuild(fixture: dict[str, object]) -> PatchworkGame:
    game = PatchworkGame()
    game.reset(seed=int(fixture["seed"]), shuffle_patches=True)
    for action in fixture["prefix"]:  # type: ignore[union-attr]
        game.step(int(action))
    return game


def run(repetitions: int, seed_count: int) -> dict[str, object]:
    fixtures = _fixtures(seed_count)
    timings: list[float] = []
    # Warm caches before timing the hot path.
    for fixture in fixtures:
        evaluate_state(_rebuild(fixture), 0)
    for _ in range(repetitions):
        started = perf_counter()
        for fixture in fixtures:
            game = _rebuild(fixture)
            evaluate_state(game, 0)
            evaluate_state(game, 1)
        timings.append(perf_counter() - started)
    decisions = len(fixtures) * 2
    return {
        "schema": 1,
        "model_version": VALUE_MODEL_VERSION,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "numpy": np.__version__,
        },
        "fixture_count": len(fixtures),
        "fixture_classes": {label: sum(item["class"] == label for item in fixtures) for label in ("early", "middle", "late")},
        "fixture_hash": hashlib.sha256(json.dumps(fixtures, sort_keys=True).encode()).hexdigest(),
        "timing": {
            "decisions": decisions,
            "repetitions": repetitions,
            "seconds": timings,
            "median_seconds": median(timings),
            "decisions_per_second": decisions / median(timings),
            "milliseconds_per_decision": 1000.0 * median(timings) / decisions,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repetitions <= 0 or args.seeds <= 0:
        parser.error("--repetitions and --seeds must be positive")
    result = run(args.repetitions, args.seeds)
    payload = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
