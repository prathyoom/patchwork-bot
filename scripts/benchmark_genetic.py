"""Repeatable parity and throughput benchmark for the genetic scorers.

This is intentionally separate from the coevolution runner: it rebuilds a
fixed corpus from random legal-action prefixes and never breeds genomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import scripts.train_genetic as runner  # noqa: E402
from patchwork.agents import genetic_agent as playable  # noqa: E402
from patchwork.game import PatchworkGame  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _corpus() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    for seed in range(12):
        game = PatchworkGame()
        game.reset(seed=seed, shuffle_patches=True)
        chooser = np.random.default_rng(10_000 + seed)
        prefix: list[int] = []
        normal_seen = 0
        captured: set[str] = set()
        while not game._require_state().terminated:
            state = game._require_state()
            legal = game.legal_actions()
            if state.phase.value == "normal":
                normal_seen += 1
                progress = max(player.time for player in state.players)
                label = "early" if progress < 12 else "middle" if progress < 36 else "late"
                if label not in captured:
                    fixtures.append(
                        {
                            "id": f"seed-{seed}-{label}",
                            "seed": seed,
                            "prefix": list(prefix),
                            "actor": state.active_player,
                            "class": label,
                        }
                    )
                    captured.add(label)
            action = int(legal[int(chooser.integers(len(legal)))])
            prefix.append(action)
            game.step(action)
    return fixtures


def _rebuild(fixture: dict[str, Any]) -> PatchworkGame:
    game = PatchworkGame()
    game.reset(seed=int(fixture["seed"]), shuffle_patches=True)
    for action in fixture["prefix"]:
        game.step(int(action))
    return game


def _genomes() -> list[tuple[str, tuple[float, ...]]]:
    values = [
        ("runner-baseline", runner.Genome.seed_baseline().as_vector()),
        ("bundled-default", playable.DEFAULT_GENOME.as_vector()),
        ("zero", (0.0,) * 8),
        ("upper", (4.0, 4.0, 4.0, 4.0, 0.1, 4.0, 4.0, 1.0)),
    ]
    rng = np.random.default_rng(20260917)
    for index in range(4):
        values.append((f"random-{index}", runner.Genome.random(rng).as_vector()))
    return values


def _record(module: Any, game: PatchworkGame, vector: tuple[float, ...], beam: int) -> dict[str, Any]:
    genome = module.Genome(*vector)
    agent = module.GeneticAgent(genome, beam_width=beam)
    state = game._require_state()
    legal = game.legal_actions()
    shortlist = agent._shortlist(game, state.active_player)
    quick = [[action, module._quick_score(game, action, state.active_player, agent.genome)] for action in shortlist]
    action = agent.select_action(game)
    return {
        "legal": legal,
        "shortlist": shortlist,
        "quick_scores": quick,
        "action": action,
        "explanation": deepcopy(agent.last_explanation),
    }


def run(repetitions: int) -> dict[str, Any]:
    fixtures = _corpus()
    cases: list[dict[str, Any]] = []
    for fixture in fixtures:
        for genome_name, vector in _genomes():
            for beam in (1, 3):
                game = _rebuild(fixture)
                left = _record(runner, game, vector, beam)
                right = _record(playable, game, vector, beam)
                if left != right:
                    raise AssertionError(f"scorer mismatch: {fixture['id']} {genome_name} beam={beam}")
                cases.append({"fixture": fixture["id"], "genome": genome_name, "beam": beam, "result": left})

    production = [(fixture, vector) for fixture in fixtures for _, vector in _genomes()[:2]]
    timings: list[float] = []
    # Warmup is excluded.
    for fixture, vector in production[:4]:
        _record(playable, _rebuild(fixture), vector, 3)
    for _ in range(repetitions):
        started = perf_counter()
        for fixture, vector in production:
            _record(playable, _rebuild(fixture), vector, 3)
        timings.append(perf_counter() - started)

    fixture_payload = json.dumps(fixtures, sort_keys=True, separators=(",", ":")).encode()
    source_paths = [ROOT / "scripts/train_genetic.py", ROOT / "src/patchwork/agents/genetic_agent.py"]
    return {
        "schema": 1,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": __import__("os").cpu_count(),
            "numpy": np.__version__,
        },
        "source_hashes": {str(path.relative_to(ROOT)): _sha256(path) for path in source_paths},
        "fixture_hash": hashlib.sha256(fixture_payload).hexdigest(),
        "fixtures": fixtures,
        "cases": cases,
        "timing": {
            "decisions_per_repetition": len(production),
            "repetitions": repetitions,
            "seconds": timings,
            "median_seconds": median(timings),
            "decisions_per_second": len(production) / median(timings),
        },
    }


def _fixed_game_job(seed: int, seat: int, repeat: int) -> dict[str, Any]:
    return runner._play_match_game(
        runner.Genome.seed_baseline(),
        runner.Genome(*playable.DEFAULT_GENOME.as_vector()),
        market_seed=seed,
        patch_order="shuffled",
        candidate_seat=seat,
        candidate_id="runner-baseline",
        opponent_id="bundled-default",
        opponent_kind="genetic",
        opponent_stream_id=0,
        task_id=f"fixed-{seed}-seat-{seat}-repeat-{repeat}",
    )


def run_game_pools(worker_counts: list[int], repeats: int) -> dict[str, Any]:
    jobs = [(seed, seat, repeat) for repeat in range(repeats) for seed in range(6) for seat in (0, 1)]
    results: dict[str, Any] = {}
    context = mp.get_context("spawn")
    for workers in worker_counts:
        whole_started = perf_counter()
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            # Force process startup separately from the measured fixed batch.
            warmups = [executor.submit(_fixed_game_job, 9000 + index, index % 2, -1) for index in range(workers)]
            for future in warmups:
                future.result()
            started = perf_counter()
            records = list(executor.map(lambda_args_adapter, jobs))
            steady_seconds = perf_counter() - started
        whole_seconds = perf_counter() - whole_started
        results[str(workers)] = {
            "games": len(records),
            "steady_seconds": steady_seconds,
            "whole_seconds": whole_seconds,
            "games_per_second": len(records) / steady_seconds,
            "records": records,
        }
    return {"jobs": jobs, "workers": results}


def lambda_args_adapter(args: tuple[int, int, int]) -> dict[str, Any]:
    """Top-level spawn-safe adapter for executor.map."""

    return _fixed_game_job(*args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--games-only", action="store_true")
    parser.add_argument("--pool-workers", default="1,4,6,8,10,12")
    parser.add_argument("--game-repeats", type=int, default=1)
    args = parser.parse_args()
    if args.games_only:
        workers = [int(value) for value in args.pool_workers.split(",") if value]
        payload = {"schema": 1, "game_pools": run_game_pools(workers, args.game_repeats)}
    else:
        payload = run(args.repetitions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    if "timing" in payload:
        summary = payload["timing"]
    else:
        summary = {
            workers: {
                key: result[key]
                for key in ("games", "steady_seconds", "whole_seconds", "games_per_second")
            }
            for workers, result in payload.get("game_pools", {}).get("workers", {}).items()
        }
    print(json.dumps({"output": str(args.output), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
