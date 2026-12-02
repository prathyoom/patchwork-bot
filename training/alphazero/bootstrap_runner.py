"""Bounded parallel Genetic/MCTS demonstration collection."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from .config import HardwareBudget, seed_partition
from .manifest import (
    create_immutable_manifest,
    experiment_manifest,
    source_fingerprints,
    write_json_atomic,
)
from .replay import ReplayStore


def _bootstrap_worker(task: tuple[int, int, int, str, str]) -> dict[str, Any] | None:
    seed, mcts_seat, mcts_seed, replay_root, cancel_file = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    from .selfplay import collect_bootstrap_game

    store = ReplayStore(replay_root)
    return collect_bootstrap_game(
        seed,
        store,
        mcts_seat=mcts_seat,
        mcts_seed=mcts_seed,
        exploration_rate=0.10,
        cancel_file=cancel_file,
    )


def _rss_mb(pids: list[int]) -> float | None:
    if not pids:
        return 0.0
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return None
    if result.returncode:
        return None
    return sum(int(line) for line in result.stdout.splitlines() if line.strip().isdigit()) / 1024.0


def run_bootstrap(
    *,
    replay_root: str | Path,
    run_dir: str | Path,
    games: int,
    workers: int,
    start_seed: int = 30000,
    max_hours: float = 2.0,
) -> dict[str, Any]:
    budget = HardwareBudget()
    budget.validate()
    if games <= 0 or workers not in (1, 2, 4, 6, 8):
        raise ValueError("games must be positive and workers one of 1, 2, 4, 6, 8")
    if not 0 < max_hours <= 6:
        raise ValueError("bootstrap job wall-clock limit must be at most six hours")
    seeds = list(range(start_seed, start_seed + games))
    if any(seed_partition(seed) != "training" for seed in seeds):
        raise ValueError("bootstrap seeds must remain inside the frozen training partition")

    started = time.perf_counter()
    deadline = started + max_hours * 3600
    replay_path = Path(replay_root).resolve()
    output = Path(run_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    cancel_file = output / "CANCEL"
    cancel_file.unlink(missing_ok=True)
    config = {
        "games": games,
        "workers": workers,
        "start_seed": start_seed,
        "seed_stop_exclusive": start_seed + games,
        "max_hours": max_hours,
        "mcts": "MCTS_ELITE_CONFIG (96 simulations, 0.90-second move ceiling)",
        "legal_action_exploration_rate": 0.10,
        "replay_root": str(replay_path),
    }
    root = Path(__file__).resolve().parents[2]
    sources = [root / "ALPHAZERO_EXECUTION_PLAN.md"]
    sources.extend(sorted((root / "training/alphazero").glob("*.py")))
    script_path = root / "scripts/run_alphazero_bootstrap.py"
    if script_path.exists():
        sources.append(script_path)
    manifest = experiment_manifest(
        name=output.name,
        config=config,
        fingerprints=source_fingerprints(sources, root),
        python_version=platform.python_version(),
        platform_string=platform.platform(),
        hardware={
            "machine": "MacBook Pro M4 Pro", "cpu_cores": 14,
            "performance_cores": 10, "efficiency_cores": 4,
            "gpu_cores": 20, "unified_memory_gb": 48,
        },
    )
    create_immutable_manifest(output / "manifest.json", manifest)
    replay = ReplayStore(replay_path)
    pending = []
    completed_ids = replay.completed_game_ids()
    for seed in seeds:
        mcts_seat = seed % 2
        game_id = f"az-bootstrap-{seed}-seat{mcts_seat}"
        if game_id not in completed_ids:
            pending.append((seed, mcts_seat, seed ^ 0xAC31, str(replay_path), str(cancel_file)))
    completed: list[dict[str, Any]] = []
    started_count = len(seeds) - len(pending)
    stop_reason = "completed"
    inflight = {}
    context = get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)
    try:
        while pending or inflight:
            if time.perf_counter() >= deadline:
                stop_reason = "hard_wall_clock_limit"
                cancel_file.touch(exist_ok=True)
                pending.clear()
            while pending and len(inflight) < workers and time.perf_counter() < deadline:
                task = pending.pop(0)
                future = pool.submit(_bootstrap_worker, task)
                inflight[future] = task[0]
            if not inflight:
                break
            done, _ = wait(inflight, timeout=5.0, return_when=FIRST_COMPLETED)
            for future in done:
                seed = inflight.pop(future)
                result = future.result()
                if result is not None:
                    completed.append(result)
                else:
                    stop_reason = "cancelled_before_game_completion"
            elapsed = time.perf_counter() - started
            total_done = started_count + len(completed)
            rate = len(completed) / max(elapsed, 1e-9)
            remaining = max(0, games - total_done)
            child_pids = [process.pid for process in pool._processes.values() if process.pid]
            child_pids.append(os.getpid())
            rss = _rss_mb(child_pids)
            status = {
                "phase": "bootstrap",
                "completed_games": total_done,
                "requested_games": games,
                "percent": 100.0 * total_done / games,
                "positions": sum(item["positions"] for item in completed),
                "games_per_hour": rate * 3600.0,
                "positions_per_hour": sum(item["positions"] for item in completed) / max(elapsed, 1e-9) * 3600,
                "elapsed_seconds": elapsed,
                "eta_seconds": remaining / rate if rate > 0 else None,
                "loss": None,
                "model_version": "frozen-genetic-mcts-bootstrap-v1",
                "workers": workers,
                "aggregate_worker_rss_mb": rss,
                "replay_games_persisted": len(replay.completed_game_ids()),
                "stop_reason": "running" if pending or inflight else stop_reason,
            }
            write_json_atomic(status_path, status)
            print(json.dumps({
                "elapsed_s": round(elapsed, 1), "games": total_done,
                "requested": games, "games_per_hour": round(status["games_per_hour"], 1),
                "positions_per_hour": round(status["positions_per_hour"]), "rss_mb": rss,
            }), flush=True)
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        cancel_file.touch(exist_ok=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        cancel_file.unlink(missing_ok=True)

    elapsed = time.perf_counter() - started
    persisted = replay.completed_game_ids()
    completed_total = sum(
        f"az-bootstrap-{seed}-seat{seed % 2}" in persisted for seed in seeds
    )
    positions = sum(item["positions"] for item in completed)
    result = {
        "phase": "completed" if completed_total == games else "interrupted",
        "requested_games": games,
        "completed_games": completed_total,
        "positions_reported_this_job": positions,
        "replay_games_persisted": len(persisted),
        "positions_per_hour_this_job": positions / max(elapsed, 1e-9) * 3600,
        "games_per_hour_this_job": len(completed) / max(elapsed, 1e-9) * 3600,
        "elapsed_seconds": elapsed,
        "workers": workers,
        "stop_reason": stop_reason,
    }
    write_json_atomic(output / "final.json", result)
    write_json_atomic(status_path, {**result, "percent": 100.0 * completed_total / games,
                                    "eta_seconds": 0})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-root", type=Path, default=Path("experiments/alphazero/replay-v1"))
    parser.add_argument("--run-dir", type=Path, default=Path("experiments/alphazero/bootstrap-v1"))
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start-seed", type=int, default=30000)
    parser.add_argument("--max-hours", type=float, default=0.25)
    args = parser.parse_args()
    print(json.dumps(run_bootstrap(
        replay_root=args.replay_root, run_dir=args.run_dir, games=args.games,
        workers=args.workers, start_seed=args.start_seed, max_hours=args.max_hours,
    ), sort_keys=True))


if __name__ == "__main__":
    main()
