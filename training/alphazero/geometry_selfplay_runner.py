"""Bounded, resumable self-play collection from the frozen geometry MCTS agent."""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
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


def _worker(task: tuple[int, int, str, str, str]) -> dict[str, Any] | None:
    seed, mcts_seed, replay_root, cancel_file, value_artifact = task
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    from .selfplay import collect_geometry_selfplay_game

    return collect_geometry_selfplay_game(
        seed,
        ReplayStore(replay_root),
        mcts_seed=mcts_seed,
        value_artifact=value_artifact,
        cancel_file=cancel_file,
    )


def _rss_mb(pids: list[int]) -> float | None:
    if not pids:
        return 0.0
    try:
        result = subprocess.run(
            ["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode:
        return None
    return sum(int(line) for line in result.stdout.splitlines() if line.strip().isdigit()) / 1024.0


def run_geometry_selfplay(
    *,
    replay_root: str | Path,
    run_dir: str | Path,
    games: int,
    workers: int,
    start_seed: int = 31000,
    max_hours: float = 1.0,
    value_artifact: str | Path | None = None,
) -> dict[str, Any]:
    budget = HardwareBudget()
    budget.validate()
    if games <= 0 or workers not in (1, 2, 4, 6, 8):
        raise ValueError("games must be positive and workers one of 1, 2, 4, 6, 8")
    if not 0 < max_hours <= 6:
        raise ValueError("geometry self-play jobs must be capped at six hours")
    seeds = list(range(start_seed, start_seed + games))
    if any(seed_partition(seed) != "training" for seed in seeds):
        raise ValueError("geometry self-play seeds must remain in the training partition")

    root = Path(__file__).resolve().parents[2]
    artifact = Path(value_artifact or root / "experiments/mcts/state-value-default-20260924.json").resolve()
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
        "replay_root": str(replay_path),
        "teacher": "geometry-value-mcts-self-play-v1",
        "value_artifact": str(artifact),
        "temperature": "visit sampling for first 12 turns, then max visits",
    }
    sources = [root / "ALPHAZERO_RECOVERY_PLAN_20260925.md"]
    sources.extend(sorted((root / "training/alphazero").glob("*.py")))
    sources.extend(
        path for path in (
            root / "src/patchwork/agents/mcts_agent.py",
            root / "src/patchwork/agents/state_value.py",
            root / "scripts/run_geometry_selfplay.py",
        ) if path.exists()
    )
    sources.append(artifact)
    manifest = experiment_manifest(
        name=output.name,
        config=config,
        fingerprints=source_fingerprints(sources, root),
        python_version=platform.python_version(),
        platform_string=platform.platform(),
        hardware={
            "machine": "MacBook Pro M4 Pro",
            "cpu_cores": 14,
            "performance_cores": 10,
            "efficiency_cores": 4,
            "gpu_cores": 20,
            "unified_memory_gb": 48,
        },
    )
    create_immutable_manifest(output / "manifest.json", manifest)

    replay = ReplayStore(replay_path)
    persisted = replay.completed_game_ids()
    pending = []
    for seed in seeds:
        game_id = f"az-geometry-selfplay-v1-{seed}"
        if game_id not in persisted:
            pending.append((seed, seed ^ 0x7A39, str(replay_path), str(cancel_file), str(artifact)))

    started = time.perf_counter()
    deadline = started + max_hours * 3600.0
    completed: list[dict[str, Any]] = []
    started_count = len(seeds) - len(pending)
    stop_reason = "completed"
    inflight = {}
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
    try:
        while pending or inflight:
            if time.perf_counter() >= deadline:
                stop_reason = "hard_wall_clock_limit"
                cancel_file.touch(exist_ok=True)
                pending.clear()
            while pending and len(inflight) < workers and time.perf_counter() < deadline:
                task = pending.pop(0)
                future = pool.submit(_worker, task)
                inflight[future] = task[0]
            if not inflight:
                break
            done, _ = wait(inflight, timeout=5.0, return_when=FIRST_COMPLETED)
            for future in done:
                inflight.pop(future)
                result = future.result()
                if result is not None:
                    completed.append(result)
                else:
                    stop_reason = "cancelled_before_game_completion"
            elapsed = time.perf_counter() - started
            rate = len(completed) / max(elapsed, 1e-9)
            total_done = started_count + len(completed)
            remaining = max(0, games - total_done)
            child_pids = [process.pid for process in pool._processes.values() if process.pid]
            child_pids.append(os.getpid())
            positions = sum(item["positions"] for item in completed)
            status = {
                "phase": "geometry_selfplay",
                "completed_games": total_done,
                "requested_games": games,
                "percent": 100.0 * total_done / games,
                "positions_reported_this_job": positions,
                "games_per_hour": rate * 3600.0,
                "positions_per_hour": positions / max(elapsed, 1e-9) * 3600.0,
                "elapsed_seconds": elapsed,
                "eta_seconds": remaining / rate if rate > 0 else None,
                "workers": workers,
                "aggregate_worker_rss_mb": _rss_mb(child_pids),
                "replay_games_persisted": len(replay.completed_game_ids()),
                "stop_reason": "running" if pending or inflight else stop_reason,
            }
            write_json_atomic(status_path, status)
            print(json.dumps({
                "elapsed_s": round(elapsed, 1),
                "games": total_done,
                "requested": games,
                "games_per_hour": round(status["games_per_hour"], 1),
                "positions_per_hour": round(status["positions_per_hour"]),
                "rss_mb": status["aggregate_worker_rss_mb"],
            }), flush=True)
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        cancel_file.touch(exist_ok=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        cancel_file.unlink(missing_ok=True)

    elapsed = time.perf_counter() - started
    persisted = replay.completed_game_ids()
    completed_total = sum(f"az-geometry-selfplay-v1-{seed}" in persisted for seed in seeds)
    positions = sum(item["positions"] for item in completed)
    result = {
        "phase": "completed" if completed_total == games else "interrupted",
        "requested_games": games,
        "completed_games": completed_total,
        "positions_reported_this_job": positions,
        "replay_games_persisted": len(persisted),
        "positions_per_hour_this_job": positions / max(elapsed, 1e-9) * 3600.0,
        "games_per_hour_this_job": len(completed) / max(elapsed, 1e-9) * 3600.0,
        "elapsed_seconds": elapsed,
        "workers": workers,
        "stop_reason": stop_reason,
    }
    write_json_atomic(output / "final.json", result)
    write_json_atomic(status_path, {**result, "percent": 100.0 * completed_total / games, "eta_seconds": 0})
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-root", type=Path, default=Path("experiments/alphazero/replay-v1"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start-seed", type=int, default=31000)
    parser.add_argument("--max-hours", type=float, default=0.5)
    parser.add_argument("--value-artifact", type=Path)
    args = parser.parse_args()
    result = run_geometry_selfplay(
        replay_root=args.replay_root,
        run_dir=args.run_dir,
        games=args.games,
        workers=args.workers,
        start_seed=args.start_seed,
        max_hours=args.max_hours,
        value_artifact=args.value_artifact,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
