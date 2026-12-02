"""Bounded multiprocess current-model self-play collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from .config import HardwareBudget, SearchConfig, seed_partition
from .manifest import (
    create_immutable_manifest,
    experiment_manifest,
    source_fingerprints,
    write_json_atomic,
)
from .replay import ReplayStore


_MODEL = None
_EVALUATOR = None
_REPLAY = None
_SEARCH_CONFIG = None
_MODEL_VERSION = None
_MODEL_HASH = None
_CANCEL_FILE = None


def _selfplay_initializer(
    checkpoint: str,
    replay_root: str,
    simulations: int,
    cancel_file: str,
) -> None:
    global _MODEL, _EVALUATOR, _REPLAY, _SEARCH_CONFIG, _MODEL_VERSION, _MODEL_HASH, _CANCEL_FILE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import torch
    from patchwork.game import PatchworkGame
    from .selfplay import TorchEvaluator, make_model_config
    from .torch_model import PolicyValueNet, load_checkpoint

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if checkpoint.endswith(".mlx.zip"):
        from .mlx_model import read_mlx_weights

        _, metadata = read_mlx_weights(checkpoint)
    else:
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata = dict(raw.get("metadata", {})) if isinstance(raw, dict) else {}
    model_config = dict(metadata.get("model_config") or make_model_config(seed=11))
    model = PolicyValueNet(**model_config)
    metadata = load_checkpoint(checkpoint, model)
    model.eval()
    _MODEL = model
    _EVALUATOR = TorchEvaluator(model, "cpu")
    _REPLAY = ReplayStore(replay_root)
    _SEARCH_CONFIG = SearchConfig(simulations=simulations, dirichlet_fraction=0.25)
    _MODEL_VERSION = str(metadata.get("model_version", Path(checkpoint).stem))
    _MODEL_HASH = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    _CANCEL_FILE = Path(cancel_file)


def _selfplay_task(seed: int) -> dict[str, Any] | None:
    from .selfplay import collect_selfplay_game

    try:
        return collect_selfplay_game(
            seed,
            _EVALUATOR,
            _REPLAY,
            search_config=_SEARCH_CONFIG,
            model_version=_MODEL_VERSION,
            model_hash=_MODEL_HASH,
            cancel_file=_CANCEL_FILE,
        )
    except InterruptedError:
        return None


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


def run_selfplay(
    *,
    checkpoint: str | Path,
    replay_root: str | Path,
    run_dir: str | Path,
    games: int,
    workers: int,
    simulations: int = 64,
    start_seed: int = 30000,
    max_hours: float = 2.0,
) -> dict[str, Any]:
    budget = HardwareBudget()
    budget.validate()
    if games <= 0 or workers not in (1, 2, 4, 6, 8):
        raise ValueError("games must be positive and workers one of 1, 2, 4, 6, 8")
    if simulations <= 0 or not 0 < max_hours <= 6:
        raise ValueError("simulation count must be positive and each job capped at six hours")
    seeds = list(range(start_seed, start_seed + games))
    if any(seed_partition(seed) != "training" for seed in seeds):
        raise ValueError("self-play seeds must remain inside the frozen training partition")

    started = time.perf_counter()
    deadline = started + max_hours * 3600.0
    checkpoint_path = Path(checkpoint).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    model_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    replay_path = Path(replay_root).resolve()
    output = Path(run_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    cancel_file = output / "CANCEL"
    cancel_file.unlink(missing_ok=True)
    run_config = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": model_hash,
        "games": games,
        "workers": workers,
        "simulations": simulations,
        "start_seed": start_seed,
        "seed_stop_exclusive": start_seed + games,
        "max_hours": max_hours,
        "replay_root": str(replay_path),
        "inference_backend": "single-state CPU; MPS/MLX inference benchmark favored CPU",
    }
    root = Path(__file__).resolve().parents[2]
    sources = [root / "ALPHAZERO_EXECUTION_PLAN.md"]
    sources.extend(sorted((root / "training/alphazero").glob("*.py")))
    script_path = root / "scripts/run_alphazero_selfplay.py"
    if script_path.exists():
        sources.append(script_path)
    manifest = experiment_manifest(
        name=output.name,
        config=run_config,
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
    store = ReplayStore(replay_path)
    game_ids = store.completed_game_ids()
    pending = []
    for seed in seeds:
        game_id = f"az-selfplay-{seed}-{model_hash[:12]}"
        if game_id not in game_ids:
            pending.append(seed)
    completed: list[dict[str, Any]] = []
    existing = len(seeds) - len(pending)
    stop_reason = "completed"
    inflight = {}
    context = get_context("spawn")
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_selfplay_initializer,
        initargs=(str(checkpoint_path), str(replay_path), simulations, str(cancel_file)),
    )
    try:
        while pending or inflight:
            if time.perf_counter() >= deadline:
                stop_reason = "hard_wall_clock_limit"
                cancel_file.touch(exist_ok=True)
                pending.clear()
            while pending and len(inflight) < workers and time.perf_counter() < deadline:
                seed = pending.pop(0)
                inflight[pool.submit(_selfplay_task, seed)] = seed
            if not inflight:
                break
            done, _ = wait(inflight, timeout=5.0, return_when=FIRST_COMPLETED)
            for future in done:
                seed = inflight.pop(future)
                record = future.result()
                if record is not None:
                    completed.append(record)
                else:
                    stop_reason = "cancelled_before_game_completion"
            elapsed = time.perf_counter() - started
            complete_now = existing + len(completed)
            rate = len(completed) / max(elapsed, 1e-9)
            pids = [process.pid for process in pool._processes.values() if process.pid]
            pids.append(os.getpid())
            rss = _rss_mb(pids)
            positions = sum(item["positions"] for item in completed)
            state = {
                "phase": "self_play",
                "completed_games": complete_now,
                "requested_games": games,
                "percent": 100.0 * complete_now / games,
                "positions": positions,
                "games_per_hour": rate * 3600,
                "positions_per_hour": positions / max(elapsed, 1e-9) * 3600,
                "elapsed_seconds": elapsed,
                "eta_seconds": max(0, games - complete_now) / rate if rate > 0 else None,
                "loss": None,
                "model_version": model_hash[:12],
                "workers": workers,
                "simulations_per_move": simulations,
                "aggregate_worker_rss_mb": rss,
                "replay_games_persisted": len(store.completed_game_ids()),
                "stop_reason": "running" if pending or inflight else stop_reason,
            }
            write_json_atomic(status_path, state)
            print(json.dumps({
                "elapsed_s": round(elapsed, 1), "games": complete_now,
                "requested": games, "positions_per_hour": round(state["positions_per_hour"]),
                "games_per_hour": round(state["games_per_hour"], 1), "rss_mb": rss,
            }), flush=True)
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        cancel_file.touch(exist_ok=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        cancel_file.unlink(missing_ok=True)

    elapsed = time.perf_counter() - started
    persisted = store.completed_game_ids()
    completed_total = sum(
        f"az-selfplay-{seed}-{model_hash[:12]}" in persisted for seed in seeds
    )
    positions = sum(item["positions"] for item in completed)
    result = {
        "phase": "completed" if completed_total == games else "interrupted",
        "model_sha256": model_hash,
        "requested_games": games,
        "completed_games": completed_total,
        "positions_reported_this_job": positions,
        "positions_per_hour_this_job": positions / max(elapsed, 1e-9) * 3600,
        "games_per_hour_this_job": len(completed) / max(elapsed, 1e-9) * 3600,
        "elapsed_seconds": elapsed,
        "workers": workers,
        "simulations_per_move": simulations,
        "stop_reason": stop_reason,
    }
    write_json_atomic(output / "final.json", result)
    write_json_atomic(status_path, {**result, "percent": 100.0 * completed_total / games, "eta_seconds": 0})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--replay-root", type=Path, default=Path("experiments/alphazero/replay-v1"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--start-seed", type=int, default=30010)
    parser.add_argument("--max-hours", type=float, default=0.25)
    args = parser.parse_args()
    print(json.dumps(run_selfplay(
        checkpoint=args.checkpoint,
        replay_root=args.replay_root,
        run_dir=args.run_dir,
        games=args.games,
        workers=args.workers,
        simulations=args.simulations,
        start_seed=args.start_seed,
        max_hours=args.max_hours,
    ), sort_keys=True))


if __name__ == "__main__":
    main()
