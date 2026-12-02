"""Measure 4/6/8 CPU self-play actors and track sustained resource behavior."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from patchwork.game import PatchworkGame

from .config import HardwareBudget, SearchConfig
from .fast_geometry import legal_actions
from .manifest import write_json_atomic
from .puct import PUCTSearch
from .selfplay import TorchEvaluator, make_model_config


def _actor_worker(args: tuple[int, float, int, int, str]) -> dict[str, Any]:
    worker_id, deadline, simulations, seed_base, cancel_file = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import resource
    import torch
    from .torch_model import PolicyValueNet

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    config = make_model_config(seed=11)
    model = PolicyValueNet(**config).eval()
    evaluator = TorchEvaluator(model, "cpu")
    games = 0
    positions = 0
    simulations_total = 0
    decisions: list[tuple[float, float]] = []
    illegal = 0
    local_start = time.perf_counter()
    game_index = 0
    while time.perf_counter() < deadline and not Path(cancel_file).exists():
        game = PatchworkGame()
        seed = seed_base + ((worker_id * 37 + game_index) % 2)
        game.reset(seed=seed, shuffle_patches=True)
        search = PUCTSearch(
            evaluator,
            SearchConfig(simulations=simulations, dirichlet_fraction=0.25),
            seed=seed ^ (worker_id << 16) ^ game_index,
        )
        game_positions = 0
        while not game._require_state().terminated:
            if Path(cancel_file).exists():
                break
            started = time.perf_counter()
            result = search.search(game, root_noise=True)
            elapsed = time.perf_counter() - started
            legal = legal_actions(game)
            if result.selected_action not in legal:
                illegal += 1
                break
            game.step_known_legal(result.selected_action)
            game_positions += 1
            simulations_total += result.completed_simulations
            decisions.append((started - local_start, elapsed))
        if game._require_state().terminated and illegal == 0:
            games += 1
            positions += game_positions
        else:
            break
        game_index += 1
    elapsed_total = max(time.perf_counter() - local_start, 1e-9)
    latency = [value * 1000 for _, value in decisions]
    max_rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    max_rss_mb = max_rss_raw / (1024 * 1024)  # ru_maxrss is bytes on macOS.
    window_counts: dict[int, int] = {}
    for offset, _ in decisions:
        window_counts[int(offset // 10)] = window_counts.get(int(offset // 10), 0) + 1
    windows = [
        {"window_start_s": start * 10, "positions": count,
         "positions_per_second": count / 10.0}
        for start, count in sorted(window_counts.items())
    ]
    return {
        "worker_id": worker_id,
        "elapsed_seconds": elapsed_total,
        "completed_games": games,
        "completed_positions": positions,
        "decision_count": len(decisions),
        "positions_per_hour": positions / elapsed_total * 3600.0,
        "games_per_hour": games / elapsed_total * 3600.0,
        "simulations_per_second": simulations_total / elapsed_total,
        "simulation_count": simulations_total,
        "decision_ms_p50": float(np.percentile(latency, 50)) if latency else 0.0,
        "decision_ms_p95": float(np.percentile(latency, 95)) if latency else 0.0,
        "decision_ms_max": max(latency) if latency else 0.0,
        "illegal_actions": illegal,
        "max_rss_mb": max_rss_mb,
        "decision_windows_10s": windows,
        "stop_reason": "cancelled" if Path(cancel_file).exists() else "group_deadline",
    }


def _process_rss_mb(pids: list[int]) -> float | None:
    if not pids:
        return 0.0
    try:
        completed = subprocess.run(
            ["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
            capture_output=True, text=True, check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    values = [int(line.strip()) for line in completed.stdout.splitlines() if line.strip().isdigit()]
    return sum(values) / 1024.0


def _memory_pressure() -> dict[str, int | float | None]:
    try:
        completed = subprocess.run(
            ["memory_pressure"], capture_output=True, text=True, check=False
        )
    except OSError:
        return {"free_percent": None, "swapins": None, "swapouts": None}
    text = completed.stdout + completed.stderr
    free = re.search(r"(?:free percentage|free):\s*(\d+(?:\.\d+)?)%", text, re.IGNORECASE)
    swapin = re.search(r"Swapins:\s*(\d+)", text)
    swapout = re.search(r"Swapouts:\s*(\d+)", text)
    return {
        "free_percent": float(free.group(1)) if free else None,
        "swapins": int(swapin.group(1)) if swapin else None,
        "swapouts": int(swapout.group(1)) if swapout else None,
    }


def _run_group(
    actor_count: int,
    seconds: float,
    hard_deadline: float,
    *,
    simulations: int,
    seed_base: int,
    cancel_file: Path,
    on_progress,
) -> dict[str, Any]:
    group_started = time.perf_counter()
    group_deadline = min(group_started + seconds, hard_deadline)
    args = [
        (worker, group_deadline, simulations, seed_base, str(cancel_file))
        for worker in range(actor_count)
    ]
    results = []
    memory_samples = []
    context = get_context("spawn")
    with ProcessPoolExecutor(max_workers=actor_count, mp_context=context) as pool:
        futures = [pool.submit(_actor_worker, item) for item in args]
        while futures:
            done, futures = wait(futures, timeout=5.0, return_when=FIRST_COMPLETED)
            for future in done:
                results.append(future.result())
            pids = [process.pid for process in pool._processes.values() if process.pid]
            pids.append(os.getpid())
            sample = {
                "elapsed_seconds": time.perf_counter(),
                "worker_rss_mb": _process_rss_mb(pids),
                "memory_pressure": _memory_pressure(),
            }
            memory_samples.append(sample)
            on_progress({
                "actor_count": actor_count,
                "workers_completed": len(results),
                "worker_count": actor_count,
                "worker_rss_mb": sample["worker_rss_mb"],
                "memory_pressure": sample["memory_pressure"],
                "seconds_remaining": max(0.0, group_deadline - time.perf_counter()),
            })
            if time.perf_counter() >= hard_deadline:
                cancel_file.touch(exist_ok=True)
        if futures:
            # A cap-triggered stop is filesystem-signalled and each worker checks per move.
            cancel_file.touch(exist_ok=True)
    elapsed = max(time.perf_counter() - group_started, 1e-9)
    total_positions = sum(item["completed_positions"] for item in results)
    total_games = sum(item["completed_games"] for item in results)
    all_decisions = [item["decision_ms_p95"] for item in results if item["decision_count"]]
    first_rates, last_rates = [], []
    for item in results:
        windows = item["decision_windows_10s"]
        if len(windows) >= 2:
            first_rates.append(windows[0]["positions_per_second"])
            last_rates.append(windows[-1]["positions_per_second"])
    return {
        "actor_count": actor_count,
        "simulation_budget_per_move": simulations,
        "elapsed_seconds": elapsed,
        "completed_games": total_games,
        "completed_positions": total_positions,
        "positions_per_hour": total_positions / max(elapsed, 1e-9) * 3600.0,
        "games_per_hour": total_games / max(elapsed, 1e-9) * 3600.0,
        "simulations_per_second": sum(item["simulation_count"] for item in results) / max(elapsed, 1e-9),
        "decision_ms_p95": float(np.percentile(all_decisions, 95)) if all_decisions else 0.0,
        "illegal_actions": sum(item["illegal_actions"] for item in results),
        "max_worker_rss_mb": max((item["max_rss_mb"] for item in results), default=0.0),
        "peak_aggregate_worker_rss_mb": max(
            (item["worker_rss_mb"] or 0.0 for item in memory_samples), default=0.0
        ),
        "memory_samples": memory_samples,
        "thermal_throughput_proxy": {
            "first_window_positions_per_second_mean": float(np.mean(first_rates)) if first_rates else None,
            "last_window_positions_per_second_mean": float(np.mean(last_rates)) if last_rates else None,
            "last_over_first": (
                float(np.mean(last_rates) / np.mean(first_rates))
                if first_rates and np.mean(first_rates) > 0 else None
            ),
            "note": "sustained throughput proxy; macOS thermal sensors were unavailable in the sandbox",
        },
        "workers": results,
    }


def run_actor_sweep(
    *,
    output: Path,
    seconds_per_group: float = 60.0,
    simulations: int = 64,
    max_hours: float = 1.0,
) -> dict[str, Any]:
    budget = HardwareBudget()
    budget.validate()
    if not 0 < max_hours <= 6:
        raise ValueError("actor sweep wall-clock limit must be at most six hours")
    if seconds_per_group <= 0 or simulations <= 0:
        raise ValueError("actor group duration and simulation count must be positive")
    started_at = time.perf_counter()
    hard_deadline = started_at + max_hours * 3600.0
    cancel_file = output.with_suffix(".cancel")
    cancel_file.unlink(missing_ok=True)
    completed_groups: list[dict[str, Any]] = []
    expected_groups = (4, 6, 8)
    status_path = output.with_suffix(".status.json")

    def progress(payload: dict[str, Any]) -> None:
        completed = len(completed_groups)
        write_json_atomic(
            status_path,
            {
                "phase": "actor_sweep",
                "completed_groups": completed,
                "total_groups": len(expected_groups),
                "percent": 100.0 * completed / len(expected_groups),
                "elapsed_seconds": time.perf_counter() - started_at,
                "eta_seconds": max(0.0, (len(expected_groups) - completed) * seconds_per_group),
                "latest": payload,
                "model_version": "fixed-random-initialization-seed-11",
                "loss": None,
                "stop_reason": "running",
            },
        )
        print(json.dumps({"elapsed_s": round(time.perf_counter() - started_at, 1), **payload}), flush=True)

    stop_reason = "completed"
    try:
        for group_index, actor_count in enumerate(expected_groups):
            if time.perf_counter() >= hard_deadline:
                stop_reason = "hard_wall_clock_limit"
                cancel_file.touch(exist_ok=True)
                break
            result = _run_group(
                actor_count,
                seconds_per_group,
                hard_deadline,
                simulations=simulations,
                seed_base=12038,
                cancel_file=cancel_file,
                on_progress=progress,
            )
            completed_groups.append(result)
            write_json_atomic(status_path, {
                "phase": "actor_sweep",
                "completed_groups": len(completed_groups),
                "total_groups": len(expected_groups),
                "percent": 100.0 * len(completed_groups) / len(expected_groups),
                "elapsed_seconds": time.perf_counter() - started_at,
                "eta_seconds": max(0.0, (len(expected_groups) - len(completed_groups)) * seconds_per_group),
                "latest": result,
                "model_version": "fixed-random-initialization-seed-11",
                "loss": None,
                "stop_reason": "running" if len(completed_groups) < len(expected_groups) else "completed",
            })
            print(json.dumps({
                "actor_count": actor_count,
                "completed_positions": result["completed_positions"],
                "positions_per_hour": round(result["positions_per_hour"]),
                "p95_ms": round(result["decision_ms_p95"], 2),
                "rss_mb": round(result["peak_aggregate_worker_rss_mb"]),
            }), flush=True)
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        cancel_file.touch(exist_ok=True)
    finally:
        cancel_file.unlink(missing_ok=True)

    baseline_rate = next((item["positions_per_hour"] for item in completed_groups
                          if item["actor_count"] == 4), None)
    for item in completed_groups:
        item["parallel_efficiency_vs_4"] = (
            item["positions_per_hour"] / (baseline_rate * item["actor_count"] / 4.0)
            if baseline_rate else None
        )
    result = {
        "protocol": "patchwork-alphazero-v1",
        "purpose": "CPU actor throughput calibration only; no strength evidence",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": {
            "cpu_cores": 14,
            "performance_cores": 10,
            "efficiency_cores": 4,
            "gpu_cores": 20,
            "unified_memory_gb": 48,
        },
        "thread_limits": {"BLAS": 1, "OpenMP": 1, "Torch intra-op": 1, "Torch inter-op": 1},
        "simulation_budget_per_move": simulations,
        "seconds_per_actor_count": seconds_per_group,
        "max_wall_hours": max_hours,
        "actor_counts": completed_groups,
        "stop_reason": stop_reason,
        "started_monotonic": started_at,
        "elapsed_seconds": time.perf_counter() - started_at,
    }
    write_json_atomic(output, result)
    write_json_atomic(status_path, {
        "phase": "completed" if stop_reason == "completed" else "interrupted",
        "percent": 100.0 * len(completed_groups) / len(expected_groups),
        "elapsed_seconds": result["elapsed_seconds"],
        "eta_seconds": 0,
        "stop_reason": stop_reason,
        "results_path": str(output),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("experiments/alphazero/protocol-20260924/actor-sweep.json"))
    parser.add_argument("--seconds-per-group", type=float, default=60.0)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--max-hours", type=float, default=1.0)
    args = parser.parse_args()
    result = run_actor_sweep(
        output=args.output,
        seconds_per_group=args.seconds_per_group,
        simulations=args.simulations,
        max_hours=args.max_hours,
    )
    print(json.dumps({
        "output": str(args.output),
        "stop_reason": result["stop_reason"],
        "actor_counts": [
            {"actors": item["actor_count"], "positions_per_hour": round(item["positions_per_hour"]),
             "efficiency": item["parallel_efficiency_vs_4"],
             "rss_mb": round(item["peak_aggregate_worker_rss_mb"])}
            for item in result["actor_counts"]
        ],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
