"""Paired seat-swapped development evaluation at a frozen time control."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from .config import HardwareBudget, SearchConfig, seed_partition
from .manifest import (
    create_immutable_manifest,
    experiment_manifest,
    source_fingerprints,
    write_json_atomic,
)
from .puct import PUCTSearch
from .replay import ReplayStore
from .selfplay import TorchEvaluator, make_model_config


_CANDIDATE = None
_OPPONENT = None
_OPPONENT_KIND = None
_OPPONENT_CHECKPOINT = None
_MOVE_SECONDS = None
_SIMULATIONS = None
_CANCEL_FILE = None


class AlphaZeroAgent:
    """CPU inference was selected from the measured one-state backend sweep."""

    def __init__(self, model, *, simulations: int, max_move_seconds: float, seed: int):
        self.model = model
        self.evaluator = TorchEvaluator(model, "cpu")
        self.search_config = SearchConfig(
            simulations=simulations,
            max_move_seconds=max_move_seconds,
            dirichlet_fraction=0.0,
        )
        self.seed = seed
        self.last_explanation: dict[str, Any] | None = None

    def select_action(self, game) -> int:
        started = time.perf_counter()
        result = PUCTSearch(self.evaluator, self.search_config, seed=self.seed).search(game)
        elapsed = (time.perf_counter() - started) * 1000.0
        self.last_explanation = {
            "phase": game._require_state().phase.value,
            "simulations": result.completed_simulations,
            "root_legal_actions": result.legal_action_count,
            "root_visited_actions": len(result.visit_counts),
            "selected": result.selected_action,
            "elapsed_ms": elapsed,
            "deadline_hit": elapsed >= self.search_config.max_move_seconds,
            "root_value": result.root_value,
        }
        return result.selected_action


def _evaluation_initializer(
    checkpoint: str,
    opponent_kind: str,
    opponent_checkpoint: str | None,
    move_seconds: float,
    simulations: int,
    cancel_file: str,
) -> None:
    global _CANDIDATE, _OPPONENT, _OPPONENT_KIND, _OPPONENT_CHECKPOINT
    global _MOVE_SECONDS, _SIMULATIONS, _CANCEL_FILE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import torch
    from .torch_model import PolicyValueNet, load_checkpoint

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    config = make_model_config(seed=11)
    model = PolicyValueNet(**config)
    load_checkpoint(checkpoint, model)
    _CANDIDATE = model.eval()
    _OPPONENT_KIND = opponent_kind
    _OPPONENT_CHECKPOINT = opponent_checkpoint
    _OPPONENT = None
    _MOVE_SECONDS = move_seconds
    _SIMULATIONS = simulations
    _CANCEL_FILE = Path(cancel_file)


def _make_opponent(seed: int):
    from patchwork.agents.genetic_agent import GeneticAgent
    from patchwork.agents.mcts_agent import MCTSAgent, MCTS_ELITE_CONFIG
    from patchwork.agents.random_agent import RandomAgent

    kind = _OPPONENT_KIND
    if kind == "genetic":
        return GeneticAgent()
    if kind == "random":
        return RandomAgent(seed=seed)
    if kind in {"legacy_mcts", "geometry_mcts"}:
        from patchwork.agents.state_value import load_state_value_config

        config = replace(MCTS_ELITE_CONFIG, seed=seed)
        value_config = None
        if kind == "geometry_mcts":
            config = replace(config, value_model="state_value")
            artifact = Path(__file__).resolve().parents[2] / "experiments/mcts/state-value-default-20260924.json"
            value_config = load_state_value_config(artifact)
        return MCTSAgent(config, value_config=value_config)
    if kind == "checkpoint":
        from .torch_model import PolicyValueNet, load_checkpoint

        config = make_model_config(seed=11)
        model = PolicyValueNet(**config)
        load_checkpoint(_OPPONENT_CHECKPOINT, model)
        return AlphaZeroAgent(model.eval(), simulations=_SIMULATIONS,
                              max_move_seconds=_MOVE_SECONDS, seed=seed ^ 0xA70)
    raise ValueError(f"unknown evaluation opponent: {kind}")


def _play_game(task: tuple[int, int, bool]) -> dict[str, Any] | None:
    seed, candidate_seat, standard_order = task
    from patchwork.game import PatchworkGame

    game = PatchworkGame()
    game.reset(seed=seed, shuffle_patches=not standard_order)
    candidate = AlphaZeroAgent(_CANDIDATE, simulations=_SIMULATIONS,
                               max_move_seconds=_MOVE_SECONDS, seed=seed ^ 0xA70)
    opponent = _make_opponent(seed ^ (candidate_seat << 20))
    agents = [None, None]
    agents[candidate_seat] = candidate
    agents[1 - candidate_seat] = opponent
    candidate_times: list[float] = []
    opponent_times: list[float] = []
    candidate_search: list[dict[str, Any]] = []
    illegal_candidate = 0
    illegal_opponent = 0
    while not game._require_state().terminated:
        if _CANCEL_FILE.exists():
            return None
        actor = game._require_state().active_player
        started = time.perf_counter()
        agent = agents[actor]
        if _OPPONENT_KIND == "random" and actor != candidate_seat:
            action = agent.select_action(game.action_mask())
        else:
            action = int(agent.select_action(game))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if actor == candidate_seat:
            candidate_times.append(elapsed_ms)
            candidate_search.append(dict(candidate.last_explanation or {}))
        else:
            opponent_times.append(elapsed_ms)
        if action not in game.legal_actions():
            if actor == candidate_seat:
                illegal_candidate += 1
            else:
                illegal_opponent += 1
            break
        game.step(action)
    scores = game.scores()
    margin = scores[candidate_seat] - scores[1 - candidate_seat]
    state = game._require_state()
    if illegal_candidate:
        outcome = "loss"
    elif illegal_opponent:
        outcome = "win"
    else:
        winner = None
        if scores[0] > scores[1]:
            winner = 0
        elif scores[1] > scores[0]:
            winner = 1
        elif state.finish_order:
            winner = state.finish_order[0]
        outcome = "draw" if winner is None else "win" if winner == candidate_seat else "loss"
    return {
        "schema_version": 1,
        "seed": seed,
        "seed_partition": "development",
        "patch_order": "standard" if standard_order else "shuffled",
        "opponent": _OPPONENT_KIND,
        "candidate_seat": candidate_seat,
        "outcome": outcome,
        "match_points": 1.0 if outcome == "win" else 0.5 if outcome == "draw" else 0.0,
        "scores": list(scores),
        "candidate_score_margin": margin,
        "candidate_decision_ms": candidate_times,
        "opponent_decision_ms": opponent_times,
        "candidate_search": candidate_search,
        "candidate_illegal_actions": illegal_candidate,
        "opponent_illegal_actions": illegal_opponent,
        "completed": bool(state.terminated),
        "turn_count": state.turn_count,
    }


def _rss_mb(pids: list[int]) -> float | None:
    if not pids:
        return 0.0
    try:
        result = subprocess.run(["ps", "-o", "rss=", "-p", ",".join(map(str, pids))],
                                capture_output=True, text=True, check=False)
    except OSError:
        return None
    if result.returncode:
        return None
    return sum(int(line) for line in result.stdout.splitlines() if line.strip().isdigit()) / 1024


def _summary(records: list[dict[str, Any]], *, standard_order: bool, seed: int) -> dict[str, Any]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(int(record["seed"]), []).append(record)
    pairs = []
    for market_seed, games in grouped.items():
        if {int(item["candidate_seat"]) for item in games} != {0, 1}:
            continue
        pairs.append((
            market_seed,
            float(np.mean([item["match_points"] for item in games])),
            float(np.mean([item["candidate_score_margin"] for item in games])),
        ))
    if pairs and not standard_order:
        rng = np.random.default_rng(seed)
        matrix = np.asarray([[row[1], row[2]] for row in pairs], dtype=np.float64)
        indices = rng.integers(0, len(matrix), size=(20000, len(matrix)))
        samples = matrix[indices].mean(axis=1)
        points_ci = np.percentile(samples[:, 0], [2.5, 97.5]).tolist()
        margin_ci = np.percentile(samples[:, 1], [2.5, 97.5]).tolist()
    else:
        points_ci = margin_ci = None
    decisions = [time for item in records for time in item["candidate_decision_ms"]]
    points = [item["match_points"] for item in records]
    margins = [item["candidate_score_margin"] for item in records]
    paired_points = float(np.mean([item[1] for item in pairs])) if pairs else None
    paired_margin = float(np.mean([item[2] for item in pairs])) if pairs else None
    return {
        "opponent": records[0]["opponent"] if records else None,
        "market_pairs": len(pairs),
        "complete_games": sum(bool(item["completed"]) for item in records),
        "wins": sum(item["outcome"] == "win" for item in records),
        "draws": sum(item["outcome"] == "draw" for item in records),
        "losses": sum(item["outcome"] == "loss" for item in records),
        "match_points": float(np.mean(points)) if points else None,
        "paired_match_points": paired_points,
        "paired_match_points_95": {"low": points_ci[0], "high": points_ci[1]} if points_ci else None,
        "mean_score_margin": float(np.mean(margins)) if margins else None,
        "paired_score_margin": paired_margin,
        "paired_score_margin_95": {"low": margin_ci[0], "high": margin_ci[1]} if margin_ci else None,
        "candidate_decision_ms": {
            "p50": float(np.percentile(decisions, 50)) if decisions else None,
            "p95": float(np.percentile(decisions, 95)) if decisions else None,
            "max": float(max(decisions)) if decisions else None,
        },
        "candidate_illegal_actions": sum(item["candidate_illegal_actions"] for item in records),
        "opponent_illegal_actions": sum(item["opponent_illegal_actions"] for item in records),
        "stratum": "standard-order repeated control" if standard_order else "seeded shuffled markets",
        "confidence_interval_unit": None if standard_order else "market seed; both seats averaged",
        "promotion_gate": {
            "passed": bool(
                not standard_order and points_ci and margin_ci
                and points_ci[0] > 0.5 and margin_ci[0] > 0.0
                and sum(item["candidate_illegal_actions"] for item in records) == 0
                and decisions and np.percentile(decisions, 95) <= 1000.0
            ),
            "informative": len(pairs) >= 200,
        },
    }


def evaluate(
    *,
    checkpoint: str | Path,
    opponent: str,
    run_dir: str | Path,
    pair_count: int,
    workers: int,
    start_seed: int = 40000,
    max_hours: float = 2.0,
    move_seconds: float = 0.90,
    simulations: int = 4096,
    standard_order: bool = False,
    opponent_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    budget = HardwareBudget()
    budget.validate()
    if opponent not in {"genetic", "random", "legacy_mcts", "geometry_mcts", "checkpoint"}:
        raise ValueError("unsupported frozen evaluation opponent")
    if pair_count <= 0 or workers not in (1, 2, 4, 6, 8):
        raise ValueError("pair count must be positive and workers one of 1, 2, 4, 6, 8")
    if not 0 < max_hours <= 6 or not 0 < move_seconds <= 1.0 or simulations <= 0:
        raise ValueError("job, move, or simulation budget exceeds the fixed protocol")
    if opponent == "checkpoint" and opponent_checkpoint is None:
        raise ValueError("checkpoint opponent requires --opponent-checkpoint")
    seeds = list(range(start_seed, start_seed + pair_count))
    if any(seed_partition(seed) != "development" for seed in seeds):
        raise ValueError("evaluation seeds must remain in the frozen development range")

    started = time.perf_counter()
    deadline = started + max_hours * 3600
    model_path = Path(checkpoint).resolve()
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    model_hash = __import__("hashlib").sha256(model_path.read_bytes()).hexdigest()
    output = Path(run_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    records_dir = output / "records"
    store = ReplayStore(records_dir)
    status_path = output / "status.json"
    cancel_file = output / "CANCEL"
    cancel_file.unlink(missing_ok=True)
    config = {
        "candidate_checkpoint_sha256": model_hash,
        "opponent": opponent,
        "opponent_checkpoint": str(opponent_checkpoint) if opponent_checkpoint else None,
        "pair_count": pair_count,
        "workers": workers,
        "start_seed": start_seed,
        "seed_stop_exclusive": start_seed + pair_count,
        "standard_order": standard_order,
        "move_seconds": move_seconds,
        "max_simulations": simulations,
        "max_hours": max_hours,
    }
    root = Path(__file__).resolve().parents[2]
    sources = [root / "ALPHAZERO_EXECUTION_PLAN.md"]
    sources.extend(sorted((root / "training/alphazero").glob("*.py")))
    script_path = root / "scripts/evaluate_alphazero.py"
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
    completed_ids = store.completed_game_ids()
    tasks = []
    for seed in seeds:
        for seat in (0, 1):
            game_id = f"eval-{opponent}-{seed}-seat{seat}"
            if game_id not in completed_ids:
                tasks.append((seed, seat, standard_order))
    existing = len(seeds) * 2 - len(tasks)
    context = get_context("spawn")
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_evaluation_initializer,
        initargs=(str(model_path), opponent,
                  str(opponent_checkpoint) if opponent_checkpoint else None,
                  move_seconds, simulations, str(cancel_file)),
    )
    pending = list(tasks)
    inflight = {}
    stop_reason = "completed"
    try:
        while pending or inflight:
            if time.perf_counter() >= deadline:
                stop_reason = "hard_wall_clock_limit"
                cancel_file.touch(exist_ok=True)
                pending.clear()
            while pending and len(inflight) < workers and time.perf_counter() < deadline:
                task = pending.pop(0)
                inflight[pool.submit(_play_game, task)] = task
            if not inflight:
                break
            done, _ = wait(inflight, timeout=5.0, return_when=FIRST_COMPLETED)
            for future in done:
                task = inflight.pop(future)
                record = future.result()
                if record is not None:
                    game_id = f"eval-{opponent}-{task[0]}-seat{task[1]}"
                    record["game_id"] = game_id
                    record["candidate_sha256"] = model_hash
                    record["move_seconds"] = move_seconds
                    record["simulation_cap"] = simulations
                    store.write_game(game_id, record)
            elapsed = time.perf_counter() - started
            complete_now = existing + len(completed_ids.symmetric_difference(store.completed_game_ids()))
            rate = max(0, complete_now - existing) / max(elapsed, 1e-9)
            pids = [process.pid for process in pool._processes.values() if process.pid]
            pids.append(os.getpid())
            state = {
                "phase": "paired_evaluation",
                "completed_games": len(store.completed_game_ids()),
                "requested_games": pair_count * 2,
                "completed_pairs": len(store.completed_game_ids()) // 2,
                "requested_pairs": pair_count,
                "percent": 100.0 * len(store.completed_game_ids()) / (pair_count * 2),
                "games_per_hour": rate * 3600,
                "elapsed_seconds": elapsed,
                "eta_seconds": max(0, pair_count * 2 - len(store.completed_game_ids())) / rate if rate else None,
                "loss": None,
                "model_version": model_hash[:12],
                "workers": workers,
                "aggregate_worker_rss_mb": _rss_mb(pids),
                "stop_reason": "running" if pending or inflight else stop_reason,
            }
            write_json_atomic(status_path, state)
            print(json.dumps({
                "elapsed_s": round(elapsed, 1), "games": state["completed_games"],
                "requested": pair_count * 2, "games_per_hour": round(state["games_per_hour"], 1),
                "rss_mb": state["aggregate_worker_rss_mb"],
            }), flush=True)
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        cancel_file.touch(exist_ok=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        cancel_file.unlink(missing_ok=True)

    records = list(store.iter_games())
    summary = _summary(records, standard_order=standard_order, seed=20260924)
    elapsed = time.perf_counter() - started
    result = {
        "phase": "completed" if len(records) == pair_count * 2 else "interrupted",
        "candidate_sha256": model_hash,
        "opponent": opponent,
        "market_seeds": {"start_inclusive": start_seed, "stop_exclusive": start_seed + pair_count},
        "standard_order": standard_order,
        "move_seconds": move_seconds,
        "max_simulations": simulations,
        "workers": workers,
        "games": len(records),
        "elapsed_seconds": elapsed,
        "games_per_hour": len(records) / max(elapsed, 1e-9) * 3600,
        "summary": summary,
        "stop_reason": stop_reason,
    }
    write_json_atomic(output / "final.json", result)
    write_json_atomic(status_path, {**result, "percent": 100.0 * len(records) / (pair_count * 2), "eta_seconds": 0})
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--opponent", choices=("genetic", "random", "legacy_mcts", "geometry_mcts", "checkpoint"), required=True)
    parser.add_argument("--opponent-checkpoint", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start-seed", type=int, default=40000)
    parser.add_argument("--max-hours", type=float, default=2.0)
    parser.add_argument("--move-seconds", type=float, default=0.90)
    parser.add_argument("--simulations", type=int, default=4096)
    parser.add_argument("--standard-order", action="store_true")
    args = parser.parse_args()
    result = evaluate(
        checkpoint=args.checkpoint,
        opponent=args.opponent,
        opponent_checkpoint=args.opponent_checkpoint,
        run_dir=args.run_dir,
        pair_count=args.pairs,
        workers=args.workers,
        start_seed=args.start_seed,
        max_hours=args.max_hours,
        move_seconds=args.move_seconds,
        simulations=args.simulations,
        standard_order=args.standard_order,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
