"""Run resumable paired-seat MCTS screens and promotion evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from patchwork.agents import (
    GeneticAgent,
    MCTSAgent,
    MCTSConfig,
    load_genome,
    load_state_value_config,
)
from patchwork.game import PatchworkGame

CANDIDATES = {
    "fast": MCTSConfig(simulations=48, exploration=0.70, beam_width=2, rollout_depth=3, max_move_seconds=0.65),
    "balanced": MCTSConfig(simulations=96, exploration=1.15, beam_width=3, rollout_depth=5, max_move_seconds=0.90),
    "deep": MCTSConfig(simulations=160, exploration=1.55, beam_width=4, rollout_depth=7, max_move_seconds=1.00),
}
STATE_VALUE_CANDIDATE = MCTSConfig(
    simulations=96,
    exploration=1.15,
    beam_width=3,
    rollout_depth=5,
    max_move_seconds=0.90,
    value_model="state_value",
)
STAGE_DEFAULTS = {"calibration": (10, 3_000), "development": (100, 4_000), "heldout": (1_000, 11_000)}


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _percentile(values: list[float], percentile: float) -> float | None:
    return float(np.percentile(values, percentile)) if values else None


def _paired_interval(records: list[dict[str, Any]], field: str) -> dict[str, float | None]:
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        by_seed.setdefault(int(record["market_seed"]), []).append(record)
    pairs = [games for games in by_seed.values() if {game["candidate_seat"] for game in games} == {0, 1}]
    if not pairs:
        return {"low": None, "high": None}
    values = [fmean(game[field] for game in games) for games in pairs]
    if len(values) == 1:
        return {"low": values[0], "high": values[0]}
    rng = np.random.default_rng(20_260_918)
    samples = np.asarray(values, dtype=float)
    means = np.mean(rng.choice(samples, size=(4_000, len(samples)), replace=True), axis=1)
    return {"low": float(np.percentile(means, 2.5)), "high": float(np.percentile(means, 97.5))}


def _standings(records: list[dict[str, Any]], candidates: dict[str, MCTSConfig]) -> list[dict[str, Any]]:
    rows = []
    for name, config in candidates.items():
        games = [record for record in records if record["candidate"] == name]
        wins = sum(record["outcome"] == "win" for record in games)
        draws = sum(record["outcome"] == "draw" for record in games)
        times = [value for record in games for value in record["candidate_decision_ms"]]
        searches = [item for record in games for item in record["search"] if item["phase"] == "normal"]
        complete_pairs = sum(
            {item["candidate_seat"] for item in games if item["market_seed"] == seed} == {0, 1}
            for seed in {item["market_seed"] for item in games}
        )
        rows.append({
            "candidate": name,
            "games": len(games),
            "complete_pairs": complete_pairs,
            "wins": wins,
            "draws": draws,
            "losses": len(games) - wins - draws,
            "points": fmean(record["points"] for record in games) if games else 0.0,
            "points_pair_bootstrap_95": _paired_interval(games, "points"),
            "mean_score_difference": fmean(record["score_difference"] for record in games) if games else 0.0,
            "score_difference_pair_bootstrap_95": _paired_interval(games, "score_difference"),
            "latency_ms": {"mean": fmean(times) if times else None, "p50": _percentile(times, 50), "p95": _percentile(times, 95), "max": max(times) if times else None},
            "search": {
                "normal_decisions": len(searches),
                "mean_simulations": fmean(item["simulations"] for item in searches) if searches else None,
                "deadline_hits": sum(bool(item["deadline_hit"]) for item in searches),
                "max_overrun_ms": max((item["overrun_ms"] for item in searches), default=0.0),
            },
            "illegal_actions": sum(record["illegal_actions"] for record in games),
            "config": asdict(config),
        })
    rows.sort(key=lambda row: (-row["points"], -row["mean_score_difference"], row["latency_ms"]["mean"] or math.inf, row["candidate"]))
    return rows


def _play(job: dict[str, Any], cancel_path: str) -> dict[str, Any] | None:
    cancel = Path(cancel_path)
    if cancel.exists():
        return None
    value_config = (
        load_state_value_config(job["value_artifact"])
        if job.get("value_artifact")
        else None
    )
    candidate = MCTSAgent(
        MCTSConfig(**job["config"], seed=job["agent_seed"]),
        value_config=value_config,
    )
    champion = GeneticAgent(job["genome"])
    agents = [champion, champion]
    agents[job["candidate_seat"]] = candidate
    game = PatchworkGame()
    game.reset(seed=job["market_seed"], shuffle_patches=True)
    candidate_times: list[float] = []
    champion_times: list[float] = []
    search: list[dict[str, Any]] = []
    illegal_actions = 0
    transition = None
    while not game._require_state().terminated:
        if cancel.exists():
            return None
        actor = game._require_state().active_player
        started = perf_counter()
        action = agents[actor].select_action(game)
        elapsed = (perf_counter() - started) * 1000.0
        if actor == job["candidate_seat"]:
            candidate_times.append(elapsed)
            if candidate.last_explanation:
                search.append(dict(candidate.last_explanation))
        else:
            champion_times.append(elapsed)
        if action not in game.legal_actions():
            illegal_actions += 1
            break
        transition = game.step(action)
    scores = game.scores()
    candidate_score = scores[job["candidate_seat"]]
    champion_score = scores[1 - job["candidate_seat"]]
    winner = transition.info.get("winner") if transition and transition.terminated else None
    outcome = "loss" if illegal_actions else "draw" if winner is None else "win" if int(winner) == job["candidate_seat"] else "loss"
    return {
        "job_id": job["job_id"], "candidate": job["candidate"], "market_seed": job["market_seed"],
        "candidate_seat": job["candidate_seat"], "agent_seed": job["agent_seed"], "outcome": outcome,
        "points": 1.0 if outcome == "win" else 0.5 if outcome == "draw" else 0.0,
        "candidate_score": candidate_score, "champion_score": champion_score,
        "score_difference": candidate_score - champion_score, "candidate_decision_ms": candidate_times,
        "champion_decision_ms": champion_times, "search": search, "illegal_actions": illegal_actions,
        "turns": game._require_state().turn_count,
    }


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _terminate_executor(executor: ProcessPoolExecutor) -> None:
    processes = list(getattr(executor, "_processes", {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=tuple(STAGE_DEFAULTS), default="calibration")
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--candidates", default=",".join(CANDIDATES))
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--value-artifact",
        type=Path,
        help="JSON state-value artifact used by the optional state_value candidate",
    )
    args = parser.parse_args()
    default_pairs, default_seed = STAGE_DEFAULTS[args.stage]
    pairs, seed = args.pairs or default_pairs, default_seed if args.seed is None else args.seed
    names = [name.strip() for name in args.candidates.split(",") if name.strip()]
    if pairs <= 0 or args.workers <= 0:
        parser.error("--pairs and --workers must be positive")
    if not 0 < args.max_hours <= 6:
        parser.error("--max-hours must be greater than zero and no more than 6")
    available_candidates = dict(CANDIDATES)
    if "state_value" in names:
        available_candidates["state_value"] = STATE_VALUE_CANDIDATE
        if args.value_artifact is None:
            parser.error("state_value candidate requires --value-artifact")
        if not args.value_artifact.exists():
            parser.error(f"value artifact does not exist: {args.value_artifact}")
    unknown = sorted(set(names) - set(available_candidates))
    if not names or unknown:
        parser.error(f"unknown or empty candidates: {unknown}")
    if args.stage == "heldout" and not (11_000 <= seed and seed + pairs <= 12_000):
        parser.error("heldout seeds must stay within the registered [11000, 12000) range")
    candidates = {name: available_candidates[name] for name in names}
    run_dir = args.output.resolve()
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        parser.error("output directory is not empty; choose a fresh directory or pass --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    records_path = run_dir / "records.jsonl"
    records = _read_records(records_path) if args.resume else []
    completed_ids = {record["job_id"] for record in records}
    genome_values = list(load_genome().as_vector())
    genome_hash = hashlib.sha256(json.dumps(genome_values, separators=(",", ":")).encode()).hexdigest()
    jobs = []
    for offset in range(pairs):
        market_seed = seed + offset
        for seat in (0, 1):
            for candidate, config in candidates.items():
                payload = asdict(config)
                payload.pop("seed")
                jobs.append({"job_id": f"{candidate}:{market_seed}:{seat}", "candidate": candidate, "config": payload,
                             "genome": genome_values, "market_seed": market_seed, "candidate_seat": seat,
                             "agent_seed": market_seed * 31 + seat,
                             "value_artifact": str(args.value_artifact) if candidate == "state_value" and args.value_artifact else None})
    pending_jobs = [job for job in jobs if job["job_id"] not in completed_ids]
    sources = [ROOT / "src/patchwork/agents/mcts_agent.py", ROOT / "src/patchwork/agents/genetic_agent.py", Path(__file__).resolve()]
    manifest = {
        "kind": "mcts-paired-evaluation-v2", "stage": args.stage, "created_at": datetime.now(timezone.utc).isoformat(),
        "pairs": pairs, "seed_start": seed, "seed_stop_exclusive": seed + pairs, "workers": args.workers,
        "max_hours": args.max_hours, "champion": {"kind": "GeneticAgent", "genome": genome_values, "genome_sha256": genome_hash},
        "candidates": {name: asdict(config) for name, config in candidates.items()},
        "value_artifact": (
            {"path": str(args.value_artifact), "sha256": _sha256(args.value_artifact)}
            if args.value_artifact else None
        ),
        "source_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in sources},
        "environment": {"python": sys.version, "platform": platform.platform()}, "scheduled_games": len(jobs),
    }
    config_path = run_dir / "config.json"
    if args.resume and config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        keys = ("stage", "pairs", "seed_start", "seed_stop_exclusive", "champion", "candidates", "value_artifact", "scheduled_games")
        previous_candidates = previous.get("candidates", {})
        current_candidates = manifest.get("candidates", {})
        # Older manifests predate the optional value model field; its omitted
        # value is equivalent to the current explicit "legacy" default.
        for configs in (previous_candidates, current_candidates):
            for config in configs.values():
                config.setdefault("value_model", "legacy")
        if any(
            previous.get(key) != manifest.get(key)
            for key in keys
            if key != "candidates"
        ) or previous_candidates != current_candidates:
            parser.error("resume configuration does not match the existing manifest")
        manifest = previous
    else:
        _atomic_json(config_path, manifest)
    started, errors, active, stop_reason = perf_counter(), [], {}, "completed"
    resumed_completed = len(records)
    deadline = started + args.max_hours * 3600.0

    def write_status(phase: str) -> None:
        elapsed, completed = perf_counter() - started, len(records)
        new_completed = max(0, completed - resumed_completed)
        throughput = new_completed / elapsed if elapsed > 0 and new_completed else None
        rows = _standings(records, candidates)
        _atomic_json(run_dir / "status.json", {
            "phase": phase, "stage": args.stage, "percent": 100.0 * completed / len(jobs),
            "completed_games": completed, "scheduled_games": len(jobs),
            "complete_pairs": sum(row["complete_pairs"] for row in rows), "elapsed_seconds": elapsed,
            "deadline_remaining_seconds": max(0.0, deadline - perf_counter()),
            "throughput_games_per_minute": throughput * 60.0 if throughput else None,
            "eta_seconds": (len(jobs) - completed) / throughput if throughput else None,
            "active_jobs": [job["job_id"] for job in active.values()],
            "latest_completion": records[-1]["job_id"] if records else None, "errors": errors,
            "standings": rows, "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    cancel_path = run_dir / ".cancel"
    cancel_path.unlink(missing_ok=True)
    executor = ProcessPoolExecutor(max_workers=args.workers)
    job_iterator = iter(pending_jobs)

    def fill_workers() -> None:
        while len(active) < args.workers:
            try:
                job = next(job_iterator)
            except StopIteration:
                return
            active[executor.submit(_play, job, str(cancel_path))] = job

    try:
        write_status("starting")
        fill_workers()
        while active:
            if perf_counter() >= deadline:
                stop_reason = "deadline_reached"; cancel_path.touch(); break
            done, _ = wait(tuple(active), timeout=1.0, return_when=FIRST_COMPLETED)
            if not done:
                write_status("running"); continue
            for future in done:
                job = active.pop(future)
                try:
                    record = future.result()
                except Exception as exc:
                    errors.append({"job_id": job["job_id"], "error": repr(exc)})
                    stop_reason = "worker_error"; cancel_path.touch(); break
                if record is not None:
                    with records_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, sort_keys=True) + "\n"); stream.flush()
                    records.append(record)
                write_status("running")
            if cancel_path.exists():
                break
            fill_workers()
    except KeyboardInterrupt:
        stop_reason = "interrupted"; cancel_path.touch()
    finally:
        if cancel_path.exists():
            for future in active:
                future.cancel()
            grace_deadline = perf_counter() + 5.0
            while active and perf_counter() < grace_deadline:
                done, _ = wait(tuple(active), timeout=0.2, return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future, None)
            if active:
                _terminate_executor(executor)
            executor.shutdown(wait=not active, cancel_futures=True)
        else:
            executor.shutdown(wait=True)
        cancel_path.unlink(missing_ok=True)
    standings = _standings(records, candidates)
    elite = []
    if args.stage == "heldout":
        for row in standings:
            if (row["complete_pairs"] == pairs and row["points_pair_bootstrap_95"]["low"] > 0.5
                    and row["score_difference_pair_bootstrap_95"]["low"] > 0.0
                    and row["latency_ms"]["p95"] <= 1_000.0 and row["illegal_actions"] == 0):
                elite.append(row)
    result = {"phase": stop_reason, "stage": args.stage, "completed_games": len(records), "scheduled_games": len(jobs),
              "standings": standings, "elite_candidates": elite,
              "provisional_leaders": standings[:2] if args.stage != "heldout" else [], "errors": errors,
              "elapsed_seconds": perf_counter() - started}
    _atomic_json(run_dir / "final.json", result); write_status(stop_reason)
    print(json.dumps({"run": str(run_dir), "phase": stop_reason, "completed": len(records), "scheduled": len(jobs),
                      "elite": [row["candidate"] for row in elite], "leaders": [row["candidate"] for row in standings[:2]]}), flush=True)
    return 0 if stop_reason == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
