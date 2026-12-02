"""Freeze seed partitions, source hashes, and the recorded MCTS baseline."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

from .config import HardwareBudget, partition_payload
from .manifest import create_immutable_manifest, experiment_manifest, source_fingerprints, write_json_atomic


def _seed_ranges(value: Any, path: str, found: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        if "seed_start" in value:
            stop = value.get("seed_stop_exclusive", value.get("seed_stop"))
            if stop is not None:
                found.append({"file": path, "start": int(value["seed_start"]), "stop": int(stop)})
        for child in value.values():
            _seed_ranges(child, path, found)
    elif isinstance(value, list):
        for child in value:
            _seed_ranges(child, path, found)


def _assert_seed_ranges_unused(root: Path) -> list[dict[str, Any]]:
    existing: list[dict[str, Any]] = []
    for path in sorted((root / "experiments").rglob("config.json")):
        try:
            _seed_ranges(json.loads(path.read_text(encoding="utf-8")),
                         path.relative_to(root).as_posix(), existing)
        except (OSError, json.JSONDecodeError):
            continue
    for split, (start, stop) in {
        "training": (30000, 40000),
        "development": (40000, 42000),
        "promotion": (50000, 51000),
    }.items():
        collisions = [item for item in existing if item["start"] < stop and item["stop"] > start]
        if collisions:
            raise ValueError(f"{split} seed range intersects existing experiments: {collisions}")
    return existing


def initialize(root: str | Path, output: str | Path) -> Path:
    base = Path(root).resolve()
    destination = Path(output)
    if not destination.is_absolute():
        destination = base / destination
    destination.mkdir(parents=True, exist_ok=True)
    old_ranges = _assert_seed_ranges_unused(base)
    screen = base / "experiments/mcts/value-geometry-100-20260924"
    summary = json.loads((screen / "final.json").read_text(encoding="utf-8"))
    paired = json.loads((screen / "paired_comparison.json").read_text(encoding="utf-8"))
    source_paths = [
        base / "ALPHAZERO_EXECUTION_PLAN.md",
        base / "src/patchwork/actions.py",
        base / "src/patchwork/catalog.py",
        base / "src/patchwork/game.py",
        base / "src/patchwork/rules.py",
        base / "src/patchwork/state.py",
        base / "src/patchwork/agents/genetic_agent.py",
        base / "src/patchwork/agents/mcts_agent.py",
        base / "src/patchwork/agents/state_value.py",
        screen / "config.json",
        screen / "final.json",
        screen / "paired_comparison.json",
    ]
    fingerprints = source_fingerprints(source_paths, base)
    budget = HardwareBudget()
    budget.validate()
    report = {
        "status": "frozen-development-baseline",
        "evidence_source": "experiments/mcts/value-geometry-100-20260924",
        "market_seeds": {"start_inclusive": 12000, "stop_exclusive": 12050},
        "seat_swapped": True,
        "fresh_for_new_promotion": False,
        "baseline_opponent": {
            "kind": "GeneticAgent",
            "genome_sha256": "9ba03022cb2cfc285ac493ed3957613bf8fc573f3e5d69ab497559b4594840e7",
        },
        "recorded_candidates": [
            {
                "name": "state_value",
                "description": "geometry-aware heuristic MCTS using the opt-in hand-designed state evaluator; not a learned network",
                "games": next(item["games"] for item in summary["standings"] if item["candidate"] == "state_value"),
                "match_points": next(item["points"] for item in summary["standings"] if item["candidate"] == "state_value"),
                "wins": next(item["wins"] for item in summary["standings"] if item["candidate"] == "state_value"),
                "score_difference_mean": next(item["mean_score_difference"] for item in summary["standings"] if item["candidate"] == "state_value"),
                "p95_decision_ms": next(item["latency_ms"]["p95"] for item in summary["standings"] if item["candidate"] == "state_value"),
                "illegal_actions": next(item["illegal_actions"] for item in summary["standings"] if item["candidate"] == "state_value"),
            },
            {
                "name": "balanced",
                "description": "legacy heuristic MCTS with genetic shortlist",
                "games": next(item["games"] for item in summary["standings"] if item["candidate"] == "balanced"),
                "match_points": next(item["points"] for item in summary["standings"] if item["candidate"] == "balanced"),
                "wins": next(item["wins"] for item in summary["standings"] if item["candidate"] == "balanced"),
                "score_difference_mean": next(item["mean_score_difference"] for item in summary["standings"] if item["candidate"] == "balanced"),
                "p95_decision_ms": next(item["latency_ms"]["p95"] for item in summary["standings"] if item["candidate"] == "balanced"),
                "illegal_actions": next(item["illegal_actions"] for item in summary["standings"] if item["candidate"] == "balanced"),
            },
        ],
        "paired_geometry_minus_legacy": paired["paired_geometry_minus_legacy"],
        "interpretation": (
            "Development evidence only. The geometry value interval for paired score margin "
            "includes zero; neither baseline is formally promoted from this screen."
        ),
        "learned_alpha_zero_checkpoints": [],
        "exact_endgame_solver": "retained as a reference on positions it can solve; no broad strength claim",
        "partition_seed_ranges_checked": len(old_ranges),
        "source_sha256": fingerprints,
        "hardware": {
            "machine": "MacBook Pro, Apple M4 Pro",
            "cpu_cores": 14,
            "performance_cores": 10,
            "efficiency_cores": 4,
            "gpu_cores": 20,
            "unified_memory_gb": 48,
            "python_engine": "3.9.6 native arm64",
            "python_model": "3.12.13 native arm64",
            "frameworks": {"torch": "2.11.0", "mlx": "0.32.2"},
            "initial_actor_sweep": [4, 6, 8],
            "threads_per_actor": 1,
            "working_set_target_gb": budget.working_set_target_gb,
            "replay_cache_target_gb": budget.replay_cache_gb,
        },
    }
    seed_registry = {
        "protocol": "patchwork-alphazero-v1",
        "source_plan": "ALPHAZERO_EXECUTION_PLAN.md",
        "seed_partitions": partition_payload(),
        "reserved_before_collection": True,
        "existing_config_ranges_scanned": old_ranges,
        "rule": "a complete market seed and both seats remain in one partition",
        "standard_order": "separate evaluation stratum; not counted as independent shuffled seeds",
        "created_for": "local training, development, and one untouched promotion",
    }
    manifest = experiment_manifest(
        name="alphazero-protocol-20260924",
        config={
            "seed_partitions": partition_payload(),
            "model": "compact board/ordered-market encoder; 2026 masked policy logits; value in [-1,1]",
            "search": {
                "initial_simulations": 64,
                "progressive_widening": "1 + floor(2 * node_visits**0.5), eventually covers legal actions",
                "evaluation_noise": False,
                "selfplay_root_noise": True,
            },
            "opponents": ["genetic-champion", "legacy-mcts", "geometry-value-mcts", "previous-checkpoints"],
            "promotion_rule": "lower paired 95% bound > 50% match points and > 0 mean score margin; zero illegal actions; p95 <= 1s",
        },
        fingerprints=fingerprints,
        python_version="3.12.13 (native arm64 model environment)",
        hardware=report["hardware"],
    )
    write_json_atomic(destination / "baseline_report.json", report)
    create_immutable_manifest(destination / "manifest.json", manifest)
    write_json_atomic(destination / "seed_registry.json", seed_registry)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/alphazero/protocol-20260924")
    )
    args = parser.parse_args()
    print(initialize(args.root, args.output))


if __name__ == "__main__":
    main()

