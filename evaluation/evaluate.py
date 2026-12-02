"""Reproducible, paired evaluation for Patchwork agents.

Every seed is evaluated twice for each requested patch order, with the agents
swapping seats. The module depends only on the baseline agent interface so it
can also support future heuristic, search, and RL benchmark runners.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from statistics import NormalDist, fmean, median
from time import perf_counter_ns
from typing import Callable, Iterable, Protocol

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchwork import PatchworkEnv
from patchwork.agents import HeuristicAgent, RandomAgent


# Promotion runs use these seeds; tuning and training must use a separate set.
# The simple definition is stable and auditable.
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(10_000, 11_000))
PATCH_ORDERS = ("standard", "shuffled")


class Agent(Protocol):
    def select_action(self, action_mask: np.ndarray) -> int: ...


AgentFactory = Callable[[int], Agent]


def make_agent(name: str, seed: int) -> Agent:
    """Construct a baseline currently available in the repository."""

    if name == "random":
        return RandomAgent(seed)
    if name == "heuristic":
        return HeuristicAgent()
    raise ValueError(f"unknown baseline agent: {name}")


@dataclass
class GameRecord:
    seed: int
    patch_order: str
    agent_a_seat: int
    outcome: str
    scores: tuple[int, int]
    score_difference: int
    decisions_a: int
    decisions_b: int
    decision_times_a_ms: list[float]
    decision_times_b_ms: list[float]
    illegal_actions_a: int = 0
    illegal_actions_b: int = 0
    termination: str = "completed"

    @property
    def total_decisions(self) -> int:
        return self.decisions_a + self.decisions_b


def _agent_seed(seed: int, patch_order: str, agent_index: int) -> int:
    """Give an agent the same RNG stream on both sides of a paired game."""

    order_offset = 0 if patch_order == "standard" else 1_000_003
    return seed * 2 + order_offset + agent_index


def _select_action(agent: Agent, action_mask: np.ndarray) -> tuple[object, float]:
    started = perf_counter_ns()
    action = agent.select_action(action_mask)
    elapsed_ms = (perf_counter_ns() - started) / 1_000_000
    return action, elapsed_ms


def _play_game(
    agent_a_factory: AgentFactory,
    agent_b_factory: AgentFactory,
    *,
    seed: int,
    patch_order: str,
    agent_a_seat: int,
) -> GameRecord:
    if patch_order not in PATCH_ORDERS:
        raise ValueError(f"unknown patch order: {patch_order}")

    env = PatchworkEnv(shuffle_patches=patch_order == "shuffled")
    _observation, info = env.reset(seed=seed)
    agent_a = agent_a_factory(_agent_seed(seed, patch_order, 0))
    agent_b = agent_b_factory(_agent_seed(seed, patch_order, 1))
    agents: list[Agent | None] = [None, None]
    agents[agent_a_seat] = agent_a
    agents[1 - agent_a_seat] = agent_b
    times: dict[str, list[float]] = {"a": [], "b": []}
    decisions = {"a": 0, "b": 0}
    illegal = {"a": 0, "b": 0}

    while True:
        actor = int(info["current_player"])
        identity = "a" if actor == agent_a_seat else "b"
        mask = info["action_mask"]
        acting_agent = agents[actor]
        assert acting_agent is not None
        action, elapsed_ms = _select_action(acting_agent, mask)
        times[identity].append(elapsed_ms)
        decisions[identity] += 1

        try:
            if not isinstance(action, Integral):
                raise TypeError("agents must return an integer action")
            encoded_action = int(action)
            is_legal = 0 <= encoded_action < len(mask) and bool(mask[encoded_action])
        except (TypeError, ValueError, OverflowError):
            encoded_action = -1
            is_legal = False

        if not is_legal:
            illegal[identity] += 1
            # An illegal action forfeits the game. Preserve the current board
            # scores rather than inventing an arbitrary score penalty.
            scores = tuple(int(score) for score in env.game.scores())
            outcome = "b" if identity == "a" else "a"
            return GameRecord(
                seed=seed,
                patch_order=patch_order,
                agent_a_seat=agent_a_seat,
                outcome=outcome,
                scores=scores,
                score_difference=scores[agent_a_seat] - scores[1 - agent_a_seat],
                decisions_a=decisions["a"],
                decisions_b=decisions["b"],
                decision_times_a_ms=times["a"],
                decision_times_b_ms=times["b"],
                illegal_actions_a=illegal["a"],
                illegal_actions_b=illegal["b"],
                termination="illegal_action_forfeit",
            )

        _observation, _reward, terminated, truncated, info = env.step(encoded_action)
        if terminated or truncated:
            scores = tuple(int(score) for score in info["scores"])
            winner = info.get("winner")
            if winner is None:
                outcome = "draw"
            else:
                outcome = "a" if int(winner) == agent_a_seat else "b"
            return GameRecord(
                seed=seed,
                patch_order=patch_order,
                agent_a_seat=agent_a_seat,
                outcome=outcome,
                scores=scores,
                score_difference=scores[agent_a_seat] - scores[1 - agent_a_seat],
                decisions_a=decisions["a"],
                decisions_b=decisions["b"],
                decision_times_a_ms=times["a"],
                decision_times_b_ms=times["b"],
                illegal_actions_a=illegal["a"],
                illegal_actions_b=illegal["b"],
                termination="truncated" if truncated else "completed",
            )


def _percentile(values: list[float] | list[int], percentile: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(values, percentile))


def _distribution(values: list[int]) -> dict:
    if not values:
        return {"min": None, "max": None, "percentiles": {}, "histogram": {}}
    return {
        "min": min(values),
        "max": max(values),
        "percentiles": {
            "p05": _percentile(values, 5),
            "p25": _percentile(values, 25),
            "p50": _percentile(values, 50),
            "p75": _percentile(values, 75),
            "p95": _percentile(values, 95),
        },
        "histogram": {
            str(value): count for value, count in sorted(Counter(values).items())
        },
    }


def _wilson_interval(wins: int, games: int, confidence: float = 0.95) -> dict:
    if games == 0:
        return {"confidence": confidence, "low": None, "high": None}
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    proportion = wins / games
    denominator = 1 + z * z / games
    centre = (proportion + z * z / (2 * games)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / games + z * z / (4 * games * games)
        )
        / denominator
    )
    return {
        "confidence": confidence,
        "low": max(0.0, centre - margin),
        "high": min(1.0, centre + margin),
        "method": "Wilson score",
    }


def _timing_summary(values: list[float]) -> dict:
    return {
        "decisions": len(values),
        "mean_ms": fmean(values) if values else None,
        "p50_ms": _percentile(values, 50),
        "p95_ms": _percentile(values, 95),
        "p99_ms": _percentile(values, 99),
    }


def _summarize(records: list[GameRecord]) -> dict:
    outcomes = Counter(record.outcome for record in records)
    differences = [record.score_difference for record in records]
    times_a = [value for record in records for value in record.decision_times_a_ms]
    times_b = [value for record in records for value in record.decision_times_b_ms]
    games = len(records)
    decisions_a = sum(record.decisions_a for record in records)
    decisions_b = sum(record.decisions_b for record in records)
    wins = outcomes["a"]
    return {
        "games": games,
        "wins": wins,
        "losses": outcomes["b"],
        "draws": outcomes["draw"],
        "win_rate": wins / games if games else None,
        "win_rate_confidence_interval": _wilson_interval(wins, games),
        "mean_score_difference_a_minus_b": fmean(differences) if differences else None,
        "median_score_difference_a_minus_b": median(differences) if differences else None,
        "score_difference_distribution": _distribution(differences),
        "decisions": {
            "total": decisions_a + decisions_b,
            "average_per_game": (decisions_a + decisions_b) / games if games else None,
            "average_agent_a_per_game": decisions_a / games if games else None,
            "average_agent_b_per_game": decisions_b / games if games else None,
        },
        "decision_time": {
            "all": _timing_summary(times_a + times_b),
            "agent_a": _timing_summary(times_a),
            "agent_b": _timing_summary(times_b),
        },
        "illegal_actions": {
            "total": sum(
                record.illegal_actions_a + record.illegal_actions_b
                for record in records
            ),
            "agent_a": sum(record.illegal_actions_a for record in records),
            "agent_b": sum(record.illegal_actions_b for record in records),
        },
        "incomplete_games": sum(record.termination != "completed" for record in records),
    }


def evaluate_paired(
    agent_a: str,
    agent_b: str,
    seeds: Iterable[int],
    *,
    patch_orders: Iterable[str] = PATCH_ORDERS,
    agent_factory: Callable[[str, int], Agent] = make_agent,
) -> dict:
    """Evaluate two named agents over paired seats and patch-order variants."""

    seeds = tuple(int(seed) for seed in seeds)
    orders = tuple(patch_orders)
    if not seeds:
        raise ValueError("at least one evaluation seed is required")
    if not orders or any(order not in PATCH_ORDERS for order in orders):
        raise ValueError(f"patch_orders must contain values from {PATCH_ORDERS}")
    if len(set(orders)) != len(orders):
        raise ValueError("patch_orders must not contain duplicates")

    records: list[GameRecord] = []
    factory_a = lambda rng_seed: agent_factory(agent_a, rng_seed)
    factory_b = lambda rng_seed: agent_factory(agent_b, rng_seed)
    for patch_order in orders:
        for game_seed in seeds:
            for agent_a_seat in (0, 1):
                records.append(
                    _play_game(
                        factory_a,
                        factory_b,
                        seed=game_seed,
                        patch_order=patch_order,
                        agent_a_seat=agent_a_seat,
                    )
                )

    return {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "paired_seeds": list(seeds),
        "patch_orders": list(orders),
        "pairing": "two games per seed and patch order with swapped seats",
        "overall": _summarize(records),
        "by_patch_order": {
            order: _summarize(
                [record for record in records if record.patch_order == order]
            )
            for order in orders
        },
        "by_agent_a_seat": {
            f"player_{seat}": _summarize(
                [record for record in records if record.agent_a_seat == seat]
            )
            for seat in (0, 1)
        },
    }


def evaluate_benchmark_suite(
    candidate: str,
    seeds: Iterable[int],
    *,
    previous_heuristic: str | None = "heuristic",
    search_champion: str | None = None,
    rl_checkpoints: Iterable[str] = (),
    patch_orders: Iterable[str] = PATCH_ORDERS,
    agent_factory: Callable[[str, int], Agent] = make_agent,
) -> dict:
    """Run every currently populated rung of the Phase 1 benchmark suite.

    Search and RL entries are explicit even before those agents exist, so a
    report cannot silently look complete while omitting a required matchup.
    Callers can register future agents through ``agent_factory`` and pass their
    names in the corresponding slots without changing the evaluation engine.
    """

    seeds = tuple(seeds)
    orders = tuple(patch_orders)
    rl_checkpoints = tuple(rl_checkpoints)
    configured: list[tuple[str, str | None, str | None]] = [
        ("random_vs_random", "random", "random"),
        ("candidate_vs_random", candidate, "random"),
        ("candidate_vs_previous_heuristic", candidate, previous_heuristic),
        ("candidate_vs_search_champion", candidate, search_champion),
    ]
    configured.extend(
        (f"candidate_vs_rl_checkpoint_{index}", candidate, checkpoint)
        for index, checkpoint in enumerate(rl_checkpoints)
    )

    matchups = {}
    for label, agent_a, agent_b in configured:
        if agent_a is None or agent_b is None:
            matchups[label] = {
                "status": "unavailable",
                "reason": "no champion or checkpoint has been registered for this rung",
            }
        else:
            matchups[label] = {
                "status": "completed",
                "result": evaluate_paired(
                    agent_a,
                    agent_b,
                    seeds,
                    patch_orders=orders,
                    agent_factory=agent_factory,
                ),
            }
    if not rl_checkpoints:
        matchups["candidate_vs_rl_checkpoint_pool"] = {
            "status": "unavailable",
            "reason": "no frozen RL checkpoints have been registered",
        }
    return {
        "candidate": candidate,
        "paired_seeds": list(seeds),
        "patch_orders": list(orders),
        "matchups": matchups,
    }


def evaluate(
    agent_a: str,
    agent_b: str,
    games: int,
    seed: int,
    *,
    patch_order: str = "standard",
) -> dict:
    """Compatibility wrapper using consecutive seeds.

    ``games`` is total games, so it must be divisible by two for one order or
    by four when ``patch_order='both'``.
    """

    orders = PATCH_ORDERS if patch_order == "both" else (patch_order,)
    games_per_seed = 2 * len(orders)
    if games <= 0 or games % games_per_seed:
        raise ValueError(f"games must be a positive multiple of {games_per_seed}")
    pair_count = games // games_per_seed
    result = evaluate_paired(
        agent_a,
        agent_b,
        range(seed, seed + pair_count),
        patch_orders=orders,
    )
    # Preserve useful fields from the original flat report.
    result["games"] = result["overall"]["games"]
    result["seed"] = seed
    result["wins"] = {
        "a": result["overall"]["wins"],
        "b": result["overall"]["losses"],
        "draw": result["overall"]["draws"],
    }
    result["mean_score_difference_a_minus_b"] = result["overall"][
        "mean_score_difference_a_minus_b"
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-a", choices=("random", "heuristic"), default="random")
    parser.add_argument("--agent-b", choices=("random", "heuristic"), default="random")
    parser.add_argument(
        "--pairs",
        type=int,
        default=10,
        help="paired seeds per patch order (two games per seed)",
    )
    parser.add_argument("--seed", type=int, default=0, help="first ordinary-run seed")
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="use the fixed promotion-test seeds instead of --seed",
    )
    parser.add_argument(
        "--patch-order", choices=("both",) + PATCH_ORDERS, default="both"
    )
    parser.add_argument(
        "--benchmark-suite",
        action="store_true",
        help="run the Phase 1 suite with --agent-a as the candidate",
    )
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args()

    if args.pairs <= 0:
        parser.error("--pairs must be positive")
    if args.held_out and args.pairs > len(HELD_OUT_SEEDS):
        parser.error(f"--pairs cannot exceed {len(HELD_OUT_SEEDS)} with --held-out")
    seeds = (
        HELD_OUT_SEEDS[: args.pairs]
        if args.held_out
        else range(args.seed, args.seed + args.pairs)
    )
    orders = PATCH_ORDERS if args.patch_order == "both" else (args.patch_order,)
    result = (
        evaluate_benchmark_suite(args.agent_a, seeds, patch_orders=orders)
        if args.benchmark_suite
        else evaluate_paired(args.agent_a, args.agent_b, seeds, patch_orders=orders)
    )
    rendered = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
