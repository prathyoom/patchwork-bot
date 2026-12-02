"""Train a small, reproducible genetic Patchwork heuristic.

The runner deliberately keeps the first implementation self-contained. It uses
the authoritative PatchworkGame for every transition, evaluates complete legal
actions, and parallelizes independent paired games with spawned processes.

Examples:
    python3 scripts/train_genetic.py --profile smoke --workers 1 --seed 42
    python3 scripts/train_genetic.py --population 12 --generations 4 \
        --seeds 4 --workers 8 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
from typing import Any, Iterable

# Numeric libraries must not create a nested thread pool inside the game
# workers.  Set this before importing NumPy; _configure_environment validates
# the same contract again at launch.
for _thread_env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_env_name] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patchwork.actions import (  # noqa: E402
    ADVANCE_ACTION,
    BuyPatchAction,
    PlaceSpecialPatchAction,
    decode_action,
)
from patchwork.catalog import PATCHES  # noqa: E402
from patchwork.game import PatchworkGame  # noqa: E402
from patchwork.rules import (  # noqa: E402
    BOARD_SIZE,
    INCOME_SPACES,
    fits,
    market_choices,
    orient,
    place,
    score as player_score,
)
from patchwork.agents.random_agent import RandomAgent  # noqa: E402
from patchwork.agents._genetic_geometry import (  # noqa: E402
    intrinsic_difficulty as _cached_intrinsic_difficulty,
    oriented_shape,
    place_proven_legal,
    unique_oriented_shapes,
)


MAIN_BOUNDS = (0.0, 4.0)
INTRINSIC_BOUNDS = (0.0, 0.1)
FOLLOWUP_BOUNDS = (0.0, 1.0)
PROMOTION_SEED_RANGE = (10_000, 11_000)
JOB_HEARTBEAT_SECONDS = 5.0
DEFAULT_JOB_TIMEOUT_SECONDS = 900.0


class BudgetExhausted(RuntimeError):
    """Raised when a configured wall-clock budget ends before a phase completes."""


@dataclass(frozen=True)
class Genome:
    """The eight mutable genes; squares are the fixed scale anchor."""

    cost: float
    time: float
    income: float
    placement: float
    intrinsic_ratio: float
    immediate_buttons: float
    bonus: float
    followup: float

    def clipped(self) -> "Genome":
        values = self.as_vector()
        bounds = [
            MAIN_BOUNDS,
            MAIN_BOUNDS,
            MAIN_BOUNDS,
            MAIN_BOUNDS,
            INTRINSIC_BOUNDS,
            MAIN_BOUNDS,
            MAIN_BOUNDS,
            FOLLOWUP_BOUNDS,
        ]
        return Genome(
            *(float(np.clip(value, low, high)) for value, (low, high) in zip(values, bounds))
        )

    def as_vector(self) -> tuple[float, ...]:
        return (
            self.cost,
            self.time,
            self.income,
            self.placement,
            self.intrinsic_ratio,
            self.immediate_buttons,
            self.bonus,
            self.followup,
        )

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Genome":
        return cls(
            cost=float(rng.uniform(0.2, 2.0)),
            time=float(rng.uniform(0.2, 1.5)),
            income=float(rng.uniform(0.2, 2.5)),
            placement=float(rng.uniform(0.5, 3.0)),
            intrinsic_ratio=float(rng.uniform(0.0, 0.08)),
            immediate_buttons=float(rng.uniform(0.2, 2.0)),
            bonus=float(rng.uniform(0.5, 2.5)),
            followup=float(rng.uniform(0.0, 1.0)),
        ).clipped()

    @classmethod
    def seed_baseline(cls) -> "Genome":
        return cls(
            cost=0.9,
            time=0.7,
            income=1.8,
            placement=2.0,
            intrinsic_ratio=0.04,
            immediate_buttons=0.9,
            bonus=1.5,
            followup=0.8,
        )


@dataclass
class GameResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    score_difference: float = 0.0
    games: int = 0
    decisions: int = 0
    decision_ms: list[float] | None = None
    illegal: int = 0

    def __post_init__(self) -> None:
        if self.decision_ms is None:
            self.decision_ms = []

    def add(self, other: "GameResult") -> None:
        self.wins += other.wins
        self.draws += other.draws
        self.losses += other.losses
        self.score_difference += other.score_difference
        self.games += other.games
        self.decisions += other.decisions
        self.decision_ms.extend(other.decision_ms or [])
        self.illegal += other.illegal

    def summary(self) -> dict[str, float | int | None]:
        values = self.decision_ms or []
        return {
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "games": self.games,
            "win_rate": (self.wins + 0.5 * self.draws) / self.games if self.games else 0.0,
            "mean_score_difference": self.score_difference / self.games if self.games else 0.0,
            "p95_decision_ms": float(np.percentile(values, 95)) if values else None,
            "illegal": self.illegal,
        }


def _empty_components(board: np.ndarray) -> tuple[int, int, int]:
    """Return component count, small-hole penalty, and singleton count."""

    empty = board == 0
    seen = np.zeros_like(empty, dtype=bool)
    components = 0
    small_penalty = 0
    singletons = 0
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            if not empty[y, x] or seen[y, x]:
                continue
            components += 1
            stack = [(x, y)]
            seen[y, x] = True
            size = 0
            while stack:
                current_x, current_y = stack.pop()
                size += 1
                for next_x, next_y in (
                    (current_x - 1, current_y),
                    (current_x + 1, current_y),
                    (current_x, current_y - 1),
                    (current_x, current_y + 1),
                ):
                    if (
                        0 <= next_x < BOARD_SIZE
                        and 0 <= next_y < BOARD_SIZE
                        and empty[next_y, next_x]
                        and not seen[next_y, next_x]
                    ):
                        seen[next_y, next_x] = True
                        stack.append((next_x, next_y))
            if size == 1:
                singletons += 1
            small_penalty += max(0, 4 - size)
    return components, small_penalty, singletons


def _future_fit_score(game: PatchworkGame, player: int) -> float:
    state = game._require_state()
    board = state.players[player].board
    total = 0
    for patch_id in market_choices(state):
        patch = game.patches[patch_id]
        for shape in unique_oriented_shapes(patch.shape):
            height, width = len(shape), len(shape[0])
            placements = 0
            saturated = False
            for y in range(BOARD_SIZE - height + 1):
                for x in range(BOARD_SIZE - width + 1):
                    placements += int(fits(board, shape, x, y))
                    if placements == 12:
                        saturated = True
                        break
                if saturated:
                    break
            total += placements
    return float(total / 36.0)


def _board_quality(game: PatchworkGame, player: int, *, include_future: bool) -> float:
    board = game._require_state().players[player].board
    components, small_penalty, singletons = _empty_components(board)
    quality = -0.20 * components - 0.55 * small_penalty - 0.75 * singletons
    if include_future:
        quality += 1.5 * _future_fit_score(game, player)
    return quality


def _future_income_potential(game: PatchworkGame, player: int) -> float:
    state = game._require_state()
    position = state.players[player].time
    remaining = sum(marker > position for marker in INCOME_SPACES)
    return float(state.players[player].income * remaining / 9.0)


def _first_special_action(game: PatchworkGame) -> int:
    legal = game.legal_actions()
    return min(legal) if legal else -1


def _resolve_specials(game: PatchworkGame) -> None:
    while game._require_state().phase.value == "special_placement":
        action = _first_special_action(game)
        if action < 0:
            raise RuntimeError("special placement phase has no legal action")
        game.step(action)


def _apply_macro(game: PatchworkGame, action: int) -> PatchworkGame:
    trial = game.clone()
    trial.step(action)
    _resolve_specials(trial)
    return trial


def _intrinsic_difficulty(shape: tuple[str, ...]) -> float:
    return _cached_intrinsic_difficulty(shape)


def _features(
    game: PatchworkGame,
    trial: PatchworkGame,
    action: int,
    actor: int,
    before_quality: float,
    *,
    include_future: bool = True,
) -> tuple[dict[str, float], float]:
    before = game._require_state()
    after = trial._require_state()
    before_player = before.players[actor]
    after_player = after.players[actor]
    action_obj = decode_action(action)
    cost = 0.0
    intrinsic = 0.0
    if isinstance(action_obj, BuyPatchAction):
        patch_id = market_choices(before)[action_obj.market_offset]
        patch = game.patches[patch_id]
        cost = float(patch.cost)
        intrinsic = _intrinsic_difficulty(orient(patch.shape, action_obj.orientation))
    area_delta = float(after_player.board.sum() - before_player.board.sum())
    time_delta = float(after_player.time - before_player.time)
    immediate_buttons = float(after_player.buttons - before_player.buttons + cost)
    income_delta = _future_income_potential(trial, actor) - _future_income_potential(game, actor)
    bonus_delta = float((after.bonus_owner == actor) and (before.bonus_owner != actor))
    quality_delta = _board_quality(trial, actor, include_future=include_future) - before_quality
    features = {
        "squares": area_delta / 9.0,
        "cost": cost / 10.0,
        "time": time_delta / 10.0,
        "income": income_delta,
        "placement": quality_delta / 10.0,
        "intrinsic": intrinsic,
        "buttons": immediate_buttons / 10.0,
        "bonus": bonus_delta,
    }
    return features, intrinsic


def _base_score(features: dict[str, float], genome: Genome) -> float:
    return (
        features["squares"]
        - genome.cost * features["cost"]
        - genome.time * features["time"]
        + genome.income * features["income"]
        + genome.placement * features["placement"]
        - genome.placement * genome.intrinsic_ratio * features["intrinsic"]
        + genome.immediate_buttons * features["buttons"]
        + genome.bonus * features["bonus"]
    )


def _quick_score(
    game: PatchworkGame,
    action: int,
    actor: int,
    genome: Genome,
    *,
    choices: tuple[int, ...] | None = None,
    before_components: tuple[int, int, int] | None = None,
    proven_legal: bool = False,
) -> float:
    """Cheap ranking pass before future-fit and continuation calculations."""

    state = game._require_state()
    action_obj = decode_action(action)
    if action == ADVANCE_ACTION:
        other_time = state.players[1 - actor].time
        distance = max(0, min(53, other_time + 1) - state.players[actor].time)
        return genome.immediate_buttons * distance / 10.0 - genome.time * distance / 10.0
    if not isinstance(action_obj, BuyPatchAction):
        return -math.inf
    if choices is None:
        choices = tuple(market_choices(state))
    patch = game.patches[choices[action_obj.market_offset]]
    shape = oriented_shape(patch.shape, action_obj.orientation)
    board = state.players[actor].board
    if not proven_legal and not fits(board, shape, action_obj.x, action_obj.y):
        return -math.inf
    trial_board = place_proven_legal(board, shape, action_obj.x, action_obj.y)
    if before_components is None:
        before_components = _empty_components(board)
    before_count, before_small, before_singletons = before_components
    after_components, after_small, after_singletons = _empty_components(trial_board)
    local_quality = (
        -0.20 * (after_components - before_count)
        -0.55 * (after_small - before_small)
        -0.75 * (after_singletons - before_singletons)
    )
    return (
        patch.area / 9.0
        - genome.cost * patch.cost / 10.0
        - genome.time * patch.time / 10.0
        + genome.income * patch.income / 3.0
        + genome.placement * local_quality / 10.0
        + genome.immediate_buttons * patch.income / 10.0
    )


class GeneticAgent:
    """State-aware, deterministic action scorer for one genome."""

    def __init__(self, genome: Genome, *, beam_width: int = 3):
        self.genome = genome.clipped()
        self.beam_width = beam_width
        self.last_explanation: dict | None = None

    def _shortlist(
        self, game: PatchworkGame, actor: int, legal: list[int] | None = None
    ) -> list[int]:
        if legal is None:
            legal = game.legal_actions()
        state = game._require_state()
        choices = tuple(market_choices(state))
        before_components = _empty_components(state.players[actor].board)
        advance = [action for action in legal if action == ADVANCE_ACTION]
        by_market: dict[int, list[tuple[float, int]]] = {0: [], 1: [], 2: []}
        for action in legal:
            if action == ADVANCE_ACTION:
                continue
            decoded = decode_action(action)
            if isinstance(decoded, BuyPatchAction):
                by_market[decoded.market_offset].append(
                    (
                        _quick_score(
                            game,
                            action,
                            actor,
                            self.genome,
                            choices=choices,
                            before_components=before_components,
                            proven_legal=True,
                        ),
                        action,
                    )
                )
        shortlist = list(advance)
        for values in by_market.values():
            values.sort(key=lambda pair: (-pair[0], pair[1]))
            shortlist.extend(action for _, action in values[: self.beam_width])
        return shortlist

    def select_action(self, game: PatchworkGame) -> int:
        state = game._require_state()
        legal = game.legal_actions()
        if not legal:
            raise RuntimeError("cannot select an action from an empty legal set")
        if state.phase.value == "special_placement":
            return _first_special_action(game)
        actor = state.active_player
        before_quality = _board_quality(game, actor, include_future=True)
        # Preserve the historical two-argument monkeypatch seam used by scorer
        # diagnostics while allowing the production method to reuse legality.
        shortlist = (
            self._shortlist(game, actor)
            if "_shortlist" in self.__dict__
            else self._shortlist(game, actor, legal)
        )

        scored: list[tuple[float, int, dict]] = []
        for action in shortlist:
            trial = _apply_macro(game, action)
            features, intrinsic = _features(game, trial, action, actor, before_quality)
            immediate = _base_score(features, self.genome)
            continuation = 0.0
            followup_action: int | None = None
            after = trial._require_state()
            if (
                not after.terminated
                and after.phase.value == "normal"
                and after.active_player == actor
            ):
                trial_legal = trial.legal_actions()
                follow_legal = (
                    self._shortlist(trial, actor)
                    if "_shortlist" in self.__dict__
                    else self._shortlist(trial, actor, trial_legal)
                )
                follow_scores: list[tuple[float, int]] = []
                # Leaf scoring omits future fits; use the same geometry-only
                # definition before and after the follow-up action.
                follow_quality = _board_quality(trial, actor, include_future=False)
                for follow in follow_legal:
                    follow_trial = _apply_macro(trial, follow)
                    follow_features, _ = _features(
                        trial,
                        follow_trial,
                        follow,
                        actor,
                        follow_quality,
                        include_future=False,
                    )
                    follow_scores.append((_base_score(follow_features, self.genome), follow))
                if follow_scores:
                    continuation, followup_action = max(
                        follow_scores, key=lambda pair: (pair[0], -pair[1])
                    )
            total = immediate + self.genome.followup * continuation
            scored.append(
                (
                    total,
                    action,
                    {
                        "immediate": immediate,
                        "continuation": continuation,
                        "followup_action": followup_action,
                        "features": features,
                        "intrinsic": intrinsic,
                    },
                )
            )
        if not scored:
            return min(legal)
        selected = max(scored, key=lambda item: (item[0], -item[1]))
        self.last_explanation = {
            "action": selected[1],
            "score": selected[0],
            **selected[2],
            "candidates": len(shortlist),
        }
        return selected[1]


def _seed_for(seed: int, *parts: int) -> int:
    """Derive an agent stream without changing the recorded market seed."""

    value = seed & 0xFFFFFFFF
    for part in parts:
        value = (value * 1_000_003 + int(part) + 97) & 0xFFFFFFFF
    return value


@dataclass(frozen=True)
class Individual:
    genome_id: str
    genome: Genome
    parents: tuple[str, ...] = ()
    mutation: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "genome": list(self.genome.as_vector()),
            "parents": list(self.parents),
            "mutation": self.mutation,
        }


@dataclass(frozen=True)
class ReferenceSlot:
    name: str
    kind: str
    genome: Genome | None
    stream_id: int


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json_atomic(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2) + "\n")
    if path.exists():
        previous = path.with_name(f"{path.name}.previous")
        shutil.copyfile(path, previous)
    temporary.replace(path)


def _play_match_game(
    candidate: Genome,
    opponent: Genome | None,
    *,
    market_seed: int,
    patch_order: str,
    candidate_seat: int,
    candidate_id: str,
    opponent_id: str,
    opponent_kind: str,
    opponent_stream_id: int,
    task_id: str,
) -> dict[str, Any]:
    """Play one auditable game using the literal market seed supplied."""

    if patch_order not in ("standard", "shuffled"):
        raise ValueError(f"unknown patch order: {patch_order}")
    game = PatchworkGame()
    game.reset(seed=int(market_seed), shuffle_patches=patch_order == "shuffled")
    candidate_agent = GeneticAgent(candidate)
    if opponent_kind == "random":
        opponent_rng_seed = _seed_for(market_seed, opponent_stream_id, int(patch_order == "shuffled"))
        opponent_agent: Any = RandomAgent(opponent_rng_seed)
    elif opponent_kind == "genetic" and opponent is not None:
        opponent_rng_seed = None
        opponent_agent = GeneticAgent(opponent)
    else:
        raise ValueError(f"invalid opponent configuration: {opponent_kind}")

    decision_times = {"candidate": [], "opponent": []}
    decisions = {"candidate": 0, "opponent": 0}
    while True:
        state = game._require_state()
        actor = state.active_player
        identity = "candidate" if actor == candidate_seat else "opponent"
        started = perf_counter()
        if identity == "candidate":
            action = candidate_agent.select_action(game)
        elif opponent_kind == "random":
            action = opponent_agent.select_action(game.action_mask())
        else:
            action = opponent_agent.select_action(game)
        decision_times[identity].append((perf_counter() - started) * 1000.0)
        decisions[identity] += 1

        if action not in game.legal_actions():
            scores = tuple(int(score) for score in game.scores())
            winner = 1 - actor
            termination = "illegal_action_forfeit"
            outcome = "win" if winner == candidate_seat else "loss"
            return {
                "task_id": task_id,
                "market_seed": int(market_seed),
                "patch_order": patch_order,
                "candidate_id": candidate_id,
                "opponent_id": opponent_id,
                "candidate_seat": candidate_seat,
                "agent_rng_seeds": {"candidate": None, "opponent": opponent_rng_seed},
                "scores": [scores[candidate_seat], scores[1 - candidate_seat]],
                "engine_winner": winner,
                "outcome": outcome,
                "score_difference": scores[candidate_seat] - scores[1 - candidate_seat],
                "decisions": decisions,
                "decision_ms": decision_times,
                "illegal_actions": {"candidate": int(identity == "candidate"), "opponent": int(identity == "opponent")},
                "termination_reason": termination,
            }

        transition = game.step(action)
        if not transition.terminated:
            continue
        scores = tuple(int(score) for score in game.scores())
        winner = transition.info.get("winner")
        outcome = "draw" if winner is None else ("win" if int(winner) == candidate_seat else "loss")
        return {
            "task_id": task_id,
            "market_seed": int(market_seed),
            "patch_order": patch_order,
            "candidate_id": candidate_id,
            "opponent_id": opponent_id,
            "candidate_seat": candidate_seat,
            "agent_rng_seeds": {"candidate": None, "opponent": opponent_rng_seed},
            "scores": [scores[candidate_seat], scores[1 - candidate_seat]],
            "engine_winner": None if winner is None else int(winner),
            "outcome": outcome,
            "score_difference": scores[candidate_seat] - scores[1 - candidate_seat],
            "decisions": decisions,
            "decision_ms": decision_times,
            "illegal_actions": {"candidate": 0, "opponent": 0},
            "termination_reason": "completed",
        }


def _play_one(
    candidate: Genome,
    opponent: Genome | None,
    *,
    seed: int,
    shuffled: bool,
    candidate_seat: int,
) -> GameResult:
    """Compatibility helper retained for focused scorer tests."""

    record = _play_match_game(
        candidate,
        opponent,
        market_seed=seed,
        patch_order="shuffled" if shuffled else "standard",
        candidate_seat=candidate_seat,
        candidate_id="candidate",
        opponent_id="genetic" if opponent is not None else "random",
        opponent_kind="genetic" if opponent is not None else "random",
        opponent_stream_id=11,
        task_id="compatibility",
    )
    result = GameResult(
        wins=int(record["outcome"] == "win"),
        draws=int(record["outcome"] == "draw"),
        losses=int(record["outcome"] == "loss"),
        score_difference=float(record["score_difference"]),
        games=1,
        decisions=int(record["decisions"]["candidate"]),
        decision_ms=list(record["decision_ms"]["candidate"]),
        illegal=sum(record["illegal_actions"].values()),
    )
    return result


def _evaluate_pair_job(payload: dict[str, Any]) -> dict[str, Any]:
    candidate = Genome(*payload["candidate_genome"])
    opponent_vector = payload.get("opponent_genome")
    opponent = Genome(*opponent_vector) if opponent_vector is not None else None
    records = [
        _play_match_game(
            candidate,
            opponent,
            market_seed=seed,
            patch_order=payload["patch_order"],
            candidate_seat=seat,
            candidate_id=payload["candidate_id"],
            opponent_id=payload["opponent_id"],
            opponent_kind=payload["opponent_kind"],
            opponent_stream_id=int(payload["opponent_stream_id"]),
            task_id=payload["task_id"],
        )
        for seed in payload["seeds"]
        for seat in (0, 1)
    ]
    return {
        "task_id": payload["task_id"],
        "candidate_id": payload["candidate_id"],
        "opponent_id": payload["opponent_id"],
        "group": payload["group"],
        "records": records,
    }


def _invert_record(record: dict[str, Any], candidate_id: str, opponent_id: str) -> dict[str, Any]:
    inverted = dict(record)
    inverted["candidate_id"] = candidate_id
    inverted["opponent_id"] = opponent_id
    inverted["candidate_seat"] = 1 - int(record["candidate_seat"])
    inverted["scores"] = [record["scores"][1], record["scores"][0]]
    inverted["score_difference"] = -int(record["score_difference"])
    inverted["engine_winner"] = (
        None if record["engine_winner"] is None else 1 - int(record["engine_winner"])
    )
    inverted["outcome"] = {"win": "loss", "loss": "win", "draw": "draw"}[record["outcome"]]
    inverted["agent_rng_seeds"] = {
        "candidate": record["agent_rng_seeds"]["opponent"],
        "opponent": record["agent_rng_seeds"]["candidate"],
    }
    inverted["decisions"] = {
        "candidate": record["decisions"]["opponent"],
        "opponent": record["decisions"]["candidate"],
    }
    inverted["decision_ms"] = {
        "candidate": record["decision_ms"]["opponent"],
        "opponent": record["decision_ms"]["candidate"],
    }
    inverted["illegal_actions"] = {
        "candidate": record["illegal_actions"]["opponent"],
        "opponent": record["illegal_actions"]["candidate"],
    }
    return inverted


def _aggregate_job_results(
    job_results: Iterable[dict[str, Any]],
    candidate_ids: Iterable[str],
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], list[dict[str, Any]]]:
    by_candidate = {
        candidate_id: {"peer": [], "reference": []}
        for candidate_id in candidate_ids
    }
    records: list[dict[str, Any]] = []
    for job in job_results:
        group = str(job["group"])
        candidate_id = str(job["candidate_id"])
        opponent_id = str(job["opponent_id"])
        for record in job["records"]:
            records.append(record)
            by_candidate[candidate_id][group].append(record)
            if group == "peer" and opponent_id in by_candidate:
                by_candidate[opponent_id][group].append(
                    _invert_record(record, opponent_id, candidate_id)
                )
    return by_candidate, records


def _record_points(record: dict[str, Any]) -> float:
    return {"win": 1.0, "draw": 0.5, "loss": 0.0}[record["outcome"]]


def _wilson_interval(wins: int, games: int, confidence: float = 0.95) -> dict[str, Any]:
    if not games:
        return {"confidence": confidence, "low": None, "high": None, "method": "Wilson score"}
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = wins / games
    denominator = 1.0 + z * z / games
    centre = (proportion + z * z / (2.0 * games)) / denominator
    margin = z * math.sqrt(
        proportion * (1.0 - proportion) / games + z * z / (4.0 * games * games)
    ) / denominator
    return {
        "confidence": confidence,
        "low": max(0.0, centre - margin),
        "high": min(1.0, centre + margin),
        "method": "Wilson score",
    }


def _summarize_records(records: list[dict[str, Any]], *, include_seats: bool = True) -> dict[str, Any]:
    games = len(records)
    wins = sum(record["outcome"] == "win" for record in records)
    draws = sum(record["outcome"] == "draw" for record in records)
    losses = sum(record["outcome"] == "loss" for record in records)
    margins = [
        0.5 + 0.5 * float(np.clip(float(record["score_difference"]) / 50.0, -1.0, 1.0))
        for record in records
    ]
    decision_values = [
        value
        for record in records
        for value in record["decision_ms"]["candidate"]
    ]
    return {
        "games": games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "points": (wins + 0.5 * draws) / games if games else 0.0,
        "win_rate_confidence_interval": _wilson_interval(wins, games),
        "mean_clipped_margin": float(np.mean(margins)) if margins else 0.0,
        "group_fitness": (
            0.75 * ((wins + 0.5 * draws) / games)
            + 0.25 * float(np.mean(margins))
            if games
            else 0.0
        ),
        "mean_score_difference": (
            float(np.mean([record["score_difference"] for record in records]))
            if records
            else 0.0
        ),
        "illegal_actions": sum(
            int(record["illegal_actions"]["candidate"]) for record in records
        ),
        "p95_decision_ms": float(np.percentile(decision_values, 95)) if decision_values else None,
        "seats": (
            {
                "seat_0": _summarize_records(
                    [record for record in records if int(record["candidate_seat"]) == 0],
                    include_seats=False,
                ),
                "seat_1": _summarize_records(
                    [record for record in records if int(record["candidate_seat"]) == 1],
                    include_seats=False,
                ),
            }
            if include_seats
            else None
        ),
    }


def _summarize_group(records: list[dict[str, Any]], *, include_seats: bool = True) -> dict[str, Any]:
    """Summarize opponents equally, then games within each opponent.

    This prevents a reference with an accidentally larger schedule from
    silently dominating breeding or finalist selection.
    """

    opponents: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        opponents.setdefault(str(record["opponent_id"]), []).append(record)
    opponent_summaries = {
        opponent_id: _summarize_records(opponent_records, include_seats=False)
        for opponent_id, opponent_records in sorted(opponents.items())
    }
    if not opponent_summaries:
        empty = _summarize_records([], include_seats=include_seats)
        empty["opponents"] = {}
        empty["opponent_count"] = 0
        return empty
    aggregate = _summarize_records(records, include_seats=include_seats)
    for field in ("points", "mean_clipped_margin", "group_fitness", "mean_score_difference"):
        aggregate[field] = float(np.mean([summary[field] for summary in opponent_summaries.values()]))
    aggregate["opponents"] = opponent_summaries
    aggregate["opponent_count"] = len(opponent_summaries)
    return aggregate


def _population_scores(
    population: list[Individual],
    by_candidate: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, dict[str, Any]]:
    scores: dict[str, dict[str, Any]] = {}
    for individual in population:
        groups = by_candidate[individual.genome_id]
        peer = _summarize_group(groups["peer"])
        reference = _summarize_group(groups["reference"])
        scores[individual.genome_id] = {
            "genome_id": individual.genome_id,
            "genome": list(individual.genome.as_vector()),
            "peer": peer,
            "reference": reference,
            "breeding_fitness": 0.5 * peer["group_fitness"] + 0.5 * reference["group_fitness"],
        }
    return scores


def _peer_pairs(population_size: int, rival_count: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    if population_size % 2 or not 1 <= rival_count < population_size:
        raise ValueError("peer schedule requires an even population and valid rival count")
    order = list(range(population_size))
    rng.shuffle(order)
    pairs: list[tuple[int, int]] = []
    for _ in range(rival_count):
        pairs.extend(
            (min(order[index], order[-index - 1]), max(order[index], order[-index - 1]))
            for index in range(population_size // 2)
        )
        order = [order[0], order[-1], *order[1:-1]]
    if len(set(pairs)) != len(pairs):
        raise RuntimeError("peer schedule generated a repeated edge")
    return pairs


def _reference_slots(
    baseline: Genome,
    previous_champion: Genome | None,
    archive: list[Individual],
    initial_specialist: Genome,
    count: int,
) -> list[ReferenceSlot]:
    historical = archive[0].genome if archive else Genome(
        min(MAIN_BOUNDS[1], initial_specialist.cost + 0.137),
        initial_specialist.time,
        initial_specialist.income,
        initial_specialist.placement,
        initial_specialist.intrinsic_ratio,
        initial_specialist.immediate_buttons,
        initial_specialist.bonus,
        initial_specialist.followup,
    ).clipped()
    choices = [
        ReferenceSlot("random", "random", None, 11),
        ReferenceSlot("baseline", "genetic", baseline, 12),
        ReferenceSlot(
            "previous_champion",
            "genetic",
            previous_champion or initial_specialist,
            13,
        ),
        ReferenceSlot(
            "historical_specialist",
            "genetic",
            historical,
            14,
        ),
    ]
    selected: list[ReferenceSlot] = []
    seen: set[tuple[float, ...]] = set()
    for slot in choices:
        if slot.genome is not None:
            key = tuple(round(value, 12) for value in slot.genome.as_vector())
            if key in seen:
                values = list(slot.genome.as_vector())
                values[1] = min(MAIN_BOUNDS[1], values[1] + 0.173)
                slot = ReferenceSlot(slot.name, slot.kind, Genome(*values).clipped(), slot.stream_id)
                key = tuple(round(value, 12) for value in slot.genome.as_vector())
            seen.add(key)
        selected.append(slot)
        if len(selected) == count:
            break
    return selected


def _generation_jobs(
    population: list[Individual],
    peer_pairs: list[tuple[int, int]],
    references: list[ReferenceSlot],
    seeds: tuple[int, ...],
    generation: int,
    *,
    stage: str,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for left, right in peer_pairs:
        first = population[left]
        second = population[right]
        jobs.append(
            {
                "task_id": f"{stage}-g{generation:04d}-peer-{left:03d}-{right:03d}",
                "candidate_id": first.genome_id,
                "opponent_id": second.genome_id,
                "candidate_genome": list(first.genome.as_vector()),
                "opponent_genome": list(second.genome.as_vector()),
                "opponent_kind": "genetic",
                "opponent_stream_id": 0,
                "group": "peer",
                "seeds": list(seeds),
                "patch_order": "shuffled",
            }
        )
    for index, individual in enumerate(population):
        for slot in references:
            jobs.append(
                {
                    "task_id": f"{stage}-g{generation:04d}-ref-{index:03d}-{slot.name}",
                    "candidate_id": individual.genome_id,
                    "opponent_id": slot.name,
                    "candidate_genome": list(individual.genome.as_vector()),
                    "opponent_genome": None if slot.genome is None else list(slot.genome.as_vector()),
                    "opponent_kind": slot.kind,
                    "opponent_stream_id": slot.stream_id,
                    "group": "reference",
                    "seeds": list(seeds),
                    "patch_order": "shuffled",
                }
            )
    return jobs


def _load_records_by_task(path: Path) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return records
    with path.open() as handle:
        for line in handle:
            try:
                record = json.loads(line)
                records.setdefault(str(record["task_id"]), []).append(record)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
    return records


def _stored_job_result(job: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "task_id": job["task_id"],
        "candidate_id": job["candidate_id"],
        "opponent_id": job["opponent_id"],
        "group": job["group"],
        "records": sorted(records, key=lambda item: (int(item["market_seed"]), int(item["candidate_seat"]))),
    }


def _update_checkpoint_progress(
    checkpoint_path: Path | None,
    *,
    stage: str,
    completed_task_ids: Iterable[str],
    pending_task_ids: Iterable[str],
    completed_games: int,
    scheduled_games: int,
    heartbeat: bool = False,
) -> None:
    if checkpoint_path is None:
        return
    payload: dict[str, Any] = {}
    if checkpoint_path.exists():
        try:
            payload = json.loads(checkpoint_path.read_text())
        except (OSError, json.JSONDecodeError):
            payload = {}
    payload["progress"] = {
        "stage": stage,
        "completed_task_ids": sorted(set(completed_task_ids)),
        "pending_task_ids": sorted(set(pending_task_ids)),
        "completed_games": int(completed_games),
        "scheduled_games": int(scheduled_games),
        "heartbeat": bool(heartbeat),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json_atomic(checkpoint_path, payload)


def _execute_jobs(
    executor: ProcessPoolExecutor,
    jobs: list[dict[str, Any]],
    *,
    workers: int,
    stage: str,
    started: float,
    status_path: Path,
    run_total_games: int,
    completed_before: int,
    matches_path: Path | None = None,
    checkpoint_path: Path | None = None,
    wall_clock_cap: float | None = None,
    job_timeout_seconds: float = DEFAULT_JOB_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Run a bounded queue with resumable tasks and five-second heartbeats."""

    if not jobs:
        return []
    stored = _load_records_by_task(matches_path) if matches_path is not None else {}
    persisted_record_keys = {
        (task_id, int(record["market_seed"]), int(record["candidate_seat"]))
        for task_id, records in stored.items()
        for record in records
    }
    results: list[dict[str, Any]] = []
    runnable: list[dict[str, Any]] = []
    completed_task_ids: set[str] = set()
    completed_games = 0
    for job in jobs:
        expected = len(job["seeds"]) * 2
        records = stored.get(str(job["task_id"]), [])
        if len(records) == expected:
            results.append(_stored_job_result(job, records))
            completed_task_ids.add(str(job["task_id"]))
            completed_games += expected
        else:
            runnable.append(job)

    pending: dict[Any, tuple[dict[str, Any], int, float]] = {}
    iterator = iter(runnable)
    queue_started = perf_counter()
    max_pending = max(1, workers * 2)

    def _status(last_task_id: str | None, *, heartbeat: bool = False) -> dict[str, Any]:
        elapsed = perf_counter() - started
        queue_elapsed = perf_counter() - queue_started
        rate = completed_games / queue_elapsed if queue_elapsed else 0.0
        remaining = max(0, run_total_games - completed_before - completed_games)
        eta = remaining / rate if rate else None
        return {
            "phase": stage,
            "scheduled_games": run_total_games,
            "completed_games": completed_before + completed_games,
            "percent": 100.0 * (completed_before + completed_games) / max(1, run_total_games),
            "throughput_games_per_s": rate,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
            "inflight_jobs": len(pending),
            "pending_task_ids": sorted(str(job["task_id"]) for job, _, _ in pending.values()),
            "completed_task_count": len(completed_task_ids),
            "last_task_id": last_task_id,
            "heartbeat": heartbeat,
        }

    def submit_until_bound() -> None:
        while len(pending) < max_pending:
            if wall_clock_cap is not None and perf_counter() - started >= wall_clock_cap:
                raise BudgetExhausted(f"wall-clock cap reached during {stage}")
            try:
                job = next(iterator)
            except StopIteration:
                return
            pending[executor.submit(_evaluate_pair_job, job)] = (job, 0, perf_counter())

    loaded_games = completed_games
    completed_games = 0
    completed_before += loaded_games
    submit_until_bound()
    if completed_task_ids:
        _update_checkpoint_progress(
            checkpoint_path,
            stage=stage,
            completed_task_ids=completed_task_ids,
            pending_task_ids=(),
            completed_games=completed_before,
            scheduled_games=run_total_games,
        )
    while pending:
        done, _ = wait(pending, timeout=JOB_HEARTBEAT_SECONDS, return_when=FIRST_COMPLETED)
        if not done:
            now = perf_counter()
            overdue = [
                (job, now - submitted)
                for job, _, submitted in pending.values()
                if now - submitted > job_timeout_seconds
            ]
            heartbeat_status = _status(None, heartbeat=True)
            heartbeat_status["stalled_jobs"] = [
                {"task_id": job["task_id"], "age_seconds": age} for job, age in overdue
            ]
            _write_json_atomic(status_path, heartbeat_status)
            _update_checkpoint_progress(
                checkpoint_path,
                stage=stage,
                completed_task_ids=completed_task_ids,
                pending_task_ids=(job["task_id"] for job, _, _ in pending.values()),
                completed_games=completed_before + completed_games,
                scheduled_games=run_total_games,
                heartbeat=True,
            )
            heartbeat_eta = (
                "unknown"
                if heartbeat_status["eta_seconds"] is None
                else f"{heartbeat_status['eta_seconds']:.1f}s"
            )
            print(
                f"phase={stage} heartbeat games={completed_before}/{run_total_games} "
                f"inflight={len(pending)} eta={heartbeat_eta}",
                flush=True,
            )
            if overdue:
                raise RuntimeError(f"stalled worker task in {stage}: {overdue[0][0]['task_id']}")
            continue
        for future in done:
            job, retries, _submitted = pending.pop(future)
            try:
                result = future.result()
            except Exception as error:
                if retries < 1:
                    pending[executor.submit(_evaluate_pair_job, job)] = (job, retries + 1, perf_counter())
                    continue
                raise RuntimeError(f"worker failed twice for {job['task_id']}") from error
            results.append(result)
            if matches_path is not None:
                _append_matches(
                    matches_path,
                    [result],
                    stage,
                    existing_keys=persisted_record_keys,
                )
            completed_task_ids.add(str(job["task_id"]))
            completed_games += len(result["records"])
            status = _status(job["task_id"])
            _write_json_atomic(status_path, status)
            _update_checkpoint_progress(
                checkpoint_path,
                stage=stage,
                completed_task_ids=completed_task_ids,
                pending_task_ids=(pending_job["task_id"] for pending_job, _, _ in pending.values()),
                completed_games=completed_before + completed_games,
                scheduled_games=run_total_games,
            )
            status_eta = "unknown" if status["eta_seconds"] is None else f"{status['eta_seconds']:.1f}s"
            print(
                f"phase={stage} progress={status['percent']:6.2f}% "
                f"games={status['completed_games']}/{run_total_games} "
                f"throughput={status['throughput_games_per_s']:.2f}/s "
                f"eta={status_eta} "
                f"task={job['task_id']}",
                flush=True,
            )
        submit_until_bound()
    return sorted(results, key=lambda result: str(result["task_id"]))


def _build_diversity_probes(seeds: tuple[int, ...]) -> list[PatchworkGame]:
    probes: list[PatchworkGame] = []
    for seed in seeds:
        game = PatchworkGame()
        game.reset(seed=seed, shuffle_patches=True)
        for step in range(30):
            if step in (0, 10, 20):
                probes.append(game.clone())
            if game._require_state().terminated:
                break
            legal = game.legal_actions()
            if not legal:
                break
            game.step(min(legal))
    return probes


def _behavior_signature(genome: Genome, probes: list[PatchworkGame]) -> tuple[int, ...]:
    agent = GeneticAgent(genome)
    return tuple(agent.select_action(probe.clone()) for probe in probes)


def _breed_individuals(
    population: list[Individual],
    scores: dict[str, dict[str, Any]],
    rng: np.random.Generator,
    generation: int,
    probes: list[PatchworkGame],
) -> list[Individual]:
    ranked = sorted(
        population,
        key=lambda individual: (-float(scores[individual.genome_id]["breeding_fitness"]), individual.genome_id),
    )
    if len(population) >= 48:
        elite_count, immigrant_count = 5, 4
    else:
        elite_count = max(1, len(population) // 4)
        immigrant_count = max(1, len(population) // 4)
    elite_count = min(elite_count, len(population) - immigrant_count)
    threshold = float(scores[ranked[min(4, len(ranked) - 1)].genome_id]["breeding_fitness"]) - 0.05
    selected: list[Individual] = ranked[: min(3, elite_count)]
    signatures = {_behavior_signature(individual.genome, probes) for individual in selected} if probes else set()
    for individual in ranked[min(3, len(ranked)) :]:
        if len(selected) >= elite_count:
            break
        if float(scores[individual.genome_id]["breeding_fitness"]) < threshold:
            continue
        signature = _behavior_signature(individual.genome, probes) if probes else ()
        if not probes or signature not in signatures:
            selected.append(individual)
            signatures.add(signature)
    selected.extend(individual for individual in ranked if individual not in selected)
    selected = selected[:elite_count]

    next_population: list[Individual] = []
    for rank, individual in enumerate(selected):
        next_population.append(
            Individual(
                f"g{generation + 1:04d}-elite-{rank:02d}",
                individual.genome,
                (individual.genome_id,),
                {"type": "elite", "gene_probability": 0.0},
            )
        )

    def parent() -> Individual:
        contestants = [ranked[int(rng.integers(0, len(ranked)))] for _ in range(3)]
        return min(contestants, key=lambda item: (-float(scores[item.genome_id]["breeding_fitness"]), item.genome_id))

    ranges = [MAIN_BOUNDS] * 4 + [INTRINSIC_BOUNDS, MAIN_BOUNDS, MAIN_BOUNDS, FOLLOWUP_BOUNDS]
    mutation = {"type": "arithmetic_crossover", "gene_probability": 0.2, "sigma_fraction": 0.1, "reset_probability": 0.02}
    offspring_target = len(population) - immigrant_count
    child_index = 0
    while len(next_population) < offspring_target:
        first, second = parent(), parent()
        values = []
        for left, right in zip(first.genome.as_vector(), second.genome.as_vector()):
            alpha = float(rng.uniform(0.25, 0.75))
            values.append(alpha * left + (1.0 - alpha) * right)
        mutated = []
        for value, (low, high) in zip(values, ranges):
            if rng.random() < mutation["reset_probability"]:
                value = float(rng.uniform(low, high))
            elif rng.random() < mutation["gene_probability"]:
                value += float(rng.normal(0.0, mutation["sigma_fraction"] * (high - low)))
            mutated.append(value)
        next_population.append(
            Individual(
                f"g{generation + 1:04d}-child-{child_index:02d}",
                Genome(*mutated).clipped(),
                (first.genome_id, second.genome_id),
                mutation,
            )
        )
        child_index += 1
    for immigrant_index in range(immigrant_count):
        next_population.append(
            Individual(
                f"g{generation + 1:04d}-immigrant-{immigrant_index:02d}",
                Genome.random(rng),
                (),
                {"type": "random_immigrant"},
            )
        )
    return next_population


def _configure_environment() -> None:
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    invalid = {name: os.environ.get(name) for name in names if os.environ.get(name) != "1"}
    if invalid:
        raise RuntimeError(f"numeric thread limit was not applied: {invalid}")


def _git_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("numpy", "gymnasium", "pytest"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def _scorer_parity_check() -> dict[str, Any]:
    """Check the training scorer against the installed runtime scorer."""

    from patchwork.agents import genetic_agent as runtime

    genome = Genome.seed_baseline()
    probes: list[PatchworkGame] = []
    for seed in (0, 11, 37):
        game = PatchworkGame()
        game.reset(seed=seed, shuffle_patches=True)
        for step in range(30):
            if step in (0, 10, 20):
                probes.append(game.clone())
            if game._require_state().terminated:
                break
            legal = game.legal_actions()
            if not legal:
                break
            game.step(min(legal))
    mismatches = []
    for index, probe in enumerate(probes):
        training_agent = GeneticAgent(genome)
        runtime_agent = runtime.GeneticAgent(runtime.Genome(*genome.as_vector()))
        training_action = training_agent.select_action(probe.clone())
        runtime_action = runtime_agent.select_action(probe.clone())
        if training_action != runtime_action or training_agent.last_explanation != runtime_agent.last_explanation:
            mismatches.append(index)
    if mismatches:
        raise RuntimeError(f"training/runtime scorer parity failed at probes {mismatches}")
    return {"probes": len(probes), "mismatches": 0, "status": "passed"}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "pilot", "m4-pro"), default="pilot")
    parser.add_argument("--population", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=None, help="training market seeds per pairing")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--references", type=int, default=None)
    parser.add_argument("--validation-seeds", type=int, default=None)
    parser.add_argument("--promotion-seeds", type=int, default=None)
    parser.add_argument("--wall-clock-cap", type=float, default=None)
    parser.add_argument("--job-timeout", type=float, default=DEFAULT_JOB_TIMEOUT_SECONDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def _profile_values(args: argparse.Namespace) -> tuple[int, int, int, int, int, int, int]:
    profiles = {
        "smoke": (8, 2, 2, 2, 2, 2, 0),
        "pilot": (12, 5, 4, 4, 4, 16, 0),
        "m4-pro": (48, 20, 4, 8, 4, 32, 1000),
    }
    defaults = profiles[args.profile]
    values = (
        args.population,
        args.generations,
        args.seeds,
        args.workers,
        args.references,
        args.validation_seeds,
        args.promotion_seeds,
    )
    return tuple(value if value is not None else default for value, default in zip(values, defaults))  # type: ignore[return-value]


def _individual_from_dict(value: dict[str, Any]) -> Individual:
    return Individual(
        str(value["genome_id"]),
        Genome(*[float(item) for item in value["genome"]]),
        tuple(str(item) for item in value.get("parents", [])),
        value.get("mutation"),
    )


def _save_checkpoint(
    output: Path,
    *,
    next_generation: int,
    population: list[Individual],
    archive: list[Individual],
    previous_champion: Genome | None,
    champion_history: list[Individual],
    rng: np.random.Generator,
) -> None:
    checkpoint_path = output / "checkpoint.json"
    progress = None
    if checkpoint_path.exists():
        try:
            progress = json.loads(checkpoint_path.read_text()).get("progress")
        except (OSError, json.JSONDecodeError):
            progress = None
    payload = {
        "version": "coevolution-v1",
        "next_generation": next_generation,
        "population": [individual.as_dict() for individual in population],
        "archive": [individual.as_dict() for individual in archive],
        "previous_champion": None if previous_champion is None else list(previous_champion.as_vector()),
        "champion_history": [individual.as_dict() for individual in champion_history],
        "rng_state": _jsonable(rng.bit_generator.state),
    }
    if progress is not None:
        payload["progress"] = progress
    _write_json_atomic(checkpoint_path, payload)


def _existing_record_keys(path: Path) -> set[tuple[str, int, int]]:
    """Return stable per-game keys already persisted in a match log."""

    if not path.exists():
        return set()
    keys: set[tuple[str, int, int]] = set()
    with path.open() as handle:
        for line in handle:
            try:
                record = json.loads(line)
                keys.add(
                    (
                        str(record["task_id"]),
                        int(record["market_seed"]),
                        int(record["candidate_seat"]),
                    )
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                # A truncated tail is ignored here; the next complete task
                # append remains usable and the recovery ledger records it.
                continue
    return keys


def _append_matches(
    path: Path,
    job_results: Iterable[dict[str, Any]],
    stage: str,
    *,
    existing_keys: set[tuple[str, int, int]] | None = None,
) -> None:
    existing = existing_keys if existing_keys is not None else _existing_record_keys(path)
    with path.open("a") as handle:
        for job in sorted(job_results, key=lambda item: str(item["task_id"])):
            for record in job["records"]:
                key = (
                    str(record["task_id"]),
                    int(record["market_seed"]),
                    int(record["candidate_seat"]),
                )
                if key in existing:
                    continue
                enriched = dict(record)
                enriched["stage"] = stage
                handle.write(json.dumps(_jsonable(enriched), sort_keys=True) + "\n")
                existing.add(key)


def _candidate_pool(
    population: list[Individual],
    archive: list[Individual],
    champion_history: list[Individual],
    baseline: Genome,
    limit: int = 8,
) -> list[Individual]:
    if limit < 1:
        return []
    recent_champion_count = min(4, limit)
    pool = [
        *reversed(champion_history[-recent_champion_count:]),
        *reversed(archive),
        *reversed(population),
        Individual("baseline", baseline),
    ]
    candidates: list[Individual] = []
    seen: set[tuple[float, ...]] = set()
    for individual in pool:
        key = tuple(round(value, 12) for value in individual.genome.as_vector())
        if key in seen:
            continue
        seen.add(key)
        candidates.append(individual)
        if len(candidates) == limit:
            break
    return [Individual(f"candidate-{index:03d}", item.genome, (item.genome_id,), item.mutation) for index, item in enumerate(candidates)]


def _genome_tag(*genomes: Genome | None) -> str:
    payload = [None if genome is None else list(genome.as_vector()) for genome in genomes]
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:10]


def _validation_jobs(
    candidates: list[Individual],
    references: list[ReferenceSlot],
    seeds: tuple[int, ...],
    *,
    stage: str = "validation",
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for left in range(len(candidates)):
        for right in range(left + 1, len(candidates)):
            first, second = candidates[left], candidates[right]
            genome_tag = _genome_tag(first.genome, second.genome)
            jobs.append(
                {
                    "task_id": f"{stage}-peer-{left:03d}-{right:03d}-{genome_tag}",
                    "candidate_id": first.genome_id,
                    "opponent_id": second.genome_id,
                    "candidate_genome": list(first.genome.as_vector()),
                    "opponent_genome": list(second.genome.as_vector()),
                    "opponent_kind": "genetic",
                    "opponent_stream_id": 0,
                    "group": "peer",
                    "seeds": list(seeds),
                    "patch_order": "shuffled",
                }
            )
    for index, candidate in enumerate(candidates):
        for slot in references:
            genome_tag = _genome_tag(candidate.genome, slot.genome)
            jobs.append(
                {
                    "task_id": f"{stage}-ref-{index:03d}-{slot.name}-{genome_tag}",
                    "candidate_id": candidate.genome_id,
                    "opponent_id": slot.name,
                    "candidate_genome": list(candidate.genome.as_vector()),
                    "opponent_genome": None if slot.genome is None else list(slot.genome.as_vector()),
                    "opponent_kind": slot.kind,
                    "opponent_stream_id": slot.stream_id,
                    "group": "reference",
                    "seeds": list(seeds),
                    "patch_order": "shuffled",
                }
            )
    return jobs


def _validation_report(
    candidates: list[Individual],
    job_results: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_candidate, _direct_records = _aggregate_job_results(
        job_results, [candidate.genome_id for candidate in candidates]
    )
    summaries = []
    for candidate in candidates:
        peer = _summarize_group(by_candidate[candidate.genome_id]["peer"])
        reference = _summarize_group(by_candidate[candidate.genome_id]["reference"])
        primary_points = 0.5 * peer["points"] + 0.5 * reference["points"]
        secondary_margin = 0.5 * peer["mean_clipped_margin"] + 0.5 * reference["mean_clipped_margin"]
        summaries.append(
            {
                "candidate_id": candidate.genome_id,
                "source_id": candidate.parents[0] if candidate.parents else None,
                "genome": list(candidate.genome.as_vector()),
                "peer": peer,
                "reference": reference,
                "primary_points": primary_points,
                "secondary_margin": secondary_margin,
                "selection_score": primary_points,
            }
        )
    summaries.sort(
        key=lambda item: (
            -float(item["primary_points"]),
            -float(item["secondary_margin"]),
            item["candidate_id"],
        )
    )
    candidate_ids = {candidate.genome_id for candidate in candidates}
    matrix: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for job in job_results:
        for record in job["records"]:
            if record["opponent_id"] not in candidate_ids:
                continue
            matrix.setdefault(record["candidate_id"], {}).setdefault(record["opponent_id"], []).append(record)
            if job["group"] == "peer":
                inverted = _invert_record(record, record["opponent_id"], record["candidate_id"])
                matrix.setdefault(inverted["candidate_id"], {}).setdefault(inverted["opponent_id"], []).append(inverted)
    matchup_matrix = {
        candidate_id: {
            opponent_id: _summarize_records(records)
            for opponent_id, records in opponents.items()
        }
        for candidate_id, opponents in matrix.items()
    }
    return {
        "ranking": summaries,
        "matchup_matrix": matchup_matrix,
        "games": sum(len(job["records"]) for job in job_results),
        "paired_seat_protocol": "common shuffled market seeds with both candidate seats",
    }, summaries


def _reference_jobs(
    candidates: list[Individual],
    references: list[ReferenceSlot],
    seeds: tuple[int, ...],
    *,
    stage: str,
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        for slot in references:
            jobs.append(
                {
                    "task_id": f"{stage}-ref-{index:02d}-{slot.name}",
                    "candidate_id": candidate.genome_id,
                    "opponent_id": slot.name,
                    "candidate_genome": list(candidate.genome.as_vector()),
                    "opponent_genome": None if slot.genome is None else list(slot.genome.as_vector()),
                    "opponent_kind": slot.kind,
                    "opponent_stream_id": slot.stream_id,
                    "group": stage,
                    "seeds": list(seeds),
                    "patch_order": "shuffled",
                }
            )
    return jobs


def _promotion_jobs(
    candidates: list[Individual],
    references: list[ReferenceSlot],
    seeds: tuple[int, ...],
    *,
    seed_batch_size: int = 2,
) -> list[dict[str, Any]]:
    if seed_batch_size < 1:
        raise ValueError("promotion seed batch size must be positive")
    jobs: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        for slot in references:
            genome_tag = _genome_tag(candidate.genome, slot.genome)
            for offset in range(0, len(seeds), seed_batch_size):
                batch = seeds[offset : offset + seed_batch_size]
                jobs.append(
                    {
                        "task_id": (
                            f"promotion-{index:02d}-{slot.name}-{genome_tag}-"
                            f"s{batch[0]:05d}-{batch[-1]:05d}"
                        ),
                        "candidate_id": candidate.genome_id,
                        "opponent_id": slot.name,
                        "candidate_genome": list(candidate.genome.as_vector()),
                        "opponent_genome": None if slot.genome is None else list(slot.genome.as_vector()),
                        "opponent_kind": slot.kind,
                        "opponent_stream_id": slot.stream_id,
                        "group": "promotion",
                        "seeds": list(batch),
                        "patch_order": "shuffled",
                    }
                )
    return jobs


def _promotion_report(
    candidates: list[Individual],
    incumbent_id: str,
    job_results: list[dict[str, Any]],
    *,
    bootstrap_seed: int,
    bootstrap_resamples: int,
    max_reference_regression: float,
    max_p95_latency_ms: float,
) -> dict[str, Any]:
    records_by_candidate: dict[str, list[dict[str, Any]]] = {
        candidate.genome_id: [] for candidate in candidates
    }
    for job in job_results:
        records_by_candidate[str(job["candidate_id"])].extend(job["records"])
    summaries = {
        candidate.genome_id: _summarize_group(records_by_candidate[candidate.genome_id])
        for candidate in candidates
    }
    incumbent_records = records_by_candidate[incumbent_id]

    def seed_points(records: list[dict[str, Any]]) -> dict[int, float]:
        grouped: dict[int, list[float]] = {}
        for record in records:
            grouped.setdefault(int(record["market_seed"]), []).append(_record_points(record))
        return {seed: float(np.mean(values)) for seed, values in grouped.items()}

    incumbent_by_seed = seed_points(incumbent_records)
    rng = np.random.default_rng(bootstrap_seed)
    comparisons = []
    for candidate in candidates:
        candidate_records = records_by_candidate[candidate.genome_id]
        candidate_by_seed = seed_points(candidate_records)
        common_seeds = sorted(set(candidate_by_seed) & set(incumbent_by_seed))
        differences = np.asarray(
            [candidate_by_seed[seed] - incumbent_by_seed[seed] for seed in common_seeds],
            dtype=float,
        )
        if differences.size:
            observed = float(np.mean(differences))
            samples = np.empty(bootstrap_resamples, dtype=float)
            for index in range(bootstrap_resamples):
                samples[index] = float(np.mean(rng.choice(differences, size=differences.size, replace=True)))
            interval = [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]
        else:
            observed = 0.0
            interval = [None, None]
        reference_regression = summaries[candidate.genome_id]["points"] - summaries[incumbent_id]["points"]
        p95_latency = summaries[candidate.genome_id]["p95_decision_ms"]
        illegal = summaries[candidate.genome_id]["illegal_actions"]
        passes = bool(
            interval[0] is not None
            and interval[0] > 0.0
            and reference_regression >= -max_reference_regression
            and illegal == 0
            and (p95_latency is None or p95_latency <= max_p95_latency_ms)
            and len(common_seeds) > 0
        )
        comparisons.append(
            {
                "candidate_id": candidate.genome_id,
                "summary": summaries[candidate.genome_id],
                "paired_seed_count": len(common_seeds),
                "paired_points_improvement": observed,
                "paired_bootstrap_95_ci": interval,
                "reference_regression_vs_incumbent": reference_regression,
                "passes_guardrails": passes,
            }
        )
    primary = next((item for item in comparisons if item["candidate_id"] == candidates[0].genome_id), None)
    return {
        "seed_range": [PROMOTION_SEED_RANGE[0], PROMOTION_SEED_RANGE[1] - 1],
        "games": sum(len(job["records"]) for job in job_results),
        "candidates": comparisons,
        "incumbent_id": incumbent_id,
        "primary_candidate_id": candidates[0].genome_id if candidates else None,
        "primary_passes": bool(primary and primary["passes_guardrails"]),
        "bootstrap": {
            "seed": bootstrap_seed,
            "resamples": bootstrap_resamples,
            "cluster": "market_seed; both seats and references retained within each cluster",
        },
        "guardrails": {
            "max_reference_regression": max_reference_regression,
            "max_p95_decision_latency_ms": max_p95_latency_ms,
            "zero_illegal_actions": True,
        },
    }


def _archive_challenge_report(
    candidates: list[Individual],
    references: list[ReferenceSlot],
    job_results: list[dict[str, Any]],
) -> dict[str, Any]:
    by_candidate: dict[str, dict[str, list[dict[str, Any]]]] = {
        candidate.genome_id: {} for candidate in candidates
    }
    for job in job_results:
        by_candidate[str(job["candidate_id"])].setdefault(str(job["opponent_id"]), []).extend(job["records"])
    matrix = {
        candidate_id: {
            opponent_id: _summarize_records(records)
            for opponent_id, records in opponents.items()
        }
        for candidate_id, opponents in by_candidate.items()
    }
    return {
        "candidates": [candidate.genome_id for candidate in candidates],
        "archive_references": [slot.name for slot in references],
        "games": sum(len(job["records"]) for job in job_results),
        "matchup_matrix": matrix,
        "admission_basis": "common training-seed challenge panel; retain incumbent and distinct profiles",
    }


def main() -> int:
    _configure_environment()
    args = _parse_args()
    (
        population_size,
        generations,
        seeds_per_stage,
        workers,
        reference_count,
        validation_seed_count,
        promotion_seed_count,
    ) = _profile_values(args)
    if population_size < 2 or population_size % 2 or generations < 1 or seeds_per_stage < 1 or workers < 1:
        raise SystemExit("population must be even and all budgets must be positive")
    if not 1 <= reference_count <= 4:
        raise SystemExit("references must be between 1 and 4")

    baseline = Genome.seed_baseline()
    resume_dir = None
    if args.resume is not None:
        resume_dir = args.resume if args.resume.is_dir() else args.resume.parent
        checkpoint_path = resume_dir / "checkpoint.json"
        if not checkpoint_path.exists():
            raise SystemExit(f"resume checkpoint not found: {checkpoint_path}")
        saved_config = json.loads((resume_dir / "config.json").read_text())
        config = saved_config
        output = resume_dir
        checkpoint = json.loads(checkpoint_path.read_text())
        population_size = int(config["population"])
        generations = int(config["generations"])
        seeds_per_stage = int(config["seeds_per_stage"])
        workers = int(config["workers"])
        reference_count = int(config["references"])
        validation_seed_count = int(config["validation_seeds"])
        promotion_seed_count = int(config.get("promotion_seeds", 0))
        if args.workers is not None:
            workers = args.workers
        if args.validation_seeds is not None:
            validation_seed_count = args.validation_seeds
        if args.promotion_seeds is not None:
            promotion_seed_count = args.promotion_seeds
        config = dict(config)
        config["validation_seeds"] = validation_seed_count
        config["promotion_seeds"] = promotion_seed_count
        config["validation_workers"] = workers
        _write_json_atomic(resume_dir / "config.json", config)
        rng = np.random.default_rng()
        rng.bit_generator.state = checkpoint["rng_state"]
        population = [_individual_from_dict(item) for item in checkpoint["population"]]
        archive = [_individual_from_dict(item) for item in checkpoint["archive"]]
        previous_champion = (
            None
            if checkpoint["previous_champion"] is None
            else Genome(*checkpoint["previous_champion"])
        )
        champion_history = [_individual_from_dict(item) for item in checkpoint["champion_history"]]
        start_generation = int(checkpoint["next_generation"])
        initial_specialist = Genome(*config["initial_specialist"])
        print(f"resuming={output} next_generation={start_generation}", flush=True)
    else:
        rng = np.random.default_rng(args.seed)
        initial_specialist = Genome.random(np.random.default_rng(args.seed + 1_000_003))
        population = [Individual("g0000-baseline", baseline, (), {"type": "seed_baseline"})]
        while len(population) < population_size:
            index = len(population)
            population.append(Individual(f"g0000-immigrant-{index:02d}", Genome.random(rng), (), {"type": "initial_random"}))
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = args.output or ROOT / "experiments" / "coevolution" / run_id
        output.mkdir(parents=True, exist_ok=True)
        config = {
            "version": "coevolution-v2",
            "profile": args.profile,
            "population": population_size,
            "generations": generations,
            "seeds_per_stage": seeds_per_stage,
            "workers": workers,
            "references": reference_count,
            "validation_seeds": validation_seed_count,
            "promotion_seeds": promotion_seed_count,
            "seed": args.seed,
            "training_seed_partition": [0, 8000],
            "validation_seed_partition": [8000, 10000],
            "promotion_seed_partition": [10000, 11000],
            "board": "9x9",
            "beam_width": 3,
            "scorer_version": "corrected-followup-v1",
            "patch_order_training": "shuffled",
            "initial_specialist": list(initial_specialist.as_vector()),
            "baseline": list(baseline.as_vector()),
            "source_hashes": {
                "catalog": hashlib.sha256((ROOT / "src" / "patchwork" / "catalog.py").read_bytes()).hexdigest(),
                "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "runtime_scorer": hashlib.sha256((ROOT / "src" / "patchwork" / "agents" / "genetic_agent.py").read_bytes()).hexdigest(),
            },
            "python": sys.version,
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
            "dependencies": _dependency_versions(),
            "git_revision": _git_revision(),
            "scorer_parity": _scorer_parity_check(),
            "job_timeout_seconds": args.job_timeout,
            "promotion_guardrails": {
                "max_reference_regression": 0.05,
                "max_p95_decision_latency_ms": 1000.0,
                "bootstrap_resamples": 10000,
            },
        }
        _write_json_atomic(output / "config.json", config)
        start_generation = 0
        archive: list[Individual] = []
        previous_champion: Genome | None = None
        champion_history: list[Individual] = []

    if start_generation > generations:
        raise SystemExit("checkpoint is beyond the configured generation budget")
    if start_generation >= generations and (output / "final.json").exists() and args.validation_seeds is None and args.promotion_seeds is None:
        print(f"already_complete={output}", flush=True)
        return 0
    output.mkdir(parents=True, exist_ok=True)
    matches_path = output / "matches.jsonl"
    checkpoint_path = output / "checkpoint.json"
    started = perf_counter()
    champion_history = list(champion_history)
    default_rival_count = 6 if population_size >= 48 else (2 if population_size <= 8 else min(4, population_size - 1))
    total_training_games = generations * (
        (population_size * default_rival_count // 2) * seeds_per_stage * 2
        + population_size * reference_count * seeds_per_stage * 2
    )
    print(
        f"run={output} profile={config['profile']} population={population_size} "
        f"generations={generations} training_games={total_training_games} "
        f"validation_games_budget={validation_seed_count} "
        f"promotion_seed_budget={promotion_seed_count} workers={workers}",
        flush=True,
    )

    last_scores: dict[str, dict[str, Any]] = {}
    wall_cap = args.wall_clock_cap
    active_generation = start_generation
    training_complete = True
    try:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            for generation in range(start_generation, generations):
                active_generation = generation
                if wall_cap is not None and perf_counter() - started >= wall_cap:
                    training_complete = False
                    break
                rival_count = 6 if population_size >= 48 else (2 if population_size <= 8 else min(4, population_size - 1))
                peer_pairs = _peer_pairs(len(population), rival_count, rng)
                references = _reference_slots(
                    baseline,
                    previous_champion,
                    archive,
                    initial_specialist,
                    reference_count,
                )
                seeds = tuple(range(generation * seeds_per_stage, (generation + 1) * seeds_per_stage))
                if seeds and seeds[-1] >= 8000:
                    raise RuntimeError("training seed schedule crossed the validation partition")
                jobs = _generation_jobs(population, peer_pairs, references, seeds, generation, stage="training")
                scheduled_games = sum(len(job["seeds"]) * 2 for job in jobs)
                print(
                    f"generation={generation + 1}/{generations} scheduled_games={scheduled_games} "
                    f"peer_pairs={len(peer_pairs)} references={len(references)}",
                    flush=True,
                )
                job_results = _execute_jobs(
                    executor,
                    jobs,
                    workers=workers,
                    stage=f"training/generation-{generation:04d}",
                    started=started,
                    status_path=output / "status.json",
                    run_total_games=total_training_games,
                    completed_before=generation * (scheduled_games),
                    matches_path=matches_path,
                    checkpoint_path=checkpoint_path,
                    wall_clock_cap=wall_cap,
                    job_timeout_seconds=args.job_timeout,
                )
                _append_matches(matches_path, job_results, f"training/generation-{generation:04d}")
                by_candidate, _ = _aggregate_job_results(job_results, [item.genome_id for item in population])
                last_scores = _population_scores(population, by_candidate)
                ranked = sorted(
                    population,
                    key=lambda item: (-float(last_scores[item.genome_id]["breeding_fitness"]), item.genome_id),
                )
                champion = ranked[0]
                champion_history.append(champion)
                archive_challenge = None
                if (generation + 1) % 5 == 0 and archive:
                    challenge_candidates = [champion, *ranked[1:4]]
                    challenge_candidates = list({item.genome_id: item for item in challenge_candidates}.values())
                    challenge_references = [
                        ReferenceSlot(
                            f"archive-{index:02d}",
                            "genetic",
                            item.genome,
                            100 + index,
                        )
                        for index, item in enumerate(archive)
                    ]
                    challenge_seed_start = 7_000 + ((generation + 1) // 5 - 1) * 8
                    challenge_seeds = tuple(range(challenge_seed_start, challenge_seed_start + 8))
                    challenge_jobs = _reference_jobs(
                        challenge_candidates,
                        challenge_references,
                        challenge_seeds,
                        stage=f"archive-g{generation:04d}",
                    )
                    challenge_started = perf_counter()
                    challenge_results = _execute_jobs(
                        executor,
                        challenge_jobs,
                        workers=workers,
                        stage=f"archive/generation-{generation:04d}",
                        started=started,
                        status_path=output / "status.json",
                        run_total_games=len(challenge_jobs) * len(challenge_seeds) * 2,
                        completed_before=0,
                        matches_path=matches_path,
                        checkpoint_path=checkpoint_path,
                        wall_clock_cap=wall_cap,
                        job_timeout_seconds=args.job_timeout,
                    )
                    _append_matches(matches_path, challenge_results, f"archive/generation-{generation:04d}")
                    archive_challenge = _archive_challenge_report(
                        challenge_candidates,
                        challenge_references,
                        challenge_results,
                    )
                    archive_challenge["seed_range"] = [challenge_seeds[0], challenge_seeds[-1]]
                    archive_challenge["elapsed_seconds"] = perf_counter() - challenge_started
                    _write_json_atomic(
                        output / f"archive-challenge-{generation:04d}.json",
                        archive_challenge,
                    )
                archive_candidates = [champion, *ranked[1:3]]
                for item in archive_candidates:
                    if not any(tuple(item.genome.as_vector()) == tuple(old.genome.as_vector()) for old in archive):
                        archive.append(item)
                archive = archive[-12:]
                _write_json_atomic(
                    output / "archive.json",
                    {
                        "generation": generation,
                        "capacity": 12,
                        "archive": [item.as_dict() for item in archive],
                        "last_challenge": archive_challenge,
                    },
                )
                generation_report = {
                    "generation": generation,
                    "market_seed_range": [seeds[0], seeds[-1]] if seeds else [],
                    "peer_pairs": [[population[left].genome_id, population[right].genome_id] for left, right in peer_pairs],
                    "references": [slot.name for slot in references],
                    "population": [item.as_dict() for item in population],
                    "scores": last_scores,
                    "champion": {
                        "genome_id": champion.genome_id,
                        "genome": list(champion.genome.as_vector()),
                        "breeding_fitness": last_scores[champion.genome_id]["breeding_fitness"],
                    },
                    "archive": [item.as_dict() for item in archive],
                    "archive_challenge": archive_challenge,
                    "games": sum(len(job["records"]) for job in job_results),
                }
                generations_dir = output / "generations"
                generations_dir.mkdir(exist_ok=True)
                _write_json_atomic(generations_dir / f"generation-{generation:04d}.json", generation_report)
                previous_champion = champion.genome
                if generation + 1 < generations:
                    probes = _build_diversity_probes(seeds)
                    population = _breed_individuals(population, last_scores, rng, generation, probes)
                _save_checkpoint(
                    output,
                    next_generation=generation + 1,
                    population=population,
                    archive=archive,
                    previous_champion=previous_champion,
                    champion_history=champion_history,
                    rng=rng,
                )
                print(
                    f"generation={generation} champion={champion.genome_id} "
                    f"breeding_fitness={last_scores[champion.genome_id]['breeding_fitness']:.4f}",
                    flush=True,
                )
    except BudgetExhausted as error:
        training_complete = False
        _save_checkpoint(
            output,
            next_generation=active_generation,
            population=population,
            archive=archive,
            previous_champion=previous_champion,
            champion_history=champion_history,
            rng=rng,
        )
        _write_json_atomic(
            output / "status.json",
            {
                "phase": "budget_exhausted",
                "generation": active_generation,
                "elapsed_seconds": perf_counter() - started,
                "error": str(error),
            },
        )
        print(f"budget_exhausted=1 checkpoint={checkpoint_path} reason={error}", flush=True)
        return 2
    except KeyboardInterrupt:
        _save_checkpoint(
            output,
            next_generation=active_generation,
            population=population,
            archive=archive,
            previous_champion=previous_champion,
            champion_history=champion_history,
            rng=rng,
        )
        _write_json_atomic(output / "status.json", {"phase": "interrupted", "elapsed_seconds": perf_counter() - started})
        print(f"interrupted=1 checkpoint={output / 'checkpoint.json'}", flush=True)
        return 130
    except RuntimeError as error:
        _save_checkpoint(
            output,
            next_generation=active_generation,
            population=population,
            archive=archive,
            previous_champion=previous_champion,
            champion_history=champion_history,
            rng=rng,
        )
        _write_json_atomic(
            output / "status.json",
            {
                "phase": "failed",
                "generation": active_generation,
                "elapsed_seconds": perf_counter() - started,
                "error": str(error),
            },
        )
        raise

    if not training_complete or active_generation < generations - 1:
        _save_checkpoint(
            output,
            next_generation=active_generation,
            population=population,
            archive=archive,
            previous_champion=previous_champion,
            champion_history=champion_history,
            rng=rng,
        )
        _write_json_atomic(
            output / "status.json",
            {
                "phase": "budget_exhausted",
                "generation": active_generation,
                "elapsed_seconds": perf_counter() - started,
            },
        )
        print(f"budget_exhausted=1 checkpoint={checkpoint_path}", flush=True)
        return 2

    _write_json_atomic(
        output / "champion.json",
        {
            "scorer_version": config["scorer_version"],
            "genome": None if previous_champion is None else list(previous_champion.as_vector()),
            "source": "last_completed_training_champion",
        },
    )
    candidate_limit = 4 if config["profile"] == "smoke" else 8
    candidates = _candidate_pool(population, archive, champion_history, baseline, candidate_limit)
    validation_seeds = tuple(range(8000, 8000 + validation_seed_count))
    if validation_seeds and validation_seeds[-1] >= 10000:
        raise RuntimeError("validation seed schedule crossed the promotion partition")
    validation_references = _reference_slots(
        baseline,
        previous_champion,
        archive,
        initial_specialist,
        min(4, reference_count),
    )
    validation_jobs = _validation_jobs(candidates, validation_references, validation_seeds)
    validation_started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
        validation_results = _execute_jobs(
            executor,
            validation_jobs,
            workers=workers,
            stage="validation",
            started=started,
            status_path=output / "status.json",
            run_total_games=total_training_games + len(validation_jobs) * validation_seed_count * 2,
            completed_before=total_training_games,
            matches_path=matches_path,
            checkpoint_path=checkpoint_path,
            wall_clock_cap=wall_cap,
            job_timeout_seconds=args.job_timeout,
        )
    _append_matches(matches_path, validation_results, "validation")
    validation, ranking = _validation_report(candidates, validation_results)
    validation.update(
        {
            "market_seed_range": [validation_seeds[0], validation_seeds[-1]] if validation_seeds else [],
            "elapsed_seconds": perf_counter() - validation_started,
            "references": [slot.name for slot in validation_references],
        }
    )
    _write_json_atomic(output / "validation.json", validation)
    finalists_dir = output / "finalists"
    finalists_dir.mkdir(exist_ok=True)
    for index, result in enumerate(ranking[:3], start=1):
        _write_json_atomic(
            finalists_dir / f"finalist-{index:02d}.json",
            {
                "rank": index,
                "candidate_id": result["candidate_id"],
                "source_id": result["source_id"],
                "genome": result["genome"],
                "scorer_version": config["scorer_version"],
                "design": {"beam_width": 3, "live_placement": True, "intrinsic_prior": True, "immediate_followup": True},
                "validation": result,
            },
        )
    promotion = {"status": "not_scheduled", "games": 0}
    if promotion_seed_count:
        if promotion_seed_count > PROMOTION_SEED_RANGE[1] - PROMOTION_SEED_RANGE[0]:
            raise RuntimeError("promotion seed schedule crossed the configured promotion partition")
        candidate_by_id = {candidate.genome_id: candidate for candidate in candidates}
        finalist_candidates = [candidate_by_id[result["candidate_id"]] for result in ranking[:3]]
        incumbent_genome = previous_champion or baseline
        incumbent_id = "incumbent"
        if not any(tuple(candidate.genome.as_vector()) == tuple(incumbent_genome.as_vector()) for candidate in finalist_candidates):
            finalist_candidates.append(Individual(incumbent_id, incumbent_genome, ("incumbent-source",), {"type": "incumbent"}))
        elif any(candidate.genome.as_vector() == incumbent_genome.as_vector() for candidate in finalist_candidates):
            incumbent_id = next(candidate.genome_id for candidate in finalist_candidates if candidate.genome.as_vector() == incumbent_genome.as_vector())
        promotion_seeds = tuple(range(PROMOTION_SEED_RANGE[0], PROMOTION_SEED_RANGE[0] + promotion_seed_count))
        promotion_references = _reference_slots(
            baseline,
            previous_champion,
            archive,
            initial_specialist,
            min(4, reference_count),
        )
        promotion_jobs = _promotion_jobs(finalist_candidates, promotion_references, promotion_seeds)
        promotion_game_count = sum(len(job["seeds"]) * 2 for job in promotion_jobs)
        promotion_started = perf_counter()
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as executor:
            promotion_results = _execute_jobs(
                executor,
                promotion_jobs,
                workers=workers,
                stage="promotion",
                started=started,
                status_path=output / "status.json",
                run_total_games=promotion_game_count,
                completed_before=0,
                matches_path=matches_path,
                checkpoint_path=checkpoint_path,
                wall_clock_cap=wall_cap,
                job_timeout_seconds=args.job_timeout,
            )
        _append_matches(matches_path, promotion_results, "promotion")
        guardrails = config["promotion_guardrails"]
        promotion = _promotion_report(
            finalist_candidates,
            incumbent_id,
            promotion_results,
            bootstrap_seed=args.seed + 70_001,
            bootstrap_resamples=int(guardrails["bootstrap_resamples"]),
            max_reference_regression=float(guardrails["max_reference_regression"]),
            max_p95_latency_ms=float(guardrails["max_p95_decision_latency_ms"]),
        )
        promotion["elapsed_seconds"] = perf_counter() - promotion_started
        _write_json_atomic(output / "promotion.json", promotion)
    final = {
        "config": config,
        "training_completed_generations": min(generations, int(json.loads((output / "checkpoint.json").read_text())["next_generation"])),
        "elapsed_seconds": perf_counter() - started,
        "best_candidate": ranking[0] if ranking else None,
        "finalists": ranking[:3],
        "validation_path": str(output / "validation.json"),
        "promotion_path": str(output / "promotion.json") if promotion_seed_count else None,
        "promotion": promotion,
    }
    _write_json_atomic(output / "final.json", final)
    _write_json_atomic(
        output / "status.json",
        {
            "phase": "completed",
            "percent": 100.0,
            "elapsed_seconds": final["elapsed_seconds"],
            "training_generations": final["training_completed_generations"],
            "validation_games": validation["games"],
            "promotion_games": promotion.get("games", 0),
        },
    )
    print(
        f"complete=100.00% best_candidate={ranking[0]['candidate_id'] if ranking else 'none'} "
        f"validation_points={ranking[0]['primary_points'] if ranking else 'none'} "
        f"promotion_primary_pass={promotion.get('primary_passes', 'not_scheduled')} output={output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
