"""A state-aware Patchwork agent driven by evolved heuristic weights.

The training runner owns the genetic algorithm, while this module owns the
runtime policy used by the browser game.  The engine remains authoritative for
legality and transitions; the agent only scores complete legal actions and
short, simulated continuations.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..actions import ADVANCE_ACTION, BuyPatchAction, decode_action
from ..game import PatchworkGame
from ..rules import BOARD_SIZE, INCOME_SPACES, fits, market_choices, orient, place
from ._genetic_geometry import (
    intrinsic_difficulty as _cached_intrinsic_difficulty,
    oriented_shape,
    place_proven_legal,
    unique_oriented_shapes,
)


MAIN_BOUNDS = (0.0, 4.0)
INTRINSIC_BOUNDS = (0.0, 0.1)
FOLLOWUP_BOUNDS = (0.0, 1.0)


@dataclass(frozen=True)
class Genome:
    """The eight evolved weights used by :class:`GeneticAgent`."""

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


# Latest recorded coevolution champion in this checkout.  Keeping a checked-in
# fallback means the installed package remains playable if experiment outputs
# are omitted from a deployment artifact.
DEFAULT_GENOME = Genome(
    0.652589694768226,
    0.5651075828317588,
    1.0687731238945277,
    1.2730509202951397,
    0.035369379238869736,
    0.9657633218393387,
    1.4332084907656237,
    0.7371860861465018,
)
DEFAULT_GENOME_PATH = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "coevolution"
    / "smoke-20260917"
    / "champion.json"
)


def _genome_from_payload(payload: Any, source: str) -> Genome:
    if isinstance(payload, dict):
        values = payload.get("genome") or payload.get("best_genome")
        if values is None and isinstance(payload.get("best_candidate"), dict):
            values = payload["best_candidate"].get("genome")
    else:
        values = payload
    if not isinstance(values, list) or len(values) != 8:
        raise ValueError(f"{source} must contain a genome list of eight values")
    try:
        genome = Genome(*(float(value) for value in values)).clipped()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} contains non-numeric genome values") from exc
    if not all(math.isfinite(value) for value in genome.as_vector()):
        raise ValueError(f"{source} contains non-finite genome values")
    return genome


def load_genome(path: str | Path | None = None) -> Genome:
    """Load the configured champion genome, falling back to the bundled one.

    ``PATCHWORK_GENETIC_GENOME`` or an explicit ``path`` can point to a JSON
    result such as ``champion.json`` or ``final.json``.  Missing or malformed
    implicit experiment output does not make the game unavailable; an
    explicitly supplied path still fails loudly so configuration mistakes are
    visible.
    """

    explicit = path is not None
    configured = Path(path) if path is not None else None
    if configured is None:
        environment_path = os.environ.get("PATCHWORK_GENETIC_GENOME")
        configured = Path(environment_path) if environment_path else DEFAULT_GENOME_PATH

    try:
        payload = json.loads(configured.read_text())
        return _genome_from_payload(payload, str(configured))
    except (OSError, json.JSONDecodeError, ValueError):
        if explicit:
            raise
        return DEFAULT_GENOME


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

    def __init__(self, genome: Genome | Sequence[float] | None = None, *, beam_width: int = 3):
        if genome is None:
            genome = load_genome()
        if not isinstance(genome, Genome):
            genome = _genome_from_payload(list(genome), "genome")
        self.genome = genome.clipped()
        self.beam_width = beam_width
        self.last_explanation: dict[str, Any] | None = None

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
        shortlist = (
            self._shortlist(game, actor)
            if "_shortlist" in self.__dict__
            else self._shortlist(game, actor, legal)
        )

        scored: list[tuple[float, int, dict[str, Any]]] = []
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


__all__ = ["DEFAULT_GENOME", "DEFAULT_GENOME_PATH", "GeneticAgent", "Genome", "load_genome"]
