"""Explainable, deterministic state-value estimates for Patchwork MCTS."""

from __future__ import annotations

import math
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from ..game import PatchworkGame
from ..rules import (
    BOARD_SIZE,
    INCOME_SPACES,
    SPECIAL_PATCH_SPACES,
    TIME_TRACK_END,
    market_choices,
    score,
)
from ._value_geometry import (
    board_mask,
    empty_components,
    fit_statistics,
    popcount,
    seven_by_seven_statistics,
)

VALUE_MODEL_VERSION = "state-value-v1"

# Features are deliberately conservative: residuals should represent future
# opportunity, while buttons, empty cells, and earned bonus remain exact.
FEATURE_NAMES = (
    "remaining_time",
    "income_markers",
    "component_penalty",
    "singletons",
    "largest_empty",
    "coverable_empty",
    "uncovered_empty",
    "fit_placements",
    "fit_patch_count",
    "affordable_fit_count",
    "market_next3_fit",
    "button_reserve",
    "time_gap",
    "active_turn",
    "pending_special",
    "special_access",
    "best_7x7_missing",
    "best_7x7_coverable",
    "bonus_race",
)


@dataclass(frozen=True)
class StateValueConfig:
    """Versioned hand-weighted residual model.

    ``weights`` may be supplied by a later fitted artifact, but the feature
    schema and exact baseline remain fixed by this module version.
    """

    version: str = VALUE_MODEL_VERSION
    temperature: float = 18.0
    residual_scale: float = 1.0
    weights: tuple[float, ...] = (
        0.04,  # remaining time
        0.55,  # future income marker count
        -0.40,  # fragmented empty regions
        -0.55,  # singleton holes
        0.01,  # largest empty region is a small flexibility signal
        0.035,  # coverable cells
        -0.035,  # provably uncovered cells
        0.012,  # placement count, saturated by normalization
        0.18,  # number of patches that fit
        0.20,  # affordable fitting patches
        0.10,  # immediate market access
        0.02,  # extra button reserve
        0.015,  # relative time/tempo
        0.15,  # active-player advantage
        0.40,  # pending leather patches
        0.08,  # unclaimed special access
        -0.10,  # missing cells in best window
        0.08,  # coverable cells in best window
        0.35,  # bonus race advantage
    )

    def __post_init__(self) -> None:
        if self.version != VALUE_MODEL_VERSION:
            raise ValueError(f"unsupported value model version: {self.version}")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(self.residual_scale):
            raise ValueError("residual_scale must be finite")
        if len(self.weights) != len(FEATURE_NAMES):
            raise ValueError(f"expected {len(FEATURE_NAMES)} value weights")
        if not all(math.isfinite(float(weight)) for weight in self.weights):
            raise ValueError("value weights must be finite")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> "StateValueConfig":
        """Load a checked, JSON-compatible model artifact."""

        if payload.get("schema", 1) != 1:
            raise ValueError("unsupported value artifact schema")
        feature_names = payload.get("feature_names")
        if feature_names is not None:
            if not isinstance(feature_names, (list, tuple)) or tuple(feature_names) != FEATURE_NAMES:
                raise ValueError("value artifact feature_names do not match this evaluator")
        weights = payload.get("weights")
        if not isinstance(weights, (list, tuple)):
            raise ValueError("value artifact must contain a weights array")
        return cls(
            version=str(payload.get("version", VALUE_MODEL_VERSION)),
            temperature=float(payload.get("temperature", 18.0)),
            residual_scale=float(payload.get("residual_scale", 1.0)),
            weights=tuple(float(value) for value in weights),
        )


def load_state_value_config(path: str | Path) -> StateValueConfig:
    """Read a versioned state-value artifact from JSON."""

    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError("value artifact must be a JSON object")
    return StateValueConfig.from_mapping(payload)


@dataclass(frozen=True)
class ValueEstimate:
    predicted_margin: float
    bounded_value: float
    baselines: tuple[float, float]
    residuals: tuple[float, float]
    contributions: Mapping[str, float] | None = None
    model_version: str = VALUE_MODEL_VERSION


def exact_baseline(game: PatchworkGame, player: int) -> float:
    """Return the score already secured plus existing future income."""

    state = game._require_state()
    participant = state.players[player]
    remaining_income = sum(marker > participant.time for marker in INCOME_SPACES)
    return float(
        score(state, player) + participant.income * remaining_income
    )


def _patch_features(game: PatchworkGame, player: int, occupied: int) -> dict[str, float]:
    state = game._require_state()
    participant = state.players[player]
    remaining_ids = tuple(state.market)
    next3 = set(market_choices(state))
    fit_placements = 0
    fit_patch_count = 0
    affordable_fit_count = 0
    coverable = 0
    next3_fit = 0
    for patch_id in remaining_ids:
        patch = game.patches[patch_id]
        placements, union = fit_statistics(occupied, patch.shape)
        if placements:
            fit_patch_count += 1
            fit_placements += min(placements, 24)
            coverable |= union
            if participant.buttons >= patch.cost:
                affordable_fit_count += 1
            if patch_id in next3:
                next3_fit += 1
    empty = ((1 << (BOARD_SIZE * BOARD_SIZE)) - 1) ^ occupied
    return {
        "coverable_empty": float(popcount(coverable & empty)),
        "uncovered_empty": float(popcount(empty & ~coverable)),
        "fit_placements": float(min(fit_placements, 96) / 24.0),
        "fit_patch_count": float(fit_patch_count),
        "affordable_fit_count": float(affordable_fit_count),
        "market_next3_fit": float(next3_fit),
    }


def _player_features(game: PatchworkGame, player: int) -> dict[str, float]:
    state = game._require_state()
    participant = state.players[player]
    opponent = state.players[1 - player]
    occupied = board_mask(participant.board)
    components, small_penalty, singletons, largest = empty_components(occupied)
    empty_cells = BOARD_SIZE * BOARD_SIZE - int(participant.board.sum())
    patch_features = _patch_features(game, player, occupied)
    best_missing, _full_windows = seven_by_seven_statistics(occupied)
    # A window's missing cells are coverable only if the market can cover them;
    # this optimistic proxy is deliberately reported separately from coverage.
    best_coverable = min(best_missing, int(patch_features["coverable_empty"]))
    remaining_markers = sum(marker > participant.time for marker in INCOME_SPACES)
    special_access = sum(
        bool(remaining and marker > participant.time)
        for remaining, marker in zip(state.special_remaining, SPECIAL_PATCH_SPACES)
    )
    bonus_race = 0.0
    if state.bonus_owner is None:
        own_missing = best_missing
        other_missing = seven_by_seven_statistics(board_mask(opponent.board))[0]
        bonus_race = float(other_missing - own_missing)
    return {
        "remaining_time": float(max(0, TIME_TRACK_END - participant.time) / TIME_TRACK_END),
        "income_markers": float(remaining_markers),
        "component_penalty": float(components + small_penalty * 0.5),
        "singletons": float(singletons),
        "largest_empty": float(largest / max(1, empty_cells)),
        **patch_features,
        "button_reserve": float(participant.buttons / 10.0),
        "time_gap": float((opponent.time - participant.time) / TIME_TRACK_END),
        "active_turn": 1.0 if state.active_player == player else 0.0,
        "pending_special": float(state.pending_special if state.active_player == player else 0),
        "special_access": float(special_access),
        "best_7x7_missing": float(best_missing),
        "best_7x7_coverable": float(best_coverable),
        "bonus_race": bonus_race,
    }


def feature_vector(game: PatchworkGame, player: int) -> tuple[float, ...]:
    if player not in (0, 1):
        raise ValueError("player must be 0 or 1")
    features = _player_features(game, player)
    return tuple(float(features[name]) for name in FEATURE_NAMES)


def evaluate_state(
    game: PatchworkGame,
    perspective: int,
    config: StateValueConfig | None = None,
    *,
    explain: bool = False,
) -> ValueEstimate:
    """Estimate final score advantage from ``perspective``."""

    if perspective not in (0, 1):
        raise ValueError("perspective must be 0 or 1")
    config = config or StateValueConfig()
    state = game._require_state()
    baselines = (exact_baseline(game, 0), exact_baseline(game, 1))
    if state.terminated:
        margin = baselines[perspective] - baselines[1 - perspective]
        if margin:
            bounded = 1.0 if margin > 0 else -1.0
        elif not state.finish_order:
            bounded = 0.0
        else:
            bounded = 1.0 if state.finish_order[0] == perspective else -1.0
        return ValueEstimate(margin, bounded, baselines, (0.0, 0.0), {}, config.version)
    vectors = (feature_vector(game, 0), feature_vector(game, 1))
    residuals = tuple(
        float(config.residual_scale * np.dot(np.asarray(config.weights), vector))
        for vector in vectors
    )
    margin = (baselines[perspective] + residuals[perspective]) - (
        baselines[1 - perspective] + residuals[1 - perspective]
    )
    bounded = float(np.tanh(margin / config.temperature))
    contributions: dict[str, float] = {}
    if explain:
        contributions = {
            name: float(config.weights[index] * (vectors[perspective][index] - vectors[1 - perspective][index]))
            for index, name in enumerate(FEATURE_NAMES)
        }
    return ValueEstimate(
        float(margin), bounded, baselines, residuals, contributions, config.version
    )


__all__ = [
    "FEATURE_NAMES",
    "VALUE_MODEL_VERSION",
    "StateValueConfig",
    "ValueEstimate",
    "evaluate_state",
    "exact_baseline",
    "feature_vector",
    "load_state_value_config",
]
