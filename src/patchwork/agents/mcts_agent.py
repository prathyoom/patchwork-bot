"""A bounded, heuristic-guided Monte Carlo Tree Search agent for Patchwork."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ..actions import PlaceSpecialPatchAction, decode_action
from ..game import PatchworkGame
from .genetic_agent import GeneticAgent, _empty_components, _quick_score
from .state_value import StateValueConfig, evaluate_state


@dataclass(frozen=True)
class MCTSConfig:
    simulations: int = 24
    exploration: float = 1.15
    beam_width: int = 3
    rollout_depth: int = 5
    max_move_seconds: float = 2.0
    seed: int = 0
    rollout_policy: str = "quick"
    value_model: str = "legacy"

    def __post_init__(self) -> None:
        numeric = (
            self.simulations,
            self.exploration,
            self.beam_width,
            self.rollout_depth,
            self.max_move_seconds,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("MCTS configuration values must be finite")
        if self.simulations <= 0 or self.beam_width <= 0:
            raise ValueError("simulations and beam_width must be positive")
        if self.exploration < 0 or self.rollout_depth < 0:
            raise ValueError("exploration and rollout_depth must be non-negative")
        if self.max_move_seconds <= 0:
            raise ValueError("max_move_seconds must be positive")
        if self.rollout_policy not in {"quick", "full", "legacy_first"}:
            raise ValueError("rollout_policy must be quick, full, or legacy_first")
        if self.value_model not in {"legacy", "state_value"}:
            raise ValueError("value_model must be legacy or state_value")


# Frozen development winner used by the playable game integration. The
# promotion screen was interrupted after its partial evidence was preserved;
# this is the candidate selected before that holdout opened.
MCTS_ELITE_CONFIG = MCTSConfig(
    simulations=96,
    exploration=1.15,
    beam_width=3,
    rollout_depth=5,
    max_move_seconds=0.90,
    rollout_policy="quick",
)


@dataclass
class _Node:
    game: PatchworkGame
    parent: "_Node | None" = None
    action: int | None = None
    children: list["_Node"] = field(default_factory=list)
    unexpanded: list[int] | None = None
    visits: int = 0
    value_sum: float = 0.0

    @property
    def mean_value(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class MCTSAgent:
    """Adversarial MCTS with champion-guided pruning and shallow rollouts.

    Values are stored from the root player's perspective. Selection reverses
    exploitation only when the opponent is actually active, which matters
    because Patchwork players can take consecutive turns.
    """

    def __init__(
        self,
        config: MCTSConfig | None = None,
        *,
        value_config: StateValueConfig | None = None,
    ):
        self.config = config or MCTSConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.guide = GeneticAgent(beam_width=self.config.beam_width)
        self.value_config = value_config or StateValueConfig()
        self.last_explanation: dict[str, object] | None = None

    def _actions(self, game: PatchworkGame) -> list[int]:
        legal = game.legal_actions()
        state = game._require_state()
        if state.phase.value == "special_placement":
            return self._rank_special_actions(game, legal)
        return self.guide._shortlist(game, state.active_player, legal)

    def _ordered_actions(self, game: PatchworkGame) -> list[int]:
        actions = self._actions(game)
        state = game._require_state()
        if state.phase.value == "special_placement":
            return actions
        actor = state.active_player
        return sorted(actions, key=lambda action: (-_quick_score(game, action, actor, self.guide.genome), action))

    @staticmethod
    def _rank_special_actions(game: PatchworkGame, legal: list[int]) -> list[int]:
        """Prefer special placements that avoid isolated holes and fragmentation."""

        state = game._require_state()
        board = state.players[state.active_player].board
        ranked: list[tuple[tuple[int, int, float, int], int]] = []
        for action in legal:
            decoded = decode_action(action)
            if not isinstance(decoded, PlaceSpecialPatchAction):
                continue
            x, y = decoded.x, decoded.y
            neighbours = sum(
                0 <= nx < 9 and 0 <= ny < 9 and bool(board[ny, nx])
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            )
            edge_contacts = int(x in (0, 8)) + int(y in (0, 8))
            centre_distance = abs(x - 4) + abs(y - 4)
            ranked.append(((neighbours, edge_contacts, -centre_distance, -action), action))
        ranked.sort(reverse=True)
        return [action for _, action in ranked]

    def _rank_special_actions_by_value(
        self,
        game: PatchworkGame,
        legal: list[int],
        root_player: int,
        deadline: float,
    ) -> tuple[int, bool]:
        """Choose a special placement by successor value within the deadline."""

        best_action: int | None = None
        best_value = -math.inf
        evaluated = 0
        for action in legal:
            if perf_counter() >= deadline:
                break
            child = self._apply(game, action)
            value = evaluate_state(child, root_player, self.value_config).bounded_value
            evaluated += 1
            if value > best_value or (value == best_value and (best_action is None or action < best_action)):
                best_action, best_value = action, value
        if best_action is None:
            return self._rank_special_actions(game, legal)[0], False
        return best_action, evaluated == len(legal)

    @staticmethod
    def _apply(game: PatchworkGame, action: int) -> PatchworkGame:
        child = game.clone()
        child.step(action)
        return child

    def _leaf_value(self, game: PatchworkGame, root_player: int) -> float:
        if self.config.value_model == "state_value":
            return evaluate_state(game, root_player, self.value_config).bounded_value
        state = game._require_state()
        scores = game.scores()
        difference = float(scores[root_player] - scores[1 - root_player])
        if state.terminated:
            if difference:
                winner = root_player if difference > 0 else 1 - root_player
            else:
                winner = state.finish_order[0] if state.finish_order else None
            if winner is None:
                return 0.0
            margin = min(abs(difference), 40.0) / 400.0
            return (1.0 + margin) if winner == root_player else -(1.0 + margin)
        me = state.players[root_player]
        other = state.players[1 - root_player]
        income_spaces = (5, 11, 17, 23, 29, 35, 41, 47, 53)
        me_income = me.income * sum(space > me.time for space in income_spaces)
        other_income = other.income * sum(space > other.time for space in income_spaces)
        _, me_small, me_singletons = _empty_components(me.board)
        _, other_small, other_singletons = _empty_components(other.board)
        geometry = (other_small + other_singletons) - (me_small + me_singletons)
        estimate = difference + 0.55 * (me_income - other_income) + 0.5 * geometry - 0.08 * (me.time - other.time)
        return float(np.tanh(estimate / 18.0))

    def _rollout_action(self, game: PatchworkGame, actions: list[int]) -> int:
        if len(actions) == 1:
            return actions[0]
        if self.config.rollout_policy == "legacy_first":
            return actions[0] if self.rng.random() < 0.72 else int(self.rng.choice(actions))
        if self.config.rollout_policy == "full":
            return self.guide.select_action(game) if self.rng.random() < 0.72 else int(self.rng.choice(actions))
        if self.rng.random() >= 0.72:
            return int(self.rng.choice(actions))
        if game._require_state().phase.value == "special_placement":
            return actions[0]
        actor = game._require_state().active_player
        return max(actions, key=lambda action: (_quick_score(game, action, actor, self.guide.genome), -action))

    def _rollout(self, game: PatchworkGame, root_player: int, deadline: float) -> float:
        trial = game.clone()
        for _ in range(self.config.rollout_depth):
            if trial._require_state().terminated or perf_counter() >= deadline:
                break
            actions = self._actions(trial)
            if not actions:
                break
            action = self._rollout_action(trial, actions)
            trial.step(action)
        return self._leaf_value(trial, root_player)

    def _select_child(self, node: _Node, root_player: int) -> _Node:
        active = node.game._require_state().active_player
        perspective = 1.0 if active == root_player else -1.0
        log_parent = math.log(max(1, node.visits))

        def score(child: _Node) -> tuple[float, int]:
            bonus = self.config.exploration * math.sqrt(log_parent / max(1, child.visits))
            return perspective * child.mean_value + bonus, -(child.action or 0)

        return max(node.children, key=score)

    def select_action(self, game: PatchworkGame) -> int:
        started = perf_counter()
        deadline = started + self.config.max_move_seconds
        state = game._require_state()
        legal = game.legal_actions()
        if not legal:
            raise RuntimeError("cannot select an action from an empty legal set")
        if state.phase.value == "special_placement":
            if self.config.value_model == "state_value":
                selected, complete = self._rank_special_actions_by_value(
                    game, legal, state.active_player, deadline
                )
            else:
                selected, complete = self._rank_special_actions(game, legal)[0], True
            elapsed = perf_counter() - started
            self.last_explanation = {
                "phase": "special_placement",
                "simulations": 0,
                "root_actions": len(legal),
                "selected": selected,
                "visits": {},
                "value_model": self.config.value_model,
                "special_value_complete": complete,
                "elapsed_ms": elapsed * 1000.0,
                "deadline_hit": elapsed >= self.config.max_move_seconds,
                "overrun_ms": max(0.0, elapsed - self.config.max_move_seconds) * 1000.0,
            }
            return selected

        root_player = state.active_player
        root = _Node(game.clone())
        root.unexpanded = self._ordered_actions(root.game)
        completed = 0

        for _ in range(self.config.simulations):
            if perf_counter() >= deadline:
                break
            node = root
            path = [node]
            while not node.game._require_state().terminated:
                if node.unexpanded is None:
                    node.unexpanded = self._ordered_actions(node.game)
                if node.unexpanded:
                    action = node.unexpanded.pop(0)
                    node = _Node(self._apply(node.game, action), parent=node, action=action)
                    node.parent.children.append(node)
                    path.append(node)
                    break
                if not node.children:
                    break
                node = self._select_child(node, root_player)
                path.append(node)

            value = self._rollout(node.game, root_player, deadline)
            for visited in path:
                visited.visits += 1
                visited.value_sum += value
            completed += 1

        if not root.children:
            selected = self.guide.select_action(game)
        else:
            selected_node = max(root.children, key=lambda child: (child.mean_value, child.visits, -(child.action or 0)))
            selected = int(selected_node.action)
        self.last_explanation = {
            "phase": "normal",
            "simulations": completed,
            "root_actions": len(root.children),
            "selected": selected,
            "visits": {str(child.action): child.visits for child in root.children},
            "legal_actions": len(legal),
            "elapsed_ms": (elapsed := perf_counter() - started) * 1000.0,
            "deadline_hit": elapsed >= self.config.max_move_seconds,
            "overrun_ms": max(0.0, elapsed - self.config.max_move_seconds) * 1000.0,
        }
        return selected


__all__ = ["MCTSAgent", "MCTSConfig", "MCTS_ELITE_CONFIG"]
