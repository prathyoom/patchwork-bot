"""Policy/value-guided search with actor-aware backup and legal widening."""

from __future__ import annotations

import math
from time import perf_counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from patchwork.game import PatchworkGame

from .config import SearchConfig
from .encoding import EncodedState, encode_game
from .fast_geometry import legal_actions


Evaluator = Callable[[EncodedState], tuple[np.ndarray, float]]


@dataclass
class _Node:
    game: PatchworkGame
    actor: int
    signature: tuple[object, ...]
    legal: list[int]
    priors: np.ndarray
    prior_by_action: dict[int, float] = field(default_factory=dict)
    evaluated: bool = False
    value: float = 0.0
    visits: int = 0
    value_sum: float = 0.0
    ranked_actions: list[int] = field(default_factory=list)
    expanded: set[int] = field(default_factory=set)
    children: list["_Edge"] = field(default_factory=list)


@dataclass
class _Edge:
    child: _Node
    action_priors: dict[int, float]
    prior: float
    visits: int = 0
    value_sum: float = 0.0  # Always from the parent actor's perspective.


@dataclass(frozen=True)
class PUCTResult:
    selected_action: int
    visit_counts: dict[int, int]
    root_value: float
    completed_simulations: int
    legal_action_count: int
    merged_equivalent_actions: int

    def policy(self, temperature: float = 1.0) -> dict[int, float]:
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if temperature == 0:
            return {self.selected_action: 1.0}
        weights = {
            action: float(count) ** (1.0 / temperature)
            for action, count in self.visit_counts.items()
            if count > 0
        }
        total = sum(weights.values())
        if total <= 0:
            return {self.selected_action: 1.0}
        return {action: value / total for action, value in weights.items()}


def _signature(game: PatchworkGame) -> tuple[object, ...]:
    state = game._require_state()
    players = tuple(
        (
            player.board.tobytes(),
            player.buttons,
            player.income,
            player.time,
        )
        for player in state.players
    )
    return (
        players,
        tuple(state.market),
        state.neutral_index,
        state.active_player,
        state.last_mover,
        state.phase.value,
        tuple(state.special_remaining),
        state.pending_special,
        state.bonus_owner,
        state.turn_count,
        tuple(state.finish_order),
    )


def _terminal_value(game: PatchworkGame, actor: int) -> float:
    first, second = game.scores()
    if first == second:
        order = game._require_state().finish_order
        winner = order[0] if order else None
    else:
        winner = 0 if first > second else 1
    if winner is None:
        return 0.0
    return 1.0 if winner == actor else -1.0


class PUCTSearch:
    """A cached, progressive-widening search over every legal policy action.

    Each node's network prior covers the complete legal set. Expansion order
    follows those priors, and the schedule `1 + floor(k * visits**alpha)` grows
    without a permanent action cap. Symmetric actions with exactly identical
    successor states share one child; root visit mass is mapped back to their
    original IDs in proportion to their legal priors.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        config: SearchConfig | None = None,
        *,
        seed: int = 0,
    ):
        self.evaluator = evaluator
        self.config = config or SearchConfig()
        self.config.validate()
        self.rng = np.random.default_rng(seed)

    def _new_node(self, game: PatchworkGame) -> _Node:
        legal = legal_actions(game)
        node = _Node(
            game=game,
            actor=game._require_state().active_player,
            signature=_signature(game),
            legal=legal,
            priors=np.zeros(len(legal), dtype=np.float64),
        )
        node.ranked_actions = list(legal)
        return node

    def _evaluate(self, node: _Node) -> None:
        if node.evaluated or node.game._require_state().terminated:
            node.evaluated = True
            return
        state = encode_game(node.game, actions=node.legal)
        prior, value = self.evaluator(state)
        prior = np.asarray(prior, dtype=np.float64)
        if prior.shape != (2026,) or not np.isfinite(prior).all():
            raise ValueError("evaluator prior must be a finite 2,026-action vector")
        legal_mask = state.action_mask
        if np.any(prior[~legal_mask] != 0.0) or np.any(prior[legal_mask] < 0.0):
            raise ValueError("evaluator prior assigns mass outside the legal set")
        mass = float(prior[legal_mask].sum())
        if mass <= 0.0 or not math.isfinite(float(value)):
            raise ValueError("evaluator returned an empty prior or non-finite value")
        prior = prior / mass
        node.priors = prior[np.asarray(node.legal, dtype=np.int64)]
        node.prior_by_action = {
            action: float(probability)
            for action, probability in zip(node.legal, node.priors.tolist())
        }
        node.ranked_actions = [
            action
            for _, action in sorted(
                zip(node.priors.tolist(), node.legal), key=lambda item: (-item[0], item[1])
            )
        ]
        node.value = float(np.clip(value, -1.0, 1.0))
        node.evaluated = True

    def _apply(self, node: _Node, action: int) -> PatchworkGame:
        child_game = node.game.clone()
        child_game.step_known_legal(action)
        return child_game

    def _widening_limit(self, node: _Node) -> int:
        if not node.legal:
            return 0
        scheduled = 1 + int(
            self.config.widening_scale
            * max(1, node.visits) ** self.config.widening_exponent
        )
        return min(len(node.legal), scheduled)

    def _expand_one(
        self,
        node: _Node,
        transpositions: dict[tuple[object, ...], _Node],
    ) -> _Edge | None:
        for action in node.ranked_actions:
            if action in node.expanded:
                continue
            node.expanded.add(action)
            child_game = self._apply(node, action)
            signature = _signature(child_game)
            child = transpositions.get(signature)
            if child is None:
                child = self._new_node(child_game)
                transpositions[signature] = child
            action_prior = node.prior_by_action[action]
            for edge in node.children:
                if edge.child.signature == signature:
                    edge.action_priors[action] = action_prior
                    edge.prior += action_prior
                    return edge
            edge = _Edge(child=child, action_priors={action: action_prior}, prior=action_prior)
            node.children.append(edge)
            return edge
        return None

    def _select(self, node: _Node) -> _Edge:
        root = math.sqrt(max(1, node.visits))

        def score(edge: _Edge) -> tuple[float, float, int]:
            q = edge.value_sum / edge.visits if edge.visits else 0.0
            u = self.config.c_puct * edge.prior * root / (1 + edge.visits)
            first_action = min(edge.action_priors)
            return q + u, edge.prior, -first_action

        return max(node.children, key=score)

    def _add_root_noise(self, root: _Node) -> None:
        if not root.legal or self.config.dirichlet_fraction <= 0:
            return
        noise = self.rng.dirichlet(
            np.full(len(root.legal), self.config.dirichlet_alpha, dtype=np.float64)
        )
        fraction = self.config.dirichlet_fraction
        root.priors = (1.0 - fraction) * root.priors + fraction * noise
        root.prior_by_action = {
            action: float(probability)
            for action, probability in zip(root.legal, root.priors.tolist())
        }
        root.ranked_actions = [
            action
            for _, action in sorted(
                zip(root.priors.tolist(), root.legal), key=lambda item: (-item[0], item[1])
            )
        ]

    @staticmethod
    def _distribute_root_visits(root: _Node) -> dict[int, int]:
        counts: dict[int, int] = {}
        for edge in root.children:
            if edge.visits <= 0:
                continue
            total_prior = sum(edge.action_priors.values())
            if total_prior <= 0:
                ordered = sorted(edge.action_priors)
                for offset in range(edge.visits):
                    action = ordered[offset % len(ordered)]
                    counts[action] = counts.get(action, 0) + 1
                continue
            exact = {
                action: edge.visits * prior / total_prior
                for action, prior in edge.action_priors.items()
            }
            allocated = {action: int(value) for action, value in exact.items()}
            remainder = edge.visits - sum(allocated.values())
            order = sorted(
                exact,
                key=lambda action: (-(exact[action] - allocated[action]), action),
            )
            for action in order[:remainder]:
                allocated[action] += 1
            for action, count in allocated.items():
                if count:
                    counts[action] = count
        return counts

    def search(self, game: PatchworkGame, *, root_noise: bool = False) -> PUCTResult:
        started = perf_counter()
        if game._require_state().terminated:
            raise RuntimeError("cannot search a terminal state")
        root_game = game.clone()
        root = self._new_node(root_game)
        if not root.legal:
            raise RuntimeError("cannot search a position without legal actions")
        transpositions = {root.signature: root}
        self._evaluate(root)
        if root_noise:
            self._add_root_noise(root)
        completed = 0

        deadline = (
            started + self.config.max_move_seconds
            if self.config.max_move_seconds is not None
            else None
        )
        for _ in range(self.config.simulations):
            if deadline is not None and perf_counter() >= deadline:
                break
            node = root
            nodes = [root]
            edges: list[_Edge] = []
            while not node.game._require_state().terminated:
                if deadline is not None and perf_counter() >= deadline:
                    break
                if not node.evaluated:
                    self._evaluate(node)
                    break
                limit = self._widening_limit(node)
                if len(node.children) < limit:
                    edge = self._expand_one(node, transpositions)
                    if edge is not None:
                        edges.append(edge)
                        node = edge.child
                        nodes.append(node)
                        if not node.evaluated:
                            self._evaluate(node)
                            break
                        continue
                if not node.children:
                    break
                edge = self._select(node)
                edges.append(edge)
                node = edge.child
                nodes.append(node)
            value = (
                _terminal_value(node.game, node.actor)
                if node.game._require_state().terminated
                else node.value
            )
            node.visits += 1
            node.value_sum += value
            for index in range(len(edges) - 1, -1, -1):
                parent, child, edge = nodes[index], nodes[index + 1], edges[index]
                parent_value = value if parent.actor == child.actor else -value
                edge.visits += 1
                edge.value_sum += parent_value
                parent.visits += 1
                parent.value_sum += parent_value
                value = parent_value
            completed += 1

        if not root.children:
            selected = root.legal[0]
        else:
            best = max(
                root.children,
                key=lambda edge: (
                    edge.visits,
                    edge.value_sum / edge.visits if edge.visits else -math.inf,
                    edge.prior,
                    -min(edge.action_priors),
                ),
            )
            selected = max(
                best.action_priors,
                key=lambda action: (best.action_priors[action], -action),
            )
        visits = self._distribute_root_visits(root)
        if not visits:
            visits = {selected: 1}
        return PUCTResult(
            selected_action=int(selected),
            visit_counts=visits,
            root_value=root.value_sum / root.visits if root.visits else root.value,
            completed_simulations=completed,
            legal_action_count=len(root.legal),
            merged_equivalent_actions=sum(max(0, len(edge.action_priors) - 1)
                                          for edge in root.children),
        )
