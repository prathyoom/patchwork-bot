"""In-memory game sessions and human/AI orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..actions import encode_action
from ..agents import (
    GeneticAgent,
    MCTSAgent,
    MCTSConfig,
    MCTS_ELITE_CONFIG,
    RandomAgent,
    load_genome,
    load_state_value_config,
)
from ..game import PatchworkGame
from .serialization import action_to_engine, serialize_state, transition_event


class SessionError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 409):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass
class GameSession:
    game_id: str
    game: PatchworkGame
    human_player: int
    opponent: str
    agent: RandomAgent | GeneticAgent | MCTSAgent
    events: list[dict[str, Any]] = field(default_factory=list)

    def _run_action(self, action: int, source: str) -> dict[str, Any]:
        state = self.game._require_state()
        before = state.clone()
        actor = state.active_player
        self.game.step(action)
        event = transition_event(self.game, before, action, actor, source)
        self.events.append(event)
        return event

    def run_ai(self) -> list[dict[str, Any]]:
        ai_events: list[dict[str, Any]] = []
        while True:
            state = self.game._require_state()
            if state.terminated or state.active_player == self.human_player:
                return ai_events

            if isinstance(self.agent, (GeneticAgent, MCTSAgent)):
                action = self.agent.select_action(self.game)
            else:
                action = self.agent.select_action(self.game.action_mask())
            ai_events.append(self._run_action(action, "ai"))

    def payload(self, events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        payload = serialize_state(
            self.game, self.game_id, self.human_player, self.events
        )
        payload["opponent"] = self.opponent
        payload["recentEvents"] = events or []
        return payload

    def start(self) -> dict[str, Any]:
        return self.payload(self.run_ai())

    def apply_human(self, action_request: Any) -> dict[str, Any]:
        state = self.game._require_state()
        if state.terminated:
            raise SessionError("GAME_FINISHED", "This game has already finished.")
        if state.active_player != self.human_player:
            raise SessionError("NOT_HUMAN_TURN", "It is currently the AI's turn.")
        action = action_to_engine(action_request)
        value = encode_action(action)
        action_mask = self.game.action_mask()
        if not action_mask[value]:
            raise SessionError(
                "ILLEGAL_ACTION", "That move is not legal in the current state."
            )
        turn_events = [self._run_action(value, "human")]
        turn_events.extend(self.run_ai())
        return self.payload(turn_events)


class SessionStore:
    def __init__(self):
        self.sessions: dict[str, GameSession] = {}

    def create(
        self,
        *,
        human_player: int,
        opponent: str = "random",
        seed: int | None,
        shuffle: bool,
    ) -> GameSession:
        game = PatchworkGame()
        game.reset(seed=seed, shuffle_patches=shuffle)
        game_id = uuid4().hex
        if opponent == "genetic":
            agent: RandomAgent | GeneticAgent | MCTSAgent = GeneticAgent(load_genome())
        elif opponent == "mcts":
            agent = MCTSAgent(
                MCTSConfig(
                    simulations=MCTS_ELITE_CONFIG.simulations,
                    exploration=MCTS_ELITE_CONFIG.exploration,
                    beam_width=MCTS_ELITE_CONFIG.beam_width,
                    rollout_depth=MCTS_ELITE_CONFIG.rollout_depth,
                    max_move_seconds=MCTS_ELITE_CONFIG.max_move_seconds,
                    rollout_policy=MCTS_ELITE_CONFIG.rollout_policy,
                    seed=(seed or 0) + 17,
                )
            )
        elif opponent == "geometry_mcts":
            artifact = (
                Path(__file__).resolve().parents[3]
                / "experiments/mcts/state-value-default-20260924.json"
            )
            agent = MCTSAgent(
                replace(
                    MCTS_ELITE_CONFIG,
                    value_model="state_value",
                    seed=(seed or 0) + 17,
                ),
                value_config=load_state_value_config(artifact),
            )
        elif opponent == "random":
            agent = RandomAgent((seed or 0) + 1)
        else:
            raise ValueError(f"unknown opponent: {opponent}")
        session = GameSession(game_id, game, human_player, opponent, agent)
        self.sessions[game_id] = session
        return session

    def get(self, game_id: str) -> GameSession:
        try:
            return self.sessions[game_id]
        except KeyError as exc:
            raise SessionError(
                "GAME_NOT_FOUND", "Game session not found.", 404
            ) from exc

    def delete(self, game_id: str) -> None:
        if game_id not in self.sessions:
            raise SessionError("GAME_NOT_FOUND", "Game session not found.", 404)
        del self.sessions[game_id]
