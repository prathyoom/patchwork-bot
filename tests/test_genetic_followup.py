"""Regression coverage for geometry-only immediate continuation scoring."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from patchwork.actions import ADVANCE_ACTION, BuyPatchAction, encode_action
from patchwork.game import PatchworkGame
from patchwork.state import Patch


spec = importlib.util.spec_from_file_location(
    "patchwork_genetic_runner",
    Path(__file__).resolve().parents[1] / "scripts" / "train_genetic.py",
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


@pytest.mark.parametrize("future_fit", [0.0, 7.0])
def test_advance_followup_has_no_geometry_penalty(monkeypatch, future_fit):
    game = PatchworkGame(
        patches=tuple(Patch(i, 0, 1, 0, ("#",)) for i in range(3))
    )
    state = game.reset()
    state.players[1].time = 3
    before = state.clone()
    buy = encode_action(BuyPatchAction(0, 0, 0, 0))
    agent = runner.GeneticAgent(runner.Genome(0, 0, 0, 1, 0, 0, 0, 1))
    monkeypatch.setattr(runner, "_future_fit_score", lambda *_: future_fit)
    # Exercise the real scorer/engine with a controlled buy -> Advance branch.
    monkeypatch.setattr(
        agent, "_shortlist",
        lambda position, actor: [buy] if position.state.turn_count == 0 else [ADVANCE_ACTION],
    )

    assert agent.select_action(game) == buy
    assert agent.last_explanation["followup_action"] == ADVANCE_ACTION
    # Advance crosses no special marker and leaves the board unchanged.
    assert agent.last_explanation["continuation"] == pytest.approx(0.0)
    assert agent.last_explanation["score"] == pytest.approx(
        agent.last_explanation["immediate"]
    )
    assert state.turn_count == before.turn_count
    assert state.market == before.market
    for actual, original in zip(state.players, before.players):
        np.testing.assert_array_equal(actual.board, original.board)
        assert (actual.time, actual.buttons, actual.income) == (
            original.time, original.buttons, original.income
        )
