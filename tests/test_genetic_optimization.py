from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

import scripts.train_genetic as runner
from patchwork.agents import genetic_agent as playable
from patchwork.agents._genetic_geometry import (
    BASE_SHAPE_CACHE_SIZE,
    ORIENTED_SHAPE_CACHE_SIZE,
    intrinsic_difficulty,
    oriented_shape,
    unique_oriented_shapes,
)
from patchwork.game import PatchworkGame
from patchwork.rules import BOARD_SIZE, fits, market_choices, orient
from patchwork.state import Patch


SCORERS = (runner, playable)


def _exhaustive_future_fit(game: PatchworkGame, player: int) -> float:
    state = game._require_state()
    board = state.players[player].board
    total = 0
    for patch_index in market_choices(state):
        patch = game.patches[patch_index]
        seen: list[tuple[str, ...]] = []
        for orientation in range(8):
            shape = orient(patch.shape, orientation)
            if shape in seen:
                continue
            seen.append(shape)
            count = sum(
                fits(board, shape, x, y)
                for y in range(BOARD_SIZE - len(shape) + 1)
                for x in range(BOARD_SIZE - len(shape[0]) + 1)
            )
            total += min(count, 12)
    return float(total / 36.0)


@pytest.mark.parametrize("scorer", SCORERS)
def test_saturated_future_fit_matches_exhaustive_with_fewer_calls(monkeypatch, scorer):
    patches = (
        Patch(90, 0, 1, 0, ("#",)),
        Patch(7, 0, 1, 0, ("##",)),
        Patch(90, 0, 1, 0, ("#", "#")),
    )
    game = PatchworkGame(patches=patches)
    game.reset()
    expected = _exhaustive_future_fit(game, 0)
    calls = 0
    original = scorer.fits

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(scorer, "fits", counted)
    assert scorer._future_fit_score(game, 0) == expected
    exhaustive_calls = sum(
        (BOARD_SIZE - len(shape) + 1) * (BOARD_SIZE - len(shape[0]) + 1)
        for patch in patches
        for shape in unique_oriented_shapes(patch.shape)
    )
    assert calls < exhaustive_calls


@pytest.mark.parametrize("scorer", SCORERS)
def test_supplied_legal_actions_avoid_reenumeration(monkeypatch, scorer):
    game = PatchworkGame()
    game.reset()
    legal = game.legal_actions()
    agent = scorer.GeneticAgent(scorer.Genome(*runner.Genome.seed_baseline().as_vector()))
    monkeypatch.setattr(game, "legal_actions", lambda: pytest.fail("re-enumerated legality"))
    shortlist = agent._shortlist(game, 0, legal)
    assert shortlist
    assert set(shortlist).issubset(legal)


def test_scorers_match_and_selection_is_immutable_on_custom_catalogue():
    patches = (
        Patch(40, 1, 1, 0, ("##",)),
        Patch(3, 2, 2, 1, ("#.", "##")),
        Patch(40, 0, 3, 0, ("#", "#")),
        Patch(999, 1, 1, 0, (".#", "##")),
    )
    game = PatchworkGame(patches=patches)
    game.reset(seed=8, shuffle_patches=True)
    state_before = game._require_state().clone()
    patches_before = deepcopy(game.patches)
    rng_before = deepcopy(game.rng.bit_generator.state)
    vector = runner.Genome.seed_baseline().as_vector()
    left = runner.GeneticAgent(runner.Genome(*vector))
    right = playable.GeneticAgent(playable.Genome(*vector))
    assert left.select_action(game) == right.select_action(game)
    assert left.last_explanation == right.last_explanation
    state_after = game._require_state()
    assert state_after.market == state_before.market
    assert state_after.turn_count == state_before.turn_count
    for index in (0, 1):
        assert np.array_equal(state_after.players[index].board, state_before.players[index].board)
    assert game.patches == patches_before
    assert game.rng.bit_generator.state == rng_before


def test_geometry_caches_are_bounded_and_exact_after_eviction():
    shape = ("##.", ".##")
    oriented_shape.cache_clear()
    unique_oriented_shapes.cache_clear()
    intrinsic_difficulty.cache_clear()
    expected = tuple(orient(shape, index) for index in range(8))
    assert tuple(oriented_shape(shape, index) for index in range(8)) == expected
    assert unique_oriented_shapes(shape) == tuple(dict.fromkeys(expected))
    first = intrinsic_difficulty(shape)
    for width in range(1, ORIENTED_SHAPE_CACHE_SIZE + 3):
        intrinsic_difficulty(("#" * width,))
    assert intrinsic_difficulty.cache_info().maxsize == ORIENTED_SHAPE_CACHE_SIZE
    assert unique_oriented_shapes.cache_info().maxsize == BASE_SHAPE_CACHE_SIZE
    assert intrinsic_difficulty(shape) == first


@pytest.mark.parametrize("scorer", SCORERS)
def test_invalid_quick_score_still_rejects_unproven_action(scorer):
    game = PatchworkGame()
    game.reset()
    # A syntactically valid buy action placed off the legal footprint remains
    # rejected by the public helper's default, unproven path.
    from patchwork.actions import BuyPatchAction, encode_action

    game._require_state().players[0].board[:, :] = 1
    action = encode_action(BuyPatchAction(0, 0, 0, 0))
    genome = scorer.Genome(*runner.Genome.seed_baseline().as_vector())
    assert scorer._quick_score(game, action, 0, genome) == -scorer.math.inf
