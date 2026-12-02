import json

from patchwork.game import PatchworkGame
from patchwork.web.serialization import legal_actions, serialize_state


def test_serialized_initial_state_is_json_safe_and_has_market():
    game = PatchworkGame()
    game.reset(seed=4)
    payload = serialize_state(game, "test-game", 0)
    json.dumps(payload)
    assert payload["gameId"] == "test-game"
    assert len(payload["players"]) == 2
    assert len(payload["players"][0]["board"]) == 9
    assert len(payload["market"]) == 3
    assert len(payload["upcomingPatches"]) == len(game.patches) - 3
    assert [patch["slot"] for patch in payload["upcomingPatches"][:2]] == [4, 5]
    visible_patch_ids = [patch["patchId"] for patch in payload["market"]]
    upcoming_patch_ids = [patch["patchId"] for patch in payload["upcomingPatches"]]
    ordered_patch_ids = visible_patch_ids + upcoming_patch_ids
    assert len(set(ordered_patch_ids)) == len(game.patches)
    state = game._require_state()
    expected_patch_ids = [
        game.patches[state.market[(state.neutral_index + offset) % len(state.market)]].id
        for offset in range(len(state.market))
    ]
    assert ordered_patch_ids == expected_patch_ids
    assert payload["legalActions"]["advance"] is True
    assert payload["legalActions"]["buy"]


def test_structured_legal_actions_include_placement_coordinates():
    game = PatchworkGame()
    game.reset(seed=4)
    actions = legal_actions(game)
    first = actions["buy"][0]
    assert first["marketOffset"] == 0
    assert first["orientations"]
    assert all("x" in cell and "y" in cell for cell in first["orientations"]["0"])
