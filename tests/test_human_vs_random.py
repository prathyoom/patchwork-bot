import pytest

from experiments.human_vs_random import (
    CommandError,
    parse_human_command,
    play_game,
)
from patchwork import AdvanceAction, BuyPatchAction, PlaceSpecialPatchAction
from patchwork.state import GamePhase


def test_parse_normal_commands():
    assert parse_human_command(" advance ", GamePhase.NORMAL).action == AdvanceAction()
    assert parse_human_command(
        "buy 2 7 4 3", GamePhase.NORMAL
    ).action == BuyPatchAction(1, 7, 4, 3)
    assert parse_human_command("preview 1 0", GamePhase.NORMAL).kind == "preview"


def test_parse_special_command_and_reject_normal_actions():
    assert parse_human_command(
        "place 8 0", GamePhase.SPECIAL_PLACEMENT
    ).action == PlaceSpecialPatchAction(8, 0)
    with pytest.raises(CommandError, match="Only `place"):
        parse_human_command("advance", GamePhase.SPECIAL_PLACEMENT)


def test_parse_rejects_bad_coordinates():
    with pytest.raises(CommandError, match="Coordinates"):
        parse_human_command("buy 1 0 9 0", GamePhase.NORMAL)


def test_scripted_human_can_quit_without_mutating_after_invalid_input():
    inputs = iter(["buy 1 0 9 0", "quit"])
    output: list[str] = []
    result = play_game(seed=3, input_fn=lambda _: next(inputs), output_fn=output.append)
    assert result["status"] == "quit"
    assert any("Invalid move" in line for line in output)


def test_scripted_advance_then_quit():
    inputs = iter(["advance", "quit"])
    result = play_game(
        seed=3, input_fn=lambda _: next(inputs), output_fn=lambda _: None
    )
    assert result["status"] == "quit"
    assert result["turns"] >= 1
