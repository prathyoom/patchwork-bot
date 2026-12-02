"""Play Patchwork interactively against the bundled random agent.

Run from the repository root after installing dependencies:

    python3 experiments/human_vs_random.py --seed 7

Normal commands are ``advance`` and ``buy SLOT ORIENTATION X Y``. During a
special-patch phase use ``place X Y``. ``help``, ``board``, ``market``,
``preview SLOT ORIENTATION``, and ``quit`` are also available.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

# Allow ``python3 experiments/human_vs_random.py`` from a source checkout
# without requiring an editable install or a manually supplied PYTHONPATH.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from patchwork import (
    AdvanceAction,
    BuyPatchAction,
    PatchworkEnv,
    PlaceSpecialPatchAction,
    decode_action,
    encode_action,
)
from patchwork.agents import RandomAgent
from patchwork.rules import BOARD_SIZE, market_choices, orient
from patchwork.state import GamePhase, GameState


class CommandError(ValueError):
    """A human command could not be parsed or is not valid in this phase."""


@dataclass(frozen=True)
class UserCommand:
    kind: str
    action: AdvanceAction | BuyPatchAction | PlaceSpecialPatchAction | None = None
    slot: int | None = None
    orientation: int | None = None


def _integers(parts: list[str], expected: int, usage: str) -> list[int]:
    if len(parts) != expected:
        raise CommandError(f"Expected: {usage}")
    try:
        return [int(value) for value in parts]
    except ValueError as exc:
        raise CommandError(f"Expected integers: {usage}") from exc


def _check_cell(x: int, y: int) -> None:
    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
        raise CommandError("Coordinates must be between 0 and 8.")


def _check_orientation(orientation: int) -> None:
    if not 0 <= orientation < 8:
        raise CommandError("Orientation must be between 0 and 7.")


def parse_human_command(text: str, phase: GamePhase) -> UserCommand:
    """Parse one UI command without consulting or mutating game state."""
    words = text.strip().lower().split()
    if not words:
        raise CommandError("Enter a command, or type `help`.")
    command, args = words[0], words[1:]
    if command in {"quit", "exit"} and not args:
        return UserCommand("quit")
    if command == "help" and not args:
        return UserCommand("help")
    if command == "board" and not args:
        return UserCommand("board")
    if command == "market" and not args:
        return UserCommand("market")
    if phase is GamePhase.SPECIAL_PLACEMENT:
        if command != "place":
            raise CommandError(
                "Only `place X Y` is allowed while placing a special patch."
            )
        x, y = _integers(args, 2, "place X Y")
        _check_cell(x, y)
        return UserCommand("action", PlaceSpecialPatchAction(x, y))
    if command == "advance" and not args:
        return UserCommand("action", AdvanceAction())
    if command == "preview":
        slot, orientation = _integers(args, 2, "preview SLOT ORIENTATION")
        if not 1 <= slot <= 3:
            raise CommandError("Market slot must be 1, 2, or 3.")
        _check_orientation(orientation)
        return UserCommand("preview", slot=slot, orientation=orientation)
    if command == "buy":
        slot, orientation, x, y = _integers(args, 4, "buy SLOT ORIENTATION X Y")
        if not 1 <= slot <= 3:
            raise CommandError("Market slot must be 1, 2, or 3.")
        _check_orientation(orientation)
        _check_cell(x, y)
        return UserCommand("action", BuyPatchAction(slot - 1, orientation, x, y))
    raise CommandError("Unknown command. Type `help` for available commands.")


def _state(env: PatchworkEnv) -> GameState:
    if env.game.state is None:
        raise RuntimeError("environment has not been reset")
    return env.game.state


def format_board(board: np.ndarray, label: str) -> str:
    lines = [label, "    " + " ".join(str(x) for x in range(BOARD_SIZE))]
    for y, row in enumerate(board):
        cells = " ".join("#" if value else "." for value in row)
        lines.append(f"{y:2d}  {cells}")
    return "\n".join(lines)


def format_shape(shape: tuple[str, ...], indent: str = "    ") -> str:
    return "\n".join(indent + row for row in shape)


def format_market(env: PatchworkEnv) -> str:
    state = _state(env)
    choices = market_choices(state)
    if not choices:
        return "Available patches\n(none remaining)"
    lines = ["Available patches"]
    for slot, patch_id in enumerate(choices, 1):
        patch = env.game.patches[patch_id]
        lines.append(
            f"[{slot}] {patch.name or f'patch-{patch.id}'}  id={patch.id}  "
            f"cost={patch.cost}  time={patch.time}  income={patch.income}  area={patch.area}"
        )
        lines.append(format_shape(patch.shape))
    return "\n".join(lines)


def format_preview(env: PatchworkEnv, slot: int, orientation: int) -> str:
    choices = market_choices(_state(env))
    if not 1 <= slot <= len(choices):
        raise CommandError(f"Market slot {slot} is not currently available.")
    patch = env.game.patches[choices[slot - 1]]
    return (
        f"Preview slot {slot}, orientation {orientation} ({patch.name or patch.id})\n"
        + format_shape(orient(patch.shape, orientation))
    )


def format_state(env: PatchworkEnv) -> str:
    state = _state(env)
    lines = [
        (
            f"Phase: {state.phase.value} | active player: {state.active_player} | "
            f"remaining patches: {len(state.market)}"
        ),
        f"7x7 bonus: {'unclaimed' if state.bonus_owner is None else f'player {state.bonus_owner}'}",
        "Special patches: "
        + ", ".join(
            "available" if remaining else "claimed"
            for remaining in state.special_remaining
        ),
    ]
    for player_id, player in enumerate(state.players):
        role = "Human" if getattr(env, "human_player", None) == player_id else "AI"
        lines.append(
            f"{role} (player {player_id}): buttons={player.buttons} "
            f"income={player.income} time={player.time}"
        )
        lines.append(format_board(player.board, f"Board player {player_id}"))
    if state.phase is GamePhase.NORMAL:
        lines.append(format_market(env))
    return "\n".join(lines)


def format_action(env: PatchworkEnv, action: int, actor: int) -> str:
    decoded = decode_action(action)
    if isinstance(decoded, AdvanceAction):
        return f"Player {actor} advances."
    if isinstance(decoded, PlaceSpecialPatchAction):
        return (
            f"Player {actor} places a special 1x1 patch at ({decoded.x}, {decoded.y})."
        )
    choices = market_choices(_state(env))
    patch = env.game.patches[choices[decoded.market_offset]]
    return (
        f"Player {actor} buys slot {decoded.market_offset + 1} "
        f"({patch.name or f'patch-{patch.id}'}) orientation {decoded.orientation} "
        f"at ({decoded.x}, {decoded.y})."
    )


def _validated_action(env: PatchworkEnv, action: object, mask: np.ndarray) -> int:
    try:
        encoded = encode_action(action)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise CommandError(str(exc)) from exc
    if encoded >= len(mask) or not mask[encoded]:
        raise CommandError(
            "That move is illegal: the patch may be unaffordable, "
            "not fit, or the cell may be occupied."
        )
    return encoded


def _print_help(output: Callable[[str], None], phase: GamePhase) -> None:
    output(
        "Commands: advance | buy SLOT ORIENTATION X Y | preview SLOT ORIENTATION | board | market | quit"
    )
    if phase is GamePhase.SPECIAL_PLACEMENT:
        output("Special-placement phase: use `place X Y` (coordinates are x then y).")
    else:
        output("Coordinates are x then y, both 0-8. Orientations are 0-7.")


def play_game(
    *,
    seed: int = 0,
    human_player: int = 0,
    shuffle: bool = False,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict:
    """Run one game; injectable I/O makes the loop scriptable in tests."""
    if human_player not in (0, 1):
        raise ValueError("human_player must be 0 or 1")
    env = PatchworkEnv(shuffle_patches=shuffle, render_mode="ansi")
    env.human_player = human_player
    agent = RandomAgent(seed + 1)
    _, info = env.reset(seed=seed)
    turns = 0
    output_fn(format_state(env))
    try:
        while True:
            actor = int(info["current_player"])
            if actor == human_player:
                while True:
                    try:
                        raw = input_fn("Your move > ")
                    except (EOFError, KeyboardInterrupt):
                        output_fn("Game abandoned.")
                        return {"status": "quit", "turns": turns}
                    try:
                        command = parse_human_command(raw, _state(env).phase)
                        if command.kind == "quit":
                            output_fn("Game abandoned.")
                            return {"status": "quit", "turns": turns}
                        if command.kind == "help":
                            _print_help(output_fn, _state(env).phase)
                            continue
                        if command.kind == "board":
                            output_fn(format_state(env))
                            continue
                        if command.kind == "market":
                            output_fn(format_market(env))
                            continue
                        if command.kind == "preview":
                            output_fn(
                                format_preview(env, command.slot, command.orientation)
                            )
                            continue
                        action = _validated_action(
                            env, command.action, info["action_mask"]
                        )
                        break
                    except CommandError as exc:
                        output_fn(f"Invalid move: {exc}")
                output_fn(format_action(env, action, actor))
            else:
                action = agent.select_action(info["action_mask"])
                output_fn("AI: " + format_action(env, action, actor))
            _, _, terminated, truncated, info = env.step(action)
            turns += 1
            output_fn(format_state(env))
            if terminated or truncated:
                output_fn(
                    f"Final scores: {info['scores']} | winner: {info.get('winner')}"
                )
                return {
                    "status": "completed",
                    "turns": turns,
                    "scores": info["scores"],
                    "winner": info.get("winner"),
                }
    except KeyboardInterrupt:
        output_fn("Game abandoned.")
        return {"status": "quit", "turns": turns}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--human-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()
    play_game(seed=args.seed, human_player=args.human_player, shuffle=args.shuffle)


if __name__ == "__main__":
    main()
