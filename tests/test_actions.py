import pytest

from patchwork import (
    ACTION_COUNT,
    AdvanceAction,
    BuyPatchAction,
    PlaceSpecialPatchAction,
    decode_action,
    encode_action,
)


@pytest.mark.parametrize(
    "action",
    [
        AdvanceAction(),
        BuyPatchAction(0, 0, 0, 0),
        BuyPatchAction(2, 7, 8, 8),
        PlaceSpecialPatchAction(0, 0),
        PlaceSpecialPatchAction(8, 8),
    ],
)
def test_action_round_trip(action):
    assert decode_action(encode_action(action)) == action


def test_action_ranges_are_stable():
    assert encode_action(AdvanceAction()) == 0
    assert (
        0
        < encode_action(BuyPatchAction(2, 7, 8, 8))
        < encode_action(PlaceSpecialPatchAction(0, 0))
    )
    assert encode_action(PlaceSpecialPatchAction(8, 8)) == ACTION_COUNT - 1


def test_invalid_action_values_fail():
    with pytest.raises(ValueError):
        decode_action(ACTION_COUNT)
    with pytest.raises(ValueError):
        encode_action(BuyPatchAction(3, 0, 0, 0))
    with pytest.raises(ValueError):
        encode_action(PlaceSpecialPatchAction(-1, 0))
