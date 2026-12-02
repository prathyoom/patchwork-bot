import numpy as np

from patchwork import ACTION_COUNT, PatchworkEnv


def test_reset_and_action_mask_are_valid():
    env = PatchworkEnv()
    observation, info = env.reset(seed=3)
    assert env.observation_space.contains(observation)
    assert env.action_space.n == ACTION_COUNT
    assert info["action_mask"].shape == (ACTION_COUNT,)
    assert info["action_mask"][0] == 1
    assert info["action_mask"].sum() > 1


def test_legal_patch_action_places_cells_and_charges_buttons():
    env = PatchworkEnv()
    _, info = env.reset()
    action = int(np.flatnonzero(info["action_mask"])[1])
    before = env.boards.copy()
    _, _, _, _, _ = env.step(action)
    assert env.boards.sum() > before.sum()
    assert env.buttons[0] < 5


def test_full_episode_with_first_legal_actions():
    env = PatchworkEnv()
    _, info = env.reset()
    for _ in range(200):
        action = int(np.flatnonzero(info["action_mask"])[0])
        _, reward, done, truncated, info = env.step(action)
        if done or truncated:
            assert "scores" in info
            assert reward in (
                info["scores"][0] - info["scores"][1],
                info["scores"][1] - info["scores"][0],
            )
            return
    raise AssertionError("game did not terminate")


def test_seeded_reset_reproduces_market():
    first = PatchworkEnv(shuffle_patches=True)
    second = PatchworkEnv(shuffle_patches=True)
    obs_a, _ = first.reset(seed=12)
    obs_b, _ = second.reset(seed=12)
    np.testing.assert_array_equal(obs_a["market"], obs_b["market"])
