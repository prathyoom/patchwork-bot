"""A reproducible legal-action random baseline."""

from __future__ import annotations

import numpy as np


class RandomAgent:
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def select_action(self, action_mask: np.ndarray) -> int:
        legal = np.flatnonzero(action_mask)
        if legal.size == 0:
            raise RuntimeError("cannot select an action from an empty mask")
        return int(self.rng.choice(legal))
