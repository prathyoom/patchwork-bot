"""Placeholder heuristic agent.

This intentionally chooses the first legal action. It provides a stable agent
interface for evaluation and can be replaced with a real heuristic later.
"""

from __future__ import annotations

import numpy as np


class HeuristicAgent:
    """Dummy baseline that prefers the first legal action deterministically."""

    def select_action(self, action_mask: np.ndarray) -> int:
        legal = np.flatnonzero(action_mask)
        if legal.size == 0:
            raise RuntimeError("cannot select an action from an empty mask")
        return int(legal[0])
