from typing import Protocol

import numpy as np


class DominoAgent(Protocol):
    def select_action(
        self, observation: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = False
    ) -> int: ...
