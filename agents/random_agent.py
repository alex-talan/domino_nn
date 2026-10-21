import numpy as np

from domino.observation import validate_visible


class RandomLegalAgent:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(
        self, observation: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = False
    ) -> int:
        validate_visible(observation, action_mask)
        legal = np.flatnonzero(action_mask)
        return int(legal[0] if deterministic else self.rng.choice(legal))
