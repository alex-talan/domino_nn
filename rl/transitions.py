from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Transition:
    episode_id: str
    player: int
    policy_version: str
    obs: np.ndarray
    mask: np.ndarray
    action: int
    old_log_prob: float
    old_value: float
    reward: float = 0.0
    done: bool = False

    def __post_init__(self) -> None:
        for field in ("obs", "mask"):
            value = getattr(self, field).copy()
            value.setflags(write=False)
            object.__setattr__(self, field, value)
