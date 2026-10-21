from dataclasses import dataclass, field

import numpy as np
import torch

from domino.observation import validate_visible
from rl.gae import gae_for_complete_player_trajectory
from rl.transitions import Transition


@dataclass
class RolloutBatch:
    trajectories: list[list[Transition]]
    policy_version: str
    episodes: list[dict] = field(default_factory=list)
    consumed: bool = False
    update_index: int = 0

    def __len__(self) -> int:
        return sum(map(len, self.trajectories))

    def tensors(
        self, expected_version: str, gamma: float, lam: float, device: torch.device,
        expected_update_index: int = 0,
    ) -> dict[str, torch.Tensor]:
        if self.consumed or self.update_index != expected_update_index or not self.policy_version or self.policy_version != expected_version:
            raise ValueError("Consumed, stale, or unversioned rollout")
        flat: list[Transition] = []
        advantages, returns = [], []
        keys = set()
        for trajectory in self.trajectories:
            if not trajectory:
                raise ValueError("Empty trajectory")
            key = trajectory[0].episode_id, trajectory[0].player
            if key in keys:
                raise ValueError("Duplicate episode/seat trajectory")
            keys.add(key)
            for index, transition in enumerate(trajectory):
                if (transition.episode_id, transition.player) != key or not 0 <= transition.player < 4:
                    raise ValueError("Mixed episode/seat trajectory")
                if transition.policy_version != expected_version:
                    raise ValueError("Mixed policy versions")
                if transition.done != (index == len(trajectory) - 1):
                    raise ValueError("Trajectory must have exactly one final terminal decision")
                if transition.reward not in (-1, 0, 1) or (not transition.done and transition.reward != 0):
                    raise ValueError("Invalid terminal reward timing")
                validate_visible(transition.obs, transition.mask)
                if type(transition.action) is not int or not 0 <= transition.action < 57 or not transition.mask[transition.action]:
                    raise ValueError("Invalid saved action")
                if not np.isfinite([transition.old_log_prob, transition.old_value]).all():
                    raise ValueError("Nonfinite saved policy data")
            adv, ret = gae_for_complete_player_trajectory(
                np.array([t.reward for t in trajectory], dtype=np.float32),
                np.array([t.old_value for t in trajectory], dtype=np.float32), gamma, lam,
            )
            advantages.extend(adv)
            returns.extend(ret)
            flat.extend(trajectory)
        if not flat:
            raise ValueError("Rollout contains no learner decisions")
        arrays = {
            "obs": np.stack([t.obs for t in flat]),
            "masks": np.stack([t.mask for t in flat]),
            "actions": np.array([t.action for t in flat], dtype=np.int64),
            "old_log_probs": np.array([t.old_log_prob for t in flat], dtype=np.float32),
            "old_values": np.array([t.old_value for t in flat], dtype=np.float32),
            "advantages": np.array(advantages, dtype=np.float32),
            "returns": np.array(returns, dtype=np.float32),
        }
        return {key: torch.from_numpy(value).to(device) for key, value in arrays.items()}
