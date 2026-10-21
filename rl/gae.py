import numpy as np


def gae_for_complete_player_trajectory(
    rewards: np.ndarray, old_values: np.ndarray, gamma: float = .99, lam: float = .95
) -> tuple[np.ndarray, np.ndarray]:
    if rewards.ndim != 1 or rewards.shape != old_values.shape:
        raise ValueError("Expected matching one-dimensional arrays")
    if not np.isfinite(rewards).all() or not np.isfinite(old_values).all():
        raise ValueError("Nonfinite GAE inputs")
    advantages = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        next_value = float(old_values[index + 1]) if index + 1 < len(rewards) else 0
        nonterminal = float(index + 1 < len(rewards))
        delta = float(rewards[index]) + gamma * nonterminal * next_value - float(old_values[index])
        running = delta + gamma * lam * nonterminal * running
        advantages[index] = running
    return advantages, advantages + old_values.astype(np.float32)
