import math

import numpy as np


def wilson(wins: int, total: int) -> list[float]:
    if total < 1:
        raise ValueError("Need at least one outcome")
    z = 1.959963984540054
    proportion = wins / total
    divisor = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / divisor
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total**2)) / divisor
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(rewards: list[float], plies: list[int], blocks: list[bool], pip_diffs: list[int]) -> dict:
    n = len(rewards)
    wins, draws, losses = rewards.count(1), rewards.count(0), rewards.count(-1)
    paired_scores = (np.asarray(rewards).reshape(-1, 2).mean(1) + 1) / 2
    mean_score = float(paired_scores.mean())
    error = 0.0 if len(paired_scores) == 1 else float(
        1.96 * paired_scores.std(ddof=1) / np.sqrt(len(paired_scores))
    )
    return {
        "hands": n, "wins": wins, "draws": draws, "losses": losses,
        "win_rate": wins / n, "draw_rate": draws / n, "non_loss_rate": (wins + draws) / n,
        "mean_reward": float(np.mean(rewards)), "score": mean_score,
        "win_rate_wilson_95_descriptive": wilson(wins, n),
        "paired_score_normal_95": [max(0, mean_score - error), min(1, mean_score + error)],
        "mean_plies": float(np.mean(plies)), "block_rate": float(np.mean(blocks)),
        "blocked_pip_differential": float(np.mean(pip_diffs)) if pip_diffs else None,
    }
