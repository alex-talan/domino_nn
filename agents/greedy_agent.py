import numpy as np

from domino.observation import validate_visible
from domino.rules import action_side, new_endpoints
from domino.tiles import TILES, tile_pips


class GreedyPipAgent:
    strategy = "greedy"

    def __init__(self, seed: int = 0, epsilon_random: float = 0.0) -> None:
        if not 0 <= epsilon_random <= 1:
            raise ValueError("epsilon_random must be in [0,1]")
        self.rng = np.random.default_rng(seed)
        self.epsilon_random = epsilon_random

    def score(self, observation: np.ndarray, action: int) -> float:
        tile = action % 28
        pips = tile_pips(tile)
        if self.strategy == "greedy":
            return float(pips)
        left = int(observation[56:64].argmax())
        right = int(observation[64:72].argmax())
        new_left, new_right = new_endpoints(
            tile, action_side(action), None if left == 7 else left, None if right == 7 else right
        )
        remaining = set(map(int, np.flatnonzero(observation[:28]))) - {tile}
        matches = sum(new_left in TILES[t] for t in remaining) + sum(
            new_right in TILES[t] for t in remaining
        )
        next_void = observation[83:90]
        partner_void = observation[90:97]
        if self.strategy == "blocking":
            return 10.0 * bool(next_void[new_left] and next_void[new_right]) + 0.1 * pips
        penalty = (
            8.0 * bool(partner_void[new_left] and partner_void[new_right])
            if self.strategy == "partner" else 0.0
        )
        return 2.0 * matches - penalty + 0.1 * pips

    def select_action(
        self, observation: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = False
    ) -> int:
        validate_visible(observation, action_mask)
        legal = np.flatnonzero(action_mask)
        if len(legal) == 1:
            return int(legal[0])
        if not deterministic and self.rng.random() < self.epsilon_random:
            return int(self.rng.choice(legal))
        return max(map(int, legal), key=lambda action: (self.score(observation, action), -action))
