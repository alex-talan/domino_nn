"""Copies of the Players API strategies (players_api/docs/specs/domino-players.md §4).

They let in-process training and evaluation face the same opponents that the Master
API uses over HTTP. LEFT corresponds to the Master's `head` and RIGHT to `tail`.
Like every scripted agent they read only the visible observation and legal mask.
"""
import numpy as np

from domino.observation import validate_visible
from domino.rules import PASS_ACTION, action_side, new_endpoints
from domino.tiles import TILES, tile_pips


def _ends(observation: np.ndarray) -> tuple[int | None, int | None]:
    left = int(observation[56:64].argmax())
    right = int(observation[64:72].argmax())
    return (None if left == 7 else left), (None if right == 7 else right)


def _legal_tiles(action_mask: np.ndarray) -> list[int]:
    """Legal tile IDs in ascending order (a tile legal at both ends appears once)."""
    return sorted({int(action) % 28 for action in np.flatnonzero(action_mask[:PASS_ACTION])})


def _default_action(tile: int, action_mask: np.ndarray) -> int:
    """The Players API default position: head (LEFT) when it matches, otherwise tail (RIGHT)."""
    return tile if action_mask[tile] else tile + 28


class MasterGreedyAgent:
    """Players API `Greedy` (StrategyA).

    Plays the legal tile with the most pips, breaking ties uniformly at random. When the
    tile fits both ends it chooses the end that leaves more of its other tiles playable,
    preferring head (LEFT) on a tie.
    """

    def __init__(self, seed: int = 0, epsilon_random: float = 0.0) -> None:
        if not 0 <= epsilon_random <= 1:
            raise ValueError("epsilon_random must be in [0,1]")
        self.rng = np.random.default_rng(seed)
        self.epsilon_random = epsilon_random

    def select_action(
        self, observation: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = False
    ) -> int:
        validate_visible(observation, action_mask)
        legal = np.flatnonzero(action_mask)
        if len(legal) == 1:
            return int(legal[0])
        if not deterministic and self.rng.random() < self.epsilon_random:
            return int(self.rng.choice(legal))
        tiles = _legal_tiles(action_mask)
        best = max(tile_pips(tile) for tile in tiles)
        candidates = [tile for tile in tiles if tile_pips(tile) == best]
        tile = candidates[0] if deterministic else int(self.rng.choice(candidates))
        if not (action_mask[tile] and action_mask[tile + 28]):
            return _default_action(tile, action_mask)
        left, right = _ends(observation)
        remaining = set(map(int, np.flatnonzero(observation[:28]))) - {tile}

        def playable_after(action: int) -> int:
            new_left, new_right = new_endpoints(tile, action_side(action), left, right)
            return sum(new_left in TILES[t] or new_right in TILES[t] for t in remaining)

        return tile if playable_after(tile) >= playable_after(tile + 28) else tile + 28


class MasterRandomAgent:
    """Players API `Random` (StrategyB): the first playable tile in hand order.

    The Master's hand order is the random deal order. A random permutation of the tile
    catalogue, drawn once per agent instance (agents are created per hand), emulates it.
    """

    def __init__(self, seed: int = 0, epsilon_random: float = 0.0) -> None:
        if not 0 <= epsilon_random <= 1:
            raise ValueError("epsilon_random must be in [0,1]")
        self.rng = np.random.default_rng(seed)
        self.epsilon_random = epsilon_random
        self.hand_order = [int(tile) for tile in self.rng.permutation(28)]

    def select_action(
        self, observation: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = False
    ) -> int:
        validate_visible(observation, action_mask)
        legal = np.flatnonzero(action_mask)
        if len(legal) == 1:
            return int(legal[0])
        if not deterministic and self.rng.random() < self.epsilon_random:
            return int(self.rng.choice(legal))
        playable = set(_legal_tiles(action_mask))
        tile = next(tile for tile in self.hand_order if tile in playable)
        return _default_action(tile, action_mask)
