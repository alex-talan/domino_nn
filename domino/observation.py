import numpy as np

from domino.tiles import checked_int
from domino.types import GameState

OBS_VERSION = "obs104_v1"
OBS_SIZE = 104


def encode_observation(state: GameState, player: int) -> np.ndarray:
    player = checked_int(player, 0, 3, "player")
    vector = np.zeros(OBS_SIZE, dtype=np.float32)
    vector[list(state.hands[player])] = 1
    for tile in state.played:
        vector[28 + tile] = 1
    vector[56 + (7 if state.left is None else state.left)] = 1
    vector[64 + (7 if state.right is None else state.right)] = 1
    for relative in range(4):
        absolute = (player + relative) % 4
        vector[72 + relative] = len(state.hands[absolute]) / 7
        for pip in state.void_suits[absolute]:
            vector[76 + relative * 7 + pip] = 1
    return vector


def validate_visible(observation: np.ndarray, mask: np.ndarray) -> None:
    if observation.shape != (104,) or observation.dtype != np.float32:
        raise ValueError("Expected float32[104] observation")
    if not np.isfinite(observation).all() or ((observation < 0) | (observation > 1)).any():
        raise ValueError("Observation must be finite and in [0,1]")
    if mask.shape != (57,) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected nonempty bool[57] mask")
    if mask[56] and mask[:56].any():
        raise ValueError("Pass cannot coexist with placements")
