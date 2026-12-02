from typing import Literal

import numpy as np

from domino.tiles import TILES, checked_int

RULESET_V1 = "double_six_partnership_v1"
# Master-aligned: a block compares the blocker (last placer) with the next seat (spec §2.5.1).
RULESET_V2 = "double_six_partnership_v2"
SUPPORTED_RULESETS = (RULESET_V1, RULESET_V2)
RULESET_VERSION = RULESET_V1  # default ruleset


def checked_ruleset(ruleset: str) -> str:
    if ruleset not in SUPPORTED_RULESETS:
        raise ValueError(f"Unsupported ruleset: {ruleset}")
    return ruleset
ACTION_VERSION = "actions57_v1"
ACTION_SIZE = 57
PASS_ACTION = 56
OPENING_TILE_ID = 27
Side = Literal["LEFT", "RIGHT", "PASS"]


class IllegalActionError(ValueError):
    """An action was rejected without committing any state change."""


def action_tile_id(action_id: int) -> int | None:
    action_id = checked_int(action_id, 0, 56, "action")
    return None if action_id == PASS_ACTION else action_id % 28


def action_side(action_id: int) -> Side:
    action_id = checked_int(action_id, 0, 56, "action")
    return "PASS" if action_id == PASS_ACTION else "LEFT" if action_id < 28 else "RIGHT"


def legal_action_mask(
    hand: set[int] | frozenset[int], left: int | None, right: int | None
) -> np.ndarray:
    mask = np.zeros(ACTION_SIZE, dtype=np.bool_)
    if left is None:
        if right is not None or OPENING_TILE_ID not in hand:
            raise ValueError("Empty board requires the opening player's hand")
        mask[OPENING_TILE_ID] = True
        return mask
    checked_int(left, 0, 6, "left endpoint")
    checked_int(right, 0, 6, "right endpoint")
    for tile in hand:
        a, b = TILES[checked_int(tile, 0, 27, "tile")]
        mask[tile] = left in (a, b)
        mask[28 + tile] = right in (a, b)
    if not mask.any():
        mask[PASS_ACTION] = True
    return mask


def new_endpoints(
    tile: int, side: str, left: int | None, right: int | None
) -> tuple[int, int]:
    a, b = TILES[checked_int(tile, 0, 27, "tile")]
    if left is None:
        if right is not None or tile != OPENING_TILE_ID or side != "LEFT":
            raise IllegalActionError("Invalid opening")
        return 6, 6
    checked_int(left, 0, 6, "left endpoint")
    checked_int(right, 0, 6, "right endpoint")
    if side == "LEFT" and left in (a, b):
        return (b if a == left else a), int(right)
    if side == "RIGHT" and right in (a, b):
        return left, (b if a == right else a)
    raise IllegalActionError("Tile does not match requested endpoint")
