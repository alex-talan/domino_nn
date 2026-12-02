from dataclasses import dataclass, field
from typing import Literal, TypedDict

import numpy as np

from domino.rules import Side


@dataclass(frozen=True)
class PublicEvent:
    ply: int
    player: int
    action: int
    tile_id: int | None
    side: Side
    before_left: int | None
    before_right: int | None
    after_left: int | None
    after_right: int | None


@dataclass
class GameState:
    hands: list[set[int]]
    current_player: int
    left: int | None = None
    right: int | None = None
    played: set[int] = field(default_factory=set)
    void_suits: list[set[int]] = field(default_factory=lambda: [set() for _ in range(4)])
    consecutive_passes: int = 0
    history: list[PublicEvent] = field(default_factory=list)
    terminated: bool = False
    winner_team: int | None = None
    terminal_reason: Literal["EMPTY_HAND", "BLOCK"] | None = None
    last_placer: int | None = None


class PlayerObservation(TypedDict):
    observation: np.ndarray
    action_mask: np.ndarray


@dataclass(frozen=True)
class HandResult:
    winner_team: int | None
    terminal_reason: Literal["EMPTY_HAND", "BLOCK"]
    team_pips: tuple[int, int]
    # v2 blocks only: the blocker seat and the (blocker, next seat) pip totals compared.
    blocker: int | None = None
    compared_pips: tuple[int, int] | None = None
