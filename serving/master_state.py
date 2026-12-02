"""Rebuild the policy's visible input from a Master `/play` request (domino-nn-player-api.md §3).

Pure game logic: no PyTorch and no HTTP. The observation is produced by the training
encoder (`domino.observation.encode_visible`) and the mask by `domino.rules`, so the
served policy sees exactly what it saw during training.
"""
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from domino.observation import encode_visible
from domino.rules import OPENING_TILE_ID, PASS_ACTION, legal_action_mask
from domino.tiles import TILES

PLAYERS = ("p0", "p1", "p2", "p3")
TILES_PER_HAND = 7


class InvalidMasterState(ValueError):
    """The request cannot describe a real game state (answered with HTTP 400)."""


@dataclass(frozen=True)
class MasterTurn:
    """A syntactically validated Master `/play` request."""

    table: tuple[int, ...]
    head: int | None
    tail: int | None
    histories: tuple[tuple[int, ...] | None, ...]  # p0..p3; None = disqualified
    seat: int
    your_tiles: tuple[int, ...]

    @classmethod
    def from_payload(
        cls, table: Sequence[int], head: int | None, tail: int | None,
        histories: Sequence[Sequence[int] | None], to_play: str, your_tiles: Sequence[int],
    ) -> "MasterTurn":
        return cls(
            tuple(table), head, tail,
            tuple(None if history is None else tuple(history) for history in histories),
            PLAYERS.index(to_play), tuple(your_tiles),
        )


@dataclass(frozen=True)
class VisibleInput:
    observation: np.ndarray
    action_mask: np.ndarray
    tile_counts: tuple[int, ...]
    void_suits: tuple[frozenset[int], ...]


def reconstruct(turn: MasterTurn) -> VisibleInput:
    """Return the exact `obs104_v1` observation and `actions57_v1` mask for the acting seat."""
    hand = set(turn.your_tiles)
    if not turn.table:
        if turn.seat != 0 or OPENING_TILE_ID not in hand:
            raise InvalidMasterState("Only p0 holding tile 27 can open the table")
        counts = tuple(TILES_PER_HAND for _ in range(4))
        voids: tuple[frozenset[int], ...] = tuple(frozenset() for _ in range(4))
    else:
        counts = _tile_counts(turn)
        voids = _replay_voids(turn)
    if counts[turn.seat] != len(hand):
        raise InvalidMasterState("your_tiles does not match the current player's history")
    mask = legal_action_mask(hand, turn.head, turn.tail)
    observation = encode_visible(turn.seat, hand, turn.table, turn.head, turn.tail, counts, voids)
    return VisibleInput(observation, mask, counts, voids)


def action_to_move(action: int) -> tuple[int, str]:
    """Map a policy action to the Master response `(tile, position)`."""
    if action == PASS_ACTION:
        return -1, ""
    return action % 28, "head" if action < 28 else "tail"


def is_legal_master_move(turn: MasterTurn, tile: int, position: str) -> bool:
    """The Master's own acceptance rules (domino-master.md, Step 3)."""
    hand = set(turn.your_tiles)
    if not turn.table:
        return tile == OPENING_TILE_ID and tile in hand
    playable = [t for t in hand if turn.head in TILES[t] or turn.tail in TILES[t]]
    if tile == -1:
        return not playable
    if tile not in hand or position not in ("head", "tail"):
        return False
    end = turn.head if position == "head" else turn.tail
    return end in TILES[tile]


def _tile_counts(turn: MasterTurn) -> tuple[int, ...]:
    # A disqualified player's tiles are out of play: they count as zero remaining tiles.
    return tuple(
        0 if history is None else TILES_PER_HAND - sum(entry != -1 for entry in history)
        for history in turn.histories
    )


@dataclass(frozen=True)
class _Chain:
    head_side: tuple[int, ...]  # head placements in placement order (outward from 27)
    tail_side: tuple[int, ...]
    head_values: tuple[int, ...]  # exposed head value after 0..n head placements
    tail_values: tuple[int, ...]


def _chain(turn: MasterTurn) -> _Chain:
    if OPENING_TILE_ID not in turn.table:
        raise InvalidMasterState("A non-empty table must contain the opening tile 27")
    opening = turn.table.index(OPENING_TILE_ID)
    head_side = tuple(reversed(turn.table[:opening]))
    tail_side = turn.table[opening + 1:]

    def exposed(side: tuple[int, ...]) -> tuple[int, ...]:
        values = [TILES[OPENING_TILE_ID][0]]
        for tile in side:
            a, b = TILES[tile]
            if values[-1] not in (a, b):
                raise InvalidMasterState("The table is not a valid domino chain")
            values.append(b if a == values[-1] else a)
        return tuple(values)

    chain = _Chain(head_side, tail_side, exposed(head_side), exposed(tail_side))
    if (chain.head_values[-1], chain.tail_values[-1]) != (turn.head, turn.tail):
        raise InvalidMasterState("head/tail do not match the table chain")
    return chain


# A replay branch: (opened, head tiles placed, tail tiles placed, known-missing numbers per seat).
_Branch = tuple[bool, int, int, tuple[frozenset[int], ...]]


def _replay_voids(turn: MasterTurn) -> tuple[frozenset[int], ...]:
    chain = _chain(turn)
    position = {tile: ("head", i) for i, tile in enumerate(chain.head_side)}
    position.update({tile: ("tail", i) for i, tile in enumerate(chain.tail_side)})
    active = [seat for seat, history in enumerate(turn.histories) if history is not None]
    known = [entry for seat in active for entry in turn.histories[seat] if entry != -1]
    if len(known) != len(set(known)) or not set(known) <= set(turn.table):
        raise InvalidMasterState("Histories must place distinct tiles that are on the table")
    # Tiles of disqualified players: on the table, but their timing is unknown.
    unknown = set(turn.table) - set(known) - {OPENING_TILE_ID}
    p0_active = turn.histories[0] is not None
    if p0_active and (not turn.histories[0] or turn.histories[0][0] != OPENING_TILE_ID):
        raise InvalidMasterState("p0's first move must be the opening tile 27")

    # One entry per active player per lap, in seat order: seats before `to_play` have
    # already moved in the current lap.
    current = len(turn.histories[turn.seat])
    if any(len(turn.histories[seat]) != current + (seat < turn.seat) for seat in active):
        raise InvalidMasterState("Histories do not follow the turn order")
    laps = max(len(turn.histories[seat]) for seat in active)
    timeline = [
        (seat, turn.histories[seat][lap])
        for lap in range(laps) for seat in active if lap < len(turn.histories[seat])
    ]
    empty: tuple[frozenset[int], ...] = tuple(frozenset() for _ in range(4))
    branches: set[_Branch] = {(not p0_active, 0, 0, empty)}

    def place_unknown(branches: set[_Branch]) -> set[_Branch]:
        """Every way to place any number of pending disqualified-player tiles first."""
        result: set[_Branch] = set()
        for opened, head, tail, voids in branches:
            if not opened:
                result.add((opened, head, tail, voids))
                continue
            head_end = head
            while head_end < len(chain.head_side) and chain.head_side[head_end] in unknown:
                head_end += 1
            tail_end = tail
            while tail_end < len(chain.tail_side) and chain.tail_side[tail_end] in unknown:
                tail_end += 1
            result.update(
                (opened, h, t, voids)
                for h in range(head, head_end + 1) for t in range(tail, tail_end + 1)
            )
        return result

    for seat, entry in timeline:
        successors: set[_Branch] = set()
        for opened, head, tail, voids in place_unknown(branches):
            if entry == -1:
                if opened:
                    missing = {chain.head_values[head], chain.tail_values[tail]}
                    updated = tuple(v | missing if s == seat else v for s, v in enumerate(voids))
                    successors.add((opened, head, tail, updated))
            elif entry == OPENING_TILE_ID:
                if not opened:
                    successors.add((True, head, tail, voids))
            elif opened:
                side, index = position[entry]
                if side == "head" and index == head:
                    successors.add((opened, head + 1, tail, voids))
                elif side == "tail" and index == tail:
                    successors.add((opened, head, tail + 1, voids))
        branches = successors
        if not branches:
            raise InvalidMasterState("The histories cannot be replayed onto the table")

    complete = [
        voids for opened, head, tail, voids in place_unknown(branches)
        if opened and head == len(chain.head_side) and tail == len(chain.tail_side)
    ]
    if not complete:
        raise InvalidMasterState("The histories cannot be replayed onto the table")
    return tuple(frozenset.intersection(*(voids[seat] for voids in complete)) for seat in range(4))
