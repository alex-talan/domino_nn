import secrets

import numpy as np

from domino.observation import encode_observation
from domino.rules import (
    RULESET_V2, RULESET_VERSION, IllegalActionError, action_side, action_tile_id,
    checked_ruleset, legal_action_mask, new_endpoints,
)
from domino.tiles import TILES, checked_int, tile_pips
from domino.types import GameState, HandResult, PlayerObservation, PublicEvent


class DominoEngine:
    def __init__(self, ruleset: str = RULESET_VERSION, *, debug: bool = True) -> None:
        self.ruleset = checked_ruleset(ruleset)
        self.debug = debug
        self._state: GameState | None = None
        self.seed: int | None = None

    @property
    def state(self) -> GameState:
        """Trusted internal state. Never pass this object to controllers."""
        if self._state is None:
            raise RuntimeError("Call reset first")
        return self._state

    def reset(self, seed: int | None = None) -> None:
        self.seed = secrets.randbits(63) if seed is None else checked_int(
            seed, 0, 2**63 - 1, "seed"
        )
        deck = np.arange(28)
        np.random.Generator(np.random.PCG64(self.seed)).shuffle(deck)
        hands = [set(map(int, deck[i * 7:(i + 1) * 7])) for i in range(4)]
        self._state = GameState(hands, next(p for p in range(4) if 27 in hands[p]))
        if self.debug:
            self.assert_invariants()

    def legal_actions(self, player: int) -> np.ndarray:
        state = self.state
        player = checked_int(player, 0, 3, "player")
        if state.terminated or player != state.current_player:
            raise ValueError("Legal actions require the active, nonterminal player")
        return legal_action_mask(state.hands[player], state.left, state.right)

    def observe(self, player: int) -> PlayerObservation:
        return {
            "observation": encode_observation(self.state, player),
            "action_mask": self.legal_actions(player),
        }

    def step(self, action_id: int) -> PublicEvent:
        state = self.state
        if state.terminated:
            raise IllegalActionError("Hand has ended")
        try:
            action_id = checked_int(action_id, 0, 56, "action")
        except ValueError as error:
            raise IllegalActionError(str(error)) from error
        player = state.current_player
        if not self.legal_actions(player)[action_id]:
            raise IllegalActionError(f"Action {action_id} is not legal")
        tile, side = action_tile_id(action_id), action_side(action_id)
        left, right = state.left, state.right
        after_left, after_right = left, right
        if tile is not None:
            after_left, after_right = new_endpoints(tile, side, left, right)
        event = PublicEvent(
            len(state.history), player, action_id, tile, side,
            left, right, after_left, after_right,
        )
        if tile is not None:
            state.hands[player].remove(tile)
            state.played.add(tile)
            state.left, state.right = after_left, after_right
            state.consecutive_passes = 0
            state.last_placer = player
            if not state.hands[player]:
                state.terminated = True
                state.winner_team = player % 2
                state.terminal_reason = "EMPTY_HAND"
        else:
            assert left is not None and right is not None
            state.void_suits[player].update((left, right))
            state.consecutive_passes += 1
            if state.consecutive_passes == 4:
                state.terminated = True
                state.winner_team = self._block_winner()
                state.terminal_reason = "BLOCK"
        state.history.append(event)
        if not state.terminated:
            state.current_player = (player + 1) % 4
        if self.debug:
            self.assert_invariants()
        return event

    def _block_winner(self) -> int | None:
        if self.ruleset == RULESET_V2:
            blocker, compared = self.block_comparison()
            return blocker % 2 if compared[0] <= compared[1] else (blocker + 1) % 2
        totals = self.team_pips()
        return None if totals[0] == totals[1] else int(totals[1] < totals[0])

    def block_comparison(self) -> tuple[int, tuple[int, int]]:
        """v2: the blocker (last placer) and the pips of (blocker, next seat)."""
        state = self.state
        blocker = state.last_placer
        assert blocker is not None, "A block always follows at least the opening placement"
        return blocker, (self.seat_pips(blocker), self.seat_pips((blocker + 1) % 4))

    def seat_pips(self, player: int) -> int:
        return sum(tile_pips(t) for t in self.state.hands[player])

    def team_pips(self) -> tuple[int, int]:
        totals = [
            sum(tile_pips(t) for p in range(team, 4, 2) for t in self.state.hands[p])
            for team in range(2)
        ]
        return totals[0], totals[1]

    def result(self) -> HandResult | None:
        state = self.state
        if not state.terminated:
            return None
        assert state.terminal_reason is not None
        if state.terminal_reason == "BLOCK" and self.ruleset == RULESET_V2:
            blocker, compared = self.block_comparison()
            return HandResult(
                state.winner_team, state.terminal_reason, self.team_pips(), blocker, compared,
            )
        return HandResult(state.winner_team, state.terminal_reason, self.team_pips())

    def assert_invariants(self) -> None:
        state = self.state
        assert len(state.hands) == len(state.void_suits) == 4
        inventory = [t for hand in state.hands for t in hand] + list(state.played)
        assert len(inventory) == 28 and set(inventory) == set(range(28))
        assert all(len(hand) <= 7 for hand in state.hands)
        assert 0 <= state.current_player < 4 and 0 <= state.consecutive_passes <= 4
        assert (state.left is None) == (state.right is None) == (not state.played)
        if state.left is not None:
            assert 0 <= state.left <= 6 and state.right is not None and 0 <= state.right <= 6
        for player in range(4):
            assert state.void_suits[player] <= set(range(7))
            assert all(
                not (state.void_suits[player] & set(TILES[t]))
                for t in state.hands[player]
            )
        assert state.terminated == (state.terminal_reason is not None)
        if not state.played:
            assert state.last_placer is None
        if state.terminated and self.ruleset == RULESET_V2:
            assert state.winner_team in (0, 1), "v2 has no draws"
        if not state.terminated:
            assert all(state.hands)
