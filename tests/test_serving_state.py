"""T15/T16: rebuilding the policy input from Master `/play` payloads."""
import numpy as np
import pytest

from agents.blocking_agent import BlockingAgent
from agents.greedy_agent import GreedyPipAgent
from agents.master_strategies import MasterGreedyAgent, MasterRandomAgent
from agents.partner_agent import PartnerAwareAgent
from agents.random_agent import RandomLegalAgent
from agents.suit_control_agent import SuitControlAgent
from domino.engine import DominoEngine
from domino.rules import RULESET_V2
from serving.master_state import (
    InvalidMasterState, MasterTurn, action_to_move, is_legal_master_move, reconstruct,
)

AGENTS = [RandomLegalAgent, GreedyPipAgent, SuitControlAgent, BlockingAgent, PartnerAwareAgent,
          MasterGreedyAgent, MasterRandomAgent]


class MasterView:
    """Tracks what the Master would send while an engine hand is played."""

    def __init__(self) -> None:
        self.table: list[int] = []
        self.histories: list[list[int]] = [[], [], [], []]

    def record(self, player: int, action: int) -> None:
        tile, position = action_to_move(action)
        self.histories[player].append(tile)
        if tile == -1:
            return
        if not self.table or position == "tail":
            self.table.append(tile)
        else:
            self.table.insert(0, tile)

    def turn(self, engine: DominoEngine, hidden: set[int] = frozenset()) -> MasterTurn:
        state = engine.state
        player = state.current_player
        rng = np.random.default_rng(len(state.history))
        hand = [int(t) for t in rng.permutation(sorted(state.hands[player]))]  # Master order is arbitrary
        histories = [None if seat in hidden else history for seat, history in enumerate(self.histories)]
        return MasterTurn.from_payload(
            self.table, state.left, state.right, histories, f"p{player}", hand,
        )


def play_hand(seed: int, ruleset: str, visit) -> None:
    engine = DominoEngine(ruleset)
    engine.reset(seed)
    agents = [AGENTS[(seed + seat) % len(AGENTS)](seed * 4 + seat) for seat in range(4)]
    view = MasterView()
    # The Master always seats the double-six holder as p0; rotate seats to match.
    while not engine.state.terminated:
        player = engine.state.current_player
        visible = engine.observe(player)
        visit(engine, view, visible)
        action = agents[player].select_action(visible["observation"], visible["action_mask"])
        engine.step(action)
        view.record(player, action)


def rotate_to_master_seats(engine: DominoEngine) -> bool:
    return 27 in engine.state.hands[0]


@pytest.mark.parametrize("ruleset", ["double_six_partnership_v1", RULESET_V2])
def test_rebuilt_input_is_identical_to_the_engine_observation(ruleset) -> None:
    checked = 0
    hands = 0
    for seed in range(4000):
        engine = DominoEngine(ruleset)
        engine.reset(seed)
        if not rotate_to_master_seats(engine):
            continue  # the Master deals [6|6] to p0; keep only such deals
        hands += 1

        def visit(engine, view, visible) -> None:
            nonlocal checked
            rebuilt = reconstruct(view.turn(engine))
            np.testing.assert_array_equal(rebuilt.observation, visible["observation"])
            np.testing.assert_array_equal(rebuilt.action_mask, visible["action_mask"])
            checked += 1

        play_hand(seed, ruleset, visit)
    assert hands > 900 and checked > 20_000


def test_lost_histories_only_remove_deductions() -> None:
    """With a null history the replay branches; deductions stay sound (subset of the truth)."""
    branched = 0
    for seed in range(600):
        engine = DominoEngine()
        engine.reset(seed)
        if not rotate_to_master_seats(engine):
            continue

        def visit(engine, view, visible) -> None:
            nonlocal branched
            player = engine.state.current_player
            for hidden in range(4):
                if hidden == player or not engine.state.played:
                    continue
                rebuilt = reconstruct(view.turn(engine, {hidden}))
                assert rebuilt.tile_counts[hidden] == 0
                for seat in range(4):
                    if seat != hidden:
                        assert rebuilt.void_suits[seat] <= engine.state.void_suits[seat]
                branched += 1

        play_hand(seed, "double_six_partnership_v1", visit)
    assert branched > 5_000


def turn(**overrides) -> MasterTurn:
    payload = {
        "table": [27, 26], "head": 6, "tail": 5, "histories": [[27], [26], [], []],
        "to_play": "p2", "your_tiles": [25, 8, 1, 16, 22, 6, 12],
    }
    payload.update(overrides)
    return MasterTurn.from_payload(**payload)


def test_spec_example_and_pass_deductions() -> None:
    rebuilt = reconstruct(turn())
    assert rebuilt.tile_counts == (6, 6, 7, 7)
    assert rebuilt.void_suits == (frozenset(),) * 4
    # p2, p3 and p0 passed on ends 6|5, so 5 and 6 are known missing for them, not for p1.
    rebuilt = reconstruct(turn(
        histories=[[27, -1], [26], [-1], [-1]], to_play="p1", your_tiles=[0, 1, 2, 3, 4, 7],
    ))
    assert rebuilt.void_suits == (frozenset({5, 6}), frozenset(), frozenset({5, 6}), frozenset({5, 6}))


def test_head_side_placements_are_read_from_the_spatial_order() -> None:
    # p1 played (5,6) at head: the table is [26, 27] with ends 5|6.
    rebuilt = reconstruct(turn(table=[26, 27], head=5, tail=6))
    assert rebuilt.tile_counts == (6, 6, 7, 7)


@pytest.mark.parametrize(
    "overrides",
    [
        {"head": 6, "tail": 4},  # ends do not match the chain
        {"table": [27, 3], "tail": 0, "histories": [[27], [3], [], []]},  # (0,3) does not touch 6
        {"histories": [[27], [25], [], []]},  # history tile not on the table
        {"your_tiles": [25, 8, 1, 16, 22, 6]},  # hand size disagrees with the history
        {"table": [26], "head": 5, "tail": 6, "histories": [[], [26], [], []]},  # no opening tile
        {"histories": [[27], [], [26], []], "to_play": "p3", "your_tiles": [0, 1, 2, 3, 4, 5, 7]},  # p1 skipped a turn
    ],
)
def test_inconsistent_requests_are_rejected(overrides) -> None:
    with pytest.raises(InvalidMasterState):
        reconstruct(turn(**overrides))


def test_opening_and_master_legality() -> None:
    opening = MasterTurn.from_payload([], None, None, [[], [], [], []], "p0", [3, 14, 27, 0, 7, 19, 11])
    rebuilt = reconstruct(opening)
    assert np.flatnonzero(rebuilt.action_mask).tolist() == [27]
    assert action_to_move(27) == (27, "head")
    assert is_legal_master_move(opening, 27, "head")
    with pytest.raises(InvalidMasterState):
        reconstruct(MasterTurn.from_payload([], None, None, [[], [], [], []], "p1", [27]))
    later = turn()
    assert action_to_move(26 + 28) == (26, "tail") and action_to_move(56) == (-1, "")
    assert is_legal_master_move(later, 25, "tail")  # (5,5) on tail 5
    assert not is_legal_master_move(later, 25, "head")
    assert not is_legal_master_move(later, -1, "")  # a tile is playable, so a pass is cheating
    assert not is_legal_master_move(later, 0, "head")  # not in hand
