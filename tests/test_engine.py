from copy import deepcopy

import numpy as np
import pytest

from agents.blocking_agent import BlockingAgent
from agents.greedy_agent import GreedyPipAgent
from agents.partner_agent import PartnerAwareAgent
from agents.random_agent import RandomLegalAgent
from agents.suit_control_agent import SuitControlAgent
from domino.engine import DominoEngine
from domino.observation import encode_observation, validate_visible
from domino.replay import replay
from domino.rewards import terminal_rewards
from domino.rules import IllegalActionError, action_side, legal_action_mask, new_endpoints
from domino.tiles import TILES, tile_id
from domino.types import GameState


def test_tiles() -> None:
    assert len(TILES) == len(set(TILES)) == 28
    assert TILES[0] == (0, 0) and TILES[27] == (6, 6)
    for a in range(7):
        for b in range(7):
            assert tile_id(a, b) == tile_id(b, a)


@pytest.mark.parametrize("left", range(7))
@pytest.mark.parametrize("right", range(7))
def test_masks_and_orientation(left: int, right: int) -> None:
    for tile, (a, b) in enumerate(TILES):
        mask = legal_action_mask({tile}, left, right)
        assert mask[tile] == (left in (a, b))
        assert mask[tile + 28] == (right in (a, b))
        assert mask[56] == (left not in (a, b) and right not in (a, b))
        for action in np.flatnonzero(mask[:56]):
            ends = new_endpoints(tile, action_side(int(action)), left, right)
            expected = (b if a == left else a, right) if action < 28 else (
                left, b if a == right else a
            )
            assert ends == expected


def test_atomic_rejection_and_opening() -> None:
    engine = DominoEngine()
    engine.reset(123)
    assert [len(hand) for hand in engine.state.hands] == [7] * 4
    assert np.flatnonzero(engine.legal_actions(engine.state.current_player)).tolist() == [27]
    for action in (-1, 57, 56, 55, True, 1.5):
        before = deepcopy(engine.state)
        with pytest.raises(IllegalActionError):
            engine.step(action)
        assert engine.state == before
    engine.step(27)
    assert (engine.state.left, engine.state.right) == (6, 6)


def test_block_and_partnership_scoring() -> None:
    engine = DominoEngine()
    engine.reset(1)
    hands = [{tile_id(1, 1)}, {tile_id(2, 2)}, {tile_id(3, 3)}, {tile_id(1, 3)}]
    engine._state = GameState(
        hands, 0, left=6, right=6, played=set(range(28)) - set.union(*hands)
    )
    for _ in range(4):
        engine.step(56)
    assert engine.result().terminal_reason == "BLOCK"
    assert engine.result().team_pips == (8, 8)
    assert engine.result().winner_team is None
    assert terminal_rewards(None) == [0] * 4
    with pytest.raises(IllegalActionError):
        engine.step(56)


def test_empty_hand_and_pass_reset() -> None:
    engine = DominoEngine()
    engine.reset(2)
    hands = [{tile_id(1, 6)}, {tile_id(2, 2)}, {tile_id(0, 0)}, {tile_id(3, 3)}]
    engine._state = GameState(
        hands, 3, left=6, right=6, played=set(range(28)) - set.union(*hands)
    )
    engine.step(56)
    assert engine.state.consecutive_passes == 1
    engine.step(tile_id(1, 6))
    assert engine.state.consecutive_passes == 0
    assert engine.result().winner_team == 0
    assert terminal_rewards(0) == [1, -1, 1, -1]


@pytest.mark.parametrize("hands,expected_team", [
    ([{tile_id(0, 0)}, {tile_id(2, 2)}, {tile_id(1, 1)}, {tile_id(3, 3)}], 0),
    ([{tile_id(3, 3)}, {tile_id(0, 0)}, {tile_id(2, 2)}, {tile_id(1, 1)}], 1),
])
def test_block_counts_both_teammates(hands: list[set[int]], expected_team: int) -> None:
    engine = DominoEngine()
    engine.reset(3)
    engine._state = GameState(
        hands, 0, left=6, right=6, played=set(range(28)) - set.union(*hands)
    )
    for _ in range(4):
        engine.step(56)
    assert engine.result().winner_team == expected_team


def test_visible_privacy_copies_and_rotation() -> None:
    engine = DominoEngine()
    engine.reset(42)
    player = engine.state.current_player
    view = engine.observe(player)
    validate_visible(view["observation"], view["action_mask"])
    assert view["observation"][63] == view["observation"][71] == 1
    assert np.array_equal(view["observation"][72:76], np.ones(4))
    hidden = [(player + 1) % 4, (player + 2) % 4]
    tiles = [min(engine.state.hands[p]) for p in hidden]
    for p, old, new in zip(hidden, tiles, tiles[::-1]):
        engine.state.hands[p].remove(old)
        engine.state.hands[p].add(new)
    assert np.array_equal(view["observation"], engine.observe(player)["observation"])
    view["observation"][:] = 0
    view["action_mask"][:] = False
    assert engine.observe(player)["action_mask"][27]
    engine.state.void_suits[(player + 2) % 4].add(3)
    vector = encode_observation(engine.state, player)
    assert vector[90 + 3] == 1
    with pytest.raises(ValueError):
        engine.observe((player + 1) % 4)


@pytest.mark.parametrize("agent_type", [
    RandomLegalAgent, GreedyPipAgent, SuitControlAgent, BlockingAgent, PartnerAwareAgent
])
def test_agents_and_replay(agent_type: type) -> None:
    for seed in range(10):
        engine = DominoEngine()
        engine.reset(seed)
        agent = agent_type(seed)
        while not engine.state.terminated:
            visible = engine.observe(engine.state.current_player)
            action = agent.select_action(visible["observation"], visible["action_mask"])
            assert visible["action_mask"][action]
            engine.step(action)
        rebuilt = replay(seed, [event.action for event in engine.state.history])
        assert rebuilt.state == engine.state
        assert rebuilt.result() == engine.result()


def test_heuristic_scores() -> None:
    obs = np.zeros(104, dtype=np.float32)
    hand = {tile_id(1, 6), tile_id(1, 2), tile_id(1, 1)}
    obs[list(hand)] = 1
    obs[62] = obs[70] = 1
    action = tile_id(1, 6)
    assert GreedyPipAgent().score(obs, action) == 7
    assert SuitControlAgent().score(obs, action) == pytest.approx(4.7)
    obs[83 + 1] = obs[83 + 6] = 1
    assert BlockingAgent().score(obs, action) == pytest.approx(10.7)
    obs[90 + 1] = obs[90 + 6] = 1
    assert PartnerAwareAgent().score(obs, action) == pytest.approx(-3.3)
