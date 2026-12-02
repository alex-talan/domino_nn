"""Ruleset double_six_partnership_v2: blocked hands compare the blocker with the next seat."""
import pytest

from agents.greedy_agent import GreedyPipAgent
from agents.random_agent import RandomLegalAgent
from domino.engine import DominoEngine
from domino.env_adapter import DominoTurnEnv
from domino.replay import replay
from domino.rules import PASS_ACTION, RULESET_V1, RULESET_V2
from domino.types import GameState

# Every tile containing a 6 is on the board and the ends are 6|6, so nobody can play.
SIX_TILES = {6, 12, 17, 21, 24, 26, 27}


def blocked_engine(ruleset: str, hands: list[list[int]], blocker: int) -> DominoEngine:
    """An engine one pass away from a block: three passes after `blocker` placed the last tile."""
    assert sorted(t for hand in hands for t in hand) == sorted(set(range(28)) - SIX_TILES)
    engine = DominoEngine(ruleset)
    engine.reset(0)
    engine._state = GameState(
        hands=[set(hand) for hand in hands], current_player=blocker, left=6, right=6,
        played=set(SIX_TILES), void_suits=[{6} for _ in range(4)], consecutive_passes=3,
        last_placer=blocker,
    )
    engine.assert_invariants()
    return engine


# Seat pips: p0=28, p1=42, p2=15, p3=20.
HANDS = [[13, 14, 15, 16, 18], [19, 20, 22, 23, 25], [0, 1, 2, 3, 4, 5], [7, 8, 9, 10, 11]]
# Seat pips: p0=29, p1=17, p2=17, p3=42 (p1 and p2 tie).
TIE_HANDS = [[11, 13, 15, 16, 18], [8, 9, 10, 14], [0, 1, 2, 3, 4, 5, 7], [19, 20, 22, 23, 25]]


@pytest.mark.parametrize(
    ("hands", "blocker", "v2_winner", "v2_compared", "v1_winner"),
    [
        (HANDS, 0, 0, (28, 42), 0),  # blocker has fewer pips
        (HANDS, 1, 0, (42, 15), 0),  # next seat has fewer pips: their team wins
        (HANDS, 3, 1, (20, 28), 0),  # p3 blocks against p0, wrapping; v1 team sums disagree
        (TIE_HANDS, 1, 1, (17, 17), 0),  # tie goes to the blocker's team; v1 disagrees
    ],
)
def test_block_resolution_v2_vs_v1(hands, blocker, v2_winner, v2_compared, v1_winner) -> None:
    v2 = blocked_engine(RULESET_V2, hands, blocker)
    v2.step(PASS_ACTION)
    result = v2.result()
    assert result is not None and result.terminal_reason == "BLOCK"
    assert result.winner_team == v2_winner
    assert result.blocker == blocker and result.compared_pips == v2_compared

    v1 = blocked_engine(RULESET_V1, hands, blocker)
    v1.step(PASS_ACTION)
    assert v1.result().winner_team == v1_winner
    assert v1.result().blocker is None


def test_unknown_ruleset_is_rejected() -> None:
    with pytest.raises(ValueError):
        DominoEngine("double_six_partnership_v9")


@pytest.mark.parametrize("agent_type", [RandomLegalAgent, GreedyPipAgent])
def test_v2_hands_complete_replay_and_never_draw(agent_type) -> None:
    blocks = 0
    for seed in range(300):
        env = DominoTurnEnv(RULESET_V2)
        env.reset(seed)
        agents = [agent_type(seed * 4 + seat) for seat in range(4)]
        while not env.is_terminal():
            player = env.current_player()
            visible = env.observe(player)
            env.step(agents[player].select_action(visible["observation"], visible["action_mask"]))
        engine = env.engine
        result = engine.result()
        assert result.winner_team in (0, 1)
        assert env.terminal_rewards() in ([1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0])
        if result.terminal_reason == "BLOCK":
            blocks += 1
            blocker, (blocker_pips, next_pips) = result.blocker, result.compared_pips
            assert blocker == engine.state.history[-5].player  # last placement before 4 passes
            expected = blocker % 2 if blocker_pips <= next_pips else (blocker + 1) % 2
            assert result.winner_team == expected
        rebuilt = replay(seed, [e.action for e in engine.state.history], RULESET_V2)
        assert rebuilt.result() == result
    assert blocks > 0
