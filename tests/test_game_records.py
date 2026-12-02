"""T25: Master game records replay exactly on the ruleset-v2 engine."""
import copy

from agents.master_strategies import MasterGreedyAgent
from domino.engine import DominoEngine
from domino.rules import RULESET_V2
from scripts.validate_game_records import replay_record


def record_from_engine(seed: int) -> dict:
    engine = DominoEngine(RULESET_V2)
    engine.reset(seed)
    hands = [sorted(hand) for hand in engine.state.hands]
    agent = MasterGreedyAgent(seed)
    turns = []
    while not engine.state.terminated:
        player = engine.state.current_player
        visible = engine.observe(player)
        before = (engine.state.left, engine.state.right)
        event = engine.step(agent.select_action(visible["observation"], visible["action_mask"]))
        turns.append({
            "turn": len(turns) + 1, "player": f"p{player}",
            "tile": -1 if event.tile_id is None else event.tile_id,
            "position": {"LEFT": "head", "RIGHT": "tail", "PASS": ""}[event.side], "accepted": True,
            "reason": None, "head_before": before[0], "tail_before": before[1],
            "head_after": engine.state.left, "tail_after": engine.state.right,
        })
    result = engine.result()
    blocked = result.terminal_reason == "BLOCK"
    return {
        "schema": "domino_game_record_v1", "hands": hands, "turns": turns,
        "outcome": {
            "reason": "blocked" if blocked else "domino", "winning_team": result.winner_team,
            "blocker": f"p{result.blocker}" if blocked else None,
            "blocker_pips": result.compared_pips[0] if blocked else None,
            "next_player_pips": result.compared_pips[1] if blocked else None,
            "disqualified": [], "final_hands": [sorted(hand) for hand in engine.state.hands],
        },
    }


def test_records_replay_and_tampering_is_detected() -> None:
    records = [record_from_engine(seed) for seed in range(400)]
    records = [r for r in records if 27 in r["hands"][0]]
    assert any(r["outcome"]["reason"] == "blocked" for r in records)
    assert all(replay_record(r) is None for r in records)

    blocked = next(r for r in records if r["outcome"]["reason"] == "blocked")
    tampered = copy.deepcopy(blocked)
    tampered["outcome"]["winning_team"] = 1 - tampered["outcome"]["winning_team"]
    assert "outcome differs" in replay_record(tampered)
    tampered = copy.deepcopy(records[0])
    tampered["turns"][1]["head_after"] = 9
    assert "ends after differ" in replay_record(tampered)
    tampered = copy.deepcopy(records[0])
    tampered["turns"][1]["player"] = "p2"
    assert "out of turn" in replay_record(tampered)
