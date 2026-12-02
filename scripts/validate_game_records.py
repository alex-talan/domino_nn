"""Replay Master game records (`domino_game_record_v1`, master_api `Domino:GameRecordPath`).

Each record without a disqualification is replayed on the DominoRL engine under the
Master-aligned ruleset (double_six_partnership_v2, spec §2.5.1). Every accepted turn must
be legal, the ends before/after must match, and the outcome (reason, winning team,
blocker and compared pips, final hands) must equal the engine's. Records with a
disqualification are counted separately: the engine has no disqualification rule.

    python scripts/validate_game_records.py --input path/to/games.jsonl
"""
import argparse
import json
from pathlib import Path

from domino.engine import DominoEngine
from domino.rules import PASS_ACTION, RULESET_V2, IllegalActionError
from domino.types import GameState


def replay_record(record: dict) -> str | None:
    """Return None when the record replays exactly, otherwise the first mismatch."""
    if record.get("schema") != "domino_game_record_v1":
        return f"unknown schema {record.get('schema')!r}"
    hands = [set(hand) for hand in record["hands"]]
    if 27 not in hands[0]:
        return "p0 does not hold [6|6]"
    engine = DominoEngine(RULESET_V2)
    engine.reset(0)
    engine._state = GameState(hands=hands, current_player=0)
    engine.assert_invariants()
    for turn in record["turns"]:
        seat = int(turn["player"][1])
        if not turn["accepted"]:
            return f"turn {turn['turn']}: rejected move in a game without disqualification"
        if seat != engine.state.current_player:
            return f"turn {turn['turn']}: {turn['player']} played out of turn"
        if (turn["head_before"], turn["tail_before"]) != (engine.state.left, engine.state.right):
            return f"turn {turn['turn']}: ends before differ"
        tile = turn["tile"]
        action = PASS_ACTION if tile == -1 else tile + (28 if turn["position"] == "tail" and engine.state.played else 0)
        try:
            engine.step(action)
        except IllegalActionError as error:
            return f"turn {turn['turn']}: illegal move ({error})"
        if (turn["head_after"], turn["tail_after"]) != (engine.state.left, engine.state.right):
            return f"turn {turn['turn']}: ends after differ"
    result = engine.result()
    if result is None:
        return "the game did not end after the recorded turns"
    outcome = record["outcome"]
    expected_reason = "domino" if result.terminal_reason == "EMPTY_HAND" else "blocked"
    if outcome["reason"] != expected_reason or outcome["winning_team"] != result.winner_team:
        return f"outcome differs: master {outcome['reason']}/{outcome['winning_team']}, engine {expected_reason}/{result.winner_team}"
    if result.terminal_reason == "BLOCK":
        blocker, (blocker_pips, next_pips) = result.blocker, result.compared_pips
        if (outcome["blocker"], outcome["blocker_pips"], outcome["next_player_pips"]) != (f"p{blocker}", blocker_pips, next_pips):
            return "blocked-game adjudication differs"
    if [sorted(hand) for hand in outcome["final_hands"]] != [sorted(hand) for hand in engine.state.hands]:
        return "final hands differ"
    return None


def validate(path: Path) -> dict:
    report = {"records": 0, "replayed": 0, "skipped_disqualification": 0, "mismatches": []}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        report["records"] += 1
        if record["outcome"]["disqualified"]:
            report["skipped_disqualification"] += 1
            continue
        mismatch = replay_record(record)
        if mismatch is None:
            report["replayed"] += 1
        else:
            report["mismatches"].append({"line": line_number, "game_id": record.get("game_id"), "error": mismatch})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    summary = validate(args.input)
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if summary["mismatches"] or summary["replayed"] == 0 else 0)
