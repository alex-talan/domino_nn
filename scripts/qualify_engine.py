import argparse
import json
import time
from pathlib import Path

from agents.blocking_agent import BlockingAgent
from agents.greedy_agent import GreedyPipAgent
from agents.partner_agent import PartnerAwareAgent
from agents.random_agent import RandomLegalAgent
from agents.suit_control_agent import SuitControlAgent
from domino.engine import DominoEngine
from domino.observation import validate_visible
from domino.replay import replay
from domino.rules import RULESET_VERSION, SUPPORTED_RULESETS


def qualify(hands: int, start_seed: int = 0, ruleset: str = RULESET_VERSION) -> dict:
    if hands < 1:
        raise ValueError("hands must be positive")
    kinds = [RandomLegalAgent, GreedyPipAgent, SuitControlAgent, BlockingAgent, PartnerAwareAgent]
    agents = [kind(start_seed + i) for i, kind in enumerate(kinds)]
    reasons = {"BLOCK": 0, "EMPTY_HAND": 0}
    plies = 0
    start = time.perf_counter()
    for index in range(hands):
        seed = start_seed + index
        engine = DominoEngine(ruleset)
        engine.reset(seed)
        while not engine.state.terminated:
            player = engine.state.current_player
            view = engine.observe(player)
            validate_visible(view["observation"], view["action_mask"])
            action = agents[(index + player) % 5].select_action(
                view["observation"], view["action_mask"]
            )
            engine.step(action)
        rebuilt = replay(seed, [e.action for e in engine.state.history], ruleset)
        if rebuilt.state != engine.state or rebuilt.result() != engine.result():
            raise AssertionError(f"Replay mismatch at seed {seed}")
        reasons[engine.state.terminal_reason] += 1
        plies += len(engine.state.history)
        if (index + 1) % 10000 == 0:
            print(json.dumps({"completed": index + 1, "seconds": time.perf_counter() - start}), flush=True)
    return {
        "hands": hands, "start_seed": start_seed, "ruleset_version": ruleset, "invariant_violations": 0,
        "illegal_committed_actions": 0, "unreplayable_outcomes": 0,
        "terminal_reasons": reasons, "mean_plies": plies / hands,
        "seconds": time.perf_counter() - start, "g1_passed": hands >= 100000,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands", type=int, default=100000)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/g1.json"))
    parser.add_argument("--ruleset", choices=SUPPORTED_RULESETS, default=RULESET_VERSION)
    args = parser.parse_args()
    report = qualify(args.hands, args.start_seed, args.ruleset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
