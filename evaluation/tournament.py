import hashlib
import time
from collections.abc import Callable, Sequence

import numpy as np

from agents.base import DominoAgent
from agents.neural_agent import NeuralAgent
from domino.engine import DominoEngine
from domino.rules import RULESET_VERSION
from evaluation.metrics import summarize
from evaluation.scenarios import BENCHMARK_OPPONENTS, BENCHMARK_VERSION, evaluation_seeds
from infra.checkpoints import policy_version
from infra.telemetry import source_revision
from rl.curriculum import AGENT_TYPES


def paired_tournament(
    candidate: DominoAgent, opponent_factory: Callable[[int], DominoAgent], seeds: Sequence[int],
    *, ruleset: str = RULESET_VERSION,
) -> dict:
    rewards, plies, blocks, diffs = [], [], [], []
    entropies, legal_counts = [], []
    learner_decisions = 0
    start = time.perf_counter()
    for seed in seeds:
        for learner_team in range(2):
            opponent = opponent_factory(seed)
            engine = DominoEngine(ruleset)
            engine.reset(seed)
            while not engine.state.terminated:
                player = engine.state.current_player
                visible = engine.observe(player)
                agent = candidate if player % 2 == learner_team else opponent
                if player % 2 == learner_team:
                    learner_decisions += 1
                    legal_counts.append(int(visible["action_mask"].sum()))
                if player % 2 == learner_team and isinstance(agent, NeuralAgent):
                    action, entropy = agent.select_action_with_entropy(**visible, deterministic=True)
                    entropies.append(entropy)
                else:
                    action = agent.select_action(
                        visible["observation"], visible["action_mask"],
                        deterministic=player % 2 == learner_team,
                    )
                engine.step(action)
            result = engine.result()
            assert result is not None
            rewards.append(0 if result.winner_team is None else 1 if result.winner_team == learner_team else -1)
            plies.append(len(engine.state.history))
            blocks.append(result.terminal_reason == "BLOCK")
            if result.terminal_reason == "BLOCK":
                diffs.append(result.team_pips[1 - learner_team] - result.team_pips[learner_team])
    summary = summarize(rewards, plies, blocks, diffs)
    elapsed = time.perf_counter() - start
    summary.update(
        hands_per_second=len(rewards) / elapsed,
        learner_decisions_per_second=learner_decisions / elapsed,
        policy_entropy=float(np.mean(entropies)) if entropies else None,
        mean_legal_action_count=float(np.mean(legal_counts)),
    )
    return summary


def benchmark(
    candidate: NeuralAgent, hands: int, *, version: str = BENCHMARK_VERSION,
    seed_file: str | None = None, reference: NeuralAgent | None = None,
    ruleset: str = RULESET_VERSION,
) -> dict:
    if version not in BENCHMARK_OPPONENTS:
        raise ValueError("Unknown benchmark version")
    for agent in (candidate, reference):
        if agent is not None and agent.ruleset not in (None, ruleset):
            raise ValueError(f"Agent trained under {agent.ruleset!r} cannot be benchmarked under {ruleset!r}")
    seeds = evaluation_seeds(hands, seed_file)
    scores = {
        name: paired_tournament(candidate, AGENT_TYPES[name], seeds, ruleset=ruleset)
        for name in BENCHMARK_OPPONENTS[version]
    }
    if reference is not None:
        scores["reference"] = paired_tournament(candidate, lambda _: reference, seeds, ruleset=ruleset)
    return {
        "benchmark_version": version, "ruleset_version": ruleset, "candidate_hash": policy_version(candidate.model),
        "reference_hash": None if reference is None else policy_version(reference.model),
        "source_revision": source_revision(),
        "seeds": list(seeds),
        "seed_hash": hashlib.sha256(",".join(map(str, seeds)).encode()).hexdigest(),
        "deterministic_candidate": True, "opponents": scores,
    }
