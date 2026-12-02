import numpy as np

from agents.base import DominoAgent
from agents.blocking_agent import BlockingAgent
from agents.greedy_agent import GreedyPipAgent
from agents.master_strategies import MasterGreedyAgent, MasterRandomAgent
from agents.partner_agent import PartnerAwareAgent
from agents.random_agent import RandomLegalAgent
from agents.suit_control_agent import SuitControlAgent

AGENT_TYPES = {
    "random": RandomLegalAgent, "greedy": GreedyPipAgent, "suit": SuitControlAgent,
    "blocking": BlockingAgent, "partner": PartnerAwareAgent,
    # Copies of the Players API strategies used through the Master (spec §11.5).
    "master_greedy": MasterGreedyAgent, "master_random": MasterRandomAgent,
}
# Weights follow AGENT_TYPES order. The trailing zeros keep the standard stages'
# sampling identical to the original five-agent curriculum.
CURRICULA = {
    "C0": [1, 0, 0, 0, 0, 0, 0], "C1": [.5, .5, 0, 0, 0, 0, 0],
    "C2": [.2, .25, .3, .25, 0, 0, 0], "C3": [.1, .2, .25, .25, .2, 0, 0],
    "C4": [.1, .2, .25, .25, .2, 0, 0],
}
# `scripted.curriculum_set: master` mixes in the Players API strategies at every stage.
MASTER_CURRICULA = {
    "C0": [.5, 0, 0, 0, 0, 0, .5], "C1": [.25, .25, 0, 0, 0, .25, .25],
    "C2": [.1, .15, .2, .15, 0, .2, .2], "C3": [.05, .1, .2, .2, .15, .15, .15],
    "C4": [.05, .1, .2, .2, .15, .15, .15],
}
CURRICULUM_SETS = {"standard": CURRICULA, "master": MASTER_CURRICULA}


def scripted_opponent(
    stage: str, rng: np.random.Generator, epsilon: float = 0, curriculum_set: str = "standard",
) -> tuple[str, DominoAgent]:
    curricula = CURRICULUM_SETS.get(curriculum_set)
    if curricula is None:
        raise ValueError(f"Unknown curriculum set {curriculum_set}")
    if stage not in curricula:
        raise ValueError(f"Unknown curriculum {stage}")
    name = str(rng.choice(list(AGENT_TYPES), p=curricula[stage]))
    seed = int(rng.integers(2**31))
    kind = AGENT_TYPES[name]
    agent = kind(seed) if name == "random" else kind(seed, epsilon)
    return name, agent
