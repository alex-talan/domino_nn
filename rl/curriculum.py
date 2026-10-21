import numpy as np

from agents.base import DominoAgent
from agents.blocking_agent import BlockingAgent
from agents.greedy_agent import GreedyPipAgent
from agents.partner_agent import PartnerAwareAgent
from agents.random_agent import RandomLegalAgent
from agents.suit_control_agent import SuitControlAgent

AGENT_TYPES = {
    "random": RandomLegalAgent, "greedy": GreedyPipAgent, "suit": SuitControlAgent,
    "blocking": BlockingAgent, "partner": PartnerAwareAgent,
}
CURRICULA = {
    "C0": [1, 0, 0, 0, 0], "C1": [.5, .5, 0, 0, 0],
    "C2": [.2, .25, .3, .25, 0], "C3": [.1, .2, .25, .25, .2],
    "C4": [.1, .2, .25, .25, .2],
}


def scripted_opponent(stage: str, rng: np.random.Generator, epsilon: float = 0) -> tuple[str, DominoAgent]:
    if stage not in CURRICULA:
        raise ValueError(f"Unknown curriculum {stage}")
    name = str(rng.choice(list(AGENT_TYPES), p=CURRICULA[stage]))
    seed = int(rng.integers(2**31))
    kind = AGENT_TYPES[name]
    agent = kind(seed) if name == "random" else kind(seed, epsilon)
    return name, agent
