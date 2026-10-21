from collections.abc import Iterable

from domino.engine import DominoEngine
from domino.rules import RULESET_VERSION


def replay(seed: int, actions: Iterable[int], ruleset_version: str = RULESET_VERSION) -> DominoEngine:
    engine = DominoEngine(ruleset_version)
    engine.reset(seed)
    for action in actions:
        engine.step(action)
    return engine
