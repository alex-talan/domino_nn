from dataclasses import dataclass

from domino.engine import DominoEngine
from domino.rewards import terminal_rewards
from domino.rules import RULESET_VERSION
from domino.types import PlayerObservation, PublicEvent


@dataclass(frozen=True)
class StepResult:
    actor: int
    next_actor: int | None
    event: PublicEvent
    terminated: bool
    rewards: list[float] | None


class DominoTurnEnv:
    def __init__(self, ruleset: str = RULESET_VERSION, *, debug: bool = True) -> None:
        self.engine = DominoEngine(ruleset, debug=debug)

    def reset(self, seed: int | None = None) -> PlayerObservation:
        self.engine.reset(seed)
        return self.observe(self.current_player())

    def current_player(self) -> int:
        if self.is_terminal():
            raise ValueError("Terminal hand has no next actor")
        return self.engine.state.current_player

    def observe(self, player: int) -> PlayerObservation:
        return self.engine.observe(player)

    def step(self, action_id: int) -> StepResult:
        event = self.engine.step(action_id)
        done = self.is_terminal()
        return StepResult(
            event.player, None if done else self.current_player(),
            event, done, self.terminal_rewards(),
        )

    def is_terminal(self) -> bool:
        return self.engine.state.terminated

    def terminal_rewards(self) -> list[float] | None:
        return terminal_rewards(self.engine.state.winner_team) if self.is_terminal() else None
