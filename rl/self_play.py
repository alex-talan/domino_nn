from pathlib import Path

import numpy as np

from agents.base import DominoAgent
from agents.neural_agent import NeuralAgent
from rl.curriculum import scripted_opponent


class OpponentSchedule:
    def __init__(self, config: dict, rng: np.random.Generator, stage: str) -> None:
        self.config = config
        self.rng = rng
        self.stage = stage
        self.archive: list[str] = []
        self._cache: dict[str, NeuralAgent] = {}

    def __call__(self, episode: int) -> tuple[list[DominoAgent | None], dict]:
        mode = "scripted"
        if self.config["training"]["mode"] == "self_play":
            settings = self.config["self_play"]
            mode = str(self.rng.choice(
                ["current", "archive", "scripted"],
                p=[settings[f"current_vs_{kind}_probability"] for kind in ("current", "archive", "scripted")],
            ))
        team = episode % 2
        if mode == "current":
            return [None] * 4, {"match_type": mode, "learner_team": "both", "opponent_ids": ["current"] * 4}
        if mode == "archive":
            if not self.archive:
                raise ValueError("Historical self-play requires a bootstrap archive")
            path = str(self.rng.choice(self.archive))
            if path not in self._cache:
                self._cache[path] = NeuralAgent.from_checkpoint(
                    path, ruleset=self.config["rules"]["ruleset_version"],
                )
            opponents = [self._cache[path]] * 2
            names = [Path(path).name] * 2
        else:
            sampling = self.config["scripted"]["sampling"]
            epsilon = self.config["scripted"]["epsilon_random"]
            curriculum_set = self.config["scripted"].get("curriculum_set", "standard")
            name, opponent = scripted_opponent(self.stage, self.rng, epsilon, curriculum_set)
            names, opponents = [name, name], [opponent, opponent]
            if sampling == "per_seat":
                names[1], opponents[1] = scripted_opponent(self.stage, self.rng, epsilon, curriculum_set)
            elif sampling != "per_team":
                raise ValueError("scripted.sampling must be per_team or per_seat")
        controllers: list[DominoAgent | None] = [None] * 4
        for index, player in enumerate(range(1 - team, 4, 2)):
            controllers[player] = opponents[index]
        return controllers, {"match_type": mode, "learner_team": team, "opponent_ids": names}

    def add_archive(self, path: str | Path) -> None:
        self.archive.append(str(Path(path).resolve()))
        self.archive = self.archive[-self.config["self_play"]["archive_max_checkpoints"]:]
        self._cache = {key: value for key, value in self._cache.items() if key in self.archive}
