import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from domino.observation import OBS_VERSION
from domino.rules import ACTION_VERSION, RULESET_VERSION
from domino.types import PlayerObservation, PublicEvent

SCHEMA_VERSION = "human_decision_v1"


def make_record(
    view: PlayerObservation, action: int, match_id: str, ply: int, seat: int,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "ruleset_version": RULESET_VERSION,
        "obs_version": OBS_VERSION, "action_version": ACTION_VERSION,
        "match_id": match_id, "hand_id": match_id + "_01", "ply": ply,
        "seat": seat, "team": seat % 2, "controller": "human",
        "observation": view["observation"].tolist(),
        "action_mask": view["action_mask"].tolist(), "action": action,
        "terminal_outcome": None, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "consent_for_training": True,
    }


class HumanLogger:
    def __init__(self, root: str | Path, match_id: str, seed: int) -> None:
        self.directory = Path(root) / match_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.match_id = match_id
        self._append("metadata.jsonl", {
            "match_id": match_id, "hand_id": match_id + "_01",
            "ruleset_version": RULESET_VERSION, "seed": seed,
        })

    def _append(self, filename: str, record: dict) -> None:
        with (self.directory / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def decision(self, record: dict) -> None:
        self._append("decisions.jsonl", record)

    def event(self, event: PublicEvent) -> None:
        self._append("events.jsonl", asdict(event))
