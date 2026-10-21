import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from domino.engine import DominoEngine
from domino.observation import OBS_VERSION, validate_visible
from domino.rules import ACTION_VERSION, RULESET_VERSION, legal_action_mask
from human.logger import SCHEMA_VERSION


def validate_record(record: dict) -> dict:
    if not isinstance(record, dict):
        raise ValueError("A decision must be a JSON object")
    versions = {
        "schema_version": SCHEMA_VERSION, "ruleset_version": RULESET_VERSION,
        "obs_version": OBS_VERSION, "action_version": ACTION_VERSION,
    }
    for key, expected in versions.items():
        if record.get(key) != expected:
            raise ValueError(f"Incompatible {key}")
    if record.get("consent_for_training") is not True or record.get("controller") != "human":
        raise ValueError("Missing consent or nonhuman demonstration")
    for key in ("match_id", "hand_id", "timestamp_utc"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError(f"Missing {key}")
    from datetime import datetime
    timestamp = datetime.fromisoformat(record["timestamp_utc"])
    if timestamp.tzinfo is None:
        raise ValueError("Timestamp must include timezone")
    for key, upper in (("seat", 3), ("action", 56), ("ply", 100)):
        if type(record.get(key)) is not int or not 0 <= record[key] <= upper:
            raise ValueError(f"Invalid {key}")
    if type(record.get("team")) is not int or record["team"] != record["seat"] % 2:
        raise ValueError("Team/seat mismatch")
    raw_obs, raw_mask = record.get("observation"), record.get("action_mask")
    if not isinstance(raw_obs, list) or any(type(v) not in (int, float) for v in raw_obs):
        raise ValueError("Observation must be a numeric array")
    if not isinstance(raw_mask, list) or any(type(v) not in (int, float, bool) or v not in (0, 1) for v in raw_mask):
        raise ValueError("Mask must contain Boolean-like values")
    obs = np.asarray(raw_obs, dtype=np.float32)
    mask = np.asarray(raw_mask, dtype=np.bool_)
    validate_visible(obs, mask)
    if not mask[record["action"]]:
        raise ValueError("Selected action is masked")
    if not np.isin(obs[:72], [0, 1]).all() or not np.isin(obs[76:], [0, 1]).all():
        raise ValueError("Binary features contain fractional values")
    if obs[56:64].sum() != 1 or obs[64:72].sum() != 1:
        raise ValueError("Endpoints must be one-hot")
    counts = obs[72:76] * 7
    if not np.allclose(counts, np.rint(counts), atol=1e-6):
        raise ValueError("Counts must encode integer hand sizes")
    hand = set(map(int, np.flatnonzero(obs[:28])))
    if len(hand) != round(float(counts[0])) or (obs[:28] * obs[28:56]).any():
        raise ValueError("Own-hand count or played tile contradiction")
    if int(round(float(counts.sum()))) + int(obs[28:56].sum()) != 28:
        raise ValueError("Tile conservation violated")
    left, right = int(obs[56:64].argmax()), int(obs[64:72].argmax())
    if (left == 7) != (right == 7) or (left == 7) != (not obs[28:56].any()):
        raise ValueError("Board/played mask mismatch")
    expected_mask = legal_action_mask(hand, None if left == 7 else left, None if right == 7 else right)
    if not np.array_equal(mask, expected_mask):
        raise ValueError("Mask does not match the pre-action own hand and board")
    return record


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_directory(source: str | Path, output: str | Path) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_dir():
        raise ValueError("Input must be a directory of collected sessions")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Validated output must be separate from raw input")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory for a new validated dataset")
    revoked_path = source / "revoked_matches.json"
    revoked = set(json.loads(revoked_path.read_text()) if revoked_path.exists() else [])
    accepted, quarantined = [], []
    for decision_path in sorted(source.glob("*/decisions.jsonl")):
        try:
            metadata = read_jsonl(decision_path.parent / "metadata.jsonl")
            if len(metadata) != 1 or metadata[0]["ruleset_version"] != RULESET_VERSION:
                raise ValueError("Invalid replay metadata")
            metadata = metadata[0]
            if metadata["match_id"] in revoked:
                raise ValueError("Training consent revoked")
            engine = DominoEngine()
            engine.reset(metadata["seed"])
            snapshots = {}
            for expected_event in read_jsonl(decision_path.parent / "events.jsonl"):
                ply = len(engine.state.history)
                player = engine.state.current_player
                snapshots[ply, player] = engine.observe(player)
                event = engine.step(expected_event["action"])
                if asdict(event) != expected_event:
                    raise ValueError("Public event fails deterministic replay")
            seen, validated = {}, []
            for record in read_jsonl(decision_path):
                validate_record(record)
                if record["match_id"] != metadata["match_id"] or record["hand_id"] != metadata["hand_id"]:
                    raise ValueError("Decision has mismatched match/hand identity")
                key = record["hand_id"], record["ply"], record["seat"]
                if key in seen:
                    if seen[key] != record:
                        raise ValueError("Conflicting duplicate event")
                    continue
                seen[key] = record
                snapshot = snapshots.get((record["ply"], record["seat"]))
                if snapshot is None:
                    raise ValueError("Mismatched ply or player")
                if not np.array_equal(snapshot["observation"], np.asarray(record["observation"], dtype=np.float32)):
                    raise ValueError("Observation is not the reconstructed pre-action state")
                if not np.array_equal(snapshot["action_mask"], record["action_mask"]):
                    raise ValueError("Mask does not match replay")
                actual_event = engine.state.history[record["ply"]]
                if actual_event.action != record["action"]:
                    raise ValueError("Action does not match the accepted public event")
                validated.append(record)
            accepted.extend(validated)
        except (ValueError, KeyError, TypeError, OSError, AssertionError) as error:
            quarantined.append({"session": decision_path.parent.name, "error": str(error)})
    output.mkdir(parents=True, exist_ok=True)
    from infra.telemetry import write_json
    with (output / "decisions.jsonl").open("w", encoding="utf-8") as stream:
        for record in accepted:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    report = {
        "accepted": len(accepted), "quarantined_sessions": quarantined,
        "source_root": str(source), "schema_version": SCHEMA_VERSION,
        "decisions_sha256": hashlib.sha256((output / "decisions.jsonl").read_bytes()).hexdigest(),
    }
    write_json(output / "manifest.json", report)
    return report
