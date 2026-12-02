"""T30-T32: learner mode and PPO through a Master, with a Python stand-in for the Master.

The stand-in plays ruleset-v2 engine hands and calls the learner/archive endpoints over
real HTTP with the Master's exact payloads (domino-master.md Step 5, including the `/end`
`player`/`reason` fields). Seats whose endpoint is `local://greedy` are played in process.
"""
import json
import socket
import urllib.request
import uuid
import numpy as np
import pytest

from agents.master_strategies import MasterGreedyAgent
from domino.engine import DominoEngine
from domino.rules import PASS_ACTION, RULESET_V2
from infra.checkpoints import load_checkpoint
from infra.config import load_config
from rl.http_trainer import batch_mapping, train_http, validate_http_config
from serving.learner import TrajectoryCollector
from serving.models import EndRequest, PlayRequest
from serving.app import Decision


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def post(url: str, payload: dict) -> dict | None:
    request = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
    return json.loads(body) if body else None


class FakeMaster:
    """Minimal Master: seeded deals with [6|6] at p0, turns, /end with team results."""

    def __init__(self) -> None:
        self.games = 0
        self.seen_endpoints: list[list[str]] = []

    def __call__(self, master_url: str, games: int, seed: int, endpoints: list[str]) -> None:
        self.seen_endpoints.append(endpoints)
        candidate = seed * 1000
        for _ in range(games):
            engine = DominoEngine(RULESET_V2)
            while True:
                engine.reset(candidate)
                candidate += 1
                if 27 in engine.state.hands[0]:
                    break
            self.play(engine, endpoints)
            self.games += 1

    @staticmethod
    def play(engine: DominoEngine, endpoints: list[str]) -> None:
        game_id, table, histories, turn = str(uuid.uuid4()), [], [[], [], [], []], 0
        local = MasterGreedyAgent(engine.seed)
        while not engine.state.terminated:
            turn += 1
            seat = engine.state.current_player
            if endpoints[seat] == "local://greedy":
                visible = engine.observe(seat)
                action = local.select_action(visible["observation"], visible["action_mask"])
            else:
                move = post(f"{endpoints[seat]}/play", {
                    "game_id": game_id, "turn": turn, "table": table, "head": engine.state.left,
                    "tail": engine.state.right, "p0": histories[0], "p1": histories[1],
                    "p2": histories[2], "p3": histories[3], "to_play": f"p{seat}",
                    "your_tiles": sorted(engine.state.hands[seat]),
                })
                action = PASS_ACTION if move["tile"] == -1 else move["tile"] + (28 if move["position"] == "tail" else 0)
            event = engine.step(action)
            histories[seat].append(-1 if event.tile_id is None else event.tile_id)
            if event.tile_id is not None and (event.side == "RIGHT" or not table):
                table.append(event.tile_id)
            elif event.tile_id is not None:
                table.insert(0, event.tile_id)
        result = engine.result()
        for seat, endpoint in enumerate(endpoints):
            if endpoint != "local://greedy":
                post(f"{endpoint}/end", {
                    "win": seat % 2 == result.winner_team, "your_tiles": sorted(engine.state.hands[seat]),
                    "game_id": game_id, "turn": turn, "player": f"p{seat}",
                    "reason": "domino" if result.terminal_reason == "EMPTY_HAND" else "blocked",
                    "winning_team": f"Team{result.winner_team}",
                })


def http_config(tmp_path, **mix) -> dict:
    config = load_config("configs/http_smoke_v2.yaml")
    config["logging"]["output_dir"] = str(tmp_path / "runs")
    config["logging"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    config["evaluation"]["hands_per_major_opponent"] = 4
    config["ppo"]["rollout_learner_decisions"] = 96
    settings = config["http_training"]
    settings.update(learner_port=free_port(), archive_port=free_port(), games_per_batch=3,
                    opponent_pools=[["local://greedy"] * 4])
    settings["mix"] = {"scripted": 1.0, "self_play": 0.0, "archive": 0.0, **mix}
    return config


def test_ppo_through_a_master_completes_updates_and_checkpoints(tmp_path) -> None:
    master = FakeMaster()
    path = train_http(http_config(tmp_path), "http_run", batch_runner=master)
    saved = load_checkpoint(path, ruleset=RULESET_V2)
    assert saved["global_update"] == 2 and saved["total_learner_decisions"] >= 192
    metrics = [json.loads(line) for line in (tmp_path / "runs/http_run/metrics.jsonl").read_text().splitlines()]
    assert [m["training/update"] for m in metrics] == [1, 2]
    assert all(m["transport"] == "master_http" and m["rollout/trajectories"] > 0 for m in metrics)
    # The learner team alternates: learner URLs on even seats, then on odd seats.
    learner_seats = [{s for s, e in enumerate(mapping) if e.startswith("http")} for mapping in master.seen_endpoints]
    assert learner_seats[0] == {0, 2} and learner_seats[1] == {1, 3}


def test_self_play_and_archive_mixtures(tmp_path) -> None:
    master = FakeMaster()
    config = http_config(tmp_path, scripted=0.0, self_play=1.0, archive=1.0)
    train_http(config, "mixed", batch_runner=master)
    kinds = {tuple(e.startswith("http") for e in mapping) for mapping in master.seen_endpoints}
    assert (True, True, True, True) in kinds  # self-play and archive batches use only HTTP seats
    archive_port = str(config["http_training"]["archive_port"])
    assert any(any(archive_port in e for e in mapping) for mapping in master.seen_endpoints)


def test_mapping_and_config_validation(tmp_path) -> None:
    pool = ["o0", "o1", "o2", "o3"]
    assert batch_mapping("scripted", 0, "L", "A", pool) == ["L", "o1", "L", "o3"]
    assert batch_mapping("scripted", 1, "L", "A", pool) == ["o0", "L", "o2", "L"]
    assert batch_mapping("self_play", 1, "L", "A", pool) == ["L"] * 4
    assert batch_mapping("archive", 0, "L", "A", pool) == ["L", "A", "L", "A"]
    config = http_config(tmp_path)
    config["rules"]["ruleset_version"] = "double_six_partnership_v1"
    with pytest.raises(ValueError, match="v2"):
        validate_http_config(config)
    config = http_config(tmp_path)
    config["http_training"]["opponent_pools"] = [["only", "three", "seats"]]
    with pytest.raises(ValueError):
        validate_http_config(config)


def decision(version: str = "v1", action: int = 27) -> Decision:
    mask = np.zeros(57, dtype=bool)
    mask[action] = True
    observation = np.zeros(104, dtype=np.float32)
    return Decision(observation, mask, action, -0.1, 0.2, version)


def play_request(game_id: str | None) -> PlayRequest:
    return PlayRequest(table=[], head=None, tail=None, p0=[], p1=[], p2=[], p3=[], to_play="p0",
                       your_tiles=[27], game_id=game_id)


def test_collector_rewards_and_discards() -> None:
    collector = TrajectoryCollector()
    game = str(uuid.uuid4())
    collector.record(play_request(game), 0, decision())
    collector.record(play_request(game), 0, decision())
    collector.record(play_request(None), 0, decision())  # no game id: never a sample
    other = str(uuid.uuid4())
    collector.record(play_request(other), 2, decision())  # never receives /end
    stale = str(uuid.uuid4())
    collector.record(play_request(stale), 1, decision(version="old"))
    collector.finish(None, EndRequest(win=True, game_id=game, player="p0", reason="domino"))
    collector.finish(None, EndRequest(win=False, game_id=stale, player="p1", reason="blocked"))
    voided = str(uuid.uuid4())
    collector.record(play_request(voided), 3, decision())
    collector.finish(None, EndRequest(win=False, game_id=voided, player="p3", reason="no_contest"))
    assert collector.decisions("v1") == 2
    trajectories, episodes = collector.drain("v1")
    assert len(trajectories) == 1 and len(trajectories[0]) == 2
    assert [t.done for t in trajectories[0]] == [False, True]
    assert trajectories[0][-1].reward == 1.0 and episodes[0]["seat"] == 0
    assert collector.dropped == 1 + 1 + 1  # no game id, no-contest, unfinished
    assert collector.drain("v1") == ([], [])
    # Without `player` the endpoint's fixed seat is used.
    collector.record(play_request(game), 1, decision())
    collector.finish(1, EndRequest(win=False, game_id=game))
    trajectories, _ = collector.drain("v1")
    assert trajectories[0][-1].reward == -1.0
    assert trajectories[0][-1].player == 1
