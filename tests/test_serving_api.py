"""T17: NN Player API contract, legality and configuration."""
import pytest
import torch
from fastapi.testclient import TestClient

from agents.policy_network import DominoActorCritic
from domino.engine import DominoEngine
from domino.rules import PASS_ACTION, RULESET_V1, RULESET_V2
from infra.checkpoints import save_checkpoint
from infra.config import load_config
from serving.app import create_app
from serving.config import ServingSettings

GAME_ID = "f47ac10b-58cc-4372-a567-0e02b2c3d479"


def make_checkpoint(path, config: str = "configs/smoke_v2.yaml", seed: int = 0):
    torch.manual_seed(seed)
    model = DominoActorCritic()
    save_checkpoint(path, model, torch.optim.Adam(model.parameters()), load_config(config), 0, 0, {}, {})
    return path


@pytest.fixture
def client(tmp_path):
    settings = ServingSettings(make_checkpoint(tmp_path / "v2.pt"), RULESET_V2, deterministic=False)
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def opening(**overrides) -> dict:
    return {"table": [], "head": None, "tail": None, "p0": [], "p1": [], "p2": [], "p3": [],
            "to_play": "p0", "your_tiles": [3, 14, 27, 0, 7, 19, 11], **overrides}


def test_opening_master_payload_and_end(client) -> None:
    response = client.post("/play", json=opening(game_id=GAME_ID, turn=1))
    assert response.status_code == 200
    assert response.json() == {"tile": 27, "position": "head"}
    end = client.post("/end", json={
        "win": True, "your_tiles": [], "game_id": GAME_ID, "turn": 25,
        "player": "p0", "reason": "domino", "winning_team": "Team0",
    })
    assert end.status_code == 200 and end.content == b""
    assert client.post("/end", json={"win": False}).status_code == 200
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["ruleset_version"] == RULESET_V2


@pytest.mark.parametrize(
    "payload",
    [
        opening(to_play="p1"),
        opening(your_tiles=[3, 14, 0]),
        opening(unexpected=1),
        opening(turn=0),
        opening(game_id="nope"),
        opening(your_tiles=[27, 27]),
        {**opening(), "table": [27, 26], "head": 6, "tail": 4, "p0": [27], "p1": [26],
         "to_play": "p2", "your_tiles": [25, 8, 1, 16, 22, 6, 12]},  # ends disagree with the chain
    ],
)
def test_invalid_requests_return_400(client, payload) -> None:
    response = client.post("/play", json=payload)
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


@pytest.mark.parametrize(
    "payload",
    [{"win": "yes"}, {"win": True, "your_tiles": [1, 1]}, {"win": True, "reason": "draw"},
     {"win": True, "player": "p4"}, {"win": True, "extra": 1}],
)
def test_invalid_end_returns_400(client, payload) -> None:
    assert client.post("/end", json=payload).status_code == 400


def test_full_hands_through_the_api_are_always_legal(client) -> None:
    """Every answer is accepted by the engine; a pass only when nothing is playable."""
    for seed in range(60):
        engine = DominoEngine(RULESET_V2)
        engine.reset(seed)
        if 27 not in engine.state.hands[0]:
            continue
        table: list[int] = []
        histories: list[list[int]] = [[], [], [], []]
        turn = 0
        while not engine.state.terminated:
            turn += 1
            player = engine.state.current_player
            payload = {
                "table": table, "head": engine.state.left, "tail": engine.state.right,
                "p0": histories[0], "p1": histories[1], "p2": histories[2], "p3": histories[3],
                "to_play": f"p{player}", "your_tiles": sorted(engine.state.hands[player]),
                "game_id": GAME_ID, "turn": turn,
            }
            response = client.post("/play", json=payload)
            assert response.status_code == 200, response.text
            move = response.json()
            mask = engine.legal_actions(player)
            if move["tile"] == -1:
                assert move["position"] == "" and mask[PASS_ACTION]
                action = PASS_ACTION
            else:
                action = move["tile"] + (28 if move["position"] == "tail" else 0)
                assert mask[action]
            engine.step(action)
            histories[player].append(move["tile"])
            if move["tile"] != -1 and (move["position"] == "tail" or not table):
                table.append(move["tile"])
            elif move["tile"] != -1:
                table.insert(0, move["tile"])


def test_ruleset_check_and_settings(tmp_path, monkeypatch) -> None:
    v1 = make_checkpoint(tmp_path / "v1.pt", "configs/smoke.yaml")
    with pytest.raises(ValueError, match="trained under"):
        with TestClient(create_app(ServingSettings(v1, RULESET_V2))):
            pass
    with TestClient(create_app(ServingSettings(v1, None))) as client:
        assert client.get("/health").json()["ruleset_version"] == RULESET_V1

    monkeypatch.delenv("NN_CHECKPOINT", raising=False)
    with pytest.raises(ValueError, match="NN_CHECKPOINT"):
        ServingSettings.from_env()
    monkeypatch.setenv("NN_CHECKPOINT", str(v1))
    monkeypatch.setenv("NN_EXPECTED_RULESET", "any")
    monkeypatch.setenv("NN_DETERMINISTIC", "false")
    monkeypatch.setenv("APP_PORT", "8101")
    settings = ServingSettings.from_env()
    assert settings.expected_ruleset is None and not settings.deterministic and settings.port == 8101
    for name, value in (("NN_EXPECTED_RULESET", "v9"), ("NN_DETERMINISTIC", "maybe"), ("APP_PORT", "0")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError):
            ServingSettings.from_env()
        monkeypatch.setenv(name, {"NN_EXPECTED_RULESET": "any", "NN_DETERMINISTIC": "true", "APP_PORT": "8100"}[name])


def test_deterministic_play_is_repeatable(tmp_path) -> None:
    settings = ServingSettings(make_checkpoint(tmp_path / "v2.pt", seed=3), RULESET_V2, deterministic=True)
    payload = {"table": [27, 26], "head": 6, "tail": 5, "p0": [27], "p1": [26], "p2": [], "p3": [],
               "to_play": "p2", "your_tiles": [25, 8, 1, 16, 22, 6, 12]}
    with TestClient(create_app(settings)) as client:
        answers = {tuple(client.post("/play", json=payload).json().values()) for _ in range(5)}
    assert len(answers) == 1
    # Legal moves on ends 6|5: (5,5) and (2,5) at tail, (0,6) and (1,6) at head.
    assert answers.pop() in {(25, "tail"), (16, "tail"), (6, "head"), (12, "head")}
