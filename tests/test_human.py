import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from agents.policy_network import DominoActorCritic
from agents.random_agent import RandomLegalAgent
from human.behavior_cloning import behavior_cloning_loss, tensors, train_bc
from human.dataset import grouped_split, load_records
from human.online_collector import collect_online_batch
from human.protocol import ActionRequest
from human.session import HumanSession
from human.validate import read_jsonl, validate_directory, validate_record
from infra.checkpoints import load_checkpoint
from infra.config import PPOConfig, load_config
from rl.masked_ppo import update_ppo
from scripts.delete_human_data import delete_match


def collect_synthetic_session(root, seed: int) -> HumanSession:
    """Exercise human plumbing using synthetic choices, not real human data."""
    session = HumanSession(0, consent=True, log_dir=root, seed=seed)
    agent = RandomLegalAgent(seed)
    while not session.engine.state.terminated:
        player = session.engine.state.current_player
        view = session.engine.observe(player)
        action = agent.select_action(**view)
        if player == 0:
            session.submit(ActionRequest(
                session.match_id, 0, len(session.engine.state.history), session.token, action
            ))
        else:
            session.automated_step(action)
    return session


def test_authorization_privacy_and_stale_inputs() -> None:
    session = HumanSession(0, consent=False, seed=42)
    while session.engine.state.current_player != 0:
        visible = session.engine.observe(session.engine.state.current_player)
        session.automated_step(int(np.flatnonzero(visible["action_mask"])[0]))
    payload = session.view(0, session.token)
    assert not ({"seed", "hands", "rng", "deck"} & payload.keys())
    with pytest.raises(PermissionError):
        session.view(1, session.token)
    with pytest.raises(PermissionError):
        session.view(0, "wrong")
    action = int(np.flatnonzero(payload["action_mask"])[0])
    request = ActionRequest(session.match_id, 0, payload["turn_sequence"], session.token, action)
    for invalid in (replace(request, turn_sequence=-1), replace(request, action=-1)):
        before = deepcopy(session.engine.state)
        with pytest.raises(ValueError):
            session.submit(invalid)
        assert session.engine.state == before
    session.submit(request)
    with pytest.raises(ValueError):
        session.submit(request)
    with pytest.raises(ValueError):
        HumanSession(0, consent=False, log_dir="should_not_exist")


def test_log_validation_split_and_revocation(tmp_path) -> None:
    raw = tmp_path / "raw"
    sessions = [collect_synthetic_session(raw, seed) for seed in range(6)]
    output = tmp_path / "validated"
    report = validate_directory(raw, output)
    assert report["accepted"] > 0 and not report["quarantined_sessions"]
    records = load_records(output)
    groups = grouped_split(records)
    matches = [{r["match_id"] for r in group} for group in groups]
    assert not matches[0] & matches[1] and not matches[0] & matches[2] and not matches[1] & matches[2]
    record = records[0]
    for key, value in [
        ("consent_for_training", False), ("action", -1),
        ("observation", [0] * 103), ("action_mask", [0] * 57),
        ("obs_version", "wrong"),
    ]:
        invalid = {**record, key: value}
        with pytest.raises(ValueError):
            validate_record(invalid)
    delete_match(raw, sessions[0].match_id)
    assert all(r["match_id"] != sessions[0].match_id for r in load_records(output))


def test_future_observations_and_conflicts_quarantined(tmp_path) -> None:
    raw = tmp_path / "raw"
    session = collect_synthetic_session(raw, 2)
    path = raw / session.match_id / "decisions.jsonl"
    records = read_jsonl(path)
    records[0]["ply"] += 1
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    report = validate_directory(raw, tmp_path / "validated")
    assert report["accepted"] == 0 and report["quarantined_sessions"]


def test_bc_trains_reloads_and_evaluates(tmp_path) -> None:
    raw = tmp_path / "raw"
    for seed in range(8):
        collect_synthetic_session(raw, seed)
    output = tmp_path / "validated"
    validate_directory(raw, output)
    config = load_config("configs/human_bc.yaml")
    config["human"]["bc_max_epochs"] = 2
    config["evaluation"]["hands_per_major_opponent"] = 4
    config["logging"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    config["logging"]["output_dir"] = str(tmp_path / "runs")
    path = train_bc(config, output, "bc")
    payload = load_checkpoint(path)
    assert payload["trainer_state"]["value_head_trained"] is False
    assert set(payload["benchmark_summary"]["opponents"]) == {"random", "greedy", "suit", "blocking", "partner"}


def test_online_only_learner_moves_and_stale_rejection(tmp_path) -> None:
    torch.set_num_threads(1)
    model = DominoActorCritic()
    batch = collect_online_batch(
        model, np.random.default_rng(42), 16, human_seat=0,
        action_provider=lambda payload: int(np.flatnonzero(payload["action_mask"])[0]),
    )
    assert all(t.player in (1, 3) for trajectory in batch.trajectories for t in trajectory)
    assert all(trajectory[-1].done for trajectory in batch.trajectories)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    metrics = update_ppo(model, optimizer, batch, PPOConfig(epochs_per_update=1))
    assert np.isfinite(metrics["loss"])


def test_masked_bc_loss_decreases_and_critic_head_is_not_supervised(tmp_path) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(10)
    raw = tmp_path / "raw"
    for seed in range(6):
        collect_synthetic_session(raw, seed)
    output = tmp_path / "validated"
    validate_directory(raw, output)
    records = [record for record in load_records(output) if sum(record["action_mask"]) > 1]
    assert len(records) >= 5
    data = tensors(records, torch.device("cpu"))
    model = DominoActorCritic()
    critic = {key: tensor.clone() for key, tensor in model.critic.state_dict().items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    initial = behavior_cloning_loss(model, *data).item()
    for _ in range(40):
        loss = behavior_cloning_loss(model, *data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < initial * .5
    assert all(torch.equal(value, model.critic.state_dict()[key]) for key, value in critic.items())


def test_conflicting_duplicates_and_dataset_tampering(tmp_path) -> None:
    raw = tmp_path / "raw"
    session = collect_synthetic_session(raw, 8)
    path = raw / session.match_id / "decisions.jsonl"
    records = read_jsonl(path)
    conflict = deepcopy(records[0])
    conflict["timestamp_utc"] = "2000-01-01T00:00:00+00:00"
    with path.open("a") as stream:
        stream.write(json.dumps(conflict) + "\n")
    report = validate_directory(raw, tmp_path / "bad")
    assert report["accepted"] == 0 and report["quarantined_sessions"]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    good = tmp_path / "good"
    validate_directory(raw, good)
    with (good / "decisions.jsonl").open("a") as stream:
        stream.write(json.dumps(records[0]) + "\n")
    with pytest.raises(ValueError, match="changed"):
        load_records(good)
    with pytest.raises(ValueError):
        validate_record([])
