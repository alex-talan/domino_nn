from copy import deepcopy

import pytest
import torch

from agents.neural_agent import NeuralAgent
from agents.policy_network import DominoActorCritic
from evaluation.promotion import should_promote
from evaluation.tournament import benchmark
from infra.checkpoints import load_checkpoint
from infra.config import load_config, validate_config
from rl.self_play import OpponentSchedule
from rl.trainer import train


def test_config_rejection() -> None:
    config = load_config("configs/smoke.yaml")
    for section, key, value in [
        ("encoding", "observation_size", 105), ("model", "hidden_size", 32),
        ("rules", "drawing_enabled", True), ("self_play", "current_vs_archive_probability", .8),
    ]:
        bad = deepcopy(config)
        bad[section][key] = value
        with pytest.raises(ValueError):
            validate_config(bad)


def test_frozen_paired_benchmark() -> None:
    torch.set_num_threads(1)
    agent = NeuralAgent(DominoActorCritic())
    first = benchmark(agent, 4)
    second = benchmark(agent, 4)
    assert first["seed_hash"] == second["seed_hash"]
    for name in first["opponents"]:
        for key in ("wins", "draws", "losses", "score"):
            assert first["opponents"][name][key] == second["opponents"][name][key]
    assert not should_promote(first, second, load_config("configs/base.yaml")["evaluation"])


def test_train_resume_and_self_play(tmp_path) -> None:
    config = load_config("configs/smoke.yaml")
    config["logging"]["output_dir"] = str(tmp_path / "runs")
    config["logging"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    config["ppo"]["max_updates"] = 1
    config["ppo"]["rollout_learner_decisions"] = 32
    config["evaluation"]["hands_per_major_opponent"] = 4
    config["self_play"]["archive_every_updates"] = 1
    path = train(config, "scripted")
    saved = load_checkpoint(path)
    assert saved["global_update"] == 1
    config["ppo"]["max_updates"] = 2
    train(config, "scripted", resume=str(path))
    assert load_checkpoint(path)["global_update"] == 2
    config["training"]["mode"] = "self_play"
    config["scripted"]["initial_curriculum"] = "C4"
    path = train(config, "selfplay", init_checkpoint=str(path))
    assert load_checkpoint(path)["global_update"] == 2
    import numpy as np
    schedule = OpponentSchedule(config, np.random.default_rng(10), "C4")
    schedule.add_archive(path)
    modes = set()
    for episode in range(100):
        controllers, metadata = schedule(episode)
        modes.add(metadata["match_type"])
        assert any(controller is None for controller in controllers)
    assert modes == {"current", "scripted", "archive"}


@pytest.mark.parametrize(("mode", "lr_schedule"), [
    ("scripted", "constant"), ("self_play", "constant"), ("scripted", "linear"),
])
def test_exact_trainer_restart(tmp_path, mode: str, lr_schedule: str) -> None:
    config = load_config("configs/smoke.yaml")
    config["logging"]["output_dir"] = str(tmp_path / "runs")
    config["logging"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    config["training"]["mode"] = mode
    config["ppo"]["lr_schedule"] = lr_schedule
    config["ppo"]["lr_end_factor"] = .5
    config["ppo"]["lr_decay_updates"] = 2
    config["ppo"]["rollout_learner_decisions"] = 16
    config["ppo"]["epochs_per_update"] = 1
    config["evaluation"]["hands_per_major_opponent"] = 2
    if mode == "self_play":
        config["self_play"]["current_vs_current_probability"] = 0
        config["self_play"]["current_vs_archive_probability"] = 1
        config["self_play"]["current_vs_scripted_probability"] = 0
    continuous = train(config, "continuous")
    config["ppo"]["max_updates"] = 1
    resumed = train(config, "resumed")
    config["ppo"]["max_updates"] = 2
    train(config, "resumed", resume=str(resumed))
    first, second = load_checkpoint(continuous), load_checkpoint(resumed)
    assert first["policy_version"] == second["policy_version"]
    assert first["total_learner_decisions"] == second["total_learner_decisions"]
    assert first["rollout_update_index"] == second["rollout_update_index"] == 2
    assert first["trainer_state"]["generator"] == second["trainer_state"]["generator"]
