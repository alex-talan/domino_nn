from dataclasses import replace

import numpy as np
import pytest
import torch

from agents.neural_agent import NeuralAgent
from agents.policy_network import DominoActorCritic
from agents.random_agent import RandomLegalAgent
from domino.engine import DominoEngine
from infra.checkpoints import (
    atomic_save, export_policy, load_checkpoint, policy_version, restore_rng, save_checkpoint,
)
from infra.config import PPOConfig, load_config
from infra.seeds import seed_all
from rl.gae import gae_for_complete_player_trajectory
from rl.masked_ppo import build_lr_scheduler, update_ppo
from rl.rollout import collect_batch


@pytest.fixture(autouse=True)
def deterministic() -> None:
    torch.set_num_threads(1)
    seed_all(42)


def schedule(episode: int) -> tuple[list, dict]:
    opponent = RandomLegalAgent(episode)
    team = episode % 2
    return [None if p % 2 == team else opponent for p in range(4)], {"learner_team": team}


def test_policy_contract() -> None:
    model = DominoActorCritic()
    obs = torch.zeros(8, 104)
    masks = torch.zeros(8, 57, dtype=torch.bool)
    masks[:, 4] = True
    distribution, value = model(obs, masks)
    assert distribution.probs.shape == (8, 57) and value.shape == (8,)
    assert torch.all(distribution.probs[:, 4] == 1)
    assert torch.all(distribution.probs[:, 0] == 0)
    action, logp, _ = model.act(obs, masks)
    assert torch.all(action == 4) and torch.all(logp == 0)
    with pytest.raises(ValueError):
        model(obs, torch.zeros_like(masks))
    with pytest.raises(ValueError):
        model(obs, masks.float())
    obs[0, 0] = float("nan")
    with pytest.raises(ValueError):
        model(obs, masks)


def test_manual_gae() -> None:
    advantages, returns = gae_for_complete_player_trajectory(
        np.array([0, 1], dtype=np.float32), np.array([.2, .4], dtype=np.float32),
        gamma=.9, lam=.8,
    )
    np.testing.assert_allclose(advantages, [.592, .6], atol=1e-6)
    np.testing.assert_allclose(returns, [.792, 1], atol=1e-6)


def test_rollout_reward_timing_and_ppo() -> None:
    model = DominoActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    batch = collect_batch(model, schedule, np.random.default_rng(1), 64)
    episodes = {e["episode_id"]: e for e in batch.episodes}
    for trajectory in batch.trajectories:
        last = trajectory[-1]
        assert last.player % 2 == episodes[last.episode_id]["learner_team"]
        assert last.reward == episodes[last.episode_id]["rewards"][last.player]
        assert last.done
        assert all(not t.done and t.reward == 0 for t in trajectory[:-1])
    old = policy_version(model)
    metrics = update_ppo(model, optimizer, batch, PPOConfig(epochs_per_update=2, minibatch_size=32))
    assert all(np.isfinite(list(metrics.values())))
    assert policy_version(model) != old
    with pytest.raises(ValueError):
        update_ppo(model, optimizer, batch, PPOConfig())


def test_bad_rollout_rejected() -> None:
    model = DominoActorCritic()
    batch = collect_batch(model, schedule, np.random.default_rng(2), 16)
    batch.trajectories[0][0] = replace(batch.trajectories[0][0], policy_version="wrong")
    with pytest.raises(ValueError):
        update_ppo(model, torch.optim.Adam(model.parameters()), batch, PPOConfig())
    batch = collect_batch(model, schedule, np.random.default_rng(3), 16)
    batch.trajectories[0][-1] = replace(batch.trajectories[0][-1], done=False)
    with pytest.raises(ValueError):
        update_ppo(model, torch.optim.Adam(model.parameters()), batch, PPOConfig())
    batch = collect_batch(model, schedule, np.random.default_rng(4), 16)
    batch.trajectories[0][0] = replace(batch.trajectories[0][0], old_value=999)
    with pytest.raises(ValueError):
        update_ppo(model, torch.optim.Adam(model.parameters()), batch, PPOConfig())


def test_rollout_arrays_are_immutable_and_zero_step_still_expires_batch() -> None:
    model = DominoActorCritic()
    batch = collect_batch(model, schedule, np.random.default_rng(22), 16)
    with pytest.raises(ValueError):
        batch.trajectories[0][0].obs[0] = 1
    saved = policy_version(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0)
    update_ppo(model, optimizer, batch, PPOConfig(epochs_per_update=1))
    assert policy_version(model) == saved
    batch.consumed = False
    with pytest.raises(ValueError):
        update_ppo(model, optimizer, batch, PPOConfig(epochs_per_update=1))


def test_ppo_consistency_check_runs_in_eval_mode() -> None:
    model = DominoActorCritic()
    # A parameter-free dropout keeps the state-dict/hash unchanged but makes train() stochastic.
    model.encoder.append(torch.nn.Dropout(0.5))
    batch = collect_batch(model, schedule, np.random.default_rng(5), 16)
    model.train()
    metrics = update_ppo(model, torch.optim.Adam(model.parameters()), batch, PPOConfig(epochs_per_update=1))
    assert np.isfinite(metrics["loss"])
    assert not model.training


def test_compiled_model_checkpoints_like_plain_model(tmp_path) -> None:
    model = DominoActorCritic()
    compiled = torch.compile(model)
    assert policy_version(compiled) == policy_version(model)
    path = tmp_path / "compiled.pt"
    optimizer = torch.optim.Adam(compiled.parameters())
    save_checkpoint(path, compiled, optimizer, load_config("configs/smoke.yaml"), 0, 0, {}, {})
    loaded = load_checkpoint(path)
    assert not any(key.startswith("_orig_mod.") for key in loaded["model_state_dict"])
    assert loaded["policy_version"] == policy_version(model)


def test_lr_schedule() -> None:
    model = DominoActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    constant = build_lr_scheduler(optimizer, PPOConfig(lr_decay_updates=4))
    for _ in range(4):
        optimizer.step()
        constant.step()
        assert optimizer.param_groups[0]["lr"] == 3e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    linear = build_lr_scheduler(optimizer, PPOConfig(lr_decay_updates=4, lr_schedule="linear", lr_end_factor=.25))
    for _ in range(6):
        optimizer.step()
        linear.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(3e-4 * .25)
    with pytest.raises(ValueError):
        PPOConfig(lr_schedule="cosine")
    with pytest.raises(ValueError):
        PPOConfig(lr_end_factor=1.5)


def test_checkpoint_export_and_restart(tmp_path) -> None:
    model = DominoActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    batch = collect_batch(model, schedule, np.random.default_rng(4), 32)
    update_ppo(model, optimizer, batch, PPOConfig(epochs_per_update=1))
    path = tmp_path / "latest.pt"
    config = load_config("configs/smoke.yaml")
    save_checkpoint(path, model, optimizer, config, 1, len(batch), {}, {"episode": 3})
    expected_random = torch.rand(5)
    loaded = load_checkpoint(path)
    restored = DominoActorCritic()
    restored.load_state_dict(loaded["model_state_dict"])
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=3e-4)
    restored_optimizer.load_state_dict(loaded["optimizer_state_dict"])
    restore_rng(loaded["rng_states"])
    assert torch.equal(torch.rand(5), expected_random)
    batch_rng = np.random.default_rng(20)
    saved_rng = batch_rng.bit_generator.state
    states = loaded["rng_states"]
    first = collect_batch(model, schedule, batch_rng, 32)
    update_ppo(model, optimizer, first, PPOConfig(epochs_per_update=1))
    restore_rng(states)
    torch.rand(5)
    batch_rng.bit_generator.state = saved_rng
    second = collect_batch(restored, schedule, batch_rng, 32)
    update_ppo(restored, restored_optimizer, second, PPOConfig(epochs_per_update=1))
    assert policy_version(restored) == policy_version(model)
    export = tmp_path / "export.pt"
    export_policy(path, export)
    agent = NeuralAgent.from_checkpoint(export)
    engine = DominoEngine()
    engine.reset(2)
    visible = engine.observe(engine.state.current_player)
    assert agent.select_action(**visible, deterministic=True) == 27
    loaded["obs_version"] = "wrong"
    atomic_save(loaded, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "bad.pt")


@pytest.mark.stress
def test_g3_thousand_neural_hands() -> None:
    agent = NeuralAgent(DominoActorCritic())
    for seed in range(1000):
        engine = DominoEngine()
        engine.reset(seed)
        while not engine.state.terminated:
            visible = engine.observe(engine.state.current_player)
            action = agent.select_action(**visible)
            assert visible["action_mask"][action]
            engine.step(action)


def test_tiny_actor_overfit() -> None:
    model = DominoActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    obs = torch.zeros(16, 104)
    masks = torch.zeros(16, 57, dtype=torch.bool)
    masks[:, :2] = True
    actions = torch.ones(16, dtype=torch.int64)
    initial = -model(obs, masks)[0].log_prob(actions).mean().item()
    for _ in range(30):
        loss = -model(obs, masks)[0].log_prob(actions).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < initial * .1


def test_export_agrees_on_nontrivial_decisions(tmp_path) -> None:
    model = DominoActorCritic()
    optimizer = torch.optim.Adam(model.parameters())
    path, exported = tmp_path / "source.pt", tmp_path / "exported.pt"
    save_checkpoint(path, model, optimizer, load_config("configs/smoke.yaml"), 0, 0, {}, {})
    export_policy(path, exported)
    restored = NeuralAgent.from_checkpoint(exported)
    original = NeuralAgent(model)
    count = 0
    for seed in range(20):
        engine = DominoEngine()
        engine.reset(seed)
        while not engine.state.terminated:
            view = engine.observe(engine.state.current_player)
            if view["action_mask"].sum() > 1:
                count += 1
                assert original.select_action(**view, deterministic=True) == restored.select_action(**view, deterministic=True)
                obs = torch.from_numpy(view["observation"])[None, :]
                mask = torch.from_numpy(view["action_mask"])[None, :]
                left, lv = model(obs, mask)
                right, rv = restored.model(obs, mask)
                assert torch.equal(left.probs, right.probs)
                assert torch.equal(lv, rv)
            engine.step(RandomLegalAgent(seed + count).select_action(**view))
    assert count > 50
