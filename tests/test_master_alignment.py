"""Master alignment: Players API strategy copies (T22) and ruleset-aware configs/checkpoints (T21)."""
import json

import numpy as np
import pytest
import torch

from agents.master_strategies import MasterGreedyAgent, MasterRandomAgent
from agents.neural_agent import NeuralAgent
from agents.policy_network import DominoActorCritic
from domino.observation import encode_observation
from domino.rules import PASS_ACTION, RULESET_V1, RULESET_V2, legal_action_mask
from domino.types import GameState
from evaluation.tournament import benchmark
from infra.checkpoints import export_policy, load_checkpoint, save_checkpoint
from infra.config import load_config, validate_config
from rl.curriculum import CURRICULA, MASTER_CURRICULA, scripted_opponent
from rl.trainer import train

RIGHT = 28  # action offset of the RIGHT (Master `tail`) end


def visible(hand: list[int], left: int | None, right: int | None) -> tuple[np.ndarray, np.ndarray]:
    others = sorted(set(range(28)) - set(hand))
    played = set() if left is None else {others.pop()}
    hands = [set(hand), set(others[:7]), set(others[7:14]), set(others[14:21])]
    state = GameState(hands, 0, left=left, right=right, played=played)
    return encode_observation(state, 0), legal_action_mask(hands[0], left, right)


# --- T22: copies of players_api strategies (players_api spec §8 acceptance scenarios) ---

def test_master_greedy_prefers_highest_points_at_the_matching_end() -> None:
    # Valid tiles 5 (0,5) and 23 (4,5) with head=2, tail=5 -> tile 23 at tail.
    observation, mask = visible([5, 23, 13], 2, 5)
    assert MasterGreedyAgent(0).select_action(observation, mask) == 23 + RIGHT


def test_master_greedy_ignores_unplayable_high_tiles_and_plays_tile_zero() -> None:
    # (6,6) scores most but matches neither end; (0,0) is the only legal tile.
    observation, mask = visible([27, 0], 0, 1)
    assert MasterGreedyAgent(0).select_action(observation, mask) == 0


def test_master_greedy_breaks_point_ties_randomly() -> None:
    # (0,6)=6 and (1,5)=6 tie on points: both must be chosen across seeds.
    observation, mask = visible([6, 11], 6, 1)
    choices = {MasterGreedyAgent(seed).select_action(observation, mask) % 28 for seed in range(40)}
    assert choices == {6, 11}


@pytest.mark.parametrize(
    ("hand", "left", "right", "expected"),
    [
        # (5,6) fits head=5 and tail=6. At head the ends become 6|6, leaving no other
        # playable tile; at tail they become 5|5 and (2,5) stays playable -> tail.
        ([26, 16], 5, 6, 26 + RIGHT),
        # Symmetric hand: both ends leave the same count -> prefer head.
        ([26], 5, 6, 26),
    ],
)
def test_master_greedy_chooses_the_end_that_keeps_more_tiles_playable(hand, left, right, expected) -> None:
    observation, mask = visible(hand, left, right)
    assert MasterGreedyAgent(0).select_action(observation, mask) == expected


def test_master_strategies_pass_only_when_forced_and_open_with_double_six() -> None:
    observation, mask = visible([0, 7], 6, 5)
    assert MasterGreedyAgent(0).select_action(observation, mask) == PASS_ACTION
    assert MasterRandomAgent(0).select_action(observation, mask) == PASS_ACTION
    observation, mask = visible([27, 0, 1, 2, 3, 4, 5], None, None)
    assert MasterGreedyAgent(0).select_action(observation, mask) == 27
    assert MasterRandomAgent(0).select_action(observation, mask) == 27


def test_master_random_plays_the_first_playable_tile_in_hand_order_at_head_first() -> None:
    observation, mask = visible([5, 23, 16], 2, 5)  # all three are playable
    agent = MasterRandomAgent(3)
    first = next(t for t in agent.hand_order if t in (5, 23, 16))
    expected = first if mask[first] else first + RIGHT  # head (LEFT) preferred
    assert agent.select_action(observation, mask) == expected
    assert {MasterRandomAgent(seed).select_action(observation, mask) % 28 for seed in range(40)} == {5, 16, 23}


def test_master_curriculum_and_standard_curriculum_sampling() -> None:
    for weights in [*CURRICULA.values(), *MASTER_CURRICULA.values()]:
        assert len(weights) == 7 and abs(sum(weights) - 1) < 1e-9
    names = {scripted_opponent("C3", np.random.default_rng(seed), 0, "master")[0] for seed in range(200)}
    assert {"master_greedy", "master_random"} <= names
    standard = {scripted_opponent("C4", np.random.default_rng(seed))[0] for seed in range(200)}
    assert not standard & {"master_greedy", "master_random"}
    with pytest.raises(ValueError):
        scripted_opponent("C0", np.random.default_rng(0), 0, "unknown")


# --- T21: ruleset-aware configs, checkpoints and evaluation ---

def test_v2_configs_validate_and_human_workflows_stay_on_v1() -> None:
    for path in ("configs/scripted_ppo_v2.yaml", "configs/self_play_v2.yaml", "configs/smoke_v2.yaml"):
        config = load_config(path)
        assert config["rules"]["ruleset_version"] == RULESET_V2
        assert config["evaluation"]["benchmark_version"] == "benchmark_v2"
    config = load_config("configs/smoke_v2.yaml")
    config["training"]["mode"] = "human_bc"
    with pytest.raises(ValueError, match="v1"):
        validate_config(config)
    config = load_config("configs/smoke.yaml")
    config["rules"]["ruleset_version"] = "double_six_partnership_v9"
    with pytest.raises(ValueError):
        validate_config(config)
    config = load_config("configs/smoke.yaml")
    config["evaluation"]["benchmark_version"] = "benchmark_v2"  # weights lack the master agents
    with pytest.raises(ValueError):
        validate_config(config)


def test_checkpoints_record_and_enforce_their_ruleset(tmp_path) -> None:
    model = DominoActorCritic()
    path = tmp_path / "v2.pt"
    save_checkpoint(path, model, torch.optim.Adam(model.parameters()), load_config("configs/smoke_v2.yaml"), 0, 0, {}, {})
    assert load_checkpoint(path)["ruleset_version"] == RULESET_V2
    assert load_checkpoint(path, ruleset=RULESET_V2)["ruleset_version"] == RULESET_V2
    with pytest.raises(ValueError, match="trained under"):
        load_checkpoint(path, ruleset=RULESET_V1)
    export_policy(path, tmp_path / "export.pt")
    agent = NeuralAgent.from_checkpoint(tmp_path / "export.pt")
    assert agent.ruleset == RULESET_V2
    with pytest.raises(ValueError, match="cannot be benchmarked"):
        benchmark(agent, 2, ruleset=RULESET_V1)
    report = benchmark(agent, 2, version="benchmark_v2", ruleset=RULESET_V2)
    assert report["ruleset_version"] == RULESET_V2
    assert set(report["opponents"]) == {
        "random", "greedy", "suit", "blocking", "partner", "master_greedy", "master_random",
    }


def test_v2_smoke_training_resume_and_cross_ruleset_initialization(tmp_path) -> None:
    def small(path: str) -> dict:
        config = load_config(path)
        config["logging"]["output_dir"] = str(tmp_path / "runs")
        config["logging"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
        config["ppo"]["max_updates"] = 1
        config["ppo"]["rollout_learner_decisions"] = 32
        config["evaluation"]["hands_per_major_opponent"] = 4
        return config

    v1_path = train(small("configs/smoke.yaml"), "v1_run")
    assert load_checkpoint(v1_path)["ruleset_version"] == RULESET_V1

    config = small("configs/smoke_v2.yaml")
    v2_path = train(config, "v2_run", init_checkpoint=str(v1_path))
    saved = load_checkpoint(v2_path, ruleset=RULESET_V2)
    assert saved["benchmark_summary"]["ruleset_version"] == RULESET_V2
    provenance = json.loads((tmp_path / "runs" / "v2_run" / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["ruleset_version"] == RULESET_V2
    assert provenance["init_checkpoint_ruleset"] == RULESET_V1
    episodes = (tmp_path / "runs" / "v2_run" / "episodes.jsonl").read_text(encoding="utf-8")
    assert all(json.loads(line)["episodes"] for line in episodes.splitlines())

    config["ppo"]["max_updates"] = 2
    train(config, "v2_run", resume=str(v2_path))
    assert load_checkpoint(v2_path)["global_update"] == 2
    with pytest.raises(ValueError):
        train(small("configs/smoke.yaml"), "v1_run", resume=str(v2_path))
