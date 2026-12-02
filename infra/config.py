from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from agents.policy_network import MODEL_CONFIG
from domino.observation import OBS_SIZE, OBS_VERSION
from domino.rules import ACTION_SIZE, ACTION_VERSION, RULESET_V1, SUPPORTED_RULESETS

LR_SCHEDULES = ("constant", "linear")


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma_per_own_decision: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.20
    entropy_coef: float = 0.01
    value_coef: float = 0.50
    max_grad_norm: float = 0.50
    epochs_per_update: int = 4
    minibatch_size: int = 256
    rollout_learner_decisions: int = 16384
    max_updates: int = 1000
    normalize_advantages: bool = True
    target_kl: float | None = 0.02
    lr_schedule: str = "constant"
    lr_end_factor: float = 1.0
    lr_decay_updates: int = 1000

    def __post_init__(self) -> None:
        import math

        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, str):
                continue
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Nonfinite PPO parameter: {field.name}")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}")
        if isinstance(self.lr_end_factor, bool) or not 0 <= self.lr_end_factor <= 1:
            raise ValueError("lr_end_factor must be in [0,1]")
        for key in ("epochs_per_update", "minibatch_size", "rollout_learner_decisions", "max_updates", "lr_decay_updates"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("gamma_per_own_decision", "gae_lambda", "clip_epsilon"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError("Learning rate and gradient norm must be positive")
        if self.entropy_coef < 0 or self.value_coef < 0:
            raise ValueError("Loss coefficients must be nonnegative")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("target_kl must be positive or null")


# Mappings whose key set depends on another setting; an override replaces them whole.
REPLACED_MAPPINGS = frozenset({"weights"})


def merge(base: dict, overrides: dict) -> dict:
    result = deepcopy(base)
    for key, value in overrides.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if key in REPLACED_MAPPINGS:
            result[key] = deepcopy(value)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path: str | Path) -> dict:
    path = Path(path)
    base_path = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    overrides = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict):
        raise ValueError("Config must be a mapping")
    config = merge(base, overrides)
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    expected = {
        "rules": {
            "num_players": 4, "max_pip": 6,
            "team_mapping": [0, 1, 0, 1], "opening_tile": [6, 6], "drawing_enabled": False,
        },
        "encoding": {
            "observation_version": OBS_VERSION, "observation_size": OBS_SIZE,
            "action_version": ACTION_VERSION, "action_size": ACTION_SIZE,
        },
        "model": MODEL_CONFIG,
    }
    for section, values in expected.items():
        for key, value in values.items():
            if config[section].get(key) != value:
                raise ValueError(f"Incompatible V1 configuration: {section}.{key}")
    ruleset = config["rules"].get("ruleset_version")
    if ruleset not in SUPPORTED_RULESETS:
        raise ValueError(f"Unsupported rules.ruleset_version: {ruleset!r}")
    human_workflow = config["training"]["mode"] == "human_bc" or config["human"]["online_ppo_enabled"]
    if human_workflow and ruleset != RULESET_V1:
        raise ValueError("Human sessions and datasets use ruleset double_six_partnership_v1")
    PPOConfig(**config["ppo"])
    if config["training"]["mode"] not in ("scripted", "self_play", "human_bc"):
        raise ValueError("Unknown training mode")
    if config["project"]["device"] not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Unknown device")
    import math

    probabilities = [
        config["self_play"][f"current_vs_{kind}_probability"]
        for kind in ("current", "archive", "scripted")
    ]
    if any(not math.isfinite(p) or p < 0 for p in probabilities) or abs(sum(probabilities) - 1) > 1e-8:
        raise ValueError("Self-play probabilities must sum to 1")
    evaluation = config["evaluation"]
    weights = evaluation["weights"]
    from evaluation.scenarios import BENCHMARK_OPPONENTS
    from rl.curriculum import CURRICULUM_SETS

    opponents = BENCHMARK_OPPONENTS.get(evaluation["benchmark_version"])
    if opponents is None:
        raise ValueError("Unknown evaluation.benchmark_version")
    if set(weights) != set(opponents) or any(not math.isfinite(w) or w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("Benchmark requires nonnegative weights for exactly its baseline opponents")
    curricula = CURRICULUM_SETS.get(config["scripted"].get("curriculum_set", "standard"))
    if curricula is None:
        raise ValueError("Unknown scripted.curriculum_set")
    if config["scripted"]["initial_curriculum"] not in curricula:
        raise ValueError("Unknown curriculum")
    for section, keys in {
        "logging": ("save_every_updates",),
        "evaluation": ("evaluate_every_updates", "hands_per_major_opponent"),
        "self_play": ("archive_max_checkpoints", "archive_every_updates"),
        "human": ("bc_batch_size", "bc_max_epochs", "bc_early_stopping_patience"),
    }.items():
        for key in keys:
            if type(config[section][key]) is not int or config[section][key] < 1:
                raise ValueError(f"{section}.{key} must be a positive integer")
    if evaluation["hands_per_major_opponent"] % 2:
        raise ValueError("Paired evaluation requires an even hand count")
    if config["scripted"]["sampling"] not in ("per_team", "per_seat"):
        raise ValueError("Unknown scripted sampling mode")
    if config["scripted"]["tie_break"] != "lowest_action_id":
        raise ValueError("V1 uses lowest_action_id for deterministic ties")
    for section, key in (
        ("scripted", "epsilon_random"), ("scripted", "promotion_score"),
        ("evaluation", "promotion_margin"), ("evaluation", "maximum_regression"),
    ):
        value = config[section][key]
        if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{section}.{key} must be in [0,1]")
    if config["human"]["optional_mixed_bc_coefficient"] != 0:
        raise ValueError("Mixed-objective BC/PPO is not enabled; use separate BC then PPO stages")
    if config["human"]["require_training_consent"] is not True:
        raise ValueError("Training consent cannot be disabled")
    if type(config["project"]["torch_threads"]) is not int or config["project"]["torch_threads"] < 1:
        raise ValueError("torch_threads must be a positive integer")
    if type(config["project"]["seed"]) is not int or not 0 <= config["project"]["seed"] < 2**32:
        raise ValueError("Project seed must be a uint32 integer")
    if config["human"]["bc_learning_rate"] <= 0 or not math.isfinite(config["human"]["bc_learning_rate"]):
        raise ValueError("BC learning rate must be finite and positive")
