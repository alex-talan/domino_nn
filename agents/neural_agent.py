from pathlib import Path

import numpy as np
import torch

from agents.policy_network import DominoActorCritic
from domino.observation import validate_visible
from infra.checkpoints import load_checkpoint


class NeuralAgent:
    def __init__(self, model: DominoActorCritic, *, ruleset: str | None = None) -> None:
        self.model = model
        # Ruleset the weights were trained under (None for an in-memory model).
        self.ruleset = ruleset
        self.model.eval()
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu", *, ruleset: str | None = None,
    ) -> "NeuralAgent":
        devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            payload = load_checkpoint(path, device, ruleset=ruleset)
            model = DominoActorCritic().to(device)
            model.load_state_dict(payload["model_state_dict"])
            model.rollout_update_index = payload.get("rollout_update_index", 0)
        return cls(model, ruleset=payload["ruleset_version"])

    def select_action(
        self, observation: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = False
    ) -> int:
        action, _ = self.select_action_with_entropy(
            observation, action_mask, deterministic=deterministic
        )
        return action

    def select_action_with_entropy(
        self, observation: np.ndarray, action_mask: np.ndarray, *, deterministic: bool = False
    ) -> tuple[int, float]:
        validate_visible(observation, action_mask)
        with torch.inference_mode():
            distribution, _ = self.model(
                torch.from_numpy(observation).unsqueeze(0).to(self.device),
                torch.from_numpy(action_mask).unsqueeze(0).to(self.device),
            )
            action = distribution.probs.argmax(-1) if deterministic else distribution.sample()
            entropy = distribution.entropy()
            if not torch.isfinite(entropy).all():
                raise FloatingPointError("Nonfinite policy entropy")
        return int(action.item()), float(entropy.item())
