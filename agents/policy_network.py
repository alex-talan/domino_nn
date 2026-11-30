import torch
from torch import nn
from torch.distributions import Categorical

from domino.observation import OBS_SIZE
from domino.rules import ACTION_SIZE

# Single source of truth for the V1 architecture; config validation and
# checkpoint compatibility checks derive from these constants.
MODEL_TYPE = "mlp_actor_critic"
HIDDEN_SIZE = 256
MODEL_CONFIG = {"type": MODEL_TYPE, "hidden_size": HIDDEN_SIZE, "recurrent": False}
MODEL_ARCHITECTURE = f"{MODEL_TYPE}_{OBS_SIZE}_{HIDDEN_SIZE}_{HIDDEN_SIZE}_{ACTION_SIZE}"


def unwrap_model(model: nn.Module) -> "DominoActorCritic":
    """Return the underlying module of a ``torch.compile`` wrapper (or the model itself)."""
    return getattr(model, "_orig_mod", model)


class DominoActorCritic(nn.Module):
    def __init__(self, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__()
        if hidden_size != HIDDEN_SIZE:
            raise ValueError(f"V1 requires hidden_size={HIDDEN_SIZE}")
        self.rollout_update_index = 0
        self.encoder = nn.Sequential(
            nn.Linear(OBS_SIZE, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_size, ACTION_SIZE)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        if obs.ndim != 2 or obs.shape[1] != OBS_SIZE or obs.dtype != torch.float32:
            raise ValueError(f"Expected float32[batch,{OBS_SIZE}]")
        if mask.shape != (obs.shape[0], ACTION_SIZE) or mask.dtype != torch.bool:
            raise ValueError(f"Expected bool[batch,{ACTION_SIZE}]")
        if obs.shape[0] == 0 or not mask.any(-1).all():
            raise ValueError("Every row needs a legal action")
        if not torch.isfinite(obs).all() or ((obs < 0) | (obs > 1)).any():
            raise ValueError("Observations must be finite and in [0,1]")
        features = self.encoder(obs)
        logits = self.actor(features)
        values = self.critic(features).squeeze(-1)
        if not torch.isfinite(logits).all() or not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite policy output")
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        return Categorical(logits=logits), values

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, mask: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        distribution, value = self(obs, mask)
        action = distribution.probs.argmax(-1) if deterministic else distribution.sample()
        logp = distribution.log_prob(action)
        if not torch.isfinite(logp).all():
            raise FloatingPointError("Nonfinite action log probability")
        return action, logp, value
