import torch
from torch import nn
from torch.distributions import Categorical

MODEL_ARCHITECTURE = "mlp_actor_critic_104_256_256_57"


class DominoActorCritic(nn.Module):
    def __init__(self, hidden_size: int = 256) -> None:
        super().__init__()
        if hidden_size != 256:
            raise ValueError("V1 requires hidden_size=256")
        self.rollout_update_index = 0
        self.encoder = nn.Sequential(
            nn.Linear(104, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU()
        )
        self.actor = nn.Linear(256, 57)
        self.critic = nn.Linear(256, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        if obs.ndim != 2 or obs.shape[1] != 104 or obs.dtype != torch.float32:
            raise ValueError("Expected float32[batch,104]")
        if mask.shape != (obs.shape[0], 57) or mask.dtype != torch.bool:
            raise ValueError("Expected bool[batch,57]")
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
