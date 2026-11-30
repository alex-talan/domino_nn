import numpy as np
import torch

from agents.policy_network import DominoActorCritic, unwrap_model
from infra.checkpoints import policy_version
from infra.config import PPOConfig
from rl.buffer import RolloutBatch


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, config: PPOConfig,
) -> torch.optim.lr_scheduler.LinearLR:
    """One ``step()`` per PPO update; ``constant`` keeps the learning rate bit-identical."""
    end = 1.0 if config.lr_schedule == "constant" else config.lr_end_factor
    return torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=end, total_iters=config.lr_decay_updates,
    )


def update_ppo(
    model: DominoActorCritic, optimizer: torch.optim.Optimizer, batch: RolloutBatch,
    config: PPOConfig,
) -> dict[str, float]:
    device = next(model.parameters()).device
    data = batch.tensors(
        policy_version(model), config.gamma_per_own_decision, config.gae_lambda, device,
        unwrap_model(model).rollout_update_index,
    )
    # Rollouts use an eval-mode frozen copy, so the consistency check must also run in eval mode.
    model.eval()
    with torch.no_grad():
        distribution, values = model(data["obs"], data["masks"])
        if not torch.allclose(distribution.log_prob(data["actions"]), data["old_log_probs"], atol=1e-5, rtol=1e-5):
            raise ValueError("Old probabilities do not match the frozen learner")
        if not torch.allclose(values, data["old_values"], atol=1e-5, rtol=1e-5):
            raise ValueError("Old values do not match the frozen learner")
    if config.normalize_advantages:
        advantages = data["advantages"]
        data["advantages"] = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)
    metrics: list[list[float]] = []
    metric_weights: list[int] = []
    batch.consumed = True
    model.train()
    for _ in range(config.epochs_per_update):
        permutation = torch.randperm(len(batch), device=device)
        epoch_kl = []
        for indices in permutation.split(config.minibatch_size):
            distribution, values = model(data["obs"][indices], data["masks"][indices])
            log_ratio = distribution.log_prob(data["actions"][indices]) - data["old_log_probs"][indices]
            ratio = log_ratio.exp()
            advantage = data["advantages"][indices]
            policy_loss = -torch.minimum(
                ratio * advantage,
                ratio.clamp(1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantage,
            ).mean()
            value_loss = (values - data["returns"][indices]).square().mean()
            entropy = distribution.entropy().mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss; update aborted")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite optimizer update; training stopped")
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean().item()
                clipped = ((ratio - 1).abs() > config.clip_epsilon).float().mean().item()
            epoch_kl.append((kl, len(indices)))
            metrics.append([loss.item(), policy_loss.item(), value_loss.item(), entropy.item(), kl, clipped, norm.item()])
            metric_weights.append(len(indices))
        if config.target_kl is not None and sum(k * n for k, n in epoch_kl) / len(batch) > config.target_kl:
            break
    model.eval()
    with torch.no_grad():
        _, predicted = model(data["obs"], data["masks"])
        variance = data["returns"].var(unbiased=False)
        explained = 0.0 if variance < 1e-12 else float(1 - (data["returns"] - predicted).var(unbiased=False) / variance)
    names = ["loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "gradient_norm"]
    result = dict(zip(names, map(float, np.average(metrics, axis=0, weights=metric_weights))))
    result.update(
        explained_variance=explained, explained_variance_defined=float(variance >= 1e-12),
        optimizer_steps=float(len(metrics)), skipped_minibatches=0.0,
        learning_rate=float(optimizer.param_groups[0]["lr"]),
    )
    unwrap_model(model).rollout_update_index += 1
    return result
