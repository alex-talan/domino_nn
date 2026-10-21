from pathlib import Path

import torch

from agents.neural_agent import NeuralAgent
from agents.policy_network import DominoActorCritic
from evaluation.tournament import benchmark
from human.dataset import grouped_split, load_records
from infra.checkpoints import load_checkpoint, save_checkpoint
from infra.config import validate_config
from infra.seeds import resolve_device, seed_all
from infra.telemetry import log_metrics, provenance, write_json


def tensors(records: list[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.tensor([r["observation"] for r in records], dtype=torch.float32, device=device),
        torch.tensor([r["action_mask"] for r in records], dtype=torch.bool, device=device),
        torch.tensor([r["action"] for r in records], dtype=torch.int64, device=device),
    )


def behavior_cloning_loss(
    model: DominoActorCritic, obs: torch.Tensor, masks: torch.Tensor, actions: torch.Tensor,
) -> torch.Tensor:
    distribution, _ = model(obs, masks)
    if not masks.gather(1, actions[:, None]).all():
        raise ValueError("BC contains illegal target actions")
    return -distribution.log_prob(actions).mean()


@torch.no_grad()
def classification_metrics(model: DominoActorCritic, data: tuple[torch.Tensor, ...]) -> dict:
    obs, masks, actions = data
    model.eval()
    distribution, _ = model(obs, masks)
    probs = distribution.probs
    top = probs.topk(3, dim=-1).indices
    return {
        "nll": float(-distribution.log_prob(actions).mean()),
        "top1_accuracy": float((probs.argmax(-1) == actions).float().mean()),
        "top3_accuracy": float((top == actions[:, None]).any(-1).float().mean()),
        "legal_action_rate": float(masks.gather(1, probs.argmax(-1)[:, None]).float().mean()),
    }


def train_bc(
    config: dict, directory: str | Path, run_name: str, init_checkpoint: str | None = None,
) -> Path:
    validate_config(config)
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        raise ValueError("run_name must be a single directory name")
    seed_all(config["project"]["seed"])
    torch.set_num_threads(config["project"]["torch_threads"])
    device = resolve_device(config["project"]["device"])
    groups = grouped_split(load_records(directory), config["project"]["seed"])
    train_data, validation_data, test_data = [tensors(group, device) for group in groups]
    model = DominoActorCritic().to(device)
    if init_checkpoint:
        model.load_state_dict(load_checkpoint(init_checkpoint, device)["model_state_dict"])
    for parameter in model.critic.parameters():
        parameter.requires_grad_(False)
    settings = config["human"]
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=settings["bc_learning_rate"]
    )
    output = Path(config["logging"]["checkpoints_dir"]) / run_name
    logs = Path(config["logging"]["output_dir"]) / run_name
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("BC run already exists; choose a new run name")
    output.mkdir(parents=True, exist_ok=True)
    write_json(logs / "config.json", config)
    write_json(logs / "provenance.json", provenance())
    best, stale, examples = float("inf"), 0, 0
    for epoch in range(1, settings["bc_max_epochs"] + 1):
        model.train()
        losses = []
        for indices in torch.randperm(len(groups[0]), device=device).split(settings["bc_batch_size"]):
            loss = behavior_cloning_loss(model, *(item[indices] for item in train_data))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite BC loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite BC update")
            examples += len(indices)
            losses.append((loss.item(), len(indices)))
        validation = classification_metrics(model, validation_data)
        metrics = {
            "epoch": epoch, "train_nll": sum(loss * n for loss, n in losses) / len(groups[0]),
            **{f"validation_{key}": value for key, value in validation.items()},
        }
        log_metrics(logs / "metrics.jsonl", metrics)
        save_checkpoint(output / "latest.pt", model, optimizer, config, epoch, examples, {}, {"mode": "bc", "value_head_trained": False})
        if validation["nll"] < best:
            best, stale = validation["nll"], 0
            save_checkpoint(output / "best_validation.pt", model, optimizer, config, epoch, examples, {}, {"mode": "bc", "value_head_trained": False})
        else:
            stale += 1
            if stale >= settings["bc_early_stopping_patience"]:
                break
    best_payload = load_checkpoint(output / "best_validation.pt", device)
    model.load_state_dict(best_payload["model_state_dict"])
    optimizer.load_state_dict(best_payload["optimizer_state_dict"])
    evaluation = config["evaluation"]
    report = benchmark(
        NeuralAgent(model), evaluation["hands_per_major_opponent"],
        version=evaluation["benchmark_version"], seed_file=evaluation["fixed_seed_file"],
    )
    write_json(logs / "evaluation.json", report)
    write_json(logs / "classification.json", {
        "validation": classification_metrics(model, validation_data),
        "test": classification_metrics(model, test_data),
        "split_sizes": list(map(len, groups)), "value_head_trained": False,
    })
    save_checkpoint(
        output / "best_validation.pt", model, optimizer, config,
        best_payload["global_update"], best_payload["total_learner_decisions"], report,
        {"mode": "bc", "value_head_trained": False, "production_promoted": False},
    )
    return output / "best_validation.pt"
