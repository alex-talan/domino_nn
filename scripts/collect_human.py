import argparse
from pathlib import Path

import numpy as np
import torch

from agents.neural_agent import NeuralAgent
from domino.rules import RULESET_V1
from human.online_collector import collect_online_batch
from infra.checkpoints import save_checkpoint
from infra.config import PPOConfig, load_config
from infra.seeds import resolve_device, seed_all
from rl.masked_ppo import build_lr_scheduler, update_ppo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/human_online/latest.pt"))
    parser.add_argument("--log-dir", default="datasets/human/new_sessions")
    parser.add_argument("--human-seat", type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    if not config["human"]["online_ppo_enabled"]:
        parser.error("human.online_ppo_enabled must be true")
    consent = input(
        "Opt in to recording your choices as separate BC demonstrations? [yes/no]: "
    ).strip().lower() == "yes"
    torch.set_num_threads(config["project"]["torch_threads"])
    seed_all(config["project"]["seed"])
    model = NeuralAgent.from_checkpoint(
        args.checkpoint, resolve_device(config["project"]["device"]), ruleset=RULESET_V1,
    ).model
    optimizer = torch.optim.Adam(model.parameters(), lr=config["ppo"]["learning_rate"])
    ppo_config = PPOConfig(**config["ppo"])
    lr_scheduler = build_lr_scheduler(optimizer, ppo_config)
    rng = np.random.default_rng(config["project"]["seed"])
    from infra.telemetry import log_metrics
    total_decisions = 0
    for update in range(1, config["ppo"]["max_updates"] + 1):
        batch = collect_online_batch(
            model, rng, config["ppo"]["rollout_learner_decisions"],
            human_seat=args.human_seat, consent=consent, log_dir=args.log_dir,
        )
        metrics = update_ppo(model, optimizer, batch, ppo_config)
        lr_scheduler.step()
        total_decisions += len(batch)
        save_checkpoint(
            args.output, model, optimizer, config, update, total_decisions, {},
            {
                "mode": "human_online", "generator": rng.bit_generator.state,
                "lr_scheduler": lr_scheduler.state_dict(),
            },
        )
        log_metrics(args.output.with_suffix(".metrics.jsonl"), {"update": update, **metrics})
    print(args.output)
