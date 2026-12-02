import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from agents.neural_agent import NeuralAgent
from agents.policy_network import DominoActorCritic
from evaluation.promotion import composite, should_promote
from evaluation.tournament import benchmark
from infra.checkpoints import load_checkpoint, restore_rng, save_checkpoint
from infra.config import PPOConfig, validate_config
from infra.seeds import resolve_device, seed_all
from infra.telemetry import log_metrics, provenance, write_json
from rl.masked_ppo import build_lr_scheduler, update_ppo
from rl.rollout import collect_batch
from rl.self_play import OpponentSchedule


def train(
    config: dict, run_name: str, *, init_checkpoint: str | None = None, resume: str | None = None,
) -> Path:
    validate_config(config)
    if init_checkpoint and resume:
        raise ValueError("Choose initialization or resume, not both")
    if config["training"]["mode"] == "human_bc":
        raise ValueError("Use the behavior cloning trainer for human_bc")
    if config["human"]["online_ppo_enabled"]:
        raise ValueError("Use scripts/collect_human.py for live-human PPO")
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        raise ValueError("run_name must be a single directory name")
    torch.set_num_threads(config["project"]["torch_threads"])
    seed_all(config["project"]["seed"])
    device = resolve_device(config["project"]["device"])
    model = DominoActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["ppo"]["learning_rate"])
    ppo_config = PPOConfig(**config["ppo"])
    lr_scheduler = build_lr_scheduler(optimizer, ppo_config)
    rng = np.random.default_rng(config["project"]["seed"])
    ruleset = config["rules"]["ruleset_version"]
    init_ruleset: str | None = None
    schedule = OpponentSchedule(config, rng, config["scripted"]["initial_curriculum"])
    directory = Path(config["logging"]["checkpoints_dir"]) / run_name
    run_dir = Path(config["logging"]["output_dir"]) / run_name
    if directory.exists() and any(directory.iterdir()) and not resume:
        raise FileExistsError(f"Run already exists: {directory}; use --resume or a new name")
    directory.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    update = decisions = episode_offset = stage_start = 0
    incumbent: dict = {}
    if init_checkpoint or resume:
        # A run may start from weights trained under another ruleset; it never resumes across them.
        loaded = load_checkpoint(init_checkpoint or resume, device, ruleset=ruleset if resume else None)
        init_ruleset = loaded["ruleset_version"]
        model.load_state_dict(loaded["model_state_dict"])
        model.rollout_update_index = loaded.get("rollout_update_index", 0)
        if resume:
            if loaded.get("artifact_type") != "training":
                raise ValueError("Resume requires a training checkpoint")
            previous = loaded["resolved_config"]
            # Runs saved before scripted.curriculum_set existed used the standard curriculum.
            previous = {**previous, "scripted": {"curriculum_set": "standard", **previous["scripted"]}}
            for key in ("project", "rules", "encoding", "model", "training", "self_play", "scripted", "evaluation"):
                if previous[key] != config[key]:
                    raise ValueError(f"Resume changes incompatible setting: {key}")
            # Checkpoints written before a PPO key existed resume with that key's default.
            previous_ppo = {**asdict(PPOConfig()), **previous["ppo"]}
            old_ppo = {k: v for k, v in previous_ppo.items() if k != "max_updates"}
            if old_ppo != {k: v for k, v in config["ppo"].items() if k != "max_updates"}:
                raise ValueError("Resume may only change PPO max_updates")
            optimizer.load_state_dict(loaded["optimizer_state_dict"])
            update, decisions = loaded["global_update"], loaded["total_learner_decisions"]
            state = loaded["trainer_state"]
            if "lr_scheduler" in state:
                lr_scheduler.load_state_dict(state["lr_scheduler"])
            elif ppo_config.lr_schedule != "constant":
                raise ValueError("Resume of a scheduled run requires saved lr_scheduler state")
            rng.bit_generator.state = state["generator"]
            episode_offset = state["episode_offset"]
            schedule.stage, stage_start = state["stage"], state["stage_start"]
            schedule.archive = state["archive"]
            incumbent = state["incumbent"]
            if not (directory / "best.pt").exists():
                raise ValueError("Resume requires the original run directory and best checkpoint")
            restore_rng(loaded["rng_states"])
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "provenance.json", {
        **provenance(), "device": str(device), "ruleset_version": ruleset,
        "init_checkpoint": init_checkpoint,
        "init_checkpoint_ruleset": init_ruleset if init_checkpoint else None,
    })

    def state() -> dict:
        return {
            "generator": rng.bit_generator.state, "episode_offset": episode_offset,
            "stage": schedule.stage, "stage_start": stage_start, "archive": schedule.archive,
            "incumbent": incumbent, "lr_scheduler": lr_scheduler.state_dict(),
        }

    def save(path: Path, report: dict) -> None:
        save_checkpoint(path, model, optimizer, config, update, decisions, report, state())
        restored = load_checkpoint(path, device, ruleset=ruleset)
        if path.name == "best.pt" and restored["policy_version"] != report["candidate_hash"]:
            raise ValueError("Promoted checkpoint differs from the evaluated candidate")

    def evaluate(reference: NeuralAgent | None = None) -> dict:
        settings = config["evaluation"]
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            return benchmark(
                NeuralAgent(model), settings["hands_per_major_opponent"],
                version=settings["benchmark_version"], seed_file=settings["fixed_seed_file"],
                reference=reference, ruleset=ruleset,
            )

    if not incumbent:
        incumbent = evaluate()
        write_json(run_dir / "evaluation_000000.json", incumbent)
        save(directory / "best.pt", incumbent)
    if not schedule.archive:
        initial = directory / "archive" / "initial.pt"
        schedule.add_archive(initial)
        save(initial, incumbent)
    latest_report = incumbent
    for update in range(update + 1, ppo_config.max_updates + 1):
        start = time.perf_counter()
        batch = collect_batch(
            model, schedule, rng, ppo_config.rollout_learner_decisions, episode_offset=episode_offset,
            ruleset=ruleset,
        )
        episode_offset += len(batch.episodes)
        decisions += len(batch)
        collection_time = time.perf_counter() - start
        metrics = update_ppo(model, optimizer, batch, ppo_config)
        lr_scheduler.step()
        if update % config["evaluation"]["evaluate_every_updates"] == 0 or update == ppo_config.max_updates:
            with torch.random.fork_rng():
                reference = NeuralAgent.from_checkpoint(directory / "best.pt", ruleset=ruleset)
            latest_report = evaluate(reference)
            write_json(run_dir / f"evaluation_{update:06d}.json", latest_report)
            promoted = should_promote(latest_report, incumbent, config["evaluation"])
            if promoted:
                incumbent = latest_report
            score = composite(latest_report, config["evaluation"]["weights"])
            if (
                schedule.stage in ("C0", "C1", "C2")
                and decisions - stage_start >= config["scripted"]["minimum_stage_decisions"]
                and score >= config["scripted"]["promotion_score"]
            ):
                schedule.stage = f"C{int(schedule.stage[1]) + 1}"
                stage_start = decisions
            if promoted:
                save(directory / "best.pt", latest_report)
        if update % config["self_play"]["archive_every_updates"] == 0:
            path = directory / "archive" / f"update_{update:06d}.pt"
            schedule.add_archive(path)
            save(path, latest_report)
        if update % config["logging"]["save_every_updates"] == 0 or update == ppo_config.max_updates:
            save(directory / "latest.pt", latest_report)
        log_metrics(run_dir / "metrics.jsonl", {
            "training/update": update, "total_learner_decisions": decisions,
            "total_hands": episode_offset, "wall_time": time.perf_counter() - start,
            **{f"ppo/{key}": value for key, value in metrics.items()},
            "rollout/learner_decisions_per_second": len(batch) / collection_time,
            "rollout/hands_per_second": len(batch.episodes) / collection_time,
            "rollout/mean_episode_plies": float(np.mean([e["plies"] for e in batch.episodes])),
            "rollout/opponent_type_frequency": dict(Counter(e["match_type"] for e in batch.episodes)),
            "rollout/blocks": sum(e["reason"] == "BLOCK" for e in batch.episodes),
            "rollout/draws": sum(e["rewards"][0] == 0 for e in batch.episodes),
            "rollout/legal_action_count": float(np.mean([t.mask.sum() for trajectory in batch.trajectories for t in trajectory])),
            "curriculum": schedule.stage,
            "checkpoint/benchmark_score": composite(latest_report, config["evaluation"]["weights"]),
        })
        log_metrics(run_dir / "episodes.jsonl", {"update": update, "episodes": batch.episodes})
        print(f"update={update} decisions={decisions} loss={metrics['loss']:.5f}", flush=True)
    return directory / "latest.pt"
