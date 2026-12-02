"""PPO training through the Domino Master API (T31/T32).

The Master plays the games; this process hosts the learner as an NN Player API in
learner mode and drives the loop:

1. Freeze the policy and serve it (sampling) on the learner endpoint.
2. Ask one or more Masters to play seeded batches (`POST /start?games=&seed=` with a
   per-batch `player_endpoints` mapping) until enough learner decisions are complete.
   A synchronous `/start` returns after every `/end`, so each batch is a sync point.
3. Drain the complete `(game_id, seat)` trajectories of that policy version and run the
   standard masked PPO update (`rl.masked_ppo.update_ppo`, same integrity checks).
4. Evaluate in process on the frozen benchmark, promote and checkpoint as `rl.trainer`.

Opponent mapping per batch (`http_training.mix`): `scripted` uses one of the
`opponent_pools` (for example Players API strategies) for the other team; `self_play`
puts the learner in all four seats; `archive` serves a random archived checkpoint of
this run from a second in-process endpoint. The learner team alternates between batches
because the Master always seats the `[6|6]` holder as p0.
"""
import json
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import uvicorn

from agents.neural_agent import NeuralAgent
from agents.policy_network import DominoActorCritic, unwrap_model
from domino.rules import RULESET_V2
from evaluation.promotion import composite, should_promote
from evaluation.tournament import benchmark
from infra.checkpoints import load_checkpoint, policy_version, save_checkpoint
from infra.config import PPOConfig, validate_config
from infra.seeds import resolve_device, seed_all
from infra.telemetry import log_metrics, provenance, write_json
from rl.buffer import RolloutBatch
from rl.masked_ppo import build_lr_scheduler, update_ppo
from serving.app import PolicyPlayer, create_app
from serving.learner import TrajectoryCollector

# (master_url, games, seed, player_endpoints) -> None; raises on failure.
BatchRunner = Callable[[str, int, int, list[str]], None]


def http_batch_runner(timeout_seconds: float, *, mirrored: bool = False) -> BatchRunner:
    """Run one synchronous Master batch (`POST /start`, master_api T08/T24/T27).

    With `mirrored`, the Master replays each deal with the two teams' endpoints swapped.
    """

    def run(master_url: str, games: int, seed: int, endpoints: list[str]) -> None:
        body = json.dumps({"player_endpoints": endpoints}).encode("utf-8")
        query = f"games={games}&seed={seed}" + ("&mirrored=true" if mirrored else "")
        request = urllib.request.Request(
            f"{master_url.rstrip('/')}/start?{query}", data=body, method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                if response.status != 202:
                    raise RuntimeError(f"Master {master_url} answered HTTP {response.status}")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"Master {master_url} answered HTTP {error.code}: {detail}") from error

    return run


class _Endpoint:
    """An in-process NN Player API served by uvicorn on a background thread."""

    def __init__(self, player: PolicyPlayer, host: str, port: int, observer=None) -> None:
        app = create_app(player_factory=lambda: player, observer=observer)
        self.server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "_Endpoint":
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("NN endpoint failed to start")
            time.sleep(0.05)
        return self

    def __exit__(self, *_exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=30)


def batch_mapping(
    kind: str, learner_team: int, learner_url: str, archive_url: str, pool: list[str],
) -> list[str]:
    if kind == "self_play":
        return [learner_url] * 4
    opponent = [archive_url] * 4 if kind == "archive" else list(pool)
    return [learner_url if seat % 2 == learner_team else opponent[seat] for seat in range(4)]


def validate_http_config(config: dict) -> None:
    validate_config(config)
    if config["rules"]["ruleset_version"] != RULESET_V2:
        raise ValueError("Training through the Master requires rules.ruleset_version double_six_partnership_v2")
    if config["training"]["mode"] not in ("scripted", "self_play"):
        raise ValueError("HTTP training supports training.mode scripted or self_play")
    settings = config["http_training"]
    if not settings["master_urls"] or settings["games_per_batch"] < 1 or settings["client_timeout_seconds"] <= 0:
        raise ValueError("http_training needs master_urls, games_per_batch >= 1 and a positive timeout")
    mix = settings["mix"]
    if set(mix) != {"scripted", "self_play", "archive"} or any(w < 0 for w in mix.values()) or sum(mix.values()) <= 0:
        raise ValueError("http_training.mix needs nonnegative scripted/self_play/archive weights")
    if mix["scripted"] > 0 and (not settings["opponent_pools"] or any(len(p) != 4 for p in settings["opponent_pools"])):
        raise ValueError("http_training.opponent_pools must hold seat-ordered lists of four endpoints")


def train_http(
    config: dict, run_name: str, *, init_checkpoint: str | None = None,
    batch_runner: BatchRunner | None = None,
) -> Path:
    validate_http_config(config)
    if Path(run_name).name != run_name or run_name in ("", ".", ".."):
        raise ValueError("run_name must be a single directory name")
    settings = config["http_training"]
    ruleset = config["rules"]["ruleset_version"]
    torch.set_num_threads(config["project"]["torch_threads"])
    seed_all(config["project"]["seed"])
    device = resolve_device(config["project"]["device"])
    model = DominoActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["ppo"]["learning_rate"])
    ppo_config = PPOConfig(**config["ppo"])
    lr_scheduler = build_lr_scheduler(optimizer, ppo_config)
    rng = np.random.default_rng(config["project"]["seed"])
    init_ruleset = None
    if init_checkpoint:
        loaded = load_checkpoint(init_checkpoint, device)
        model.load_state_dict(loaded["model_state_dict"])
        model.rollout_update_index = loaded.get("rollout_update_index", 0)
        init_ruleset = loaded["ruleset_version"]
    directory = Path(config["logging"]["checkpoints_dir"]) / run_name
    run_dir = Path(config["logging"]["output_dir"]) / run_name
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Run already exists: {directory}; use a new name")
    directory.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "provenance.json", {
        **provenance(), "device": str(device), "ruleset_version": ruleset, "transport": "master_http",
        "init_checkpoint": init_checkpoint, "init_checkpoint_ruleset": init_ruleset,
    })
    runner = batch_runner or http_batch_runner(settings["client_timeout_seconds"])
    learner_url = settings["learner_url"] or f"http://{settings['learner_host']}:{settings['learner_port']}"
    archive_url = f"http://{settings['learner_host']}:{settings['archive_port']}"
    kinds = ["scripted", "self_play", "archive"]
    weights = np.array([settings["mix"][kind] for kind in kinds], dtype=float)

    collector = TrajectoryCollector()
    frozen = deepcopy(unwrap_model(model)).eval()
    learner = PolicyPlayer(frozen, policy_version(frozen), ruleset, deterministic=False)
    archive_player = PolicyPlayer(deepcopy(frozen), policy_version(frozen), ruleset, deterministic=False)
    archive: list[str] = []
    update = decisions = batch_index = 0

    def trainer_state() -> dict:
        return {"transport": "master_http", "batch_index": batch_index, "archive": archive}

    def save(path: Path, report: dict) -> None:
        save_checkpoint(path, model, optimizer, config, update, decisions, report, trainer_state())

    def evaluate(reference: NeuralAgent | None = None) -> dict:
        evaluation = config["evaluation"]
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            return benchmark(
                NeuralAgent(model), evaluation["hands_per_major_opponent"],
                version=evaluation["benchmark_version"], seed_file=evaluation["fixed_seed_file"],
                reference=reference, ruleset=ruleset,
            )

    incumbent = evaluate()
    write_json(run_dir / "evaluation_000000.json", incumbent)
    save(directory / "best.pt", incumbent)
    archive.append(str((directory / "archive" / "initial.pt").resolve()))
    save(Path(archive[-1]), incumbent)
    latest_report = incumbent

    with _Endpoint(learner, settings["learner_host"], settings["learner_port"], collector), \
            _Endpoint(archive_player, settings["learner_host"], settings["archive_port"]), \
            ThreadPoolExecutor(max_workers=len(settings["master_urls"])) as pool:
        for update in range(1, ppo_config.max_updates + 1):
            start = time.perf_counter()
            frozen = deepcopy(unwrap_model(model)).eval()
            version = policy_version(frozen)
            learner.swap(frozen, version, ruleset)
            batch_kinds: Counter[str] = Counter()
            while collector.decisions(version) < ppo_config.rollout_learner_decisions:
                jobs = []
                for master_url in settings["master_urls"]:
                    kind = str(rng.choice(kinds, p=weights / weights.sum()))
                    if kind == "archive":
                        path = str(rng.choice(archive))
                        payload = load_checkpoint(path, device, ruleset=ruleset)
                        opponent = DominoActorCritic().to(device)
                        opponent.load_state_dict(payload["model_state_dict"])
                        archive_player.swap(opponent, payload["policy_version"], ruleset)
                    pool_index = int(rng.integers(len(settings["opponent_pools"]))) if settings["opponent_pools"] else 0
                    endpoints = batch_mapping(
                        kind, batch_index % 2, learner_url, archive_url,
                        settings["opponent_pools"][pool_index] if settings["opponent_pools"] else [],
                    )
                    seed = config["project"]["seed"] * 1_000_003 + batch_index
                    jobs.append(pool.submit(runner, master_url, settings["games_per_batch"], seed, endpoints))
                    batch_kinds[kind] += 1
                    batch_index += 1
                    if kind == "archive":
                        break  # the archive endpoint serves one checkpoint at a time
                for job in jobs:
                    job.result()
            trajectories, episodes = collector.drain(version)
            batch = RolloutBatch(trajectories, version, episodes, update_index=frozen.rollout_update_index)
            decisions += len(batch)
            collection_time = time.perf_counter() - start
            metrics = update_ppo(model, optimizer, batch, ppo_config)
            lr_scheduler.step()
            if update % config["evaluation"]["evaluate_every_updates"] == 0 or update == ppo_config.max_updates:
                with torch.random.fork_rng():
                    reference = NeuralAgent.from_checkpoint(directory / "best.pt", ruleset=ruleset)
                latest_report = evaluate(reference)
                write_json(run_dir / f"evaluation_{update:06d}.json", latest_report)
                if should_promote(latest_report, incumbent, config["evaluation"]):
                    incumbent = latest_report
                    save(directory / "best.pt", latest_report)
            if update % config["self_play"]["archive_every_updates"] == 0:
                path = directory / "archive" / f"update_{update:06d}.pt"
                save(path, latest_report)
                archive.append(str(path.resolve()))
                archive[:] = archive[-config["self_play"]["archive_max_checkpoints"]:]
            if update % config["logging"]["save_every_updates"] == 0 or update == ppo_config.max_updates:
                save(directory / "latest.pt", latest_report)
            rewards = [episode["reward"] for episode in episodes]
            log_metrics(run_dir / "metrics.jsonl", {
                "training/update": update, "total_learner_decisions": decisions,
                "wall_time": time.perf_counter() - start, "transport": "master_http",
                **{f"ppo/{key}": value for key, value in metrics.items()},
                "rollout/learner_decisions_per_second": len(batch) / collection_time,
                "rollout/trajectories": len(trajectories),
                "rollout/learner_win_rate": float(np.mean([r > 0 for r in rewards])) if rewards else None,
                "rollout/batch_kinds": dict(batch_kinds),
                "rollout/dropped_decisions": collector.dropped,
                "checkpoint/benchmark_score": composite(latest_report, config["evaluation"]["weights"]),
            })
            print(f"update={update} decisions={decisions} loss={metrics['loss']:.5f}", flush=True)
    return directory / "latest.pt"
