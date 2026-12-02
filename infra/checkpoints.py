import hashlib
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from agents.policy_network import MODEL_ARCHITECTURE, DominoActorCritic, unwrap_model
from domino.observation import OBS_VERSION
from domino.rules import ACTION_VERSION, SUPPORTED_RULESETS
from infra.telemetry import source_revision

# The ruleset is stored per checkpoint (spec §2.5.1); the encodings and network are fixed.
VERSIONS = {
    "obs_version": OBS_VERSION, "action_version": ACTION_VERSION,
    "model_architecture": MODEL_ARCHITECTURE,
}


def policy_version(model: DominoActorCritic) -> str:
    digest = hashlib.sha256()
    for name, tensor in unwrap_model(model).state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def capture_rng() -> dict:
    state = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
    }


def restore_rng(states: dict) -> None:
    random.setstate(states["python"])
    torch.set_rng_state(states["torch"].cpu())
    if states["cuda"]:
        if not torch.cuda.is_available():
            raise ValueError("Cannot resume CUDA RNG state on a CPU-only host")
        torch.cuda.set_rng_state_all([state.cpu() for state in states["cuda"]])
    name, keys, pos, has_gauss, cached = states["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))


def atomic_save(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_checkpoint(
    path: str | Path, model: DominoActorCritic, optimizer: torch.optim.Optimizer,
    config: dict, update: int, total_decisions: int, benchmark: dict,
    trainer_state: dict,
) -> None:
    # Save the uncompiled module so keys never carry torch.compile's "_orig_mod." prefix.
    model = unwrap_model(model)
    atomic_save({
        **VERSIONS, "ruleset_version": config["rules"]["ruleset_version"],
        "artifact_type": "training", "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "resolved_config": config,
        "global_update": update, "total_learner_decisions": total_decisions,
        "policy_version": policy_version(model), "rng_states": capture_rng(),
        "rollout_update_index": model.rollout_update_index,
        "source_revision": source_revision(), "benchmark_summary": benchmark,
        "trainer_state": trainer_state,
    }, path)


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu", *, ruleset: str | None = None,
) -> dict:
    """Load and verify a checkpoint; with `ruleset`, refuse one trained under another ruleset."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a versioned mapping")
    for key, expected in VERSIONS.items():
        if payload.get(key) != expected:
            raise ValueError(f"Incompatible checkpoint {key}: {payload.get(key)!r}")
    if payload.get("ruleset_version") not in SUPPORTED_RULESETS:
        raise ValueError(f"Incompatible checkpoint ruleset_version: {payload.get('ruleset_version')!r}")
    if ruleset is not None and payload["ruleset_version"] != ruleset:
        raise ValueError(
            f"Checkpoint was trained under {payload['ruleset_version']!r}, expected {ruleset!r}"
        )
    devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        model = DominoActorCritic().to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.rollout_update_index = payload.get("rollout_update_index", 0)
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Checkpoint has nonfinite weights")
    if payload.get("policy_version") != policy_version(model):
        raise ValueError("Checkpoint policy hash mismatch")
    return payload


def export_policy(source: str | Path, destination: str | Path) -> None:
    payload = load_checkpoint(source)
    atomic_save({
        **VERSIONS, "ruleset_version": payload["ruleset_version"], "artifact_type": "inference",
        "model_state_dict": payload["model_state_dict"],
        "policy_version": payload["policy_version"],
        "rollout_update_index": payload.get("rollout_update_index", 0),
    }, destination)
