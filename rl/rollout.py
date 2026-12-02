from copy import deepcopy
from dataclasses import replace
from collections.abc import Callable

import numpy as np
import torch

from agents.base import DominoAgent
from agents.policy_network import DominoActorCritic, unwrap_model
from domino.env_adapter import DominoTurnEnv
from domino.rules import RULESET_VERSION
from infra.checkpoints import policy_version
from rl.buffer import RolloutBatch
from rl.transitions import Transition

ControllerSchedule = Callable[[int], tuple[list[DominoAgent | None], dict]]


def collect_batch(
    model: DominoActorCritic, schedule: ControllerSchedule, rng: np.random.Generator,
    min_learner_decisions: int, *, episode_offset: int = 0, ruleset: str = RULESET_VERSION,
) -> RolloutBatch:
    if min_learner_decisions < 1:
        raise ValueError("Need at least one learner decision")
    frozen = deepcopy(unwrap_model(model)).eval()
    version = policy_version(frozen)
    device = next(frozen.parameters()).device
    batch = RolloutBatch([], version, update_index=frozen.rollout_update_index)
    while len(batch) < min_learner_decisions:
        episode = episode_offset + len(batch.episodes)
        controllers, metadata = schedule(episode)
        if len(controllers) != 4 or all(c is not None for c in controllers):
            raise ValueError("A hand needs four controllers and at least one learner")
        seed = int(rng.integers(2**63 - 1))
        env = DominoTurnEnv(ruleset)
        env.reset(seed)
        pending: list[list[Transition]] = [[], [], [], []]
        while not env.is_terminal():
            player = env.current_player()
            visible = env.observe(player)
            controller = controllers[player]
            if controller is None:
                with torch.no_grad():
                    action_tensor, logp, value = frozen.act(
                        torch.from_numpy(visible["observation"]).unsqueeze(0).to(device),
                        torch.from_numpy(visible["action_mask"]).unsqueeze(0).to(device),
                    )
                action = int(action_tensor.item())
                pending[player].append(Transition(
                    str(episode), player, version, visible["observation"].copy(),
                    visible["action_mask"].copy(), action, float(logp.item()), float(value.item()),
                ))
            else:
                action = controller.select_action(visible["observation"], visible["action_mask"])
            env.step(action)
        rewards = env.terminal_rewards()
        assert rewards is not None
        for player, trajectory in enumerate(pending):
            if trajectory:
                trajectory[-1] = replace(trajectory[-1], reward=rewards[player], done=True)
                batch.trajectories.append(trajectory)
        batch.episodes.append({
            **metadata, "episode_id": str(episode), "seed": seed, "rewards": rewards,
            "plies": len(env.engine.state.history), "reason": env.engine.state.terminal_reason,
        })
    return batch
