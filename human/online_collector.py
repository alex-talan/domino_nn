from copy import deepcopy
from dataclasses import replace
from collections.abc import Callable

import numpy as np
import torch

from agents.policy_network import DominoActorCritic, unwrap_model
from agents.random_agent import RandomLegalAgent
from human.cli_player import request_action
from human.protocol import ActionRequest
from human.session import HumanSession
from infra.checkpoints import policy_version
from rl.buffer import RolloutBatch
from rl.transitions import Transition


def collect_online_batch(
    model: DominoActorCritic, rng: np.random.Generator, min_decisions: int, *,
    human_seat: int = 0, consent: bool = False, log_dir: str | None = None,
    action_provider: Callable[[dict], int] | None = None,
) -> RolloutBatch:
    if min_decisions < 1:
        raise ValueError("Need a positive decision target")
    frozen = deepcopy(unwrap_model(model)).eval()
    version = policy_version(frozen)
    batch = RolloutBatch([], version, update_index=frozen.rollout_update_index)
    device = next(frozen.parameters()).device
    while len(batch) < min_decisions:
        session = HumanSession(
            human_seat, consent=consent, log_dir=log_dir if consent else None,
            seed=int(rng.integers(2**63 - 1)),
        )
        random_agent = RandomLegalAgent(int(rng.integers(2**31)))
        pending: list[list[Transition]] = [[], [], [], []]
        while not session.engine.state.terminated:
            player = session.engine.state.current_player
            if player == human_seat:
                if action_provider is None:
                    request = request_action(session)
                else:
                    payload = session.view(human_seat, session.token)
                    request = ActionRequest(
                        session.match_id, human_seat, payload["turn_sequence"],
                        session.token, action_provider(payload),
                    )
                session.submit(request)
            else:
                view = session.engine.observe(player)
                if player % 2 != human_seat % 2:
                    action_tensor, logp, value = frozen.act(
                        torch.from_numpy(view["observation"]).unsqueeze(0).to(device),
                        torch.from_numpy(view["action_mask"]).unsqueeze(0).to(device),
                    )
                    action = int(action_tensor.item())
                    pending[player].append(Transition(
                        session.match_id, player, version, view["observation"].copy(),
                        view["action_mask"].copy(), action, float(logp.item()), float(value.item()),
                    ))
                else:
                    action = random_agent.select_action(**view)
                session.automated_step(action)
        from domino.rewards import terminal_rewards
        rewards = terminal_rewards(session.engine.state.winner_team)
        for player, trajectory in enumerate(pending):
            if trajectory:
                trajectory[-1] = replace(trajectory[-1], reward=rewards[player], done=True)
                batch.trajectories.append(trajectory)
        batch.episodes.append({
            "episode_id": session.match_id, "match_type": "human_online",
            "learner_team": 1 - human_seat % 2,
            "rewards": rewards, "plies": len(session.engine.state.history),
            "reason": session.engine.state.terminal_reason,
        })
    if policy_version(model) != version or unwrap_model(model).rollout_update_index != batch.update_index:
        raise ValueError("Learner changed during human collection; discard PPO samples")
    return batch
