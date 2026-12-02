"""Learner mode for the NN Player API (T30): on-policy PPO data from games run by the Master.

The served policy samples actions (not argmax) with a frozen snapshot. Every decision is
stored with its observation, mask, action, log-probability, value and policy version,
keyed by `(game_id, seat)`. The Master's `/end` closes the trajectory with the team
reward (+1/-1) on the seat's last decision, exactly as `rl.rollout` does in process.
Games without a game id, without an `/end` (disqualification, timeout) or ending as
`no_contest` never become samples.
"""
import logging
import threading
from dataclasses import replace

from rl.transitions import Transition
from serving.app import Decision
from serving.models import EndRequest, PlayRequest

logger = logging.getLogger("domino_nn.learner")


class TrajectoryCollector:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[tuple[str, int], list[Transition]] = {}
        self._complete: list[list[Transition]] = []
        self._episodes: list[dict] = []
        self.dropped = 0

    def record(self, request: PlayRequest, seat: int, decision: Decision) -> None:
        if request.game_id is None:
            with self._lock:
                self.dropped += 1
            return
        transition = Transition(
            str(request.game_id), seat, decision.policy_version, decision.observation,
            decision.action_mask, decision.action, decision.log_prob, decision.value,
        )
        with self._lock:
            self._pending.setdefault((str(request.game_id), seat), []).append(transition)

    def finish(self, endpoint_seat: int | None, result: EndRequest) -> None:
        seat = int(result.player[1]) if result.player is not None else endpoint_seat
        if result.game_id is None or seat is None:
            logger.warning("learner_end_ignored reason=missing game_id or seat")
            return
        key = (str(result.game_id), seat)
        with self._lock:
            trajectory = self._pending.pop(key, None)
            if trajectory is None:
                return  # the seat never acted (for example a forfeited opening)
            if result.reason == "no_contest":
                self.dropped += len(trajectory)
                return
            trajectory[-1] = replace(trajectory[-1], reward=1.0 if result.win else -1.0, done=True)
            self._complete.append(trajectory)
            self._episodes.append({
                "episode_id": key[0], "seat": seat, "reward": trajectory[-1].reward,
                "reason": result.reason, "decisions": len(trajectory),
            })

    def decisions(self, policy_version: str) -> int:
        with self._lock:
            return sum(len(t) for t in self._complete if t[0].policy_version == policy_version)

    def drain(self, policy_version: str) -> tuple[list[list[Transition]], list[dict]]:
        """Completed trajectories of `policy_version`; everything else is discarded."""
        with self._lock:
            current = [
                index for index, trajectory in enumerate(self._complete)
                if all(x.policy_version == policy_version for x in trajectory)
            ]
            keep = [self._complete[index] for index in current]
            episodes = [self._episodes[index] for index in current]
            stale = len(self._complete) - len(keep)
            unfinished = sum(len(t) for t in self._pending.values())
            self._complete, self._episodes, self._pending = [], [], {}
            self.dropped += unfinished
        if stale or unfinished:
            logger.info("learner_drain stale_trajectories=%d unfinished_decisions=%d", stale, unfinished)
        return keep, episodes
