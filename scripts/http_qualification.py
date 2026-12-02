"""T33: HTTP qualification. Compare NN win rates through the Master with in-process benchmarks.

The script serves the checkpoint itself (deterministic NN Player API) for the NN team,
asks a running Master to play seeded, mirrored batches against Players API opponents
(each deal is played twice with the teams swapped), counts the results from the `/end`
notifications, and runs the matching in-process ruleset-v2 benchmark against the Players
API strategy copies (`master_greedy`, `master_random`). Both are reported with 95% Wilson
intervals; they agree when the difference is within the combined sampling error.

Example (Master on :7000, Players API Greedy on :5002/:5004, Random on :5012/:5014):
    python scripts/http_qualification.py --checkpoint checkpoints/scripted_v2/best.pt \
        --opponent greedy=http://localhost:5002,http://localhost:5004 \
        --opponent random=http://localhost:5012,http://localhost:5014 --games 200
"""
import argparse
import json
import math
import threading
from pathlib import Path

import torch

from agents.neural_agent import NeuralAgent
from domino.rules import RULESET_V2
from evaluation.metrics import wilson
from evaluation.tournament import paired_tournament
from rl.curriculum import AGENT_TYPES
from rl.http_trainer import _Endpoint, http_batch_runner
from serving.app import PolicyPlayer
from serving.config import ServingSettings
from serving.models import EndRequest

IN_PROCESS_COPY = {"greedy": "master_greedy", "random": "master_random"}


class ResultCounter:
    """Collects the NN team's result per game from `/end` (one notification per NN seat)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.results: dict[str, bool] = {}

    def record(self, *_args) -> None:
        pass

    def finish(self, _seat: int | None, result: EndRequest) -> None:
        if result.game_id is not None and result.reason != "no_contest":
            with self._lock:
                self.results[str(result.game_id)] = result.win


def interval(successes: float, total: int) -> tuple[float, float, float]:
    """Rate with its 95% Wilson interval (evaluation.metrics.wilson)."""
    if total == 0:
        return math.nan, math.nan, math.nan
    low, high = wilson(round(successes), total)
    return successes / total, low, high


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--master-url", default="http://localhost:7000")
    parser.add_argument("--opponent", action="append", required=True,
                        help="name=url_seat_a,url_seat_b (name: greedy or random)")
    parser.add_argument("--games", type=int, default=200, help="Deals per opponent (x2 with mirroring)")
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8112)
    parser.add_argument("--client-timeout", type=float, default=3600)
    parser.add_argument("--output", type=Path, default=Path("runs/http_qualification.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)

    settings = ServingSettings(Path(args.checkpoint), RULESET_V2, deterministic=True)
    player = PolicyPlayer.from_checkpoint(settings)
    candidate = NeuralAgent.from_checkpoint(args.checkpoint, ruleset=RULESET_V2)
    nn_url = f"http://{args.host}:{args.port}"
    runner = http_batch_runner(args.client_timeout, mirrored=True)
    report: dict = {"checkpoint": args.checkpoint, "policy_version": player.policy_version,
                    "games_per_opponent": args.games, "seed": args.seed, "opponents": {}}
    for spec in args.opponent:
        name, urls = spec.split("=", 1)
        seat_a, seat_b = urls.split(",")
        counter = ResultCounter()
        with _Endpoint(player, args.host, args.port, counter):
            # NN at p0/p2; mirroring replays each deal with the NN at p1/p3.
            runner(args.master_url, args.games, args.seed, [nn_url, seat_a, nn_url, seat_b])
        wins = sum(counter.results.values())
        http = interval(wins, len(counter.results))
        local = paired_tournament(
            candidate, lambda seed, kind=AGENT_TYPES[IN_PROCESS_COPY[name]]: kind(seed),
            range(10_000_000 + args.seed, 10_000_000 + args.seed + args.games), ruleset=RULESET_V2,
        )
        local_hands = 2 * args.games
        in_process = interval(local["score"] * local_hands, local_hands)
        se = math.sqrt(
            (http[0] * (1 - http[0])) / max(len(counter.results), 1)
            + (in_process[0] * (1 - in_process[0])) / local_hands
        )
        report["opponents"][name] = {
            "http": {"games": len(counter.results), "win_rate": http[0], "ci95": http[1:]},
            "in_process": {"opponent": IN_PROCESS_COPY[name], "hands": local_hands,
                           "score": in_process[0], "ci95": in_process[1:]},
            "difference": http[0] - in_process[0],
            "agree": abs(http[0] - in_process[0]) <= 1.96 * se,
        }
        print(json.dumps({name: report["opponents"][name]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.output)
    raise SystemExit(0 if all(o["agree"] for o in report["opponents"].values()) else 1)


if __name__ == "__main__":
    main()
