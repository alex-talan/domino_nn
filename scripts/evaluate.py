import argparse
from pathlib import Path

import torch

from agents.neural_agent import NeuralAgent
from evaluation.tournament import benchmark
from infra.seeds import seed_all
from infra.telemetry import write_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--benchmark", default="benchmark_v1")
    parser.add_argument("--hands", type=int, default=10000)
    parser.add_argument("--seed-file")
    parser.add_argument("--reference")
    parser.add_argument(
        "--ruleset", help="Ruleset to evaluate under (default: the checkpoint's own ruleset)",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed_all(42)
    candidate = NeuralAgent.from_checkpoint(args.checkpoint, ruleset=args.ruleset)
    ruleset = args.ruleset or candidate.ruleset
    report = benchmark(
        candidate, args.hands, version=args.benchmark, seed_file=args.seed_file,
        reference=NeuralAgent.from_checkpoint(args.reference, ruleset=ruleset) if args.reference else None,
        ruleset=ruleset,
    )
    write_json(args.output, report)
    print(args.output)
