import argparse
from pathlib import Path

from infra.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-checkpoint")
    initialization.add_argument("--resume")
    parser.add_argument("--human-data")
    parser.add_argument(
        "--max-updates", type=int, help="Override ppo.max_updates (bounded runs; may change on --resume)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_updates is not None:
        if args.max_updates < 1:
            parser.error("--max-updates must be positive")
        config["ppo"]["max_updates"] = args.max_updates
    run_name = args.run_name or Path(args.config).stem
    if config["training"]["mode"] == "human_bc":
        from human.behavior_cloning import train_bc
        if not args.human_data or args.resume:
            parser.error("BC requires --human-data and does not use --resume")
        path = train_bc(config, args.human_data, run_name, args.init_checkpoint)
    else:
        from rl.trainer import train
        if args.human_data:
            parser.error("--human-data is only valid for human_bc")
        path = train(config, run_name, init_checkpoint=args.init_checkpoint, resume=args.resume)
    print(path)


if __name__ == "__main__":
    main()
