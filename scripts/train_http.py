"""PPO through the Domino Master API (rl/http_trainer.py; docs/training.md, HTTP training)."""
import argparse
from pathlib import Path

from infra.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--max-updates", type=int, help="Override ppo.max_updates")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.max_updates is not None:
        if args.max_updates < 1:
            parser.error("--max-updates must be positive")
        config["ppo"]["max_updates"] = args.max_updates
    from rl.http_trainer import train_http

    print(train_http(config, args.run_name or Path(args.config).stem, init_checkpoint=args.init_checkpoint))


if __name__ == "__main__":
    main()
