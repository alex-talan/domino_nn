import argparse

from infra.checkpoints import export_policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export_policy(args.checkpoint, args.output)
    print(args.output)
