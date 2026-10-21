import argparse
import json

from human.validate import validate_directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = validate_directory(args.input, args.output)
    print(json.dumps(report, indent=2))
    if report["quarantined_sessions"]:
        raise SystemExit(1)
