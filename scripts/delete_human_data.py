import argparse
import json
from pathlib import Path

from infra.telemetry import write_json


def delete_match(source: str | Path, match_id: str) -> None:
    root = Path(source).resolve(strict=True)
    if len(match_id) != 32 or any(character not in "0123456789abcdef" for character in match_id):
        raise ValueError("Expected exact collected match UUID")
    directory = root / match_id
    if directory.is_symlink() or directory.resolve().parent != root:
        raise ValueError("Unsafe match directory")
    registry = root / "revoked_matches.json"
    revoked = set(json.loads(registry.read_text()) if registry.exists() else [])
    revoked.add(match_id)
    write_json(registry, sorted(revoked))
    for name in ("decisions.jsonl", "events.jsonl", "metadata.jsonl"):
        path = directory / name
        if path.exists():
            path.unlink()
    if directory.exists():
        directory.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--match-id", required=True)
    args = parser.parse_args()
    delete_match(args.input, args.match_id)
    print("Raw match deleted; future dataset loads exclude its revoked consent.")
