import hashlib
import json
from pathlib import Path

import numpy as np

from human.validate import read_jsonl, validate_record


def load_records(directory: str | Path) -> list[dict]:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256((directory / "decisions.jsonl").read_bytes()).hexdigest() != manifest["decisions_sha256"]:
        raise ValueError("Validated dataset changed; revalidate before training")
    source = Path(manifest["source_root"])
    if not source.is_dir():
        raise ValueError("Raw source/consent registry unavailable; revalidate before training")
    revoked_path = source / "revoked_matches.json"
    revoked = set(json.loads(revoked_path.read_text()) if revoked_path.exists() else [])
    records = [validate_record(record) for record in read_jsonl(directory / "decisions.jsonl")]
    records = [record for record in records if record["match_id"] not in revoked]
    if not records:
        raise ValueError("No consented validated records remain")
    return records


def grouped_split(records: list[dict], seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    matches = sorted({record["match_id"] for record in records})
    if len(matches) < 3:
        raise ValueError("BC requires at least three distinct matches for train/validation/test")
    np.random.default_rng(seed).shuffle(matches)
    n_test = max(1, len(matches) // 10)
    n_validation = max(1, len(matches) // 10)
    test, validation = set(matches[:n_test]), set(matches[n_test:n_test + n_validation])
    return (
        [r for r in records if r["match_id"] not in test | validation],
        [r for r in records if r["match_id"] in validation],
        [r for r in records if r["match_id"] in test],
    )
