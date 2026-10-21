import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml


def source_revision() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for folder in ("domino", "agents", "rl", "infra", "evaluation", "human", "scripts"):
        for path in sorted((root / folder).glob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return "sha256:" + digest.hexdigest()


def provenance() -> dict:
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "torch": str(torch.__version__), "pyyaml": yaml.__version__,
        "cuda": torch.version.cuda, "source_revision": source_revision(),
    }


def write_json(path: str | Path, payload: dict | list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, allow_nan=False)
    handle, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def log_metrics(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, allow_nan=False) + "\n")
