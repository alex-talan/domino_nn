"""Environment configuration for the NN Player API (domino-nn-player-api.md §4)."""
import os
from dataclasses import dataclass
from pathlib import Path

from domino.rules import RULESET_V2, SUPPORTED_RULESETS

ANY_RULESET = "any"


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    raise ValueError(f"{name} must be true or false")


def _integer(name: str, default: int, low: int, high: int) -> int:
    value = os.getenv(name, "").strip()
    try:
        parsed = int(value) if value else default
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error
    if not low <= parsed <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return parsed


@dataclass(frozen=True)
class ServingSettings:
    checkpoint: Path
    expected_ruleset: str | None  # None accepts any supported ruleset
    deterministic: bool = True
    device: str = "cpu"
    torch_threads: int = 1
    host: str = "0.0.0.0"
    port: int = 8100

    @classmethod
    def from_env(cls) -> "ServingSettings":
        checkpoint = os.getenv("NN_CHECKPOINT", "").strip()
        if not checkpoint:
            raise ValueError("NN_CHECKPOINT must be configured")
        path = Path(checkpoint)
        if not path.is_file():
            raise ValueError(f"NN_CHECKPOINT does not exist: {path}")
        expected = os.getenv("NN_EXPECTED_RULESET", RULESET_V2).strip() or RULESET_V2
        if expected != ANY_RULESET and expected not in SUPPORTED_RULESETS:
            raise ValueError(f"NN_EXPECTED_RULESET must be one of {SUPPORTED_RULESETS} or '{ANY_RULESET}'")
        return cls(
            checkpoint=path,
            expected_ruleset=None if expected == ANY_RULESET else expected,
            deterministic=_flag("NN_DETERMINISTIC", True),
            device=os.getenv("NN_DEVICE", "cpu").strip() or "cpu",
            torch_threads=_integer("NN_TORCH_THREADS", 1, 1, 256),
            host=os.getenv("APP_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=_integer("APP_PORT", 8100, 1, 65535),
        )
