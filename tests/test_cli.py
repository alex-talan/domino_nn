import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from infra.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", [
    "train", "evaluate", "export_policy", "play_cli", "validate_logs", "collect_human",
    "delete_human_data", "qualify_engine",
])
def test_command_help(script: str) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_training_evaluation_export_commands(tmp_path) -> None:
    config = load_config(ROOT / "configs" / "smoke.yaml")
    config["ppo"]["max_updates"] = 1
    config["ppo"]["rollout_learner_decisions"] = 16
    config["evaluation"]["hands_per_major_opponent"] = 2
    config["logging"]["output_dir"] = str(tmp_path / "runs")
    config["logging"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    config_path = tmp_path / "smoke.yaml"
    config_path.write_text(yaml.safe_dump(config))
    checkpoint = tmp_path / "checkpoints" / "smoke" / "best.pt"
    commands = [
        ["train.py", "--config", str(config_path)],
        ["evaluate.py", "--checkpoint", str(checkpoint), "--hands", "2", "--output", str(tmp_path / "eval.json")],
        ["export_policy.py", "--checkpoint", str(checkpoint), "--output", str(tmp_path / "exported.pt")],
    ]
    for script, *arguments in commands:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *arguments],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
    assert (tmp_path / "exported.pt").is_file()
