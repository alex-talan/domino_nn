# DominoRL

A Python/NumPy rules engine and PyTorch masked-PPO learner for one double-six, four-player partnership domino hand. The actor sees only its own hand, public played tiles, endpoints, remaining counts, and publicly established pass evidence.

The normative design is [the technical specification](docs/specs/dominoRL_technical_specification.md).
The package directories live directly in this repository root.

## Install and test

PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

Python 3.11+ is the target; the current tested environment is Windows x64, Python 3.13.15, NumPy 2.5.4, PyTorch 2.14.1, PyYAML 6.0.3 and pytest 9.1.1. [requirements-lock.txt](requirements-lock.txt) pins that environment, not all Python/platform combinations. PyTorch's default Windows wheel here is CPU-only. For another platform or CUDA installation, select a compatible PyTorch build, install this project, and re-run qualification. No GPU is required.

Quick tests exclude long qualification runs. Run these explicitly:

```powershell
.\.venv\Scripts\python.exe scripts\qualify_engine.py --hands 100000 --output runs\g1.json
.\.venv\Scripts\python.exe -m pytest -q -m stress tests\test_neural.py
```

The first command checks every committed state and replays every hand, using mixed random/scripted controllers. G1 requires the full 100,000 hands, not a representative subset. The second runs 1,000 complete all-neural hands.

## Train and evaluate

First exercise the complete pipeline with a small, explicitly noncompetitive run:

```powershell
.\.venv\Scripts\python.exe scripts\train.py --config configs\smoke.yaml --run-name smoke
.\.venv\Scripts\python.exe scripts\evaluate.py --checkpoint checkpoints\smoke\best.pt --benchmark benchmark_v1 --hands 20
.\.venv\Scripts\python.exe scripts\export_policy.py --checkpoint checkpoints\smoke\best.pt --output checkpoints\smoke\exported_policy.pt
```

Actual experiment configurations:

```powershell
.\.venv\Scripts\python.exe scripts\train.py --config configs\scripted_ppo.yaml --run-name scripted_baseline
.\.venv\Scripts\python.exe scripts\train.py --config configs\self_play.yaml --run-name self_play --init-checkpoint checkpoints\scripted_baseline\best.pt
.\.venv\Scripts\python.exe scripts\evaluate.py --checkpoint checkpoints\self_play\best.pt --benchmark benchmark_v1 --hands 10000 --reference checkpoints\scripted_baseline\best.pt --output runs\self_play\release_evaluation.json
```

Every experiment config overrides [configs/base.yaml](configs/base.yaml). Default PPO uses 16,384 learner decisions per rollout, completed hands only, per-seat GAE, Adam 3e-4, four epochs, and minibatches of 256. Training starts in
C0 and advances through C3 only after benchmark and sample-budget thresholds. Switch to the self-play config for C4. Self-play uses the configured 50/30/20 current/archive/scripted mixture; a frozen initial checkpoint bootstraps the pool.

`--init-checkpoint` initializes weights for a new experiment (including BC to PPO). `--resume` restores optimizer, RNGs, archive, counters, and curriculum in the original run directory. Keep its `best.pt` and archive files. To extend a run,
copy its experiment YAML, increase `ppo.max_updates`, and run:

```powershell
.\.venv\Scripts\python.exe scripts\train.py --config configs\your_extended_config.yaml --run-name scripted_baseline --resume checkpoints\scripted_baseline\latest.pt
```

Only the PPO update limit may change within the algorithm settings when resuming. Existing runs are never silently overwritten.

Run artifacts:

- `runs/<name>/config.json`, `provenance.json`, `metrics.jsonl`, `episodes.jsonl`
- frozen `evaluation_*.json` reports
- `checkpoints/<name>/latest.pt`, `best.pt`, and the historical pool

Benchmarks pair each deal with both team assignments. `benchmark_v1` includes 5,000 immutable deal seeds (1,000,000 through 1,004,999), supporting 10,000 hands per opponent. An explicit seed file can override that list; its hash is part
of the report, and promotion rejects mismatched suites. The composite score is win + half-draw, equally weighted over the five scripted baselines. Defaults require +0.01 improvement and at most 0.02 regression against any baseline.
Reference neural results are reported separately, not inserted into that score. The initial evaluated policy establishes the incumbent; `best` does not mean that a strength target has been reached. Small smoke benchmarks are not
statistically meaningful evidence of improvement. The paired normal interval is approximate; the Wilson interval is descriptive and does not model pairing.

## Playing and training with the Domino Master

The NN player can play in Domino Master games and be trained through the Master. See
[docs/master-integration.md](docs/master-integration.md):

- ruleset `double_six_partnership_v2` (the Master's blocked-game rule) and the v2
  configs (`configs/*_v2.yaml`), with copies of the Players API strategies in the
  curriculum and in `benchmark_v2`;
- the NN Player API (`python -m serving`, `compose.yaml`, spec
  [domino-nn-player-api.md](docs/specs/domino-nn-player-api.md));
- PPO through the Master (`scripts/train_http.py`) and HTTP qualification
  (`scripts/http_qualification.py`).

## Human demonstrations and behavior cloning

```powershell
.\.venv\Scripts\python.exe scripts\play_cli.py --mode human_demonstrations --log-dir datasets\human\new_sessions
.\.venv\Scripts\python.exe scripts\validate_logs.py --input datasets\human\new_sessions --output datasets\human\validated
.\.venv\Scripts\python.exe scripts\train.py --config configs\human_bc.yaml --run-name human_bc --human-data datasets\human\validated
```

At least three distinct matches are required for whole-match train/validation/test splits. Each CLI invocation creates one hand and one match. Collection asks for explicit opt-in; declining allows play without writing human logs. A local session supports one human seat and programmed/neural seats. Multiple networked human clients and a web UI are not implemented.

The same CLI supports `human_vs_neural`, `mixed_human_partner`, and `human_tournament_eval` with `--checkpoint`. The single local human's other team seat is scripted in human-vs-neural mode. In mixed mode, the neural controller is the human's partner. CLI games alone do not create PPO samples.

Raw logs include private server replay seeds. **Do not distribute the raw directory to players or serve it through a client API.** A local operator with filesystem access is trusted; seat tokens are an in-process boundary, not operating-system isolation. Client views omit seeds and all other hands. Logs are retained until the operator deletes them. Restrict filesystem access using the host's permissions; the human workflows start no network service.

Validation replays the exact pre-action state, verifies masks and accepted moves, rejects conflicting events, and reports quarantined sessions without silently training on them. Output must be a new, separate directory. The sanitized dataset contains only consented decision records and an integrity manifest. An abandoned hand's valid accepted human choices can still be used for BC.

BC trains the encoder and actor with masked NLL; the critic head is not supervised. It early-stops on held-out NLL and writes `best_validation.pt`, classification metrics, and an actual playing benchmark. This checkpoint is not automatically production-promoted. Start simulated PPO from it using `--init-checkpoint`. For PPO -> human adaptation -> PPO, supply the previous PPO checkpoint to the BC command, then initialize a new PPO run from its result. Mixed BC/PPO objectives are deliberately rejected rather than silently ignored.

To revoke future use and delete a raw collected match:

```powershell
.\.venv\Scripts\python.exe scripts\delete_human_data.py --input datasets\human\new_sessions --match-id EXACT_MATCH_UUID
```

Future validated dataset loads consult that source's revocation registry, so keep the source/registry available. This does not delete copied datasets or unlearn existing checkpoints: operators must remove external copies and retrain models when their deletion obligations require it. Do not store names/contact details in match IDs. Participant-separated splits are not available without additional consented participant identifiers.

Optional live-human PPO:

```powershell
.\.venv\Scripts\python.exe scripts\collect_human.py --config configs\human_online.yaml --checkpoint checkpoints\scripted_baseline\best.pt
```

The learner controls the opposing partnership; a scripted teammate plays with the human. The collector keeps one frozen policy until enough complete hands arrive, then performs one PPO update per configured window (one by default). This is a synchronous, dedicated collection window, not an asynchronous server. Exiting early produces no PPO update. Human choices are separately logged for BC only with consent. The default 16,384-decision target is intentionally large; use an explicitly overridden config for a small live experiment. No human data is needed for simulated PPO.

## Inference

The export is a restricted-loader-compatible model-only state dictionary with
ruleset, observation, action, architecture, and policy-hash metadata:

```python
from agents.neural_agent import NeuralAgent

agent = NeuralAgent.from_checkpoint("checkpoints/smoke/exported_policy.pt")
# observation: NumPy float32[104]; action_mask: NumPy bool[57]
action = agent.select_action(observation, action_mask, deterministic=True)
```

All loaders use `torch.load(..., weights_only=True)` and verify versions, weights, and hashes. Still accept only artifacts from sources you trust; restricted loading is not a general resource-exhaustion sandbox. 
## Scope and remaining optional work

Implemented: engine (rulesets v1 and v2), observations, seven scripted agents (including the Players API copies), NN Player API for the Master, PPO through the Master, PPO, scripted curriculum, self-play/archive pool, paired evaluation/promotion, consented CLI logs, replay validation, grouped BC, dedicated live-human PPO, checkpoint restart, and inference export. Engine modules have no PyTorch imports.

Deferred: PettingZoo AEC adapter, networked/multiple-human sessions, optional scripted-demonstration BC generation, mixed-objective BC/PPO, recurrent/belief models, and GPU/distributed optimizations. JSON/JSONL is the experiment logger; TensorBoard is not required. The PyTorch skill is applied, but speculative compilation/mixed-precision changes are intentionally avoided for this small FP32 baseline.

Training functionality and measured playing strength are separate deliverables. Do not claim convergence, production promotion, or human skill improvement from synthetic fixtures or short smoke runs.
