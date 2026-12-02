# DominoRL — Training Guide

This guide explains, step by step, how to train the DominoRL neural network: where the training data comes from (format, structure, volume), which commands to run, what each phase produces, how long it takes, and how to tell whether training is working.

- Network architecture, inputs and outputs: [neural-network-architecture.md](neural-network-architecture.md)
- Normative contract (rules, encodings, PPO, BC, evaluation): [dominoRL_technical_specification.md](specs/dominoRL_technical_specification.md), §8, §10, §12, §13, §14 and §15. If this guide and the specification disagree, **the specification wins**.

All commands are PowerShell, run from the repository root, with the virtual environment activated (`.\.venv\Scripts\Activate.ps1`) so that `python` refers to `.venv\Scripts\python.exe`.

---

## Table of contents

1. [Training at a glance](#1-training-at-a-glance)
2. [Prerequisites](#2-prerequisites)
3. [Training data: where it comes from](#3-training-data-where-it-comes-from)
4. [Step-by-step: automated training (no humans needed)](#4-step-by-step-automated-training-no-humans-needed)
5. [Step-by-step: training with human players](#5-step-by-step-training-with-human-players)
6. [Resuming and extending a run](#6-resuming-and-extending-a-run)
7. [Configuration reference](#7-configuration-reference)
8. [Outputs and monitoring](#8-outputs-and-monitoring)
9. [Compute and time budget (measured)](#9-compute-and-time-budget-measured)
10. [Troubleshooting](#10-troubleshooting)
11. [Checklists](#11-checklists)

---

## 1. Training at a glance

The network can be trained in three ways. Only the first is required.

| Pathway | Algorithm | Data source | Needs humans? | Command |
|---|---|---|---|---|
| **A. Simulated RL** (main) | Masked PPO | Generated on the fly by the game engine (self-generated games) | No | `scripts/train.py` with `scripted_ppo.yaml`, then `self_play.yaml` |
| **B1. Human imitation** | Behavior cloning (BC) | Recorded, consented human decisions | Yes (offline) | `play_cli.py` → `validate_logs.py` → `train.py` with `human_bc.yaml` |
| **B2. Online RL vs humans** (optional) | Masked PPO | Live games against a human | Yes (live) | `scripts/collect_human.py` |

The recommended default pipeline is:

```mermaid
flowchart LR
    Q["0. Install + tests<br/>+ engine qualification (G1)"] --> S["1. Smoke run<br/>(minutes)"]
    S --> A2["2. PPO vs scripted<br/>curriculum C0→C3"]
    A2 --> A3["3. Self-play + archive pool<br/>(C4, 50/30/20 mix)"]
    A3 --> E["4. Frozen benchmark<br/>evaluation"]
    E --> X["5. Export inference<br/>artifact"]
    H["Optional: human BC<br/>(workflow H1 or H2)"] -.-> A2
    A3 -.-> H
```

**Key idea:** PPO does **not** need a pre-built dataset. Each PPO update plays thousands of fresh hands with the *current* (frozen) network, learns from them once, and discards them. Only human behavior cloning uses a stored dataset.

---

## 2. Prerequisites

### 2.1 Environment

- **Python:** 3.11+ (tested: Windows x64, Python 3.13).
- **Pinned dependencies:** NumPy, PyTorch (CPU build), PyYAML and pytest, pinned in [requirements-lock.txt](../requirements-lock.txt).
- **GPU:** not required. The network has about 107k parameters and the run time is dominated by game simulation on the CPU.

```powershell
uv venv .venv --python 3.13
.\.venv\Scripts\Activate.ps1
$env:UV_LINK_MODE = "copy"            # needed if the uv cache and repo are on cloud-synced storage (e.g. OneDrive)
uv pip install -r requirements-lock.txt
uv pip install -e ".[dev]"
```

(Using plain pip instead: `python -m venv .venv`, then `python -m pip install -e ".[dev]"`.)

### 2.2 Verify the code before training

```powershell
python -m pytest -q                                                       # ~1 min, must be all green
python scripts\qualify_engine.py --hands 100000 --output runs\g1.json     # acceptance gate G1
python -m pytest -q -m stress tests\test_neural.py                        # gate G3: 1,000 all-neural hands
```

Spec §12.2 requires the engine qualification to pass (**zero** illegal actions, inventory errors or unreplayable hands) before any PPO training. You only need to repeat it after changing the engine, rules, observations or agents.

---

## 3. Training data: where it comes from

### 3.1 PPO data (pathway A): simulated, per update

**Source.** [rollout.py](../rl/rollout.py) `collect_batch` plays complete hands with the engine:

- Seats controlled by the **learner** use a frozen copy of the current network, sampling actions stochastically.
- The other seats use a scripted agent, an archived neural checkpoint, or the current network again (in self-play).
- Each hand uses a fresh random deal seed.

**What is recorded.** Only the **learner's** decisions are recorded, one `Transition` each ([transitions.py](../rl/transitions.py)). Opponent moves are part of the environment and are never used as training samples.

| Field | Type / shape | Meaning |
|---|---|---|
| `episode_id` | `str` | Hand identifier within the run |
| `player` | `int` 0–3 | Seat that made the decision |
| `policy_version` | `str` (SHA-256) | Hash of the frozen network weights that produced the sample |
| `obs` | `float32[104]` (read-only) | Pre-action observation (see the architecture guide, §2) |
| `mask` | `bool[57]` (read-only) | Pre-action legal-action mask |
| `action` | `int` 0–56 | Sampled action |
| `old_log_prob` | `float` | `log π_old(action | obs, mask)` at collection time |
| `old_value` | `float` | Critic's `V(obs)` at collection time |
| `reward` | `float` | `0` except on the seat's **last** decision: `+1` win / `−1` loss / `0` draw for its team |
| `done` | `bool` | `True` only on the seat's last decision of the hand |

**Structure.** Samples are grouped into one trajectory per `(episode, seat)`, i.e. a seat's own consecutive decisions in one hand. GAE (γ = 0.99, λ = 0.95) runs **per trajectory** ([gae.py](../rl/gae.py)). The batch is then flattened into tensors by `RolloutBatch.tensors` ([buffer.py](../rl/buffer.py)). That step also rejects batches that are stale, have mixed policy versions, contain duplicate seat trajectories, or have invalid masks.

**Volume per PPO update** (default `rollout_learner_decisions: 16384`; the last hand is always finished, so a batch can slightly exceed the target):

| Quantity | Typical value | Notes |
|---|---|---|
| Plies (moves incl. passes) per hand | ≈ 26–27 | Measured: 26.7 (scripted runs), 25.7 (self-play smoke) |
| Decisions per seat per hand | ≈ 6.7 | ≈ 27 / 4 |
| Learner decisions per hand | ≈ 13.4 (2 learner seats) / ≈ 27 (4 learner seats) | 2 seats vs scripted or archive opponents; 4 seats in current-vs-current self-play |
| Hands per update | ≈ 1,220 (scripted mode) / ≈ 820 (default self-play mix) | Measured scripted run: 639,234 decisions in 47,696 hands |
| Batch tensor memory | ≈ 8 MB | 16,384 × (416 B obs + 57 B mask + scalars) |
| Mean legal actions per decision | ≈ 2.1 | Many decisions are forced or nearly forced |

Nothing is stored for reuse. Per-hand **metadata** (seed, opponents, rewards, plies, end reason) is logged to `runs/<run>/episodes.jsonl`, at about 250 KB per update (see §8).

### 3.2 Human demonstration data (pathways B1/B2): recorded, validated, versioned

Human data is produced **only** by the CLI client ([cli_player.py](../human/cli_player.py)), and **only after explicit opt-in**. If the player declines consent, the game is played but nothing is written.

#### 3.2.1 Raw collection layout (`--log-dir`, default `datasets/human/new_sessions`)

Each CLI invocation is **one match containing one hand**, and creates one directory named by a random 32-hex match ID:

```text
datasets/human/new_sessions/
├── 3f2a…e9/                    ← one match (match_id = uuid4 hex)
│   ├── metadata.jsonl          ← 1 line: match_id, hand_id, ruleset_version, seed (PRIVATE)
│   ├── events.jsonl            ← every public move of the hand, in order
│   └── decisions.jsonl         ← one line per HUMAN decision (the BC samples)
├── 7c11…04/
│   └── …
└── revoked_matches.json        ← created by delete_human_data.py (consent revocations)
```

> ⚠️ `metadata.jsonl` contains the **private deal seed**, which lets anyone reconstruct every hand. Never share the raw directory with players, and keep it out of version control.

**`metadata.jsonl`** (one record):

```json
{"match_id": "3f2a…e9", "hand_id": "3f2a…e9_01", "ruleset_version": "double_six_partnership_v1", "seed": 123456789}
```

**`events.jsonl`** (one `PublicEvent` per ply, all seats, written by [logger.py](../human/logger.py)):

```json
{"ply": 0, "player": 2, "action": 27, "tile_id": 27, "side": "LEFT",
 "before_left": null, "before_right": null, "after_left": 6, "after_right": 6}
```

**`decisions.jsonl`** (schema `human_decision_v1`, one record per human move, captured **before** the move is applied):

```json
{
  "schema_version": "human_decision_v1",
  "ruleset_version": "double_six_partnership_v1",
  "obs_version": "obs104_v1",
  "action_version": "actions57_v1",
  "match_id": "3f2a…e9",
  "hand_id": "3f2a…e9_01",
  "ply": 4,
  "seat": 0,
  "team": 0,
  "controller": "human",
  "observation": [0.0, 1.0, …],          // exactly 104 numbers in [0,1]
  "action_mask": [false, true, …],        // exactly 57 booleans
  "action": 31,                           // the human's legal choice, 0..56
  "terminal_outcome": null,
  "timestamp_utc": "2026-11-30T15:04:05.123456+00:00",
  "consent_for_training": true
}
```

The observation and mask have exactly the same layout the network consumes, so the network input format is the storage format.

#### 3.2.2 Validated dataset layout (`validate_logs.py --output …`)

[validate.py](../human/validate.py) `validate_directory` processes each raw match as follows:

1. **Replay check:** it rebuilds the hand from `seed` and checks that every `events.jsonl` line matches the deterministic replay.
2. **Record check:** it checks each decision's versions, consent, field types, `team = seat % 2`, timezone-aware timestamp and `ply ≤ 100`.
3. **Feature checks:** binary and one-hot features must be valid, hand counts must be integers, the 28 tiles must all be accounted for, and the mask must equal the rules mask for the recorded hand and board.
4. **Pre-action check:** each observation and mask must equal the *replayed pre-action* state at that ply and seat, and the action must equal the move that was actually played.
5. **Revocations and duplicates:** revoked matches are dropped, exact duplicates are de-duplicated, and conflicting duplicates are rejected.

Any failure **quarantines the whole match**. It is reported, never silently used.

Output (must be a new, empty directory, separate from the raw input):

```text
datasets/human/validated/
├── decisions.jsonl     ← all accepted human_decision_v1 records (same schema as above)
└── manifest.json       ← {"accepted": N, "quarantined_sessions": [{"session", "error"}…],
                           "source_root": "<raw dir>", "schema_version": "human_decision_v1",
                           "decisions_sha256": "<hash of decisions.jsonl>"}
```

At training time, [dataset.py](../human/dataset.py) `load_records`:

- re-checks the SHA-256 hash (any edit means you must revalidate);
- requires `source_root` to still exist, so that `revoked_matches.json` can be consulted;
- re-validates every record and drops revoked matches.

`grouped_split` then splits **by whole match** (seeded): about 10% test, 10% validation and 80% train, with at least 1 match each. This is why **at least 3 matches are required**.

#### 3.2.3 Human data volume

| Quantity | Value |
|---|---|
| Human decisions per hand (one human seat) | ≈ 6–7 (including forced passes) |
| Size of one decision record | ≈ 1.4 KB (JSON) |
| Hands per CLI session | 1 |
| Minimum for BC | 3 matches (≈ 20 decisions). Technically runs, but statistically meaningless |
| Suggested *starting point* (rule of thumb, not measured) | ≥ 300 matches (≈ 2,000 decisions, ≈ 3 MB) for a first BC experiment; thousands of matches for a stable adaptation |

Human play is slow (minutes per hand), so the spec (§13.6) recommends **human BC plus fast simulated PPO**, not millions of human RL decisions.

**Not valid as training data:** records from physical games or tile lists that do not let you recover the exact player-visible hand and legal mask at each decision (spec §13.5).

---

## 4. Step-by-step: automated training (no humans needed)

### Step 1 — Smoke run (≈ 1 minute)

Exercises the whole pipeline with tiny settings (2 updates, 128 decisions per update, 20 evaluation hands). The results are **not** meaningful; this only checks that everything runs.

```powershell
python scripts\train.py --config configs\smoke.yaml --run-name my_smoke
python scripts\evaluate.py --checkpoint checkpoints\my_smoke\best.pt --hands 20 --output runs\my_smoke\cli_evaluation.json
python scripts\export_policy.py --checkpoint checkpoints\my_smoke\best.pt --output checkpoints\my_smoke\exported_policy.pt
```

The self-play equivalent is `configs\self_play_smoke.yaml`. Run names must be new: existing run directories are never overwritten.

### Step 2 — PPO against scripted opponents (curriculum C0 → C3)

```powershell
python scripts\train.py --config configs\scripted_ppo.yaml --run-name scripted_baseline
```

What happens ([trainer.py](../rl/trainer.py)):

1. A randomly initialized network is created (or loaded from `--init-checkpoint`), with Adam at lr `3e-4`.
2. **Initial evaluation** on the frozen benchmark. The result becomes the first "incumbent", saved as `best.pt` and `archive/initial.pt`.
3. For each update `1 … max_updates` (default 1000):
   1. **Collect** at least 16,384 learner decisions. In each hand, the learner controls **both seats of one team**, alternating team 0 and team 1 between hands. The opposing team is one scripted agent type drawn from the current curriculum stage (`scripted.sampling: per_team`).
   2. **PPO update:** per-seat GAE, advantage normalization, 4 epochs of minibatches of 256, clip 0.2, value coefficient 0.5, entropy coefficient 0.01, gradient-norm clip 0.5, and optional early stop when KL > 0.02.
   3. **Step the LR scheduler** (constant by default).
   4. Every `evaluation.evaluate_every_updates` (10), **evaluate** against the 5 scripted baselines plus the current `best.pt` as a reference. **Promote** the new checkpoint to `best.pt` only if the composite score beats the incumbent by ≥ `promotion_margin` (0.01), with no baseline regressing by more than `maximum_regression` (0.02).
   5. **Advance the curriculum** (C0→C1→C2→C3) when, at an evaluation, at least `scripted.minimum_stage_decisions` (163,840 ≈ 10 updates) have been spent in the current stage **and** the composite score is ≥ `scripted.promotion_score` (0.55).
   6. Every 10 updates: save `archive/update_NNNNNN.pt` and `latest.pt`, and append to `metrics.jsonl` and `episodes.jsonl`.

Curriculum stages ([curriculum.py](../rl/curriculum.py)). Each value is the probability of drawing that opponent type for a hand:

| Stage | random | greedy | suit | blocking | partner |
|---|---:|---:|---:|---:|---:|
| C0 | 1.00 | — | — | — | — |
| C1 | 0.50 | 0.50 | — | — | — |
| C2 | 0.20 | 0.25 | 0.30 | 0.25 | — |
| C3 | 0.10 | 0.20 | 0.25 | 0.25 | 0.20 |
| C4 | same as C3 | | | | (used as the scripted share in self-play) |

Scripted mode stops at **C3**. C4 is reached by switching to the self-play config (step 3).

### Step 3 — Self-play with an archive of past checkpoints

Start from the best scripted-baseline checkpoint:

```powershell
python scripts\train.py --config configs\self_play.yaml --run-name self_play --init-checkpoint checkpoints\scripted_baseline\best.pt
```

Differences from step 2 ([self_play.py](../rl/self_play.py)):

- Each hand draws its **match type**: 50% current-vs-current (all 4 seats are learner seats), 30% current-vs-archive (a frozen older checkpoint from this run's `archive/`), and 20% current-vs-scripted (stage C4).
- The archive starts with `archive/initial.pt` (the loaded weights) and gains a checkpoint every `archive_every_updates` (10). Only the newest `archive_max_checkpoints` (20) are kept.
- `--init-checkpoint` loads **weights only**: the optimizer, counters and run directory are new.

> A self-play win rate near 50% says nothing about strength, because both teams are the same network. Judge progress only with the **frozen benchmark** (step 4).

### Step 4 — Evaluate on the frozen benchmark

```powershell
python scripts\evaluate.py --checkpoint checkpoints\self_play\best.pt --benchmark benchmark_v1 --hands 10000 `
    --reference checkpoints\scripted_baseline\best.pt --output runs\self_play\release_evaluation.json
```

- `--hands` is the number of hands **per opponent**. It must be even: each deal is played twice, with the teams swapped. `benchmark_v1` has 5,000 frozen seeds (1,000,000–1,004,999), so the maximum is 10,000 unless you pass `--seed-file` (one integer seed per line).
- The candidate plays deterministically (argmax).
- The report includes, per opponent: wins, draws and losses, `score` (win + ½ draw, paired), Wilson and paired confidence intervals, block rate, pip differential, policy entropy and throughput. It also includes the policy hashes, `seed_hash` and the source revision.
- Small evaluations (e.g. 20 hands) are **not** statistically meaningful.

### Step 5 — Export for inference

```powershell
python scripts\export_policy.py --checkpoint checkpoints\self_play\best.pt --output checkpoints\self_play\exported_policy.pt
```

The export contains only the weights, the version tags and the policy hash (no optimizer or RNG state). It is loaded with `NeuralAgent.from_checkpoint(...)`. See the architecture guide, §6 and §9.

---

## 5. Step-by-step: training with human players

### 5.1 Collect demonstrations (B1)

```powershell
python scripts\play_cli.py --mode human_demonstrations --log-dir datasets\human\new_sessions --human-seat 0
```

- **Consent:** answer `yes` to the consent prompt to record; otherwise nothing is written.
- **Seats:** the other three seats are played by the random agent in `human_demonstrations` mode.
- **Other modes:** `human_vs_neural`, `mixed_human_partner` and `human_tournament_eval` require `--checkpoint`, and use the neural policy for the opposing team or for the partner respectively.
- **Choosing moves:** the CLI shows your tiles, the open ends, the tile counts, the public moves and the legal `(action ID, tile, side)` list. Type the action ID.
- **Volume:** repeat once per hand you want to record.

### 5.2 Validate

```powershell
python scripts\validate_logs.py --input datasets\human\new_sessions --output datasets\human\validated_2026_11_30
```

Read `manifest.json`: check `accepted`, and inspect every `quarantined_sessions` entry. Each validation needs a **new, empty** output directory.

### 5.3 Train behavior cloning

```powershell
# H1 — imitation first (random init)
python scripts\train.py --config configs\human_bc.yaml --run-name human_bc --human-data datasets\human\validated_2026_11_30

# H2 — adapt an existing RL policy to human play
python scripts\train.py --config configs\human_bc.yaml --run-name human_bc_adapt --human-data datasets\human\validated_2026_11_30 `
    --init-checkpoint checkpoints\self_play\best.pt
```

What happens ([behavior_cloning.py](../human/behavior_cloning.py)):

- **Loss:** masked negative log-likelihood of the human's action, using Adam at `human.bc_learning_rate` (1e-4), batch size 256, up to 20 epochs and gradient clipping at 0.5.
- **Critic frozen:** the critic (value head) is **frozen**, so BC trains only the encoder and actor.
- **Each epoch:** logs `train_nll` and validation NLL, top-1 / top-3 accuracy and legal-action rate. It saves `latest.pt`, and saves `best_validation.pt` when the validation NLL improves.
- **Early stopping:** after `bc_early_stopping_patience` (4) epochs without improvement.
- **At the end:** reloads the best checkpoint, runs the **playing benchmark** (`evaluation.json`), and writes `classification.json` (validation and test metrics, split sizes).
- **Resume:** BC runs cannot be resumed (`--resume` is rejected). Start a new run name instead.

### 5.4 Continue with simulated PPO

A BC checkpoint has an **untrained value head** and is not production-promoted. Always continue with PPO:

```powershell
python scripts\train.py --config configs\scripted_ppo.yaml --run-name after_bc --init-checkpoint checkpoints\human_bc\best_validation.pt
```

Workflows (spec §13.7):

- **H1:** human BC → PPO vs scripted → self-play → benchmark.
- **H2:** PPO → self-play → human BC adaptation (small learning rate) → resumed PPO → benchmark.

Mixed `L_PPO + β·L_BC` training is deliberately **not enabled** (`human.optional_mixed_bc_coefficient` must be `0`).

### 5.5 Optional: online PPO against a live human (B2)

```powershell
# copy configs\human_online.yaml and lower ppo.rollout_learner_decisions first (16,384 ≈ 1,200 human hands!)
python scripts\collect_human.py --config configs\my_human_online.yaml --checkpoint checkpoints\scripted_baseline\best.pt `
    --output checkpoints\human_online\latest.pt --human-seat 0
```

- **Seats:** the learner controls the opposing partnership, and a scripted teammate plays with the human.
- **What is trained:** only the learner's sampled actions become PPO samples. Human moves are logged for BC only with consent.
- **Policy fixed per window:** the policy stays frozen until the decision target is reached. Then one PPO update runs per configured update (`ppo.max_updates`).
- **Exiting early:** this produces **no** update.

---

## 6. Resuming and extending a run

`--resume` restores everything from a **training** checkpoint:

- the weights and the optimizer;
- the LR scheduler;
- all RNG states;
- the update and decision counters and the episode offset;
- the curriculum stage, the archive and the incumbent benchmark.

A resumed run continues bit-for-bit as if it had never stopped.

```powershell
# 1. copy the experiment YAML and raise ppo.max_updates (the only algorithm setting allowed to change)
Copy-Item configs\scripted_ppo.yaml configs\scripted_ppo_ext.yaml   # then edit: ppo: { max_updates: 2000 }
# 2. resume in the SAME run name, from latest.pt
python scripts\train.py --config configs\scripted_ppo_ext.yaml --run-name scripted_baseline --resume checkpoints\scripted_baseline\latest.pt
```

Rules:

- The `project`, `rules`, `encoding`, `model`, `training`, `self_play`, `scripted` and `evaluation` sections must be identical to the original run, and so must every `ppo` key except `max_updates`.
- The original run directory, with its `best.pt` and archive, must still exist.
- `--init-checkpoint` and `--resume` are mutually exclusive. Use `--init-checkpoint` to start a **new** experiment from existing weights.
- `latest.pt` is written every `logging.save_every_updates` (10) updates and at the end, so a crash loses at most 9 updates.

---

## 7. Configuration reference

Every config in [configs/](../configs) is **merged over** [base.yaml](../configs/base.yaml).

- **Unknown keys are rejected.** Add new keys to `base.yaml` first.
- **V1 contract values are enforced.** For example, `model.hidden_size` must be 256 and `encoding.observation_size` must be 104.
- **The resolved config is saved** with every run, as `runs/<run>/config.json`.

### 7.1 Provided configs

| File | Use |
|---|---|
| `scripted_ppo.yaml` | Step 2 (`training.mode: scripted`) |
| `self_play.yaml` | Step 3 (`training.mode: self_play`, starts at C4) |
| `human_bc.yaml` | Step 5.3 (`training.mode: human_bc`) |
| `human_online.yaml` | Step 5.5 (`human.online_ppo_enabled: true`, 1 update) |
| `smoke.yaml`, `self_play_smoke.yaml` | Fast pipeline checks |
| `scripted_ppo_v2.yaml`, `self_play_v2.yaml`, `smoke_v2.yaml` | Master-aligned ruleset v2 with the `master` curriculum and `benchmark_v2` ([master-integration.md](master-integration.md)) |
| `http_v2.yaml`, `http_smoke_v2.yaml` | PPO through the Master API (`scripts/train_http.py`) |

### 7.2 Knobs you are most likely to change

| Key | Default | Effect / advice |
|---|---|---|
| `project.seed` | 42 | Changes every deal, sample and initialization. Use several seeds to measure run-to-run variance. |
| `project.device` | `auto` | `cpu` / `cuda` / `mps`. The CPU is usually enough. |
| `project.torch_threads` | 1 | Torch intra-op threads. Raising it barely helps (simulation dominates). |
| `ppo.max_updates` | 1000 | Training length. The only PPO key that may change on resume. |
| `ppo.rollout_learner_decisions` | 16384 | Batch size per update. Larger is more stable but slower per update. |
| `ppo.learning_rate` | 3e-4 | Adam learning rate. |
| `ppo.lr_schedule` / `lr_end_factor` / `lr_decay_updates` | `constant` / 1.0 / 1000 | Optional linear decay (spec §15.1). |
| `ppo.entropy_coef` | 0.01 | Raise to explore longer; lower for sharper play. |
| `ppo.target_kl` | 0.02 | Stops an update's epochs early when the policy moves too far; `null` disables it. |
| `scripted.initial_curriculum` | C0 | Start stage (C0–C4). |
| `scripted.promotion_score` / `minimum_stage_decisions` | 0.55 / 163840 | Curriculum advancement thresholds. |
| `scripted.sampling` | `per_team` | `per_seat` gives the two opposing seats independent scripted types. |
| `scripted.epsilon_random` | 0.0 | Adds random moves to the scripted opponents (diversity). |
| `self_play.current_vs_*_probability` | 0.5 / 0.3 / 0.2 | Must sum to 1. |
| `evaluation.hands_per_major_opponent` | 10000 | Even number. **The main cost driver** (see §9). Lower it for experiments, and keep 10,000 for promotion decisions. |
| `evaluation.evaluate_every_updates` | 10 | How often to benchmark, promote and advance the curriculum. |
| `logging.save_every_updates` | 10 | How often `latest.pt` and the archive are written. |
| `human.bc_*` | 1e-4, 256, 20, 4 | BC learning rate, batch size, maximum epochs and patience. |

Example of a cheaper exploratory config (`configs/scripted_fast.yaml`):

```yaml
training:
  mode: scripted
ppo:
  max_updates: 200
evaluation:
  hands_per_major_opponent: 2000
```

> Changing `evaluation` settings changes the benchmark suite (`seed_hash`). Reports with different suites **cannot** be compared for promotion.

---

## 8. Outputs and monitoring

### 8.1 Files produced by a PPO run

```text
runs/<run>/
├── config.json              ← fully resolved configuration
├── provenance.json          ← python/numpy/torch/pyyaml/cuda versions, platform, source revision
├── metrics.jsonl            ← one JSON line per PPO update (≈ 0.9 KB/line)
├── episodes.jsonl           ← one line per update with every hand's metadata (≈ 250 KB/update at default size)
└── evaluation_NNNNNN.json   ← frozen benchmark report per evaluation (≈ 75 KB at 10,000 hands)

checkpoints/<run>/
├── latest.pt                ← most recent training state (≈ 0.45 MB)
├── best.pt                  ← current promoted checkpoint
└── archive/
    ├── initial.pt
    └── update_NNNNNN.pt     ← self-play opponent pool
```

For a full 1,000-update run, plan for about **250 MB** of `episodes.jsonl`, about 1 MB of metrics, about 7.5 MB of evaluation reports and roughly 45 MB of archive checkpoints.

A BC run writes `checkpoints/<run>/latest.pt` and `best_validation.pt`, and in `runs/<run>/` the files `config.json`, `provenance.json`, `metrics.jsonl` (per epoch), `evaluation.json` and `classification.json`.

### 8.2 Reading `metrics.jsonl`

Load it with a few lines of Python, e.g. `pandas.read_json("runs/<run>/metrics.jsonl", lines=True)`, and plot the curves over `training/update`.

| Key | What it means | Healthy behavior (rules of thumb) |
|---|---|---|
| `ppo/policy_loss` | Clipped surrogate loss | Small, noisy around 0 |
| `ppo/value_loss` | Critic MSE vs returns | Starts around 0.7 (returns are ±1) and should decrease |
| `ppo/explained_variance` | How well the critic predicts returns (1 = perfect) | Starts near 0 and should rise above 0. If it stays ≤ 0, the critic is not learning |
| `ppo/entropy` | Average policy entropy | Starts around 0.6 (about 2.1 legal moves on average) and decreases slowly. A collapse to ~0 early means premature determinism |
| `ppo/approx_kl` | Policy change per update | Usually below `target_kl` (0.02). Often hitting it means the learning rate is too high |
| `ppo/clip_fraction` | Share of samples hitting the PPO clip | Roughly 0.05–0.3. Near 0 means updates are tiny; very high means updates are too aggressive |
| `ppo/gradient_norm` | Pre-clip gradient norm | Finite. Regularly far above `max_grad_norm` (0.5) means it is clipped every step |
| `ppo/learning_rate` | Current lr | Constant, or decaying when `lr_schedule: linear` |
| `ppo/optimizer_steps` | Minibatch steps actually taken | Lower than epochs × minibatches when KL early stopping triggered |
| `rollout/learner_decisions_per_second`, `rollout/hands_per_second` | Simulation throughput | See §9 |
| `rollout/mean_episode_plies`, `rollout/blocks`, `rollout/draws` | Game statistics | About 26–27 plies per hand |
| `rollout/opponent_type_frequency` | Match type mix in this batch | Matches the curriculum or self-play probabilities |
| `curriculum` | Current scripted stage | Should advance over time in scripted mode |
| `checkpoint/benchmark_score` | Composite score of the last evaluation | **The real progress signal.** 0.5 means even with the baselines on average |

### 8.3 Is it learning?

- **Look at the benchmark, not the training reward.** The composite `checkpoint/benchmark_score` and the per-opponent `score` in `evaluation_*.json` should rise above the initial evaluation. Check the confidence intervals before believing small gains.
- **Promotions happen.** `best.pt` should be replaced from time to time, and `policy_version` in `best.pt` changes when it is.
- **The curriculum advances.** In the measured `scripted_baseline` run, the score rose from 0.447 (random init) to about 0.55 and the curriculum advanced C0→C1→C2→C3 within 30 updates.
- **No result is guaranteed.** Training is stochastic. Report strength only from frozen evaluations with their seeds and configs.

---

## 9. Compute and time budget (measured)

These timings were measured on the reference machine (Windows x64, CPU, `torch_threads: 1`) from the `scripted_baseline` run (default config, 16,384 decisions per update):

| Phase | Time |
|---|---|
| One update at C0 (random opponents) | ≈ 9 s |
| One update at C1–C3 (heuristic opponents are slower to simulate) | ≈ 25–28 s |
| One evaluation at 10,000 hands × 5 baselines (+ reference) | ≈ 10–11 min |
| Simulation throughput | ≈ 1,350 learner decisions/s, ≈ 100 hands/s |

**Estimate for a full default scripted run** (1,000 updates, evaluation every 10 updates):

- Updates: about 1,000 × ~25 s ≈ 7 h.
- Evaluations: 100 × ~10.5 min ≈ 17.5 h.
- Total: **about 1 day on one CPU core**, of which about 70% is evaluation.

To speed things up:

- Lower `evaluation.hands_per_major_opponent` (e.g. 2,000) or raise `evaluate_every_updates` during exploration. Use 10,000 for final or release evaluations.
- Run several seeds or experiments in parallel processes; each uses one core.
- A GPU gives little benefit at this model size.

---

## 10. Troubleshooting

| Error message (abridged) | Cause | Fix |
|---|---|---|
| `Run already exists: …; use --resume or a new name` | The run directory is not empty | Choose a new `--run-name`, or `--resume` |
| `Resume changes incompatible setting: <section>` / `Resume may only change PPO max_updates` | The config differs from the original run | Use the original YAML and change only `ppo.max_updates` |
| `Resume requires the original run directory and best checkpoint` | `best.pt` was deleted or moved | Restore it, or start a new run with `--init-checkpoint` |
| `Resume of a scheduled run requires saved lr_scheduler state` | Resuming an old checkpoint with `lr_schedule: linear` | Resume with `constant`, or start a new run |
| `Unknown configuration key: …` | Typo, or a key missing from `base.yaml` | Fix the key name |
| `Incompatible V1 configuration: …` | A contract value was changed (hidden size, observation size, …) | Restore the V1 value (see the architecture guide, §10) |
| `Self-play probabilities must sum to 1` / `Paired evaluation requires an even hand count` | Invalid config values | Fix the values |
| `Not enough frozen seeds for requested paired evaluation` | `--hands` > 10,000 without a seed file | Lower `--hands`, or pass `--seed-file` |
| `Cannot compare different frozen benchmark suites` | Promotion between reports with different seeds | Keep `evaluation` settings fixed within a run |
| `CUDA requested but unavailable` | `device: cuda` on a CPU-only build | Use `auto` or `cpu` |
| `Old probabilities do not match the frozen learner` | Samples were produced by different weights | Do not modify the model between collection and update |
| `Nonfinite PPO loss; update aborted` / `Nonfinite optimizer update` | Numerical blow-up | Lower the learning rate, and check recent code changes |
| `BC requires --human-data and does not use --resume` | Wrong arguments for BC | Pass `--human-data`; use a new run name instead of resuming |
| `BC requires at least three distinct matches` | Too little human data | Record more hands |
| `Validated dataset changed; revalidate before training` | `decisions.jsonl` was edited after validation | Re-run `validate_logs.py` into a new directory |
| `Raw source/consent registry unavailable` | The raw directory was moved or deleted | Restore it (needed for consent revocation checks) |
| `Use an empty output directory for a new validated dataset` | Validation output exists | Use a new output directory |
| `uv trampoline failed to canonicalize script path` | The venv was moved after creation | Use `python -m pip …`, or recreate the venv |
| `failed to hardlink file … (os error 396)` | uv cache on cloud-synced storage | `$env:UV_LINK_MODE = "copy"` |

---

## 11. Checklists

**Before a real training run**

- [ ] `python -m pytest -q` is green.
- [ ] `qualify_engine.py --hands 100000` passed after the last engine change.
- [ ] The smoke run, evaluation and export all work.
- [ ] A new `--run-name` is chosen, and a copy of the config is saved if it was customized.
- [ ] There is enough disk space (≈ 300 MB per 1,000-update run) and time (≈ 1 CPU-day at default evaluation size).

**Before using human data**

- [ ] Every recorded match has explicit consent.
- [ ] The raw directory is private (it contains seeds) and outside version control.
- [ ] `validate_logs.py` output was reviewed (`accepted`, `quarantined_sessions`).
- [ ] There are at least 3 matches; aim for hundreds.

**Before calling a model "better"**

- [ ] It was evaluated with `--hands 10000` on `benchmark_v1`, against the previous best as `--reference`.
- [ ] The confidence intervals were checked, not just point scores.
- [ ] The report's `seed_hash`, policy hashes and config were archived alongside the claim.
