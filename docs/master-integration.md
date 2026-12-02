# Training, serving and qualifying the NN player for the Domino Master

This guide covers the NN player's integration with the Domino Master API
(`master_api`). The normative rules are in the
[technical specification](specs/dominoRL_technical_specification.md) (§2.5.1 rulesets,
§11.5 Players API strategy copies) and in the
[NN Player API specification](specs/domino-nn-player-api.md).

There are four workflows:

| # | Workflow | Speed | Use it for |
|---|---|---|---|
| 1 | In-process training under ruleset v2 | fast (≈ 600 learner decisions/s) | **primary training path** |
| 2 | Serving a checkpoint as a Master player | — | playing in Master games |
| 3 | PPO through the Master (HTTP) | slower (one HTTP call per move) | integration fine-tuning, self-play over the real contract |
| 4 | HTTP qualification | minutes | checking that served play matches in-process play |

## Why ruleset v2

The Master resolves a blocked game by comparing the **blocker** (the player who placed
the last tile) with the **next seat**; a tie goes to the blocker's team, and there are no
draws. The original engine ruleset (`double_six_partnership_v1`) compares team pip sums,
with draws. `double_six_partnership_v2` implements the Master's rule. About 23% of hands
end blocked, so training under the Master's rule matters for blocking decisions. The
observation and action encodings are identical in both rulesets, so v1 weights can
initialize a v2 run.

Checkpoints record their ruleset. Evaluation, archived opponents and `--resume` refuse
to mix rulesets. `--init-checkpoint` may cross rulesets; the source ruleset is recorded
in `runs/<run>/provenance.json`. Human sessions and datasets stay on v1.

## 1. In-process training under v2 (primary path)

```powershell
# Engine qualification under v2 (G1: 100,000 hands, zero violations)
.\.venv\Scripts\python.exe scripts\qualify_engine.py --hands 100000 --ruleset double_six_partnership_v2 --output runs\g1_v2.json

# Smoke run (seconds)
.\.venv\Scripts\python.exe scripts\train.py --config configs\smoke_v2.yaml --run-name smoke_v2

# Scripted curriculum with the Players API strategy copies, optionally from v1 weights
.\.venv\Scripts\python.exe scripts\train.py --config configs\scripted_ppo_v2.yaml --run-name scripted_v2 `
    --init-checkpoint checkpoints\scripted_baseline\best.pt --max-updates 60

# Self-play under v2
.\.venv\Scripts\python.exe scripts\train.py --config configs\self_play_v2.yaml --run-name self_play_v2 `
    --init-checkpoint checkpoints\scripted_v2\best.pt

# Evaluation (uses the checkpoint's own ruleset)
.\.venv\Scripts\python.exe scripts\evaluate.py --checkpoint checkpoints\scripted_v2\best.pt --benchmark benchmark_v2 --hands 10000
```

The v2 configs set `rules.ruleset_version: double_six_partnership_v2`,
`scripted.curriculum_set: master` and `evaluation.benchmark_version: benchmark_v2`. The
`master` curriculum adds `MasterGreedyAgent` and `MasterRandomAgent` (copies of the
Players API `Greedy` and `Random` strategies) to every stage. `benchmark_v2` adds them to
the five benchmark opponents, and promotion weighs all seven. `--max-updates` bounds a
run without editing the config.

## 2. Serving a checkpoint as a Master player

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[serve]"     # or: uv pip install -e ".[serve]"
$env:NN_CHECKPOINT = "checkpoints\scripted_v2\best.pt"
$env:APP_PORT = "8100"
.\.venv\Scripts\python.exe -m serving
```

With Docker, `compose.yaml` starts four instances (seats p0–p3) on host ports 8100–8103.
They mount `./checkpoints` read-only and serve `checkpoints/$NN_RUN/best.pt`
(default run `scripted_v2`):

```powershell
$env:NN_RUN = "scripted_v2"
docker compose up --build -d
```

Then list the NN endpoints in the Master's `Domino:PlayerEndpoints`, in seat order, for
example `["http://localhost:8100", "http://localhost:5002", "http://localhost:8102", "http://localhost:5004"]`.
Any mix of NN, Players API and GenAI players works.

| Variable | Default | Notes |
|---|---|---|
| `NN_CHECKPOINT` | required | Training or exported checkpoint |
| `NN_EXPECTED_RULESET` | `double_six_partnership_v2` | `any` accepts v1 checkpoints, with a warning |
| `NN_DETERMINISTIC` | `true` | `false` samples from the policy |
| `NN_DEVICE`, `NN_TORCH_THREADS` | `cpu`, `1` | |
| `APP_HOST`, `APP_PORT` | `0.0.0.0`, `8100` | Ports 8100–8103 (workspace `docs/ports.md`) |

The service rebuilds the exact training observation from each `/play` request (spec
§3.2). Tiles left of `[6|6]` in `table` were head plays and tiles right of it were tail
plays. The histories interleave lap by lap, so the ends at every past pass are known
exactly. Requests that cannot describe a real game get HTTP 400. The service checks
every answer against the Master's own rules before returning it.

## 3. PPO through the Master (HTTP)

`scripts/train_http.py` (`rl/http_trainer.py`) keeps the Master as the moderator:

1. It serves the frozen learner policy (sampling) on `http_training.learner_port`
   (default 8110), in process.
2. It calls `POST /start?games=&seed=` with a per-batch `player_endpoints` body. The
   learner takes one team's seats, and the team alternates every batch because the
   Master always seats the `[6|6]` holder as p0.
3. `/start` is synchronous and returns after every `/end`. The learner collects
   `(game_id, seat)` trajectories, assigns ±1 from `/end` (`win`, `player`), and drops
   games without an `/end` or that end as `no_contest`.
4. Once enough decisions are complete it runs the same masked PPO update as in-process
   training (the stored log-probabilities and values are checked against the frozen
   policy), then evaluates and checkpoints.

```powershell
# Start the Master (allow-listed hosts: Domino:AllowedPlayerHosts) and the opponent seats first.
.\.venv\Scripts\python.exe scripts\train_http.py --config configs\http_smoke_v2.yaml --run-name http_smoke
.\.venv\Scripts\python.exe scripts\train_http.py --config configs\http_v2.yaml --run-name http_v2 `
    --init-checkpoint checkpoints\scripted_v2\best.pt
```

`http_training` settings (in `configs/base.yaml`):

| Key | Meaning |
|---|---|
| `master_urls` | One or more Masters. Each runs its own batches in parallel. |
| `opponent_pools` | Seat-ordered lists of four opponent endpoints; the learner replaces its team's seats. |
| `mix` | Weights of `scripted` (an opponent pool), `self_play` (learner in all seats) and `archive` (a random archived checkpoint served on `archive_port`). |
| `games_per_batch`, `client_timeout_seconds` | Size of each `POST /start`, and the client timeout. The Master's `Domino:BatchTimeoutSeconds` must be shorter. |

From the workspace root, `pwsh ./scripts/nn-http-check.ps1 -Mode train` starts a Master
and four Players API seats and runs the smoke config end to end.

## 4. HTTP qualification

```powershell
# from the workspace root: starts Master + Players API Greedy/Random seats, then runs the check
pwsh ./scripts/nn-http-check.ps1 -Mode qualify -Games 200
```

`scripts/http_qualification.py` serves the checkpoint (deterministic) for the NN team.
It plays seeded, **mirrored** Master batches (each deal twice, with the teams swapped)
against Players API Greedy and Random, and counts the NN team's results from `/end`. It
then runs the matching in-process v2 benchmark against `master_greedy` and
`master_random`. It reports both win rates with 95% Wilson intervals and exits with an
error when they disagree by more than the combined sampling error. Agreement shows that
the HTTP adapter and the in-process copies of the Players API strategies behave alike.

## Results (2026-12-01, CPU, single process)

**Engine qualification under v2** (`runs/g1_v2.json`): 100,000 hands with mixed
scripted controllers; zero invariant violations, illegal actions or unreplayable
outcomes; 22.8% of hands blocked.

**Master cross-check:** 300 Master games (Players API seats, including 63 blocked
games) were recorded with `Domino:GameRecordPath`. All of them replayed on the v2
engine with identical moves, ends, winners, blockers and compared pips
(`scripts/validate_game_records.py`).

**Run `scripted_v2`** (`configs/scripted_ppo_v2.yaml`, initialized from the v1 run
`scripted_baseline/best.pt`, 60 updates, 983,410 learner decisions, curriculum C0 → C3):

| Opponent (`benchmark_v2`, 10,000 paired hands each) | Initial weights | Update 60 (promoted `best.pt`) |
|---|---|---|
| random | 0.589 | 0.601 |
| greedy | 0.598 | 0.611 |
| suit | 0.514 | 0.525 |
| blocking | 0.584 | 0.600 |
| partner | 0.532 | 0.542 |
| master_greedy | 0.597 | 0.617 |
| master_random | 0.581 | 0.586 |
| **composite** | **0.571** | **0.583** |
| reference (head to head against the initial weights) | — | 0.546 |

Scores are win + ½ draw, and v2 has no draws. The improvement is modest. It was
promoted only at update 60, the first evaluation to clear the +0.01 margin. Longer
runs and v2 self-play (`configs/self_play_v2.yaml`) are the next steps. The run crashed
once with a native segmentation fault after update 19, and was resumed from the
update-10 checkpoint with `--resume`. The resumed run is reproducible from that
checkpoint.

**HTTP qualification** of `checkpoints/scripted_v2/exported_policy.pt` (500 deals,
mirrored, so 1,000 Master games per opponent):

| Opponent | Through the Master | In process (copy) | Agree |
|---|---|---|---|
| Players API Greedy | 0.588 [0.557, 0.618] | 0.619 [0.588, 0.649] | yes |
| Players API Random | 0.588 [0.557, 0.618] | 0.599 [0.568, 0.629] | yes |

Smoke runs (`*_smoke*.yaml`) only check the pipeline and are not evidence of playing
strength.
