# DominoRL — Neural Network Architecture Guide

This document explains the neural network used by DominoRL: what goes in, what each layer does, what comes out, how it is trained, and **where to change the code** to try improvements.

It describes the code as currently implemented. The normative contract is still the technical specification, [dominoRL_technical_specification.md](specs/dominoRL_technical_specification.md) (§4 actions, §6 observations, §9 network, §10 PPO, §13 behavior cloning, §18 future extensions). If this guide and the specification disagree, **the specification wins**.

---

## Table of contents

1. [The big picture](#1-the-big-picture)
2. [Input 1 — the observation vector (104 floats)](#2-input-1--the-observation-vector-104-floats)
3. [Input 2 — the legal-action mask (57 booleans)](#3-input-2--the-legal-action-mask-57-booleans)
4. [Layer-by-layer walkthrough](#4-layer-by-layer-walkthrough)
5. [Outputs and their format](#5-outputs-and-their-format)
6. [How the network is used (inference, rollout, training)](#6-how-the-network-is-used)
7. [How the network learns (PPO and behavior cloning)](#7-how-the-network-learns)
8. [Safety checks built into the model](#8-safety-checks-built-into-the-model)
9. [Checkpoints and versioning](#9-checkpoints-and-versioning)
10. [Modification cookbook — "If you want X, change Y"](#10-modification-cookbook)
11. [Checklist before merging an architecture change](#11-checklist-before-merging-an-architecture-change)
12. [Quick reference: files and symbols](#12-quick-reference-files-and-symbols)

---

## 1. The big picture

The model is a small **shared actor-critic multilayer perceptron (MLP)**, implemented as `DominoActorCritic` in [policy_network.py](../agents/policy_network.py).

- **Actor** ("what should I play?"): a probability for each of the 57 possible actions.
- **Critic** ("how good is my situation?"): one number estimating the expected final team reward.

Both heads share the same feature extractor (the "encoder" / "trunk"). The **same single network** plays every seat. Each seat sees the board from its own point of view, because the observation is encoded *relative to the acting player*.

```mermaid
flowchart TD
    OBS["observation<br/>float32 [B, 104]"] --> L1["Linear 104→256"]
    L1 --> R1["ReLU"]
    R1 --> L2["Linear 256→256"]
    L2 --> R2["ReLU"]
    R2 --> FEAT["shared features<br/>[B, 256]"]
    FEAT --> ACT["actor: Linear 256→57<br/>raw logits [B, 57]"]
    FEAT --> CRI["critic: Linear 256→1<br/>squeeze → value [B]"]
    MASK["legal mask<br/>bool [B, 57]"] --> MF["masked_fill(illegal → finfo.min)"]
    ACT --> MF
    MF --> DIST["Categorical distribution<br/>(illegal prob = 0)"]
```

Text version (identical to spec §9.1):

```text
obs[104] -> Linear(104, 256) -> ReLU
         -> Linear(256, 256) -> ReLU
           /                         \
  actor Linear(256,57)        critic Linear(256,1)
           |                         |
  masked categorical               V(obs)
```

**Identifier:** `MODEL_ARCHITECTURE = "mlp_actor_critic_104_256_256_57"`. This string is saved in every checkpoint and checked on load. It is *derived* from the single-source constants `MODEL_TYPE`, `HIDDEN_SIZE`, `OBS_SIZE` and `ACTION_SIZE`. The same constants also define `MODEL_CONFIG`, which `validate_config` requires for the `model:` section of the config.

**Size:** 107,578 trainable parameters (very small; it trains comfortably on a CPU).

| Layer | Weights | Biases | Total |
|---|---:|---:|---:|
| `encoder[0]` Linear(104→256) | 104×256 = 26,624 | 256 | 26,880 |
| `encoder[2]` Linear(256→256) | 256×256 = 65,536 | 256 | 65,792 |
| `actor` Linear(256→57) | 256×57 = 14,592 | 57 | 14,649 |
| `critic` Linear(256→1) | 256 | 1 | 257 |
| **Total** | | | **107,578** |

---

## 2. Input 1 — the observation vector (104 floats)

Produced by `encode_observation(state, player)` in [observation.py](../domino/observation.py). Version tag: `obs104_v1`.

- Shape `(104,)` for one decision; the network takes a batch `[B, 104]`.
- dtype `float32`.
- Every value is in `[0, 1]` and finite. The model **rejects** anything else.
- The vector contains **only information the acting player is allowed to see**. Opponents' hands are never encoded.

### 2.1 Layout (zero-based, half-open ranges)

| Indices | Size | Meaning | Encoding |
|---|---:|---|---|
| `[0:28)` | 28 | My hand | `1` if I hold tile *i* (tile ID) |
| `[28:56)` | 28 | Tiles already on the table | `1` if tile *i* has been played |
| `[56:64)` | 8 | Left open end | one-hot: index `56+p` for pip `p∈0..6`; `63` means "empty board" |
| `[64:72)` | 8 | Right open end | one-hot: index `64+p`; `71` means "empty board" |
| `[72:76)` | 4 | Tiles left per player | `count / 7` for relative seats 0,1,2,3 |
| `[76:104)` | 28 | Known "voids" (public pass evidence) | 4 relative seats × 7 pips; `1` = that seat publicly passed when pip `p` was open, so it is **known not to hold** pip `p` |

### 2.2 Relative seats

Seats are rotated so that slot 0 is always "me":

| Relative slot `k` | Absolute seat `(player + k) % 4` | Who |
|---|---|---|
| 0 | acting player | me |
| 1 | next clockwise | opponent (plays after me) |
| 2 | across | **partner** |
| 3 | previous | opponent (plays before me) |

As a result, the network learns one strategy for "me / next opponent / partner / previous opponent" instead of four separate seat-specific strategies.

### 2.3 Tile IDs

Tiles are numbered by `combinations_with_replacement(range(7), 2)` in [tiles.py](../domino/tiles.py):

| ID | Tile | ID | Tile | ID | Tile | ID | Tile |
|---:|---|---:|---|---:|---|---:|---|
| 0 | 0\|0 | 7 | 1\|1 | 14 | 2\|3 | 21 | 3\|6 |
| 1 | 0\|1 | 8 | 1\|2 | 15 | 2\|4 | 22 | 4\|4 |
| 2 | 0\|2 | 9 | 1\|3 | 16 | 2\|5 | 23 | 4\|5 |
| 3 | 0\|3 | 10 | 1\|4 | 17 | 2\|6 | 24 | 4\|6 |
| 4 | 0\|4 | 11 | 1\|5 | 18 | 3\|3 | 25 | 5\|5 |
| 5 | 0\|5 | 12 | 1\|6 | 19 | 3\|4 | 26 | 5\|6 |
| 6 | 0\|6 | 13 | 2\|2 | 20 | 3\|5 | 27 | 6\|6 |

### 2.4 Worked example

Suppose it is the opening move. Seat 0 holds `[6|6]` and six other tiles, and nothing has been played. Then:

- `obs[27] = 1` (holds 6|6), plus six other `1`s in `[0:28)`.
- `obs[28:56]` all `0` (nothing played).
- `obs[63] = 1` and `obs[71] = 1` (both ends "empty").
- `obs[72:76] = [1, 1, 1, 1]` (everyone has 7/7 tiles).
- `obs[76:104]` all `0` (nobody has passed yet).

### 2.5 What the network does *not* see (by design)

- **The order of past moves.** It sees *which* tiles were played, but not *who* played them or *when*. A recurrent extension is planned (see [§10.9](#109-give-the-model-memory-of-the-move-history-gru--lstm)).
- **The match score.** V1 is a single hand.
- **Hidden hands, RNG state, or future deals.** These must never become inputs (spec §6.3).

---

## 3. Input 2 — the legal-action mask (57 booleans)

Produced by the rules engine ([rules.py](../domino/rules.py)). Version tag: `actions57_v1`. Shape `[B, 57]`, dtype `bool`. `True` = legal.

| Action IDs | Meaning |
|---|---|
| `0..27` | Place tile `id` on the **left** end |
| `28..55` | Place tile `id - 28` on the **right** end |
| `56` | **Pass** (only legal when no placement exists) |

Mask rules (also validated in [observation.py](../domino/observation.py) `validate_visible`):

- At least one `True` per row.
- Pass (`56`) never coexists with a placement.
- On the opening move only action `27` (`[6|6]` left) is legal.
- The same tile can be legal on both sides (e.g. after `[6|6]`, playing `[5|6]` is legal as `26` *and* `54`).

The mask is **not** fed into the dense layers. It is applied **after** the actor head, to the logits. As a result the network never needs to learn the rules: illegal moves always get probability 0.

---

## 4. Layer-by-layer walkthrough

Code: [policy_network.py](../agents/policy_network.py).

### 4.1 `encoder[0]` — `nn.Linear(104, 256)`

- **What it does:** computes `h1 = W1 · obs + b1`. Each of the 256 neurons is a weighted sum of all 104 input features.
- **Why:** this layer combines raw facts into first-level patterns, for example "I hold several 5s and 5 is open on the left" or "my partner passed on 3s and 3 is open".
- **Init:** PyTorch default (Kaiming-uniform style for weights, uniform bias). Spec §9.3 allows orthogonal init behind a config flag (see [§10.6](#106-change-weight-initialization-eg-orthogonal)).

### 4.2 `encoder[1]` — `nn.ReLU()`

- **What it does:** `max(0, x)` element-wise.
- **Why:** this non-linearity lets the network learn "if A and B then …" style rules. Without it the whole stack would collapse into a single linear function.

### 4.3 `encoder[2]` — `nn.Linear(256, 256)`

- **What it does:** a second mixing layer over the 256 first-level patterns.
- **Why:** it builds higher-level concepts, such as "blocking the next opponent is good *and* my partner can still follow".

### 4.4 `encoder[3]` — `nn.ReLU()`

The output is the **shared feature vector** `features ∈ ℝ^[B, 256]`. Both heads read it.

### 4.5 `actor` — `nn.Linear(256, 57)`

- **What it does:** produces one raw score ("logit") per action. Higher means preferred.
- **Then:** `logits.masked_fill(~mask, torch.finfo(dtype).min)` replaces illegal entries with the most negative representable float. `Categorical(logits=...)` applies a softmax, and illegal actions end up with probability exactly 0.
- **Why `finfo.min` and not `-inf`:** `-inf` can produce `NaN` in the entropy (`0 · -inf`). `finfo.min` stays finite, and it adapts automatically if the dtype ever changes (e.g. bf16).

### 4.6 `critic` — `nn.Linear(256, 1)` + `squeeze(-1)`

- **What it does:** produces one number per row, `V(obs)`, the predicted discounted team reward from the acting player's perspective.
- **Range in practice:** roughly `[-1, +1]`, because terminal rewards are `+1` (win), `-1` (loss) or `0` (draw), and intermediate rewards are 0. There is **no activation** on this output, so it is unbounded in principle (see [§10.8](#108-bound-the-value-output-tanh)).

---

## 5. Outputs and their format

`forward(obs, mask)` returns `(distribution, values)`:

| Output | Type / shape | Meaning |
|---|---|---|
| `distribution` | `torch.distributions.Categorical` over 57 actions, batch `[B]` | `.probs` → `[B,57]` probabilities (illegal = 0); `.logits` → normalized log-probs; `.sample()` → `[B]` int64 action IDs; `.log_prob(a)` → `[B]`; `.entropy()` → `[B]` |
| `values` | `float32 [B]` | Critic estimate `V(obs)` for each row |

`act(obs, mask, deterministic=False)` (no gradients) returns `(action, log_prob, value)`, each of shape `[B]`:

- `deterministic=False` samples from the distribution (used for training rollouts).
- `deterministic=True` takes the `argmax` of the probabilities (greedy play, evaluation).

The action ID is turned back into a game move by the engine: tile `= id % 28` and side `= LEFT if id < 28 else RIGHT`, with `56 = PASS`.

---

## 6. How the network is used

| Context | Where | Mode | Notes |
|---|---|---|---|
| Inference / play | [neural_agent.py](../agents/neural_agent.py) `NeuralAgent.select_action` | `eval()` + `torch.inference_mode()` | Validates the visible observation and mask, adds a batch dim of 1, returns an `int` action. |
| PPO rollout | [rollout.py](../rl/rollout.py) `collect_batch` | `deepcopy(model).eval()` + `act()` | **Frozen** copy; stores `old_log_prob` and `old_value` for each learner decision. |
| PPO update | [masked_ppo.py](../rl/masked_ppo.py) `update_ppo` | `eval()` → `train()` → `eval()` | The consistency check (stored `old_log_prob`/`old_value` vs. the current model) runs in `eval()`, matching the frozen rollout copy. The optimization epochs run in `train()`. The final explained-variance pass runs in `eval()`, and the model is **left in `eval()` mode**. |
| Behavior cloning | [behavior_cloning.py](../human/behavior_cloning.py) `train_bc` | `train()` | Critic parameters frozen (`requires_grad_(False)`); actor + encoder trained by NLL. |
| Export | [checkpoints.py](../infra/checkpoints.py) `export_policy` | — | Saves a stripped `"inference"` artifact (weights + version tags). |

---

## 7. How the network learns

### 7.1 PPO (main training) — [masked_ppo.py](../rl/masked_ppo.py)

For each minibatch:

```text
ratio        = exp(logp_new - logp_old)
policy_loss  = -mean(min(ratio·A, clip(ratio, 1±0.2)·A))
value_loss   = mean((V(obs) - return)²)
entropy      = mean(H(masked distribution))
loss         = policy_loss + 0.5·value_loss - 0.01·entropy
```

Then `Adam(lr=3e-4)`, gradient-norm clipping at `0.5`, 4 epochs, and minibatches of 256. Advantages come from **per-seat GAE** ([gae.py](../rl/gae.py), γ=0.99, λ=0.95) and are standardized over the whole update batch. Hyperparameters are in [base.yaml](../configs/base.yaml) under `ppo:`.

**Learning-rate schedule.** `build_lr_scheduler` in [masked_ppo.py](../rl/masked_ppo.py) creates a `LinearLR` scheduler, and the trainer steps it **once per PPO update**. The keys and their resume rules are part of spec §15.1. The `ppo:` config keys are:

| Key | Default | Meaning |
|---|---|---|
| `lr_schedule` | `constant` | `constant` keeps the learning rate bit-identical to `learning_rate`. `linear` decays it linearly. |
| `lr_end_factor` | `1.0` | With `linear`: the final lr is `learning_rate × lr_end_factor`, in `[0, 1]`. |
| `lr_decay_updates` | `1000` | With `linear`: the number of PPO updates needed to reach the final lr; after that the lr stays constant. This is deliberately independent of `max_updates`, so that extending a run with `--resume` does not change the decay. |

The scheduler state is saved in `trainer_state["lr_scheduler"]` of every training checkpoint ([trainer.py](../rl/trainer.py) and [collect_human.py](../scripts/collect_human.py)), and restored on `--resume`. The current lr is logged as `ppo/learning_rate`. Checkpoints written before these keys existed resume with the defaults (`constant`). Resuming such a checkpoint with a `linear` schedule is rejected.

In plain words:

- The **actor** is pushed toward actions that turned out better than the critic expected (positive advantage), but never too far in one update (the clip).
- The **critic** is regressed toward the observed returns.
- The **entropy** bonus keeps the policy from becoming deterministic too early.

### 7.2 Behavior cloning — [behavior_cloning.py](../human/behavior_cloning.py)

`loss = -mean(log π(human_action | obs, mask))`, with Adam `1e-4`, batch 256, up to 20 epochs and early stopping on validation NLL. Only the actor and encoder learn. The critic is frozen, so a BC checkpoint has **no trained value head** (`value_head_trained: False`).

---

## 8. Safety checks built into the model

`forward()` raises an error if:

- `obs` is not `float32 [B, 104]`, or contains non-finite values or values outside `[0, 1]`.
- `mask` is not `bool [B, 57]`, or any row has no legal action, or the batch is empty.
- The logits or values come out non-finite (`FloatingPointError`).

The training loops also raise on non-finite losses, gradients, or parameters after an optimizer step. **Keep these checks** when modifying the architecture. They are how the acceptance gates G3/G4 catch silent numerical bugs.

---

## 9. Checkpoints and versioning

[checkpoints.py](../infra/checkpoints.py) stores, among other fields:

- `ruleset_version`, `obs_version`, `action_version`, `model_architecture`
- `model_state_dict`, `optimizer_state_dict`, `rng_states`, `resolved_config`
- `policy_version`: a SHA-256 hash of the weights, verified on load.

`load_checkpoint` refuses any checkpoint whose version tags differ from the code, and it loads weights with `strict=True`. **Any change to layer shapes, layer names, or the input/output contract makes old checkpoints unloadable.** This is intentional. Bump `MODEL_ARCHITECTURE` (and `OBS_VERSION`/`ACTION_VERSION` if those change) so the mismatch is reported clearly.

---

## 10. Modification cookbook

> ⚠️ **Read first.** V1 *fixes* the architecture (`104 → 256 → 256`, heads `57` and `1`), as required by spec §9. All checks derive from **one place**, the constants at the top of [policy_network.py](../agents/policy_network.py):
>
> ```python
> MODEL_TYPE = "mlp_actor_critic"
> HIDDEN_SIZE = 256
> MODEL_CONFIG = {"type": MODEL_TYPE, "hidden_size": HIDDEN_SIZE, "recurrent": False}
> MODEL_ARCHITECTURE = f"{MODEL_TYPE}_{OBS_SIZE}_{HIDDEN_SIZE}_{HIDDEN_SIZE}_{ACTION_SIZE}"
> ```
>
> - `DominoActorCritic.__init__` rejects any `hidden_size != HIDDEN_SIZE`.
> - `validate_config` ([config.py](../infra/config.py)) requires `config["model"] == MODEL_CONFIG`.
> - `MODEL_ARCHITECTURE` is checked on every checkpoint load ([checkpoints.py](../infra/checkpoints.py)).
> - `OBS_SIZE` / `ACTION_SIZE` come from [observation.py](../domino/observation.py) / [rules.py](../domino/rules.py). Layer shapes and `forward()` checks use them, so there are no literal `104`/`57` values in the model.
> - [test_training.py](../tests/test_training.py) asserts that `hidden_size: 32` is rejected. Update it if you deliberately change the architecture.
>
> Every recipe below that changes shapes or layers is therefore a **new versioned architecture** (e.g. `mlp_actor_critic_v2_…`), not a silent edit of V1. Propose the specification change separately (see `CLAUDE.md` §1). Old checkpoints will not load into the new model.
>
> **Config keys:** `merge()` in [config.py](../infra/config.py) rejects any key that is not already present in [base.yaml](../configs/base.yaml). Add new knobs to `base.yaml` first (with a default that reproduces current behavior), then read them where the model or optimizer is built.
>
> **Where the model and optimizer are built** (update all of them consistently):
> - [trainer.py](../rl/trainer.py): `DominoActorCritic()` + `torch.optim.Adam(...)` (PPO)
> - [behavior_cloning.py](../human/behavior_cloning.py): `DominoActorCritic()` + `Adam` (BC)
> - [collect_human.py](../scripts/collect_human.py): `Adam` for online human PPO
> - [neural_agent.py](../agents/neural_agent.py) and [checkpoints.py](../infra/checkpoints.py): `DominoActorCritic()` when loading
>
> If the constructor gains arguments, the loaders must rebuild the model with the **same** arguments. Store them in the checkpoint, or derive them from `MODEL_ARCHITECTURE`.

### 10.1 Make the network wider (more neurons per layer)

*Goal:* more capacity, so it can learn subtler patterns.

- **Simplest change (a new fixed width):** set `HIDDEN_SIZE = 512` in [policy_network.py](../agents/policy_network.py). The layers, `MODEL_CONFIG` and `MODEL_ARCHITECTURE` (→ `mlp_actor_critic_104_512_512_57`) all follow automatically. Then set `model.hidden_size: 512` in [base.yaml](../configs/base.yaml).
- **Configurable width:** remove the `hidden_size != HIDDEN_SIZE` guard and pass `config["model"]["hidden_size"]` at every construction site. Relax the `model` check in `validate_config`, and include the width in the saved architecture string so loaders can rebuild the right shape.
- Either way, update the test that expects `32` to be rejected.
- **Tip:** a game this small rarely needs more than 512. Check `explained_variance` and benchmark win rates before going bigger.

### 10.2 Make the network deeper (add hidden layers)

*Goal:* more levels of abstraction.

- **Change:** extend `self.encoder`, and rename `MODEL_TYPE` (e.g. `mlp3_actor_critic`, together with `model.type` in [base.yaml](../configs/base.yaml)) so the derived `MODEL_ARCHITECTURE` string changes and old checkpoints are rejected clearly:
  ```python
  self.encoder = nn.Sequential(
      nn.Linear(OBS_SIZE, hidden_size), nn.ReLU(),
      nn.Linear(hidden_size, hidden_size), nn.ReLU(),
      nn.Linear(hidden_size, hidden_size), nn.ReLU(),   # new layer
  )
  ```
- **Tip:** beyond about 3–4 layers, add residual connections and LayerNorm (see 10.3) for stable gradients. For example:
  ```python
  class ResidualBlock(nn.Module):
      def __init__(self, d: int) -> None:
          super().__init__()
          self.norm = nn.LayerNorm(d)
          self.fc1, self.fc2 = nn.Linear(d, d), nn.Linear(d, d)
      def forward(self, x: torch.Tensor) -> torch.Tensor:
          return x + self.fc2(torch.relu(self.fc1(self.norm(x))))
  ```

### 10.3 Add normalization (LayerNorm)

*Goal:* steadier training and less sensitivity to the learning rate.

- **Use `nn.LayerNorm`**, inserted after each `Linear` and before the `ReLU`.
- **Avoid `nn.BatchNorm1d`.** Its output in `train()` depends on the minibatch statistics, while rollouts use the `eval()` running statistics. As a result, the PPO ratio `π_new/π_old` is biased from the very first minibatch. The running-statistics buffers also change the policy hash on every forward pass in `train()`. (The consistency check in `update_ppo` itself runs in `eval()`, so it is not affected.)

### 10.4 Add regularization

| Technique | Where to change | Notes |
|---|---|---|
| **Weight decay (L2)** | Replace `torch.optim.Adam(...)` with `torch.optim.AdamW(..., weight_decay=1e-4)` in [trainer.py](../rl/trainer.py), [behavior_cloning.py](../human/behavior_cloning.py) and [collect_human.py](../scripts/collect_human.py). Add `ppo.weight_decay` / `human.bc_weight_decay` to `base.yaml` (default `0.0`) and validate them in `PPOConfig` / `validate_config`. | The safest regularizer for PPO. Changes only the optimizer, not the architecture or checkpoint shapes. Optionally exclude biases and LayerNorm parameters via parameter groups. |
| **Dropout** | `nn.Dropout(p)` after a `ReLU` in the encoder. | ⚠️ **Not recommended for PPO.** It no longer *crashes*: `update_ppo` runs its consistency check in `eval()`, and this is covered by `test_ppo_consistency_check_runs_in_eval_mode`. However, rollouts still run in `eval()` (no dropout) while the optimization epochs run in `train()` (dropout active), so `ratio = π_new/π_old` is noisy and biased even before any learning. Prefer weight decay. Dropout is reasonable for **BC only**. |
| **Entropy bonus** | `ppo.entropy_coef` in the YAML config. | Already present (`0.01`). Raise it to keep exploring longer; lower it for sharper play. |
| **Label smoothing (BC)** | In `behavior_cloning_loss`, mix the NLL with a uniform term over **legal** actions only: `loss = (1-ε)·NLL - ε·mean_legal(log π)`. | Helps when human data is noisy. Never put probability mass on illegal actions. |
| **Gradient clipping** | `ppo.max_grad_norm` (PPO); hard-coded `.5` in BC. | Already present. |
| **Early stopping** | BC: `human.bc_early_stopping_patience`. PPO: `ppo.target_kl`. | Already present. |

### 10.5 Separate actor and critic trunks

*Goal:* stop the value loss from interfering with policy features. This is a common PPO improvement.

- **Change:** create two encoders:
  ```python
  self.actor_encoder = nn.Sequential(...)
  self.critic_encoder = nn.Sequential(...)
  ...
  logits = self.actor(self.actor_encoder(obs))
  values = self.critic(self.critic_encoder(obs)).squeeze(-1)
  ```
- **Watch out:** BC currently freezes only `model.critic`. With separate trunks, also freeze `critic_encoder` during BC (or leave it trainable on purpose and document that choice).

### 10.6 Change weight initialization (e.g. orthogonal)

Spec §9.3 explicitly allows orthogonal init behind a config flag. A common PPO recipe:

```python
def _init(module: nn.Module, gain: float) -> None:
    nn.init.orthogonal_(module.weight, gain)
    nn.init.zeros_(module.bias)

for layer in self.encoder:
    if isinstance(layer, nn.Linear):
        _init(layer, gain=2 ** 0.5)
_init(self.actor, gain=0.01)   # near-uniform initial policy
_init(self.critic, gain=1.0)
```

Add a key such as `model.init: default | orthogonal` to `base.yaml` and `validate_config`. Initialization does not change shapes, so `MODEL_ARCHITECTURE` can stay the same. However, it changes training dynamics, so record the setting in the run config.

### 10.7 Add new input features (change the observation)

*Goal:* give the model more information, such as the pip counts per seat, "who played last" or the number of consecutive passes.

1. Edit `encode_observation` and `OBS_SIZE` in [observation.py](../domino/observation.py). Append the new features **at the end** so the existing index ranges stay readable.
2. **Keep every value in `[0, 1]`**, e.g. divide counts by their maximum. Both `forward()` and `validate_visible()` reject anything else.
3. Bump `OBS_VERSION` (e.g. `obs112_v2`) and update `OBS_SIZE`. The model's first `Linear`, its `forward()` shape check and `MODEL_ARCHITECTURE` all derive from `OBS_SIZE`, so they follow automatically.
4. Update `encoding.observation_size` / `observation_version` in [base.yaml](../configs/base.yaml) and the expectations in `validate_config`.
5. Human BC datasets store the 104-vector. Old datasets become incompatible, so re-encode them from replays or keep them on the old version.
6. **Privacy rule:** every new feature must be derivable from public information plus the player's own hand (spec §6.3). Never encode opponents' tiles.

### 10.8 Bound the value output (tanh)

Returns are in `[-1, 1]`, so you can wrap the critic in `torch.tanh(...)`. This can stabilize early value learning. The trade-off is that gradients vanish near ±1. Keep `value_loss` unchanged, and compare `explained_variance` before and after the change.

### 10.9 Give the model memory of the move history (GRU / LSTM)

The V1 observation loses the move order (§2.5). Spec §18.1 describes the planned extension:

- Feed the engine's chronological public event sequence into an `nn.GRU`/`nn.LSTM`, and concatenate its last hidden state with the 104-vector before the shared trunk.
- Version it as `recurrent_actor_critic_v2`, and set `model.recurrent: true`.
- This requires **recurrent PPO**. Rollouts must store sequences (or initial hidden states), minibatches must be built from whole per-seat trajectories, and hidden states must be reset at hand boundaries. Never let history from another hand leak into the current hidden state.
- A cheaper alternative is to append a fixed-size summary of recent moves to the observation (see 10.7) and keep the MLP.

### 10.10 Learn tile embeddings / structure-aware encoders

Each tile is a pair of pips, and pips matter more than tile identity. Instead of a flat 28-dim one-hot, you could:

- Embed each tile with `nn.Embedding(28, d)` (or build it from two pip embeddings) and pool over the hand and played set (sum or mean, i.e. a DeepSets-style encoder).
- Or add a small self-attention block (`nn.MultiheadAttention`) over the tiles in hand.

Keep the external `obs104_v1` input if possible and reshape inside `forward()`. That way only `MODEL_ARCHITECTURE` changes, and the observation contract does not.

### 10.11 Add an auxiliary "belief" head

Spec §18.2: predict, for each opponent and each unseen tile, the probability that they hold it (`3 × 28` sigmoid outputs) from the shared features. Train it with masked binary cross-entropy, using the simulator's hidden hands as **labels only**. Add it as a third head (`self.belief = nn.Linear(256, 84)`), and add `aux_coef · BCE` to the PPO loss (new config key). The actor must **never** receive the true hands as inputs, only the predictions.

### 10.12 Learning-rate schedule

A linear decay is **already built in** (see [§7](#7-how-the-network-learns)). To enable it:

```yaml
ppo:
  lr_schedule: linear
  lr_end_factor: 0.1       # final lr = 3e-4 * 0.1
  lr_decay_updates: 500    # reach it after 500 PPO updates
```

To add another shape (e.g. cosine):

1. Add the name to `LR_SCHEDULES` in [config.py](../infra/config.py), plus any new keys to `PPOConfig` and [base.yaml](../configs/base.yaml).
2. Return the new scheduler from `build_lr_scheduler` in [masked_ppo.py](../rl/masked_ppo.py). Keep `constant` bit-identical to a fixed lr.

Saving and restoring the state, stepping once per update and logging are already handled by the callers. Any new hyperparameter should be independent of `max_updates`: resume is allowed to change `max_updates`, and that must not alter the schedule.

### 10.13 Speed: `torch.compile` / GPU / mixed precision

- **`torch.compile(model, mode="reduce-overhead")`** can help for large batches. Compile *after* loading weights. Compiled wrappers prefix their `state_dict()` keys with `_orig_mod.`. The code handles this through `unwrap_model()` ([policy_network.py](../agents/policy_network.py)): `save_checkpoint`, `policy_version`, the rollout/online collectors and `update_ppo` all operate on the underlying module. Checkpoints and policy hashes are therefore identical whether or not the model was compiled (covered by `test_compiled_model_checkpoints_like_plain_model`). If you add new code that reads `state_dict()` or `rollout_update_index`, route it through `unwrap_model()` too.
- **GPU:** set `project.device: cuda` (or `auto`). At this model size, CPU is often just as fast, because game simulation dominates the run time.
- **Mixed precision (bf16):** the `finfo(dtype).min` masking already adapts to the dtype. However, the PPO consistency check uses `atol=1e-5`, which bf16 will not meet. Keep the rollout and update in the same precision, or loosen that check deliberately.

### 10.14 Different action space

Changing `57` (e.g. adding draw actions for a different ruleset) is a new `ACTION_VERSION` and `RULESET_VERSION`. Change the rules mask and `ACTION_SIZE` (the actor head and `forward()` checks derive from it). Also update the `57` check in `validate_visible()`, the config, and all scripted agents. Treat it as a new game variant (spec §18.4), not an architecture tweak.

---

## 11. Checklist before merging an architecture change

- [ ] Spec change proposed or documented. Version tags bumped (`MODEL_ARCHITECTURE`, and `OBS_VERSION`/`ACTION_VERSION` if affected).
- [ ] `base.yaml` and `validate_config` updated; new keys have defaults that reproduce current behavior.
- [ ] Every construction and loading site builds the same model (trainer, BC, collect_human, NeuralAgent, checkpoints).
- [ ] Forward checks preserved: shapes, dtypes, `[0,1]` range, non-empty mask, finite outputs.
- [ ] No hidden information reaches the actor inputs.
- [ ] `python -m pytest -q` passes (in particular `tests/test_neural.py` and `tests/test_training.py`).
- [ ] A short smoke run (`python scripts/train.py --config configs/smoke.yaml --run-name <new>`) completes, and the checkpoint reloads.
- [ ] Improvement is **measured** with `scripts/evaluate.py` on the fixed benchmark against the previous best. A self-play win rate near 50% is not evidence either way.

---

## 12. Quick reference: files and symbols

| What | Where |
|---|---|
| Network definition | [policy_network.py](../agents/policy_network.py): `DominoActorCritic`, `MODEL_ARCHITECTURE`, `MODEL_CONFIG`, `HIDDEN_SIZE`, `unwrap_model` |
| Observation encoder and validation | [observation.py](../domino/observation.py): `encode_observation`, `validate_visible`, `OBS_SIZE`, `OBS_VERSION` |
| Tile catalog | [tiles.py](../domino/tiles.py): `TILES`, `tile_id` |
| Legal-action mask | [rules.py](../domino/rules.py) |
| Inference agent | [neural_agent.py](../agents/neural_agent.py): `NeuralAgent` |
| Rollout collection | [rollout.py](../rl/rollout.py): `collect_batch` |
| GAE | [gae.py](../rl/gae.py) |
| PPO update and LR schedule | [masked_ppo.py](../rl/masked_ppo.py): `update_ppo`, `build_lr_scheduler` |
| PPO trainer and optimizer | [trainer.py](../rl/trainer.py): `train` |
| Behavior cloning | [behavior_cloning.py](../human/behavior_cloning.py): `train_bc`, `behavior_cloning_loss` |
| Checkpoints and export | [checkpoints.py](../infra/checkpoints.py): `save_checkpoint`, `load_checkpoint`, `export_policy` |
| Config validation | [config.py](../infra/config.py): `PPOConfig`, `validate_config` |
| Hyperparameters | [base.yaml](../configs/base.yaml) |
| Normative spec | [dominoRL_technical_specification.md](specs/dominoRL_technical_specification.md) §4, §6, §9, §10, §13, §15.1 (config, incl. LR schedule), §18 |

### 12.1 Other source files

These files are not part of the network itself, but they produce its inputs, consume its outputs, or drive its training and evaluation. The **Role for the NN** column says why you might open the file when working on the model.

#### `domino/` — game engine (pure Python/NumPy, no PyTorch)

| File | What it does | Role for the NN |
|---|---|---|
| [engine.py](../domino/engine.py) | `DominoEngine` is the single authoritative rules engine. It handles dealing (`reset(seed)`), `legal_actions`, `observe`, an atomic `step` (illegal actions raise without mutating state), team pip totals, `result` and `assert_invariants`. | Source of every observation and mask the model sees. `observe()` calls `encode_observation` and the legal-mask builder. |
| [types.py](../domino/types.py) | Data classes: `GameState` (all hands, endpoints, played set, `void_suits`, history, terminal info), `PublicEvent` (one public move), `PlayerObservation` (`observation` + `action_mask`), `HandResult`. | `void_suits` feeds observation slots `[76:104)`. `history` (a list of `PublicEvent`) is the input you would use for a recurrent encoder ([§10.9](#109-give-the-model-memory-of-the-move-history-gru--lstm)). |
| [rewards.py](../domino/rewards.py) | `terminal_rewards(winner_team)` returns `+1/-1/0` per seat. | Defines the critic's target scale (values roughly in `[-1, 1]`, see [§10.8](#108-bound-the-value-output-tanh)). |
| [replay.py](../domino/replay.py) | `replay(seed, actions)` deterministically rebuilds a hand from its seed and action list. | Used to check human logs and engine qualification. Lets you reconstruct the exact pre-action observation for any logged decision. |
| [env_adapter.py](../domino/env_adapter.py) | `DominoTurnEnv`: a turn-based wrapper (`reset`, `current_player`, `observe`, `step` → `StepResult`, `terminal_rewards`). | The environment interface used by rollout collection. |

#### `agents/` — controllers that play a seat

All agents implement the same interface: `select_action(observation, action_mask, *, deterministic=False) -> int`. They see **only** the visible observation and the mask.

| File | What it does | Role for the NN |
|---|---|---|
| [base.py](../agents/base.py) | `DominoAgent` protocol (the shared interface above). | `NeuralAgent` implements the same protocol, so neural and scripted players are interchangeable. |
| [random_agent.py](../agents/random_agent.py) | `RandomLegalAgent`: picks uniformly among legal actions (lowest ID when deterministic). | Weakest baseline (curriculum stage C0). An untrained network should play roughly at this level. |
| [greedy_agent.py](../agents/greedy_agent.py) | `GreedyPipAgent`: plays the legal tile with the most pips, with an optional `epsilon_random` exploration rate and lowest-action-ID tie-break. It also contains the shared `score()` logic for the three subclasses below. | Baseline opponent. `score()` is a readable example of a hand-written heuristic built from the same 104 features the network uses. |
| [suit_control_agent.py](../agents/suit_control_agent.py) | `SuitControlAgent` (`strategy = "suit"`): prefers moves that leave open ends matching many of its remaining tiles. | Baseline opponent. |
| [blocking_agent.py](../agents/blocking_agent.py) | `BlockingAgent` (`strategy = "blocking"`): prefers leaving both ends on pips the next opponent is known to lack. | Baseline opponent. Uses the pass evidence features (`obs[83:90]`). |
| [partner_agent.py](../agents/partner_agent.py) | `PartnerAwareAgent` (`strategy = "partner"`): like suit control, but avoids leaving both ends on pips the partner is known to lack. | Baseline opponent. Uses the partner's pass evidence (`obs[90:97]`). |

#### `rl/` — reinforcement-learning plumbing

| File | What it does | Role for the NN |
|---|---|---|
| [transitions.py](../rl/transitions.py) | `Transition`: one immutable learner decision (`episode_id`, `player`, `policy_version`, `obs`, `mask`, `action`, `old_log_prob`, `old_value`, `reward`, `done`). Arrays are copied and made read-only. | The exact training sample format produced by `act()` during rollouts. |
| [buffer.py](../rl/buffer.py) | `RolloutBatch`: holds per-(episode, seat) trajectories. `tensors()` validates them (single policy version, not consumed, not stale, no duplicate or mixed seats, valid masks), runs GAE per trajectory, and returns flat tensors. | Turns rollouts into the `[N,104]` / `[N,57]` / `[N]` tensors that `update_ppo` consumes. It is the main guard against off-policy or corrupted samples. |
| [curriculum.py](../rl/curriculum.py) | `AGENT_TYPES` (the five scripted agents) and `CURRICULA` C0–C4 (sampling weights over them). `scripted_opponent(stage, rng)` draws one. | Controls how hard the opponents are while the network learns. |
| [self_play.py](../rl/self_play.py) | `OpponentSchedule`: for each hand, chooses current-vs-current, current-vs-archive or current-vs-scripted (per `self_play:` probabilities), and which seats the learner controls. | Decides which seats produce learner samples. It loads archived checkpoints as frozen `NeuralAgent` opponents. |

#### `evaluation/` — measuring strength

| File | What it does | Role for the NN |
|---|---|---|
| [scenarios.py](../evaluation/scenarios.py) | `BENCHMARK_VERSION`, the fixed `BENCHMARK_SEEDS`, and `evaluation_seeds()` (optionally from a seed file). | Ensures every checkpoint is evaluated on the same deals. |
| [tournament.py](../evaluation/tournament.py) | `paired_tournament` plays each seed twice with the teams swapped. `benchmark` runs the candidate (deterministically) against every baseline and an optional reference checkpoint. | Produces the evaluation reports used for checkpoint promotion. Also records policy entropy and legal-action counts. |
| [metrics.py](../evaluation/metrics.py) | `summarize` computes win/draw/loss counts and rates, paired score, confidence intervals (Wilson and normal), block rate and pip differential. | How "is the new architecture better?" is quantified. |
| [promotion.py](../evaluation/promotion.py) | `composite` (weighted score over opponents) and `should_promote` (requires the composite to improve by at least `promotion_margin`, with no per-opponent regression beyond `maximum_regression`, on the same frozen suite). | Decides whether a new checkpoint replaces `best.pt`. |

#### `human/` — human play and data collection

| File | What it does | Role for the NN |
|---|---|---|
| [protocol.py](../human/protocol.py) | `ActionRequest`: `match_id`, `seat`, `turn_sequence`, `token`, `action`. | Message format for human moves (prevents stale or replayed input). |
| [session.py](../human/session.py) | `HumanSession`: one match with an authenticated human seat (secret token, lock, turn sequence). Consent is required before any logging. | Ensures the human sees only their own view and that logged pre-action observations are legitimate. |
| [cli_player.py](../human/cli_player.py) | Terminal UI: `request_action` and `play_cli` (modes such as demonstrations and human-vs-neural). | Produces human demonstrations. Can load a checkpoint as the opponent or partner. |
| [logger.py](../human/logger.py) | `HumanLogger` and `make_record`: write `decisions.jsonl` / `events.jsonl` with schema `human_decision_v1`, including the 104-vector, the 57-mask and the chosen action. | Creates the raw BC dataset. Changing the observation version makes old logs incompatible. |
| [validate.py](../human/validate.py) | `validate_record` / `validate_directory`: check consent, versions, shapes, one-hot and binary features, tile conservation, and agreement between mask and action. Replay-check each decision, and quarantine bad sessions. | Gatekeeper ensuring BC trains only on correct, consented, reproducible samples. |
| [dataset.py](../human/dataset.py) | `load_records` (verifies the manifest hash and excludes revoked matches) and `grouped_split` (train/validation/test split **by whole match**). | Feeds `train_bc` and prevents leakage between the splits. |
| [online_collector.py](../human/online_collector.py) | `collect_online_batch`: live human-vs-neural hands where only the neural learner's sampled actions become PPO transitions. Rejects the batch if the policy changed mid-collection. | Optional online PPO with humans (spec §13.6). |

#### `infra/` — shared utilities

| File | What it does | Role for the NN |
|---|---|---|
| [seeds.py](../infra/seeds.py) | `seed_all(seed)` (Python, NumPy, torch) and `resolve_device("auto"/"cpu"/"cuda"/"mps")`. | Reproducibility and device placement for every training entry point. |
| [telemetry.py](../infra/telemetry.py) | `source_revision` (git hash), `provenance` (versions, hardware), atomic `write_json`, and `log_metrics` (JSONL). | Writes `runs/<name>/metrics.jsonl`, where `ppo/*` losses, KL, entropy and `ppo/learning_rate` are logged. |

#### `scripts/` — command-line entry points

| File | What it does |
|---|---|
| [train.py](../scripts/train.py) | `--config`, `--run-name`, `--init-checkpoint` \| `--resume`, `--human-data`. Calls `rl.trainer.train` (scripted / self-play) or `human.behavior_cloning.train_bc` (`training.mode: human_bc`). |
| [evaluate.py](../scripts/evaluate.py) | Runs the frozen benchmark for a checkpoint (`--checkpoint`, `--hands`, `--reference`, `--seed-file`, `--output`). |
| [export_policy.py](../scripts/export_policy.py) | Writes the stripped inference artifact (`export_policy`). |
| [collect_human.py](../scripts/collect_human.py) | Online PPO against a live human (requires `human.online_ppo_enabled: true`). |
| [play_cli.py](../scripts/play_cli.py) | Starts a terminal game (`--mode human_demonstrations \| human_vs_neural \| mixed_human_partner \| human_tournament_eval`). |
| [validate_logs.py](../scripts/validate_logs.py) | Validates raw human logs into a training-ready dataset (`validate_directory`). |
| [delete_human_data.py](../scripts/delete_human_data.py) | Deletes one match's raw data and records its consent as revoked, so future dataset loads exclude it. |
| [qualify_engine.py](../scripts/qualify_engine.py) | Acceptance gate G1: plays many random hands and checks legality, invariants and replayability (`runs/g1.json`). |

#### `configs/` — experiment presets (merged over [base.yaml](../configs/base.yaml))

| File | Purpose |
|---|---|
| [scripted_ppo.yaml](../configs/scripted_ppo.yaml) | PPO against scripted opponents (`training.mode: scripted`). |
| [self_play.yaml](../configs/self_play.yaml) | Self-play with the archive pool, starting at curriculum C4. |
| [human_bc.yaml](../configs/human_bc.yaml) | Behavior cloning from validated human data. |
| [human_online.yaml](../configs/human_online.yaml) | Online PPO with a live human. |
| [smoke.yaml](../configs/smoke.yaml), [self_play_smoke.yaml](../configs/self_play_smoke.yaml) | Tiny, fast CPU runs used by tests and to check an architecture change end to end. |

#### `tests/` — executable checks

| File | Covers |
|---|---|
| [test_engine.py](../tests/test_engine.py) | Tiles, legality and tile orientation, atomic rejection, scoring, observation privacy and seat rotation, scripted agents and heuristic scores, replay. |
| [test_neural.py](../tests/test_neural.py) | Model contract, GAE, rollout and reward timing, PPO update, eval-mode consistency, `torch.compile` checkpoints, LR schedule, checkpoint restart and export. **Run this first after any architecture change.** |
| [test_training.py](../tests/test_training.py) | Config rejection (incl. `hidden_size`), frozen benchmark, train / resume / self-play, exact restart (incl. linear LR). |
| [test_human.py](../tests/test_human.py) | Seat authorization and stale inputs, log validation and quarantine, consent revocation, grouped splits, BC training (critic not supervised), online PPO collection with humans. |
| [test_cli.py](../tests/test_cli.py) | Every script's `--help` plus an end-to-end train → evaluate → export run. |
