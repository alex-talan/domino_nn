# DominoRL — Instructions for Coding Agents

This file governs all AI-assisted engineering work in this repository. Its purpose is to turn the project specification into a **correct, testable, trainable Python implementation**, not a prototype that merely appears to run.

## 1. Source of truth and precedence

**Mandatory primary specification:** [`docs/specs/dominoRL_technical_specification.md`](docs/specs/dominoRL_technical_specification.md).

1. **Read the full specification before making design or implementation decisions.** Revisit the relevant numbered section before touching a module.
2. Implement the specification faithfully, including its rule conventions, dimensions, interfaces, file layout, training modes, tests, checkpoint metadata, and acceptance gates. Use its defined names and versions wherever possible.
3. If this file summarizes a requirement less precisely than the specification, **the specification wins**. This file adds agent workflow instructions, not a competing game design.
4. Do not silently alter normative behavior to simplify implementation. If the specification is contradictory, incomplete, or incompatible with a dependency, document the exact conflict and propose the smallest explicit, testable resolution. Do not invent a new ruleset, encoding, loss function, or training regime.
5. Treat the specification as version-controlled design documentation. Do not change it as a side effect of a code task; call out proposed edits separately, including their effects on data/checkpoint compatibility.
6. If the specification is missing at the path above, **report the missing dependency and do not implement its requirements from guesswork**. Non-implementation setup/documentation tasks may continue.

## 2. Mandatory PyTorch skill

**For every task involving PyTorch, load and follow the `pytorch` skill BEFORE writing or modifying code.** This includes neural-network modules, losses, PPO/GAE integration, optimizers, tensors and datasets, training loops, numerical stability, GPU/device handling, `torch.compile`, distributed training, checkpoint loading, export, inference, and PyTorch tests.

The required skill is identified by this metadata:

```yaml
---
name: pytorch
description: Building and training neural networks with PyTorch. Use when implementing deep learning models, training loops, data pipelines, model optimization with torch.compile, distributed training, or deploying PyTorch models
---
```

**Skill activation protocol:**

1. Discover the installed skill named **`pytorch`** using the coding environment's skill mechanism (e.g. Claude Code's Skill tool, if available). Load its **full instructions**, not just the metadata above.
2. If it is configured as a local project skill, read `.claude/skills/pytorch/SKILL.md` and any reference materials it requires. Do not assume this path exists without checking.
3. Apply the skill to design, implementation, tests, training and deployment. Resolve PyTorch-specific implementation details in accordance with that skill, provided they do not change the normative DominoRL behavior.
4. If no usable `pytorch` skill can be found, **explicitly report that PyTorch work is blocked**. Do not pretend the skill was loaded or replace it with invented instructions. You may work on pure-Python engine, rules, or documentation tasks while the skill is unavailable.
5. In the final task report, identify whether the `pytorch` skill was actually loaded and applied when PyTorch code was touched.

## 3. Project target and non-negotiable contracts

Implement **V1** as specified: one four-player, double-six partnership domino hand; 28 unique tiles; seven tiles per player; no stock or draw; team 0 consists of seats 0 and 2, team 1 seats 1 and 3; the owner of `[6|6]` opens with that tile. Turns advance clockwise; players must pass if and only if they have no placement. A hand ends when a player empties their hand or after four consecutive passes. On a block, ruleset v1 compares the **total remaining pip count of both teammates** (equality is a draw); ruleset v2 (Master-aligned, spec §2.5.1) compares the **blocker (last placer) with the next seat**, ties to the blocker's team.

Preserve these versioned model interfaces exactly:

| Contract | Required V1 value |
| --- | --- |
| Ruleset version | `double_six_partnership_v1` (default) or `double_six_partnership_v2` (spec §2.5.1) |
| Observation version | `obs104_v1` |
| Action version | `actions57_v1` |
| Tile IDs | 28 IDs, `0..27`, ordered with `combinations_with_replacement(range(7), 2)` |
| Actions | `0..27` left placement; `28..55` right placement; `56` pass |
| Action mask | Boolean vector of length `57`; opening mask only `[6|6]` left; pass only when forced |
| Observation | `float32` vector of length `104`, with precisely the index ranges in §6 |
| Model | Shared actor-critic: `104 → 256 → 256`, actor `→ 57` logits, critic `→ 1` value |
| Rewards | Terminal `+1` per winning teammate, `-1` per losing teammate, `0` for a draw (v1 only); intermediate `0` |

**Observation layout, zero-based half-open indexing:**

- `[0:28)`: own-hand tile indicator.
- `[28:56)`: publicly played tile indicator.
- `[56:64)`: one-hot left endpoint, 0–6 plus empty.
- `[64:72)`: one-hot right endpoint, 0–6 plus empty.
- `[72:76)`: remaining tile counts for relative seats, divided by 7.
- `[76:104)`: known-absent pip indicators, four relative seats × seven pips.

Relative seat `k` is `(acting_player + k) % 4`; relative seat 2 is the partner. Known-absent flags describe **publicly established absence** from prior forced passes, not possession probabilities. All agent-side decisions must be based on a player-visible observation and that player's legal-action mask.

**Never expose opponents' hidden tiles, unrevealed dealing order, RNG state, or future information to the actor, programmed agents, human clients, or supervised feature matrices.** Internal engine state may hold all hands for validation. A later supervised belief model may use hidden hands as **labels only**, subject to its separately versioned design.

## 4. Architecture and implementation boundaries

Follow the directory layout and module responsibilities in specification §3. In particular:

- `domino/`: tile catalog, action mapping, authoritative rules, game state, transition engine, observation encoding, rewards, deterministic replay, optional environment adapter. **No PyTorch imports**.
- `agents/`: shared agent protocol; random and heuristic agents; PyTorch policy network; neural inference adapter. Agents receive only observation and mask.
- `rl/`: learner-only transitions, complete-hand rollouts, per-seat GAE, masked PPO, curriculum, self-play/controller assignment and trainer.
- `human/`: authenticated seat/session input, consented decision collection, validation, grouped datasets, masked behavior cloning and optional live human-vs-neural collection.
- `evaluation/`: frozen paired-seed tournaments, metrics, benchmark suite and checkpoint promotion.
- `infra/`: config validation, reproducibility, logging and checkpoint serialization.
- `scripts/`, `configs/` and `tests/`: command-line workflows, reproducible experiment configs and acceptance tests.

Keep game rules in **one** engine. Do not duplicate legality, orientation or terminal scoring in a training loop, web handler, or agent. Reject invalid actions **atomically**, without partially modifying engine state. Keep optional PettingZoo AEC integration in an adapter; verify against its API tests rather than guessing the turn bookkeeping.

## 5. Implementation workflow for every coding task

1. **Inspect first.** Read the relevant spec sections, existing code, tests and current configs. Identify the module boundaries and interfaces affected.
2. **Plan briefly.** State the intended files, behavior, tests, and whether the `pytorch` skill is mandatory. Keep changes focused on the assigned milestone.
3. **Implement complete vertical slices.** Code must be runnable and integrated, not pseudocode, stubs masquerading as finished work, or isolated examples without call sites.
4. **Test locally.** Add/update deterministic unit tests for changed behavior. Use narrow tests during development, then the relevant integration suite and full `pytest` when feasible.
5. **Verify invariants and privacy.** Check legal masks, tile conservation, visibility and shape/dtype compatibility; for RL changes, inspect the source and timing of each stored transition.
6. **Report evidence.** Summarize files changed, commands executed, pass/fail outcomes, training status, and remaining blockers. Do not claim that training converged or that a checkpoint is strong without actual evaluation results.

Default conventions: Python 3.11+, type hints on public APIs, deterministic seeded tests, NumPy for game data, PyTorch for models, `pytest` for tests, YAML for configs, structured machine-readable training metrics. Introduce a dependency only when required and document/pin a tested compatible version. Favor understandable correct code over speculative optimization.

## 6. Required build sequence and quality gates

Execute the milestones in specification §17 in dependency order, unless the user requests a specific scoped task:

1. **M1 — Game engine:** canonical tiles, placement, forced passing, partnership scoring, atomic step, replay; test rules and state invariants.
2. **M2 — Observations:** exact 104-vector, 57-mask, player-relative seat mapping, privacy and environment adapter.
3. **M3 — Programmed agents:** random legal, greedy-pip, suit-control, blocking and partner-aware; scripted curricula C0–C4.
4. **M4 — Neural PPO:** actor-critic, frozen-policy complete-hand rollout, per-learner-seat GAE, masked PPO, training CLI, basic checkpoint/restart.
5. **M5 — Self-play:** all-neural self-play, archived opponent pool, reproducible tournament evaluation and model promotion.
6. **M6 — Human collection:** CLI game client, consent, before-action logs, versioned human dataset and validation.
7. **M7 — Human learning:** masked behavior cloning, model adaptation, optional on-policy matches with humans.
8. **M8 — Delivery:** fixed benchmark suite, release gates and version-checked inference export.

**Do not call a milestone complete without its tests.** The acceptance criteria in specification §16 are mandatory, particularly:

- **G1:** 100,000 random/scripted hands with zero illegal committed actions, inventory errors or unreplayable outcomes.
- **G2:** stable observation/mask contracts and deterministic seeded replay.
- **G3:** random-initialized neural player completes 1,000 hands without illegal actions or numerical errors.
- **G4:** finite PPO update from valid complete-hand, per-seat GAE samples, with checkpoint restart.
- **G5:** programmed-opponent training produces checkpoints, metrics and frozen baseline evaluation.
- **G6:** consented human data validates, BC trains and reloads, and checkpoints can be evaluated.
- **G7:** production inference loads a compatible checkpoint and selects legal actions from visible information alone.

Skill improvement is **measured**, not guaranteed. Do not weaken correctness tests to make a gate pass.

## 7. Training process A — programmed opponents and self-play

Implement and keep separate the phases specified in §§11–12:

- Validate the engine and the programmed opponents first. Programmed strategies use **only** their visible observation and legal mask; deterministic tie-breaking uses lowest action ID unless configured otherwise.
- Support optional masked behavior cloning from **scripted demonstrations** as a pretraining experiment, not as PPO transitions.
- Train PPO against scripted opponents with the learner in both seats of one team and programmed opponents in the opposing partnership; alternate learner team across hands.
- Support full four-seat neural self-play with one shared **frozen rollout policy**; every learner-controlled seat supplies its own trajectory.
- Support archived neural opponents and the specified initial mixture: **50% current-vs-current, 30% current-vs-archive, 20% current-vs-scripted**; treat these fractions as configurable experiment defaults.
- Implement scripted curriculum stages **C0 → C4** and promote stages using frozen benchmark results, never solely the self-play win rate.
- Only learner-controlled decisions enter that PPO update. Opponent actions are environment transitions, **not** learner samples.

### On-policy PPO integrity

- Freeze the learner policy during rollout collection; store `episode_id`, `player`, `policy_version`, observation, mask, action, `old_log_prob` and `old_value` with each learner decision.
- Collect **complete hands** for V1; do not silently bootstrap mid-hand truncations.
- A transition's successor is **that same player's next decision**, not the next global turn. Compute GAE **separately for each `(episode_id, learner_seat)`** before flattening batches.
- Assign terminal team reward to the **last observed decision of each learner seat**, even if a different player ends the hand. Mark that local final decision terminal. Do not manufacture transitions for seats that never acted.
- Keep stored old log-probabilities/values and returns fixed during PPO optimization. Reject mixed-policy, stale, invalid, nonfinite and unversioned samples.
- Use masked categorical logits to give illegal actions probability zero. Validate mask non-emptiness before sampling. Never turn invalid actions into a reward-penalty learning problem.
- Start with spec defaults: Adam `3e-4`, `gamma=0.99` per own decision, GAE `lambda=0.95`, PPO clip `0.20`, value coef `0.50`, entropy coef `0.01`, max grad norm `0.5`, four PPO epochs, minibatch `256`, and at least `16,384` learner decisions per rollout update (finish final hand).
- Instrument policy/value loss, KL, clipping, entropy, gradients, throughput, opponent mix, and benchmark results. Stop/raise on nonfinite optimizer updates.

## 8. Training process B — human players

Implement the **two distinct** human workflows in specification §13; keep demonstrations and PPO experiences separate:

**B1: Human demonstrations / supervised behavior cloning**

- Provide a playable human interface (at least CLI) using the *same engine* and legal-action mask as training.
- Require explicit consent before capturing human moves for training. Record the **pre-action** 104-vector, corresponding 57-mask, selected legal action, match/hand/ply/seat/team identifiers, consent flag, and schema/ruleset versions in the prescribed dataset format.
- Enforce seat permissions and turn sequence IDs; never show other hands, private seeds, or future data during live play. Reject stale or illegal inputs without changing state.
- Validate data shape, finiteness, mask-action agreement, duplicate/conflicting events, version compatibility, reconstruction where available, and consent. Quarantine invalid data.
- Split train/validation/test by **whole match** (ideally participant as well) to prevent leakage.
- Train the **same masked actor** with human demonstration negative log-likelihood. Default to Adam `1e-4`, batch `256`, max 20 epochs, early stopping on held-out NLL. BC does not by itself provide a correctly trained value head.
- Evaluate BC checkpoints by **actual domino win rate** as well as top-1/top-3 accuracy and validation NLL; behavioral imitation is not equivalent to winning.

**B2: Online PPO against human players (optional)**

- Allow humans to occupy supported seats/teams while the learner controls one or more other seats. Store human moves as optional BC examples **only with consent**.
- Record and train PPO **only on the neural learner's sampled actions**. Never fabricate learner log-probabilities for human choices or insert demonstrations as on-policy transitions.
- A live human match contributes PPO samples only if its hand finishes under the same **frozen learner policy version** used for the corresponding update. Stale/abandoned sessions are not PPO updates; keep eligible consented human examples for BC when appropriate.
- Support both documented combined schedules: **H1** (human BC → PPO vs scripted/self-play) and **H2** (scripted/self-play PPO → human adaptation → resumed PPO). Any mixed `L_PPO + beta * L_BC` experiment uses separate minibatches, an explicit beta, and independent benchmarks.
- Respect retention, deletion and access policies. Keep raw human data outside version control; do not include personally identifying information in routine training metadata.

## 9. Evaluation, checkpoints and reproducibility

- Benchmark against `RandomLegalAgent`, `GreedyPipAgent`, `SuitControlAgent`, `BlockingAgent`, `PartnerAwareAgent`, frozen previous checkpoints, and optional consenting humans.
- Use fixed evaluation seed lists, balanced team/seat assignments and paired comparisons. Record win/draw/loss counts, team rewards, block frequency and uncertainty; report human evaluations separately.
- Promote a checkpoint only under the fixed benchmark criteria in specification §14. A self-play win rate near 50% **is not evidence of no learning or of strong learning**.
- Persist `latest` and `best` independently. Checkpoints must include model and optimizer state, resolved configuration, RNG states, update index, policy/source revision, benchmark results, and `ruleset_version`, `obs_version`, `action_version`, and network architecture identifiers.
- Verify schema compatibility when loading checkpoints. Save atomically; do not deserialize untrusted checkpoints unsafely. Export an inference artifact that selects legal actions using only visible observations and the mask.
- Seed all applicable RNGs and game workers, and log run-specific seeds, dependency versions, hardware and configuration. Run tests after changing encodings, tensor shapes or serialization logic.

## 10. CLI and verification contract

Match the command surface described in specification §15, including:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q

python scripts/train.py --config configs/scripted_ppo.yaml --run-name scripted_baseline
python scripts/train.py --config configs/self_play.yaml --init-checkpoint checkpoints/scripted_baseline/best.pt
python scripts/play_cli.py --mode human_demonstrations --log-dir datasets/human/new_sessions
python scripts/validate_logs.py --input datasets/human/new_sessions --output datasets/human/validated
python scripts/train.py --config configs/human_bc.yaml --human-data datasets/human/validated
python scripts/collect_human.py --config configs/human_online.yaml --checkpoint checkpoints/best.pt
python scripts/evaluate.py --checkpoint checkpoints/best.pt --benchmark benchmark_v1 --hands 10000
python scripts/export_policy.py --checkpoint checkpoints/best.pt --output checkpoints/exported_policy.pt
```

These are **required target interfaces**, not claims that scripts are already implemented. Build and test them progressively. Do not run expensive training by default in routine test suites; provide bounded smoke tests and separate explicit long-running benchmarks/training commands.

## 11. Definition of done for an agent task

An implementation task is complete only when:

- The result is consistent with the exact specification sections and versioned contracts it affects.
- The relevant `pytorch` skill was successfully loaded for any PyTorch work, or the missing skill was reported as a blocker.
- Code is wired into its actual caller(s), configuration and CLI, with no hidden privileged-information path.
- New behavior has executable tests and all applicable tests were actually run and reported (or the environment limitation is stated).
- Training-related results come with reproducible seeds/configs and honest metrics; unrun training is never reported as a success.
- Any spec ambiguity, deviation, unmet acceptance gate or follow-up work is made explicit.

**When in doubt: follow the technical specification, preserve hidden-information boundaries, keep PPO on-policy, use the `pytorch` skill, and prove correctness with tests before optimization.**
