# NN Player API — Functional Specification

## 1. Objective

Expose a trained DominoRL policy (`dominoRL_technical_specification.md`) as a Player API
that the Domino Master (`master_api/docs/specs/domino-master.md`) can call like any
other player. The service turns each Master `/play` request into the policy's exact
visible input (observation `obs104_v1`, mask `actions57_v1`), selects an action with
the checkpoint, and returns the Master's `{tile, position}` answer.

The service is a thin adapter. Game rules, legality and orientation come from the
existing `domino/` package and are not reimplemented in the HTTP layer.

## 2. Master contract

The service implements the Master's player contract (`domino-master.md`, Step 5)
exactly, with the same validation as the other player specifications
(`domino-players.md` §5.2, `domino-genai-player.md`).

### 2.1 `POST /play`

Accepted fields: `table`, `head`, `tail`, `p0`–`p3`, `to_play`, `your_tiles` (all
required) and the optional diagnostic fields `game_id` (UUID) and `turn` (integer
≥ 1). Any other field returns HTTP 400.

Validation (HTTP 400 on failure, never a pass):

- Tile identifiers are strict integers 0–27; `table` and `your_tiles` have no
  duplicates and do not overlap; `your_tiles` holds 1–7 tiles.
- Empty table: `head` and `tail` are null, `to_play` is `p0`, and `your_tiles`
  contains tile 27. Non-empty table: `head` and `tail` are integers 0–6, and
  `table` contains tile 27.
- Histories are arrays of integers −1…27 or null; the `to_play` history is not null.
- Consistency with the reconstruction in §3: the table must form a valid chain
  whose outer values are `head` and `tail`; the histories must replay onto it; and
  `len(your_tiles)` must equal `7 −` the number of tiles in the current player's
  history.

Response (HTTP 200): `{"tile": <int>, "position": "head" | "tail" | ""}`.

### 2.2 `POST /end`

Accepts `win` (required boolean) and the optional fields `your_tiles` (0–7 unique
identifiers), `game_id`, `turn`, `player` (`p0`–`p3`), `reason` (`domino`, `blocked`,
`forfeit`, `no_contest`) and `winning_team` (`Team0`, `Team1` or null). It logs the
result and returns HTTP 200 with an empty body. Repeated notifications are harmless.

### 2.3 `GET /health`

Returns HTTP 200 with `{"status": "ok", "policy_version": …, "ruleset_version": …}`
once the checkpoint is loaded.

## 3. From the Master state to the policy input

### 3.1 Mapping

| Master | Policy |
|---|---|
| `to_play` = `pN` | acting seat `N` (team `N % 2`, partner `N + 2`) |
| `head` / `tail` | LEFT / RIGHT endpoint |
| `your_tiles` | own hand `[0:28)` |
| `table` | played tiles `[28:56)` |
| remaining tiles of seat `s` | `7 −` its non-pass history entries; a null (disqualified) history counts 0 |
| known-missing numbers of seat `s` | both ends showing at each of that seat's passes (§3.2) |

The observation is built by the same encoder used in training
(`domino.observation`), and the mask by `domino.rules.legal_action_mask`.

### 3.2 Exact replay of the public history

The Master does not send past ends, so the service rebuilds them exactly:

1. **Placement side.** The table is in spatial order, head first, and always
   contains tile 27, which was placed first. Tiles left of 27 were head (LEFT)
   placements; tiles right of 27 were tail (RIGHT) placements. On each side,
   spatial distance from 27 is the order of placement.
2. **Chain values.** Walking outward from 27 (`6|6`) gives each side's exposed
   value after every placement. The outermost values must equal `head` and `tail`.
3. **Chronology.** Every non-disqualified player has exactly one history entry per
   lap, in seat order `p0 → p3`. Interleaving the non-null histories lap by lap
   gives the exact order of their moves.
4. **Replay.** Apply the interleaved moves. A placement advances its side; it must
   be the next tile on that side. A pass at ends `(L, R)` adds `L` and `R` to that
   seat's known-missing numbers.
5. **Disqualified players.** Their tiles are on the table but missing from the
   histories, so their timing is unknown. The replay branches over every
   consistent moment at which each such tile could have been placed. It keeps only
   the numbers proven on **all** branches that reach the current table.
   A request with no consistent branch is invalid (HTTP 400).

### 3.3 Action mapping

| Policy action | Response |
|---|---|
| 0–27 (tile on LEFT) | `{"tile": a, "position": "head"}` |
| 28–55 (tile on RIGHT) | `{"tile": a − 28, "position": "tail"}` |
| 56 (pass) | `{"tile": -1, "position": ""}` |
| opening (empty table) | `{"tile": 27, "position": "head"}` |

Because the policy samples only masked-legal actions, it never returns an illegal
move or an unjustified pass. The service also checks the chosen move against the
Master's rules before answering.

## 4. Configuration

Environment variables (startup fails on invalid values):

| Variable | Default | Meaning |
|---|---|---|
| `NN_CHECKPOINT` | — (required) | Training or exported checkpoint to load. |
| `NN_EXPECTED_RULESET` | `double_six_partnership_v2` | Refuse checkpoints trained under another ruleset. Use `any` to accept, for example, a v1 checkpoint; a warning is logged. |
| `NN_DETERMINISTIC` | `true` | `true` plays the argmax action; `false` samples from the policy. |
| `NN_DEVICE` | `cpu` | Torch device. |
| `NN_TORCH_THREADS` | `1` | Torch intra-op threads. |
| `APP_HOST` / `APP_PORT` | `0.0.0.0` / `8100` | Bind address. See the workspace port plan (`docs/ports.md`): 8100–8103. |

The service is stateless across requests: no hand, game or session is cached. It
answers well within the Master's player timeout (inference is a single CPU forward
pass).

## 5. Logging

Each move logs `game_id`, `turn`, seat, chosen action, tile, position, the action's
probability, and the checkpoint's `policy_version`. `/end` logs the result fields.
No hidden information exists in the request, so none can be logged.

## 6. Acceptance criteria

- **Parity.** For thousands of seeded engine hands, the rebuilt observation and
  mask are identical to `engine.observe(player)` at every ply.
- **Contract.** The Master payload examples from all specifications are accepted;
  invalid requests return 400.
- **Legality.** The service never returns an illegal move or a pass while a tile
  is playable; the opening is always tile 27 at head.
- **Interoperability.** A Master batch with NN players at some seats and Players
  API players at the others completes with no disqualification (root smoke test).
