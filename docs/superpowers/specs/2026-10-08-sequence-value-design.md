# Sequence value model, rungs 0–2: does game history predict outcomes beyond a snapshot?

Status: design approved in conversation 2026-10-08 (user: "lets try out B",
"do the experiments"). Base game only, no domestic trade, 3 players, 10 VP.

## Question and decision rule

**Question.** At the start of each turn of a base 3-player no-trade game, does
a recurrent model over the per-turn history predict "this seat wins" better
than models that see only the current snapshot (plus hand-built trajectory
features) at the same decision points?

**Why it matters.** The 2026-10-05 importance fit showed 10 snapshot features
reach about 94% of a 56-feature model's gain on Builder self-play. Before
spending on recurrent RL, a learned memory must first show it carries
information the snapshot does not. This is rung 0–2 of a ladder whose later
rungs (auxiliary heads for hidden hands and income forecasts, a graph encoder,
use as a critic or MCTS leaf) are **out of scope** here.

**Primary metric.** Held-out, game-weighted log loss of P(win) at every
(turn, seat) row. Paired difference GRU minus MLP+trajectory, with a 10,000-draw
bootstrap over whole games (seed 20261008), on the in-distribution test split.

**Pre-registered decision rule.**
- *Detected:* the 95% interval of (GRU − MLP+traj) log loss lies entirely below 0.
- *Meaningful:* the point estimate is at least 0.010 better (the 10-vs-56 feature
  gap in the importance fit was 0.0095).
- *Robust:* the GRU is also better by point estimate on the unseen-generator panel.
- All three → "history matters; proceed to rung 3". Detected but not
  meaningful → "history adds little; prefer trajectory features". Not detected →
  "snapshot suffices at this data scale". Report every number either way.

Prediction quality is not decision quality (methodology A07). Nothing here
makes a bot stronger; it decides whether a sequence model is worth building into one.

## Data generation (rung 0a): experiment framework

Games come from `python -m catan_engine.experiments run` so each has a replay,
a resolved spec, policy hashes and a verified box score. Specs live in
`experiments/specs/seqval-*.json`, committed before running.

Rules for every spec: `scenario base, players 3, cities_knights false,
target_vp 10, domestic_trade false, turn_rule paired, max_steps 5000`,
`boards.mode random`, `seating all_rotations`, `record.replays true`,
`decision_timing false`, `backend python`.

| Spec | Lineup | Boards | Games | Role |
|---|---|---:|---:|---|
| seqval-bbb | builder, builder, builder | 1200 | 3600 | train/val/test |
| seqval-bww | builder, weighted, weighted | 1200 | 3600 | train/val/test |
| seqval-bbw | builder, builder, weighted | 1200 | 3600 | train/val/test |
| seqval-bwr | builder, weighted, random | 300 | 900 | unseen-generator panel only |

Board seeds differ per spec (`boards.seed` 20261008, 20261009, 20261010,
20261011). `seqval-bbb` uses `dice_per_board: 3` because the framework
deduplicates the identical rotations of an all-Builder lineup; the other
specs use 1 dice seed and three rotations. Splits are by board either way. Expected cost: the importance collector did 2,000 Builder games in
671 s on this 8-core machine, so about 12,000 games with box scores is roughly
1–2 hours. Sizes are the spec's `boards.count`; if generation is slower than
expected, cut all three train specs equally and record the change here.

**Splits.** Within each train spec, by `board_index`: boards with
`index % 10 == 8` are validation, `== 9` are test, the rest train. All three
rotations of a board share its split. `seqval-bwr` is test only. Games that are
truncated or errored are dropped from every split and their counts reported.

## Row extraction (rung 0b): `src/catan_engine/sequence_rows.py`

A re-walk of one stored game. Build the game exactly as `game_stats._new_game`
does from the replay record (reuse it or lift it into a shared helper), wrap it
in `SeafarersEnv` the way `headless.play_game` does, and apply the replay's
decisions in order through `env.step`. The game's fingerprint after the walk
must equal the stored replay fingerprint, otherwise the game is rejected.

At every turn start (first time `game.phase == "roll"` for a new `game.turn`),
one row per seat:

- `features`: `Position.from_observation(env.observe(seat) + known_development_plays).feature_values()`
  exactly as `scripts/fit_brief_importance.py:seat_features` builds them,
  including the per-seat `PublicPlays` memory. 56 floats, `FEATURE_VERSION` 2.
  Nothing a seat cannot see enters `features`.
- `keys`: `turn, seat, step, current_player`.
- `labels` (omniscient, from `env.game`, never fed to a model as input in this
  milestone, stored so rung 3 needs no new games): each seat's resource hand
  (5 counts), each seat's development cards held by type, each seat's true VP
  (`game._score(i, reveal_vp=True)`), and resources each seat gained from
  production since the previous row (from the engine's event facts).
- Per game: `winner`, final true VP per seat, `turns`, `outcome`, the spec
  name, board index, rotation, dice index, each seat's policy label
  (`name@policy_hash` from `games.jsonl.gz`), replay fingerprint, extractor
  version.

Output: per-spec `rows/<chunk>.npz` (float32 feature matrix, int keys, label
arrays, per-game offsets) plus `rows/<chunk>.json` manifest, under
`work/sequence-value-20261008/<spec>/`. Extraction is parallel across games
and resumable by chunk, mirroring the importance collector.

**Checks (tests/test_sequence_rows.py).**
- Determinism: re-walking the same replay twice gives identical arrays.
- Label agreement: `winner` and final VP per seat equal the box score stored in
  `games.jsonl.gz` for that task.
- No leakage: walking the replay truncated after turn *t*'s decisions
  reproduces rows for turns ≤ *t* exactly.
- Uses a tiny generated experiment (2 boards, random/weighted lineup,
  `max_steps` small) so the test runs in seconds.

## Trajectory features (rung 1): `sequence_rows.trajectory_features`

Causal, per (game, seat), from that seat's own row sequence only:

The engine's `game.turn` counts player-turns, so a *round* is `players`
turns and rows for one seat arrive once per turn (three per round). Lags are
stated in rounds and converted to rows with `players`.

- `round = turn // players` and `round / 30` (clipped at 1).
- For 8 named snapshot features — `vp`, `vp_margin`, `income_margin`,
  `income_total`, `hand_size`, `route_length`, `knights`, `development_cards` —
  the difference versus 1 round ago and versus 5 rounds ago (0 when unavailable).
- Resources gained from production over the last 5 rounds (public: the
  dice and board are visible to all), and this seat's resources lost to
  robber steals and discards over the last 5 rounds, both from that seat's
  visible events.

About 18 floats appended to the 56. Exact names are fixed in code and listed in
the report. One unit test with a hand-computed three-turn example.

## Models (rung 0c, 1, 2): `scripts/experiment_sequence_value.py`

Stages `extract`, `fit`, `evaluate`, `report`, each deterministic and
resumable, following the layout of `scripts/fit_brief_importance.py`.
PyTorch (CPU wheel, `pip install --user torch --index-url
https://download.pytorch.org/whl/cpu`) is a research dependency listed under
`[project.optional-dependencies] research` in `pyproject.toml`; the engine
and tests outside this experiment never import it.

All models: features standardized with train-split mean/std; Adam; early
stopping on validation game-weighted log loss; 3 training seeds each; reported
as mean and per-seed. Loss weights every game equally (mean over its rows),
matching the evaluation metric.

| Model | Input | Form |
|---|---|---|
| constant | — | train win rate |
| vp_only | own VP, vp_margin | logistic |
| linear | 56 snapshot | logistic |
| linear+traj | 56 + 18 | logistic |
| mlp+traj | 56 + 18 | 2×128 ReLU, dropout 0.1 |
| gru | 56 snapshot per turn | GRU hidden 64, 1 layer, logit at every turn, padded and masked sequences |

A validation-only sweep of GRU hidden size {32, 64, 128} picks one before any
test evaluation. The MLP is the required control: without it, "GRU beats
linear" could just be non-linearity.

## Evaluation and report

On the in-distribution test split and the `seqval-bwr` panel, per model:
game-weighted log loss, AUC, Brier, calibration by decile, and log loss by round
bucket (0–5, 6–12, 13–20, 21+). Paired bootstrap intervals for GRU − MLP+traj,
GRU − linear+traj and MLP+traj − linear. The decision rule above is applied
mechanically in `report` and its verdict printed.

Artifacts: `work/sequence-value-20261008/` (rows, checkpoints, logs,
report.json, REPORT.md), a portable copy at
`docs/benchmarks/sequence-value-2026-10-08.json`, and a methodology.md section
in the existing hypothesis/goal/implementation/results/interpretation/decision
format, numbered after the last entry.

## Out of scope

Auxiliary heads, graph or hex encoders, any use inside a policy, Seafarers or
Cities & Knights, domestic trading, human data, GPU.
