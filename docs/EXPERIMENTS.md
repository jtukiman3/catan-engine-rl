# Experiments: one standard way to run and record bot comparisons

Status: design approved 2026-10-06 (user: "create a standardized framework for
experimenting and running the simulations"). Being built on branch
`experiment-framework`.

## Why

Roughly a hundred `scripts/experiment_*`, `benchmark_*` and `evaluate_*`
runners each invent their own conventions, so results do not compare:

- **One board.** The shipped `base` scenario has a single fixed terrain/number
  layout; seeds change only dice and decks. Every base benchmark that varied
  only seeds is a one-board result (the trader study's "seat 4 wins 8%" was this
  artifact). A seeded `randomize_board` exists only as copies inside
  `scripts/experiment_trader.py` and `scripts/experiment_jev_brief.py`.
- **Hidden rule defaults.** Native runners used `domestic_trade=False` and a
  3000-decision cap; `headless run` uses domestic trade on and 5000; one runner
  assumes 3 players when the count is missing.
- **Ad hoc protocols.** Each study writes its own `protocol.json` shape, seat
  rotation scheme, parity reference and interval method.

Recording itself is mostly solved: `game_stats` (docs/GAME_STATS.md) gives a
verified per-seat box score. This framework standardizes the *conditions* and the
*report*, and adds the records the box score lacks (placements, per-round
trajectories, trade detail, decision timing, board context).

## Shape

A thin layer over existing parts; nothing replaces `headless` or `game_stats`.

```
spec.json ──► experiments run ──► headless.play_game (per task) ──► games.jsonl.gz
                                     └─ game_stats.analyze (box score, verified, + new sections)
                         experiments report DIR ──► report.json + report.md
```

- `src/catan_engine/experiments.py`: spec loading/validation/resolution, task
  expansion, running (parallel, resumable), reporting, CLI
  (`python -m catan_engine.experiments run|report|verify`).
- Engine: seeded board generation becomes a real game option (below), so a
  random-board game is reproducible from its record.
- `headless.play_game`: optional per-decision timing; carries the board option.
- `game_stats`: new box-score sections (below), same verification rules.

Old archives stay readable through `game_stats` as today; old scripts are not
migrated.

## The experiment spec

A JSON file, checked into `experiments/specs/` when it is worth keeping. Every
rule is explicit in the *resolved* spec written to the output directory: no
field is silently defaulted downstream.

```json
{
  "name": "base3p-builder-vs-mcts",
  "question": "Does MCTS v2 beat Builder on varied 3-player base boards?",
  "primary_metric": "win_rate_excess",
  "rules": {"scenario": "base", "players": 3, "cities_knights": false,
            "target_vp": null, "domestic_trade": true, "turn_rule": "paired",
            "max_steps": 5000},
  "boards": {"mode": "random", "count": 100, "seed": 20261006},
  "dice_per_board": 1,
  "lineup": ["builder", "mcts", "weighted"],
  "seating": "all_rotations",
  "backend": "python",
  "workers": null,
  "record": {"replays": true, "decision_timing": true},
  "artifacts": ["path/to/weights.npz"]
}
```

- `rules`: exactly the `headless` game options. `target_vp: null` resolves to the
  scenario standard and the resolved value is written out.
- `boards.mode`:
  - `random` (the default for `base`): a seeded terrain + number shuffle per
    board, red tokens (6/8) never adjacent. Board *i* uses a board seed derived
    from `boards.seed` and *i*.
  - `scenario`: the scenario's shipped layout. Allowed, but the report header
    states "single fixed layout" so nobody mistakes it for a varied-board result.
  - Random boards for Seafarers scenarios are out of scope for now; asking for
    them is a validation error.
- `dice_per_board`: dice/deck seeds per board (default 1).
- `lineup`: one policy name per seat, in `headless.resolve_policy` syntax
  (`builder`, `module:factory`, ...). Its length must equal `rules.players`.
- `seating`: `all_rotations` (default; every cyclic rotation of the lineup on
  every board and dice seed: a paired design) or `fixed`.
- `artifacts`: extra files (weights, tables) whose sha256 goes into provenance.
- Validation rejects unknown keys, a lineup/player mismatch, unknown policies
  and unsupported board modes before any game runs.

**Provenance** written into the resolved spec: git commit and dirty flag, the
engine backend and its version, sha256 of every policy module source file
(`headless` `source_fingerprints` style) plus `artifacts`, Python version,
`PYTHONHASHSEED` (forced to `0`, as the Builder needs for exact replays), CPU
count, start/finish times and the full task count. `question` and
`primary_metric` are recorded before the first game so results cannot be
re-framed afterwards.

**Tasks** are `(board_index, dice_index, rotation)`. A task's result depends only
on its own seeds, never on worker count or order (external policies such as JEV
excepted). A deterministic `task_id` makes runs **resumable**: rerunning `run`
on an existing output directory with the same resolved spec skips finished tasks;
a different spec is refused.

## Output directory

```
work/experiments/<name>/          (default; --output overrides)
  spec.json          resolved spec + provenance
  games.jsonl.gz     one row per task: headless row + box score + new records
  replays/           replay records (when record.replays)
  report.json        machine-readable report
  report.md          the human-readable report
```

## Board as a game option

The board must be part of game construction, not a post-hoc mutation, so a
random-board game replays from its record and `game_stats` can verify it.

- `SeafarersGame`/`SeafarersEnv` gain a `board_seed: int | None = None` option
  (python backend; Rust too if the native engine can accept a layout, else
  `random` + `rust` is a validation error with a clear message).
- `None` leaves every existing game, fingerprint and frozen result unchanged.
- The algorithm follows the existing `randomize_board` (terrain shuffle, then
  number shuffle with non-touching red tokens, ports keep the scenario's own
  seeded placement), moved into the engine with a versioned salt.
- `board_seed` is included in `replay_record()`, the state fingerprint and the
  `game_stats` `GameRecord`, so replays reproduce and verify the board.
- Each game records a `board` block: layout hash, terrain/number per hex, ports,
  and **board pips per resource** (resource scarcity on that board).

## New records

All are computed by `game_stats` during its verified replay (so they also work
on any replayable archive), except decision timing, which can only be measured
live. They are new box-score sections; the web dialog's redaction whitelist
means none reach the browser.

1. **Placements** (`placements`, per setup pick in order): pick number (1..2n,
   snake order), seat, vertex, adjacent hexes (terrain, number, pips), port,
   whether it is the settlement that grants starting resources, and its **rank
   among all legal setup vertices by pips at that moment** (1 = best available)
   plus the best available pips. Per seat: total pips by resource after setup and
   resource diversity.
2. **Round snapshots** (`rounds`): one per seat per complete round, taken where
   `vp_after_round` is (just before the next round's first roll): true and public
   VP, hand by material, expected income per material (pips/36 × yield, robber
   ignored), pieces on board (settlements, cities, routes) and dev cards held.
3. **Trade detail** (`trading.detail`): a seat × seat count of completed player
   trades and cards each way by material; each trade's turn; whether the trader
   made a purchase later in the same turn (**trade→build**); whether the partner
   was the public-VP leader among the others at trade time (**traded with
   leader**). Bank trades get the same turn and trade→build fields.
4. **Action mix by phase** (`behavior.phase_mix`): action-type counts per seat in
   early / mid / late thirds of the game's rounds, normalized per own turn.
5. **Dice unusualness** (`dice.fairness`, game-level): chi-square of the game's
   dice-sum histogram against 2d6, its p-value, and the count of 7s vs expected.
6. **Decision timing** (`timing`, live only, from `headless.play_game`): per seat,
   decisions, total seconds, p50, p95 and max. Timing is excluded from every
   determinism comparison.

Truncated games keep their records and form their own stratum, as in
`game_stats`.

## The standard report

`experiments report DIR` rebuilds everything from `games.jsonl.gz`; the same
games always give the same report (timing is reported but never compared).

- **Header**: name, question, primary metric, resolved rules, board mode (with
  the single-layout warning when it applies), lineup, task counts, provenance
  summary.
- **Integrity**: completed / truncated / errored; box-score statuses (every
  completed game must be `ok`, and the report says loudly when one is not);
  unattributed cards and waterfall mismatches (must be 0).
- **Strength** per policy: games, wins, win rate, fair share (1/players), excess
  over fair share, Wilson interval, and a **board-clustered bootstrap** interval
  (resample boards, fixed seed, 10000 draws). Pairwise head-to-head differences
  when the lineup has several distinct policies.
- **Seat position**: win rate by seat, and by policy × seat.
- **Per board**: wins by policy per board and its board pips per resource, so a
  board that favours one seat or policy is visible.
- **Box score** per policy: the existing `game_stats.aggregate` tables.
- **Placements** per policy: mean pick rank by pick number, start pips, start
  diversity, port rate.
- **Trades** per policy: player trades per game, trade→build rate, traded-with-
  leader rate, partner matrix aggregated by policy pair; bank trades by rate.
- **Trajectories** per policy: mean VP, hand size and expected income per round.
- **Dice**: distribution of the per-game fairness p-values, luck by policy.
- **Timing** per policy: mean and p95 seconds per decision.

`report.md` is the readable form; `report.json` holds the same numbers plus
per-game rows for later analysis.

## Done for this milestone

- `experiments run` on the example spec (`experiments/specs/smoke-base3p.json`:
  3-player base, random boards, cheap policies) writes the directory above,
  every completed game `ok`.
- `experiments report` regenerates an identical `report.json` (timing aside).
- Rerunning `run` resumes; a changed spec is refused.
- Running with 1 worker and with several gives identical game rows (timing aside).
- Existing behaviour unchanged: `board_seed=None` games, fingerprints, and the
  full existing test suite pass.
- Not in this milestone: rerunning the 3-player base study (another session is
  running it), random Seafarers boards, plots, migrating old scripts.
