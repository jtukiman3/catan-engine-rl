# Experiments: one standard way to run and record bot comparisons

Status: design approved 2026-10-06 (user: "create a standardized framework for
experimenting and running the simulations"). Built on branch
`experiment-framework` (not yet merged): the engine's `board_seed`, headless
decision timing, the new box-score sections, `catan_engine.experiments`
(`run`/`report`/`verify`/`index`/`fingerprint`), policy version tracking
(docs/POLICIES.md) and `experiments/specs/smoke-base3p.json`. See "How to run"
and "Decisions made while building" at the end.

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
  scenario standard and the resolved value is written out. Optional
  `isolated_dice_rng: true` (python backend only) draws the dice and the C&K event
  die from their own stream (`seed ^ 0xD1CE5EED`, three draws per roll), so the
  k-th roll of a board's game is the same in every rotation and arm whatever the
  policies did (common random numbers); determinizations (`counterfactual.reseed`,
  `decision_bank.determinize_game`) reseed it, so search never sees future rolls.
  It is written to the resolved rules only when true, so other specs keep their
  identity; replays record it (`"isolated_dice_rng": true`).
- `boards.mode`:
  - `random` (the default for `base`): a seeded terrain + number shuffle per
    board, red tokens (6/8) never adjacent. Board *i* uses a board seed derived
    from `boards.seed` and *i*.
  - `scenario`: the scenario's shipped layout. Allowed, but the report header
    states "single fixed layout" so nobody mistakes it for a varied-board result.
  - `random` also works on every Seafarers map at every player count it
    supports (not `greater-catan`), via `randomize_seafarers_board`, algorithm
    `seafarers-island-groups-v1`: terrain and numbers shuffle within the map's
    region pools (New Shores: main island and outer islands apart; Four / Six
    Islands: all land as one pool; Through the Desert: each printed region
    apart, deserts fixed; Fog Islands / Oceania: each home island group apart,
    fog stays fog). Sea, harbors and pirate stay printed. See
    [SEAFARERS_MAPS.md](SEAFARERS_MAPS.md) for the pools. Seafarers
    maps still default to `scenario`, so a spec without `boards.mode` keeps the
    printed layout.
- `dice_per_board`: dice/deck seeds per board (default 1).
- `lineup`: one policy name per seat, in `headless.resolve_policy` syntax
  (`builder`, `module:factory`, ...). Its length must equal `rules.players`.
- `seating`: `all_rotations` (default; every cyclic rotation of the lineup on
  every board and dice seed: a paired design) or `fixed`. `cyclic_windows`
  (added for the setup x play factorial, 2026-12-03): `lineup` is a pool of
  N >= `rules.players` distinct policies, and rotation r (0..N-1) seats
  `pool[(r + k) % N]` in seat k, so every board and dice seed plays N games in
  which each pool policy sits in every seat exactly once (a cyclic Latin
  rectangle). Row `rotation` is r; policy seeds follow the seat as usual.
- `window_offsets` (optional, `cyclic_windows` only): `rules.players` distinct
  integers in [0, N) starting with 0; rotation r seats `pool[(r + o_k) % N]` in
  seat k instead of `pool[(r + k) % N]`. Every pool policy still sits in every
  seat once per board; the offsets choose which policies meet (e.g. `[0, 1, 3]`
  for 3 seats over a pool of 6 seats every pair together at least once). Left
  out of the resolved spec when absent, so existing identities are unchanged.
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

- `SeafarersGame`/`SeafarersEnv` gain a `board_seed: int | None = None` option.
  It works on both backends: the native engine takes its whole initial state,
  layout included, from the Python game, and random-board native games
  replay-verify (native fingerprint, then the Python cross-check).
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
- **Competitiveness** (how close the whole table played, not one policy's
  strength): per completed game with an `ok` box score, the population stdev
  of final true VP (`final_sd`), winner minus best rival (`win_margin`),
  `first_minus_last`, `close_finish` (margin <= 1), the VP stdev after rounds
  10/15/20 (`sd_r10`..`sd_r20`, only games with a `vp_after_round` snapshot
  for that round, so a game ending on the round's last turn is left out;
  `games` says how many), whether the winner was among the seats tied for the lead
  after rounds 10/15 (`leader_r10_wins`, `leader_r15_wins`) and `turns`. Run
  means with the same board-clustered bootstrap as Strength (same seed and
  draws); skipped rows are counted by reason.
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

## How to run

Everything runs from the repository root with `PYTHONPATH=src` (no install).
Policy names are `headless.resolve_policy` names: `random`, `weighted`,
`builder`, `jev` (paid, opt-in) or `module:factory`, for example
`catan_engine.trader:trader_factory`. How policy versions are identified and
named: [docs/POLICIES.md](POLICIES.md).

1. Write a spec (copy `experiments/specs/smoke-base3p.json`; the fields are in
   "The experiment spec" above). Commit it if the run should be **official**.
2. Run it, then read `report.md`:

```
PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/smoke-base3p.json
PYTHONPATH=src python -m catan_engine.experiments report work/experiments/smoke-base3p
PYTHONPATH=src python -m catan_engine.experiments verify work/experiments/smoke-base3p
PYTHONPATH=src python -m catan_engine.experiments index --policy builder --rules base3p
```

- `run SPEC [--output DIR] [--workers N] [--index FILE]` validates the spec
  (every problem is listed; nothing runs), resolves it, computes each policy's
  behaviour fingerprint (cached), plays the missing tasks, writes the report
  and appends a line to the run index (only when it played games). The default directory is
  `work/experiments/<name>/`. Rerunning resumes: finished tasks are skipped
  (`0 new games, N already finished`). A directory holding a different
  resolved spec is refused, naming what differs (`rules`, `lineup`, `code`,
  ...) and any policy whose `policy_hash` changed; use another `--output`.
  Exit code 1 when a game errored, a finished game has no `ok` box score, a
  ledger check is nonzero or no game was decided; 2 for a refused directory.
- `report DIR` rebuilds `report.json` and `report.md` from `spec.json` and
  `games.jsonl.gz` only.
- `verify DIR [--workers N]` checks every stored row against its task (the
  same checks as a resume, below), re-replays every stored replay in the
  Python engine and checks that the box score equals the stored one (exit 1
  on any mismatch; a missing or corrupt replay fails that game).
- Before resuming, `run` recomputes the stored spec's identity (an edited
  `spec.json` is refused) and checks every stored row against the task it
  claims to be: coordinates, game and board seeds, seating, policy hashes and
  the replay's game configuration. Rows that do not match are refused, never
  silently kept.
- `compare-spread DIR_A DIR_B [--json FILE]` prints a paired A - B table of
  the competitiveness metrics for two runs of the same tasks (for example the
  same boards and dice with a different lineup). Games pair by `task_id`; a
  pair whose game or board seed or `stats.game.board.layout_hash` differs is
  an error (exit 2). A pair counts for a metric only when both games have it;
  skipped pairs are counted by each side's reason. Differences are averaged
  per board, then over boards (each board weighs the same), with the
  board bootstrap. It reads both directories and writes nothing there.
- `index [--policy NAME] [--rules base3p] [--index FILE]` lists finished runs:
  status, rules, games, `name@policy_hash`, behaviour hash, win rate and
  excess over fair share with its interval. A name seen with several
  `policy_hash` values is marked `*`.
- `fingerprint POLICY [--rules base3p] [--output FILE]`,
  `fingerprint-diff A.json B.json` and `bank RULES`: behaviour fingerprints
  and position banks, see docs/POLICIES.md.
- `python -m catan_engine.game_stats DIR` also reads an experiment directory
  (`games.jsonl.gz` plus gzip replays).
- `$CATAN_EXPERIMENTS_DIR` moves the default output root, the fingerprint
  cache (`.fingerprints/`) and the index (`index.jsonl`);
  `$CATAN_EXPERIMENTS_INDEX` (or `--index`) moves only the index.
- Python API: `experiments.validate(spec)`, `resolve(spec)`, `expand(resolved)`,
  `run(spec, output, workers=...)`, `build_report(dir)`, `write_report(dir)`,
  `verify(dir)`, `read_index()`, `game_spread(row)`, `compare_spread(a, b)`; `comparable(value)` strips timing fields for
  comparisons.

**Official vs exploratory.** A run is official only with a clean tree under
`src/` and a committed, unchanged spec file whose content is the spec that
ran; otherwise it is exploratory. A directory is official only if every
invocation that wrote rows to it was: each row names its `invocation`, so an
interrupted dirty invocation still counts and no-op reruns do not. Both
run; the status is in the report header, `spec.json` (per run) and the index.

The smoke spec (12 random boards x 3 rotations of `builder`, `weighted`,
`random`) runs in about 15 s of games on 8 cores, plus a few seconds the first
time for the behaviour fingerprints. The Builder wins every game against the
two random baselines, so its numbers check the plumbing, not a research
question.

Spec rules beyond the design above: `name` (also the directory name, letters,
digits, `.`, `_`, `-`), `question`, `primary_metric` (`win_rate_excess`,
`win_rate` or `mean_vp`), `rules.scenario`, `rules.players`, `boards.count`,
`boards.seed` and `lineup` are required; everything else has the default shown
in the resolved `spec.json`. `boards.mode` defaults to `random` for `base` and
`scenario` otherwise. Relative `artifacts` paths are relative to the repository
root. `workers` (spec or `--workers`) is not part of the experiment's identity.

### Compression analysis (optional)

`python -m catan_engine.compression analyze DIR [--out OUT] [--max-games N]` reads
any run directory with replays and writes `COMPRESSION.md` + `compression.json`:
which state fields and field groups predict the winner, per game stage, with a
bootstrap stability score for every claim (`compare DIR_A DIR_B` shows which
fields shift between two runs). A spec can ask for it after the report with
`"analysis": {"compression": {}}` (options `max_games`, `rows_per_game`,
`boots`, `sets`, `seed`; `true` means defaults). The block is validated but is
not part of the experiment identity or any policy hash, and the package is
imported only when the block is present. Design:
docs/superpowers/specs/2026-12-01-compression-module-design.md.

### Measurement: adjusted estimates, power and map axes (optional)

`python -m catan_engine.measure estimate DIR --treatment-point P` reports each
policy's win-rate excess naive and adjusted by a cross-fitted control variate,
both with board-bootstrap CIs, plus the variance-reduction factor and the
equivalent number of naive games (`--metric win vp` adds mean final VP;
`--versus Q` the paired A - B on the same games; `--paired DIR_B --policy-b Q`
a board-paired comparison with a second run on the same boards; `--effect 0.02`
a power table). The treatment point says where the arms first differ: `board`
(map), `setup`, `play` (identical setup) or `turn:N` (identical before round N).
Only covariates measured before it are used (seat; board features from `setup`;
the post-setup state from `play`; the round-N state from `turn:N`); asking for a
later one is refused with the reason. A balance check (should be 0) flags a
point declared too late. Raw dice production is refused (it depends on where a
policy built), but the zero-mean martingale families are legal at every point and
must be listed explicitly: `--covariates seat,board,luck` (the `catan_engine.luck`
terms, total and per round window) or `state_luck` / `state_luck:ridge` (the same
windows weighted by a compressed-state win-probability slope taken at each
window's start: state-compressed AIVAT). They are fitted with no intercept and
replayed once per run (cached as `luck-<run>-<key>.json.gz` next to the
extraction cache). In a fully rotated run seat and board covariates change
nothing (rotation already balances them); state covariates help only after the
treatment point, and luck at any point. `catan_engine.measure.mlmc` gives the
early-truncation (multi-level) estimator. Measured gains:
docs/benchmarks/compressed-sample-reduction-2026-12-04.md. `power DIR --treatment-point P --effect 0.02`
gives games needed naive vs adjusted; `maps DIR [DIR ...]` names board axes
(PCA of board features) and how a policy's excess and the first seat's
advantage vary along them, with stability flags. A spec can ask for it after the
report with `"analysis": {"measure": {"treatment_point": "play"}}` (options
`policy`, `covariates`, `metrics`, `effects`, `draws`, `seed`, `by_point`);
like `compression` it is validated (leakage included) but is not part of the
identity or any policy hash, and writes `MEASURE.md` + `measure.json`. Design:
docs/superpowers/specs/2026-12-03-measurement-module-design.md.

### Output details

- `spec.json`: the resolved spec plus `identity` (sha256 over everything except
  provenance) and `provenance`: git commit, `dirty` and `dirty_src` (the dirty
  paths under `src/`; dirty runs are allowed and marked), Python, platform, CPU
  count, the spec as given and one entry per `run` invocation (start, finish,
  workers, tasks run and skipped, git state, `status` official or exploratory
  and why). It is written before the first game, so the
  question and primary metric are fixed first.
- `behavior`: per lineup policy its `behavior_hash` and bank id
  (docs/POLICIES.md), computed once per directory and cached per
  (policy_hash, bank). Derived data, so not part of the identity.
- `code.policies`: per lineup policy a `policy_hash` (12 hex) and its inputs.
  A clean interpreter (`python -c`, not a multiprocessing child, which would
  re-import the caller's `__main__`) plays a short game with the policy in
  every seat: setup and up to 40 main-game decisions (200 in all), so code it
  imports lazily, such as the native simulator `expansion_mcts` uses after
  setup, loads too. External policies such as `jev` are only imported, since a
  decision would be a paid request. It then hashes the file of every module
  loaded after interpreter startup outside the standard library and installed
  packages: the engine, the policy and native extension modules, except the
  orchestration modules (`experiments.py`, `fingerprints.py`). Installed
  packages (site-packages: numpy, torch, ...) count by distribution name and
  version (`distributions`), which is stable across machines with the same
  versions. An audit hook records every other file the probe opened only for
  reading (a mode string without `w`/`a`/`x`/`+`, or `os.open` flags with
  `O_RDONLY`), outside the interpreter, its packages and volatile places
  (`/proc`, `/sys`, `/dev`, `/run`, `/var/run`, temp dirs): their sha256s are
  hashed in as `files_read`, keyed repo-relative (else `~/...`) so the same
  checkout elsewhere gets the same hash; `files_read_paths` lists the physical
  paths for information only. Every `CATAN_*` environment variable (except
  `CATAN_EXPERIMENTS_DIR` and `CATAN_EXPERIMENTS_INDEX`) is hashed in as
  `environment`, path values in the same portable form, so
  `CATAN_OPENING_MODEL=...` selects a different version. A checkpoint kept in
  a temp dir is not tracked: keep checkpoints in the repository's `work/` or
  pass them as `artifacts`. A cached probe is reused within one process only
  while every hashed file, distribution version and the `CATAN_*` environment
  are unchanged. The hash also covers the factory config
  (always `{}` today: specs take no policy arguments), the `artifacts` hashes
  and the whole `src/catan_engine/models/` directory. Every game row carries
  `policy_hashes` (one per seat) and report.md labels policies `name@hash`.
- `code.source_fingerprints` (engine, `headless.py`, `game_stats.py`) and
  `code.engine` (backend; for `rust` the native module's sha256). Because the
  code that plays and analyzes games is part of the identity, changing it
  refuses a resume: finish the run first, or start a new directory.
  `experiments.py` is not hashed (report-only edits must not block a resume);
  its `ROW_SCHEMA` constant is in the identity instead and must be bumped when
  `run_task` changes what a row means.
- `games.jsonl.gz`: one row per task in canonical task order: the headless row
  (`seed`, `rotation`, `seats`, `outcome`, `winner`, scores, `actions`, `stats`
  = the verified box score, `timing`) plus `task_id`, `board_index`,
  `dice_index`, `board_seed`, `policy_hashes` and `replay_file`. Rows are
  appended to `games.partial.jsonl` as games finish and merged at the end (or
  at the start of a resumed run); a line cut short by a stop is ignored and its
  game replayed.
- `replays/<task_id>.json.gz`: the replay records.
- Live timing (`seconds`, `stats_seconds`, `timing`) is the only part of a row
  that changes between runs; `experiments.comparable()` drops it.

### Reproducibility

- Seeds: board *i* gets `sha256("{boards.seed}|board|{i}")` and dice seed *j*
  of board *i* `sha256("{boards.seed}|dice|{i}|{j}")`, 48 bits each. A seed
  depends on its own label only, so adding boards or dice seeds keeps every
  existing task and seed. Two tasks drawing one seed (astronomically unlikely)
  is a spec error, never a silent re-draw.
- Random-board replay records name their board algorithm (`board_algorithm`);
  replaying one under another algorithm is refused with a clear error instead
  of failing verification. Policy seeds follow headless
  (`seed * 1009 + seat`).
- Every game runs in a spawned worker process with `PYTHONHASHSEED=0`, also
  with one worker, so the Builder replays exactly whatever the calling
  process's hash seed is. Rows are identical for 1 and N workers (tested).
- The report is a pure function of `spec.json` and the rows: `report` twice
  gives the same `report.json`; 1-worker and N-worker directories give the
  same report except provenance and timing (tested).

### Decisions made while building

- Random boards work on the Rust backend too (see above), so `random` + `rust`
  is not a validation error.
- `builder` is now a `headless` policy name (lazy import of
  `catan_engine.builder.builder_factory`), as the spec's example lineup assumed.
- `board_seed` is a game attribute only when set (a class default of `None`
  otherwise), so `vars(game)`, fingerprints and replay records of every other
  game are byte-identical; the tests pin fingerprints captured before the change.
- The board shuffle is land only: since 5d12cd3 Base has a one-hex sea ring,
  which stays put. Printed hexes keep their pre-ring IDs, order and vertices,
  so the land-only shuffle on the ringed board produces exactly the layouts v1
  produced before the ring (checked for 3-6 players x 300 board seeds,
  including the robber), and the salt stays `terrain-and-numbers-v1`.
  `layout_hash` is over land hexes only, like the scripts' `board_fingerprint`.
- The board algorithm and salt are exactly the research `randomize_board`
  (`terrain-and-numbers-v1`); for 3-4 players a board seed gives the same
  layout as `scripts/experiment_trader.py` (tested). With two deserts (5-6
  players) the robber starts on the first desert, as the scenario does.
- Ports keep the scenario's own seeded placement, as designed, so they follow
  the *game* seed: with `dice_per_board` > 1 one board index has the same
  terrain and numbers but different ports per dice seed. The per-board report
  shows the layout hash (terrain and numbers) and each box score's `board.ports`
  has the ports.
- Placement rank is a competition rank: 1 + the number of legal setup vertices
  with strictly more pips (ties share a rank). "Traded with leader" means the
  partner was strictly ahead of the trader's other opponents in public VP;
  sharing the lead is reported separately ("tied leader"), because early in a
  game everyone ties.
- Report timing per policy: pooled mean seconds per decision, and the median
  over seat-games of each game's own p95 (rows keep per-seat p50/p95/max, not
  every decision).
- Trajectories use completed games, and a game that has finished keeps its
  final state (`final_state` in the box score) in every later round, so the
  means are not conditioned on survival (fast wins would otherwise drop out
  of later rounds). Each point shows `running`, the games still in play. A
  policy with box scores recorded before `final_state` existed gets no
  trajectory (`trajectories_unavailable` says why) rather than a biased one.
- Strength and seat position use decided (completed) games only. Truncated
  games are censored: counted, warned about, and kept in the box score's own
  stratum, never scored as losses. A run with no decided game exits 1.
  Placements, trades and dice also summarize completed games only;
  `report.json` `truncated` holds the truncated games' count and the same
  three summaries (when there are any), and report.md shows them separately.
- Wilson intervals treat seat-games as independent; they are omitted for a
  policy that fills several seats of one game. The board-clustered bootstrap
  resamples board indices (all dice seeds and rotations of a board together)
  and is omitted with fewer than two boards.
- Dice fairness tests random rolls only; Alchemist and injected rolls are
  choices and are counted separately (`chosen_rolls_excluded`).
- Spec validation checks each scenario's own player counts (Oceania: 3-4).

### Known limitations

- Tasks of one board share a dice seed across rotations (the paired design),
  so per-game dice p-values and luck are correlated within a board.
- The policy probe plays one short game (setup plus 40 main-game decisions). A
  module or file first used later than that (say, only in the endgame) is
  missed by the policy hash; the engine files in `code.source_fingerprints`
  are always covered.
- `verify` needs `record.replays` (the default); without replays it reports
  every game as skipped.

## Luck and counterfactual dice

Added 2026-11-30 (branch `luck-eval`; results in
[benchmarks/luck-eval-2026-11-30.md](benchmarks/luck-eval-2026-11-30.md)). Two report tools that use the fact
that a simulated game can be replayed: one measures each seat's dice luck in a finished game and subtracts it
from the comparison, the other re-plays games from mid-game snapshots with fresh dice. Neither changes how games
are played.

### Per-seat luck (`catan_engine.luck`)

Every chance event adds, per seat, `f(S, outcome) - E[f(S, ·)]`, where `S` is the full state just before the
event and the expectation is over the event's true law given `S`. Summed over a game this is a martingale, so
its expectation is **exactly zero whatever the policies do**: where a policy built, whom it robbed and when it
bought are all part of `S`. "Income versus the board average" is *not* such a term (it depends on where the
policy built) and is not used. `f` need not match the engine (bank shortages, a barbarian attack before
production): the same `f` gives the outcome and its expectation, so the term stays zero-mean. Fidelity only
affects how much noise the term removes.

| term | event | unit |
|---|---|---|
| `prod` | dice total: cards the seat's buildings produce (cities 2, gold, C&K commodities, aqueduct +1), robber hex excluded | cards |
| `block` | dice total: minus the cards the robber hex withholds | cards |
| `seven_discard` | a 7: minus half the hand when over the limit (C&K walls included) | cards |
| `seven_rob` | a 7 with a live robber: +1 roller, -1 shared by the others holding cards | cards |
| `steal` | stolen card: its value minus the victim's mean card value (thief +, victim -), fixed values in `STEAL_VALUE` | value |
| `dev_vp`, `dev_knight` | development draw: drew a VP / Knight minus the share left in the deck | VP, cards |
| `progress_draw` | C&K event die + red die: progress cards drawn minus their chance (Alchemist: only the event die is random) | cards |
| `progress_vp` | progress draw: Constitution/Printer minus their share of the still-shuffled block (returned cards sit at the bottom in known order) | VP |
| `fog_cards`, `fog_pips` | fog reveal: immediate card and number pips minus their expectation over the unrevealed bag | cards, pips |
| `barbarian` | event die when the next ship attacks: (ship - 1/2) x the attack's VP effect on the seat now | VP |

Only rolls the engine draws are charged; chosen dice (Alchemist) charge only the event die. `luck.replay_luck`
computes the terms by re-executing a stored replay with instance-level hooks (like `game_stats`) and checks the
final fingerprint; each game also stores card-unit and VP-unit luck per round (`rounds`, `rounds_vp`).

**Adjusted strength.** For each decided seat-game, features are every term for the seat and the mean of its
opponents. `beta` comes from OLS of the outcome (win, or final VP) on the features plus intercept, seat dummies
and the arm dummy (nuisance, not subtracted), fitted on the *other* board folds (5 folds by board hash:
cross-fitting). The adjusted outcome is `Y - beta · X`; since `E[X] = 0` for every policy and `beta` is
independent of the fold's games, the adjusted arm - control difference is unbiased. CIs use the board-clustered
bootstrap (clusters `run|board`, 10000 draws, seed 20261006, the same draws for raw and adjusted). Reported:
raw and adjusted differences, `ess_multiplier` = (raw SE / adjusted SE)², the adjusted-minus-raw gap with its
own CI, R² of the luck fit, corr(net card luck, win) and exchange rates (VP and win probability per card of net
luck, by regression).

```
PYTHONPATH=src python -m catan_engine.experiments luck DIR [DIR ...] --arm NAME --control NAME \
    --cache-dir work/luck --json out.json [--workers 4]
# A-vs-A inside one run: --arm-positions 0 --control-positions 1 (lineup indices)
```

Pooled directories must share a lineup and have distinct directory names (the name labels the bootstrap
clusters and the cache). Policy names may be the full lineup entry or the factory name. Per-game luck is cached
per directory (`<dir name>.luck.jsonl.gz`, owned by one source directory through `<cache>.source`; another
directory with the same name is refused) and resumes. The replay runs in *this* checkout's engine; for a run
made on another branch use a code tree of that commit. A replay that does not reproduce its stored fingerprint
describes another game than the stored winner and VP, so the command refuses to fit if any cached game is
unverified. With one board the bootstrap interval has zero width and the CI-width ratio is reported as n/a.

### Counterfactual dice (`catan_engine.counterfactual`)

For each sampled task (the first `--boards` boards, all rotations) the game is played live again with the same
seeds and policies (checked against the stored replay fingerprint). At each snapshot round (0 = the first roll
after setup; r = before the first roll after r complete rounds) the env and the policies are pickled. Each of
`k` continuations restores it, re-seeds only what is still random, and plays to the end:

- engine RNG (dice, event die, stolen cards): fresh seed;
- development deck: reshuffled;
- C&K progress decks: only the still-shuffled original block;
- unrevealed fog: terrains re-dealt over hidden hexes, numbers over the hidden numbered ones (the generator's
  law); a Greater Catan number supply is reshuffled.

Policies keep their state and RNG. With the check on, a continuation that keeps the original RNG and decks must
end with the live game's exact fingerprint (`exact_replay`). If the live re-play does not reproduce the stored
fingerprint, the snapshots belong to another game: the task is written as an error (`"diverged": true`, retried
on resume) before any continuation is played. Time-capped policies (`seafarers_search_capped`) are not
reproducible from seeds (12 of 32 sampled games diverged in `luck-eval`); `--allow-divergence` keeps such
games as fresh games of the same policies (`live.reproduced` false). `summarize` leaves unreproduced games out
unless `include_unreproduced=True`, and never joins them to stored luck. An output file resumes only with the
same source directory, spec identity, rounds, `k` and divergence setting (stored in `<output>.config.json`; an
output without it is refused). Pooled result files must have distinct names.

```
PYTHONPATH=src python -m catan_engine.experiments counterfactual DIR --output cf.jsonl \
    --boards 25 --k 16 --rounds 0,5,10,15 [--workers 4]
```

`counterfactual.summarize(read_results([...]), arm=..., control=..., luck_by_task=...)` reports:

- **(a) Rao-Blackwellised strength**: the mean of `P(win | snapshot)` (continuations only, so independent of
  the real result) instead of the 0/1 win, arm - control with the board bootstrap and the ESS multiplier
  against the raw wins *of the same games*. Same estimand: `E[P(win | snapshot)] = E[win]`. It is not free:
  each continuation costs most of a game, so compare the multiplier with `k` before using it for precision.
- **(b) Decomposition**: `Var(W) = Var(V_t) + E[V_t (1 - V_t)]` with `V_t = P(win | round t)` (a game that
  already ended has `V_t = W`); `share_decided` is the Monte Carlo-corrected `Var(V_t) / Var(W)`, the part of
  the outcome already fixed by the state at round t, and `share_open` the part still decided by later dice
  (and play under them). Mean `V_t` of eventual winners says how much of a typical win was locked in. Per
  interval, the change in `V` is regressed on that interval's measured luck (`luck_r2`). Both ends carry
  continuation noise `V(1 - V)/(k - 1)`, which inflates `Var(dV)` (by roughly 5 points of `Var(W)` per end at
  `k = 16`); `share_of_outcome_var_corrected` and `luck_r2_corrected` subtract it (the noise is independent of
  the realised luck, so only the denominator changes).
- **(c) Per board**: `P(an arm seat wins) - P(a control seat wins)` over fresh dice after setup, averaged over
  the board's rotations, with its spread across boards corrected for Monte Carlo noise.

Cost: from round 0 each continuation is a whole game; budget `k` x (1 + later snapshots' remaining share) games
per sampled task.

## Overfitting audit

Added 2026-12-01 (branch `overfit-audit`, `catan_engine.overfit`). Three ways a bot gain can be overfitted
here: the same boards are used to pick a variant and to confirm it (`boards.seed` 20261063 and 20261064
each back ten tuning/confirmation specs), almost every comparison is against one opponent (the room
Builder), and the best of several variants is promoted (winner's curse). The tools below measure that; they
play no games themselves.

**Board ledger.** Seeds are `sha256(boards.seed | label)`, so two specs share boards only through the same
`boards.seed`. A board key is `<map>|board:<board seed>` for random boards and `<map>|game:<game seed>` for a
fixed `scenario` layout (there the game seed is what repeats: dice, decks, fog, ports). Keys ignore player
count and C&K (3 and 4 players share the base layout), so the ledger errs towards reporting overlap.
Sources: `experiments/specs/**/*.json`, the stored `spec.json` of every run in the run index (with policy
hashes), and the holdout ledger. Scripts that pick their own seeds (CMA-ES sweeps) are not visible.

```
PYTHONPATH=src python -m catan_engine.experiments ledger [--reused] [--policy NAME] [--json FILE]
PYTHONPATH=src python -m catan_engine.experiments ledger --check SPEC [--arm NAME ...] [--no-hash]
```

`--check` reports, per arm (default: the spec's `candidate`, else every lineup policy), how many of the
spec's boards were already used by another spec or run involving that policy, matched by name (or the same
`module:factory` suffix) or by `policy_hash` (probed unless `--no-hash`). Exit 1 when any overlap.

**Reserved holdout boards.** Specs take two optional keys (only present keys enter the resolved spec, so
older specs keep their identity): `purpose` (`exploration`, `pilot`, `tuning`, `dev`, `official` or
`holdout`) and `candidate` (a lineup entry). `boards.seed` in [9000000000000, 10000000000000) is reserved:
validation refuses it unless `purpose` is `holdout`, and a holdout spec must use it and name its candidate.
Before a holdout spec plays, `run` refuses it if any of its boards were already used with the candidate
(ledger rules above; the spec's own file and runs, same `name`, are a resume and skipped). Its first
invocation that plays games appends a line to `experiments/holdout-ledger.jsonl` (commit it): name,
identity, boards, candidate and its `policy_hash`. A later run of a *changed* candidate on those boards is
refused, so a holdout cannot be peeked at, tweaked against and re-tested.

**Audit spec templates.** `experiments audit-specs DEV_SPEC --candidate NAME [--baseline NAME] [--boards N]
[--opponent NAME ...] [--players N ...] [--map NAME ...] [--out-dir DIR]` writes holdout specs (default
`experiments/specs/audit/<dev name>/`), each on its own fresh reserved seed (the next unused one), plus a
`generalization.json` skeleton pointing at their default run directories. Variants: the same setting
(`holdout_boards`); candidate + baseline at a table filled with another opponent (default the expansion
MCTS `SearchPolicy` and an older Builder: classic `builder` for base, `ExpansionBuilder` for C&K,
`seafarers_marginal` for Seafarers; skipped when it is the baseline); the other player count (3 <-> 4); for
Seafarers every other map (random boards where the map has them). Specs failing validation are skipped and
listed. Nothing runs.

**Generalization report.** `experiments generalization CONFIG [--output DIR] [--no-luck] [--workers N]`
(default output `work/experiments/generalization/<name>/`, `generalization.md` + `.json`):

```json
{"name": "port-route-tuned-audit", "candidate": "catan_engine.builder_params:port_route_tuned",
 "control": "catan_engine.builder_params:tuned_fixed", "luck": true, "cache_dir": "work/luck",
 "rule": {"metric": "win_raw", "holdout_ci_lower_above": 0.0, "overfit_at_or_below": 0.0},
 "cells": [{"name": "dev", "axis": "dev", "runs": ["work/experiments/port-route-tuned-4p"]},
           {"name": "holdout", "axis": "holdout_boards", "runs": ["work/experiments/...-audit-holdout"]},
           {"name": "mcts", "axis": "opponent:SearchPolicy", "runs": ["..."]},
           {"name": "3p", "axis": "players:3", "runs": ["..."], "arm_positions": [0], "control_positions": [1]}]}
```

- Axes: `dev` (where the candidate was developed/selected) and `holdout_boards`, exactly one each, plus any
  `opponent:<name>`, `players:<n>`, `map:<name>`, `other:<label>`. A cell pools its runs; arm and control
  default to the top-level `candidate`/`control` (names as `experiments luck` takes them, or lineup
  positions). Arm and control may sit in different runs on the same boards: records cluster by board key,
  not by run, so such runs pair.
- Per cell: raw win-rate difference (arm - control per seat-game) with the board-clustered bootstrap (10000
  draws, seed 20261006 + cell index, so cells are independent), the luck-adjusted difference (`luck.py`;
  luck on needs replays that reproduce in this code tree, else use `--no-luck`), final-VP difference,
  games, boards, and boards shared with the dev cell.
- Summary: cells where the gain holds (CI lower > 0), null, significantly negative (CI upper < 0); the
  worst cell; **holdout shrinkage** = holdout effect / dev effect with a percentile CI from the two cells'
  bootstrap draws (n/a when the dev effect is not positive; no CI when more than 2.5% of dev draws are <= 0;
  a warning when the holdout shares boards with dev).
- **Verdict**, printed with its rule in the header (configurable through `rule`, default metric `win_raw`):
  OVERFIT if the holdout point estimate <= 0; else GENERALIZES if the holdout CI lower bound > 0 and no cell
  is significantly negative; else FRAGILE. The rule does not look at power: a holdout too small to detect
  the dev effect gives OVERFIT or FRAGILE by noise, so size it first (at least as many boards as dev).

Smoke check (`experiments/specs/overfit-smoke-{dev,holdout}.json`, 5 boards each, base 4p, `tuned_fixed`
vs Builder): each runs in ~15 s at 2 workers and the report builds end to end (plumbing only: with 5 boards
the CIs are about ±30pp). The holdout spec consumed reserved seed 9000000000000 for `tuned_fixed@66ff7dbe6ef2`.

## Win/loss dynamics (`DYNAMICS.md`)

`catan_engine.dynamics` adds a standardized post-simulation analysis over the verified box scores and
round snapshots already stored in `games.jsonl.gz` (no extra game replays needed, works even with
`record.replays: false`). Enable it automatically in any spec via `"analysis": {"dynamics": true}` (or
`{"dynamics": {"candidate": "...", "reference": "...", "draws": 5000}}`) to write `DYNAMICS.md` and
`dynamics.json` alongside `report.md`, or run it standalone on one or more finished directories (pooling
boards across maps as independent clusters, or pairing two runs on identical boards via `--paired`):

```
PYTHONPATH=src python -m catan_engine.experiments dynamics DIR [DIR ...] [--candidate P] [--reference Q] [--paired DIR_B] [--out OUT]
PYTHONPATH=src python -m catan_engine.dynamics DIR [DIR ...] [--candidate P] [--reference Q] [--paired DIR_B] [--out OUT]
```

The report covers four standardized pillars: (1) **Capitalization & closing power** (win margins with
board-clustered 95% CIs, `+1` close vs `+2..3` solid vs `+4+` blowout wins, closing tempo, checkpoint
lead conversion and blown leads); (2) **Comeback mechanics** (conditional win rates when behind at live
round checkpoints, ever-trailed `>=2/3/4 VP` comeback rates, mutually exclusive win trajectories, and
`Comeback Wins` vs `Failed Comebacks` mechanistic comparison including `income_gap_at_peak_deficit`);
(3) **Strategy taxonomy** (VP source breakdown, primary win archetypes, and loss failure-mode diagnostics);
and (4) **Outcome percentile tiers, seat/pick-order curve, and optional `--paired` same-seat comparison**.
