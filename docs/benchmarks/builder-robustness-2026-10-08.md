# Builder tuned-weight robustness confirmation — 8 October 2026

Status: **completed 9 October 2026**. Registered 8 October 2026 before the
first game (commit `32d3e3e`); results below. Branch `experiments-20261008`
(`builder-tuning` merged with `main`). Follows the Builder tuning study
[builder-tuning-2026-10-06.md](builder-tuning-2026-10-06.md), whose
recommendation asked for a confirmation run before promoting the tuned fixed
weights. Numbers: [builder-robustness-2026-10-08.json](builder-robustness-2026-10-08.json)
(`scripts/report_builder_robustness.py`).

## Question

Does the CMA-ES tuned fixed Builder (`catan_engine.builder_params:tuned_fixed`,
weights `src/catan_engine/builder_weights/tuned-fixed-20261006.json`) keep its
advantage over the default Builder (`builder`)

- (a) at larger scale against MCTS v2 rivals (`catan_engine.expansion_mcts:SearchPolicy`),
- (b) at 5 and 6 players (untested so far; the base scenario has no 2p),
- (c) when the opponents also carry the tuned weights (crowding / transitivity),
- (d) against Catanatron AlphaBeta at a scale that can decide the sign?

The decision at stake: whether `tuned_fixed` becomes the playable `builder`
default. Null or negative results are acceptable outcomes.

## Hypotheses

- H1 (a): the tuned minus default difference vs MCTS v2 is positive with an
  interval excluding 0 at both 4p and 3p (previous: +10.0 [+5.4, +14.6] on 125
  boards and +8.9 [+3.6, +14.0] on 150 boards).
- H2 (b): the tuned focal wins more than its fair share (1/5, 1/6) against
  default Builders at 5p and 6p.
- H3 (c): the advantage is not an artefact of a lone deviant: a lone default
  among three tuned players wins less than 1/4, and a tuned pair against a
  default pair wins more than 1/2.
- H4 (d): tuned minus default vs AlphaBeta 3p is positive (previous +4.2
  [-3.8, +11.7] on 80 boards); at 200 boards the interval half-width should be
  about 4.5pp, enough to decide the sign if the true gain is near +4pp or more.

## Panels

All framework panels: `base`, 10 VP, domestic trade on (the Builder neither
proposes nor accepts), `paired` turn rule, 5000-step cap, seeded random
boards, `all_rotations` (every cyclic rotation of the lineup on every board,
so each board contributes one game per seat), Python backend, replays and
decision timing recorded, `workers: 3` (the machine is shared). Specs in
`experiments/specs/builder-robustness-*.json`, committed before the first
game; runs are official only if `src/` was clean. Board seeds are fresh:
20261091-20261095 have not been used by any earlier study (prior studies used
20261006, 20261063, 20261064 and the CMA bases 71000000-74000000).

| # | Spec (`builder-robustness-`) | Players | Lineup (focal first) | Boards | Games | boards.seed |
|---|---|---|---|---|---|---|
| 1 | `4p-fixed-vs-mcts` | 4 | tuned_fixed + 3 MCTS v2 | 250 | 1000 | 20261091 |
| 1 | `4p-default-vs-mcts` (paired control) | 4 | builder + 3 MCTS v2 | 250 | 1000 | 20261091 |
| 2 | `3p-fixed-vs-mcts` | 3 | tuned_fixed + 2 MCTS v2 | 200 | 600 | 20261092 |
| 2 | `3p-default-vs-mcts` (paired control) | 3 | builder + 2 MCTS v2 | 200 | 600 | 20261092 |
| 3 | `5p-fixed-vs-builder` | 5 | tuned_fixed + 4 builder | 100 | 500 | 20261093 |
| 3 | `5p-default-vs-builder` (identity reference) | 5 | default_params + 4 builder | 100 | 500 | 20261093 |
| 3 | `6p-fixed-vs-builder` | 6 | tuned_fixed + 5 builder | 100 | 600 | 20261094 |
| 3 | `6p-default-vs-builder` (identity reference) | 6 | default_params + 5 builder | 100 | 600 | 20261094 |
| 4(i) | `4p-default-vs-fixed` (mirror) | 4 | builder + 3 tuned_fixed | 150 | 600 | 20261095 |
| 4(ii) | `4p-pair` | 4 | tuned_fixed, tuned_fixed, builder, builder | 150 | 600 | 20261095 |
| 5 | external AlphaBeta 3p (`scripts/builder_robustness_external.py`) | 3 | focal + 2 Catanatron AlphaBeta | 200 x 3 seats | 600 per focal (tuned, default) | Catanatron board `Random(773000000 + i)` |

`catan_engine.builder_params:default_params` is `ParamBuildPolicy` with the
default weights: bit-identical in behaviour to `builder` (same behaviour
hashes in the tuning study). Its win rate in the focal seat shows what an
identical policy gets on these boards (exactly 1/n over all rotations, by
symmetry, up to the policy-seed difference `seed*1009+seat` which is the same
for both) and gives the seat-position baseline and the behaviour baseline
for the mediators; it is cheap (Builder-only games).

Panel 5 runs outside the framework in the pinned Catanatron engine (2026-10-05
adapter: `scripts/benchmark_external_catan.py`, `scripts/benchmark_player_counts.py`,
`scripts/builder_tuning_external.py` `batch`, isolated venv
`work/external-benchmark-20261005/venv`, `PYTHONHASHSEED=0`), its own rules
(Catanatron 10 VP, no domestic trade, 500 turns / 5000 decisions cap, every
game replay-verified with `--verify`). Fresh board seeds 773000000 + i
(the tuning study used 770000000-772000000 + i). Both focals (default =
stock adapter Builder; tuned = `tuned-fixed-20261006.json` loaded onto the
frozen package) play every seat of every board. Scale: target 200 boards x 3
seats x 2 focals = 1200 games **if a 10-board pilot (60 games) projects the
full panel at about an hour or less**; otherwise as many boards as fit in
about an hour, the count stated here before the main batch starts. The pilot
boards are the first 10 of the same seed range and are kept (resume), not
discarded. If the pinned adapter cannot run, the panel is skipped and said so.

Run order: 1, 2, 4, 3, then 5 (last). No pilot for panels 1-4 (costs known
from the tuning study: 500 4p MCTS games took about 218 s at 8 workers).

## Statistics (registered)

- **Unit**: a board. A policy's board win rate is its wins over its seat-games
  on that board (all rotations of the board together; in panel 4(ii) the
  tuned pair's two seats pool into one rate per board).
- **Primary metric per panel**: win-rate excess over fair share 1/players,
  95% interval from a board-clustered bootstrap (resample boards with
  replacement, 10000 draws, `numpy.random.default_rng(20261008)`).
- **Paired comparison** (panels 1, 2, 3, 5): tuned and default arms use the
  same `boards.seed` and count, so board *i* is the same terrain and numbers
  (and the same dice seed) in both arms. The statistic is the mean over boards
  of (tuned board rate - default board rate), with the same board-clustered
  bootstrap (both arms' rates of a board resampled together), 10000 draws,
  seed 20261008. In panel 5 the default arm is the stock Builder on the same
  Catanatron seeds and seats.
- **Panel 4 orientation**: every panel statistic is reported as a *tuned
  advantage* so that "significantly negative" means the same thing
  everywhere: 4(i) tuned advantage = 1/4 - default win rate (how much a lone
  default loses against three tuned); 4(ii) tuned advantage = tuned pair's
  combined win rate - 1/2. Panel 3 tuned advantage = tuned win rate - 1/n
  (primary) and tuned minus the identity reference on the same boards
  (secondary; both are reported).
- **Exclusions**: none. Truncated (5000-step cap; 500 turns externally) and
  errored games are **non-wins** for every policy in the registered
  statistics (they stay in the denominator); their counts are reported per
  panel, and more than 1% in any panel is discussed before any claim. The
  framework's own `report.md` censors truncated games instead; the registered
  numbers come from `scripts/report_builder_robustness.py` on the raw
  `games.jsonl.gz` rows.
- **Secondary / descriptive**: seat-position breakdown (win rate by policy x
  seat); behaviour mediators per seat-game from the verified box scores
  (cards discarded to a 7, roads built after setup, Longest Road VP and the
  share of games holding Longest Road at the end, development cards bought,
  mean hand size at end of own turn, own turns ending over 7 cards,
  settlements and cities built, knights played, setup pips); the framework's
  `report.md` per run (Wilson and bootstrap intervals, censoring truncation).
  Marginal intervals are not multiplicity-adjusted.

## Promotion rule (registered)

Recommend promoting `tuned_fixed` to the playable `builder` default **only
if** both MCTS panels' paired tuned-minus-default differences (panel 1 at 4p
and panel 2 at 3p) are positive with 95% intervals excluding 0, **and** no
other panel's tuned-advantage statistic (panels 3, 4(i), 4(ii), 5) has a 95%
interval entirely below 0. Anything else: do not promote from this study;
report what failed. A failure of the external panel to run leaves the rule
evaluable on the remaining panels, stated as such.

## Execution log and deviations

- 2026-10-08 23:5x: registration, specs and external driver committed (`32d3e3e`)
  with a clean tree; `work/external-benchmark-20261005` linked into this
  worktree's git-ignored `work/` so the pinned adapter resolves.
- First launch of panel 1 (23:58) errored every game within seconds: MCTS v2's
  `SearchPolicy` needs the native Rust simulator, which was not built in this
  worktree (`ImportError: Build the Rust backend first`). The queue was
  stopped, the three affected run directories and their index lines deleted
  (no decided game existed), `scripts/build_native.py` run (39 s; the module
  is git-ignored, `src/` stayed clean), and the queue restarted at 00:00. No
  spec, seed or statistic changed. Logs of the aborted attempt:
  `work/builder-robustness-20261008/aborted-no-native/`.
- Framework runs, 3 workers each, in the registered order 1, 2, 4, 3:
  00:00-02:06 (4p MCTS arms 16 + 20 min, 3p MCTS arms 15 + 14 min, 4(i) 11
  min, 4(ii) 8 min, 5p arms 8 + 7 min, 6p arms 10 + 17 min). The machine was
  shared (load average 14-18 at times); worker count and load change no game.
  All ten runs are **official** (clean `src/`, committed specs, commit
  `32d3e3e`); every game completed, no truncation, no error, every box score
  `ok`; `experiments report` regenerates every `report.json` identically.
- Analysis script: the first committed version (`1b9fb0a`) computed panel
  4(ii) as the pair's *per-seat* rate minus 1/2 (-19pp), not the registered
  combined per-game rate minus 1/2; corrected in `381b17c` to the registered
  definition before any verdict was written. Panels 4(i)/4(ii) read both
  arms from their single run (the other policy's seats of the same games).
- External panel: a 10-board pilot (60 games, 3 workers) took 211 s, about
  3.5 s of wall time per game, projecting the registered 200-board target
  (1140 more games) at about 67 min; the full 200 boards were run as the
  target allows ("about an hour"). The pilot's games are kept (resumed by
  content address, not replayed). Seal:
  `work/builder-robustness-20261008/external/seal.json`.
- Identity reference (panel 3): with an identical policy in every seat and
  the policy seed `seed*1009+seat` fixed per seat, the n rotations of a board
  are the *same game*, so the `default_params` focal wins exactly one of them
  and its rate is exactly 1/n with zero bootstrap width. The reference
  therefore adds nothing to the primary 5p/6p statistic (the paired
  difference equals the excess) but gives the seat effect of the all-Builder
  table and the behaviour baseline on the same boards, as intended.

## Results

Numbers from `scripts/report_builder_robustness.py` (registered statistics:
board-clustered bootstrap, 10000 draws, seed 20261008; truncated/errored
games would be non-wins, none occurred). Win rates for a policy that fills
several seats (panel 4) are the *combined* rate of those seats per game, with
the matching fair share. "Tuned advantage" is oriented so that positive means
the tuned weights did better, as registered.

### Headline per panel (all five panels)

| Panel | Games (tuned / default) | Tuned win rate [95%] | Default win rate [95%] | Fair share | Tuned advantage [95%] | Paired diff [95%] |
|---|---|---|---|---|---|---|
| 1: 4p vs MCTS v2 | 1000 / 1000 | 36.8% [33.8, 39.8] | 28.5% [25.8, 31.3] | 25.0% | +8.3 [+4.6, +11.9] | +8.3 [+4.6, +11.9] |
| 2: 3p vs MCTS v2 | 600 / 600 | 49.8% [45.8, 53.8] | 39.0% [34.8, 43.2] | 33.3% | +10.8 [+5.8, +15.8] | +10.8 [+5.8, +15.8] |
| 3: 5p vs Builders | 500 / 500 | 18.8% [15.0, 22.8] | 20.0% [20.0, 20.0] | 20.0% | -1.2 [-5.0, +2.8] | -1.2 [-5.0, +2.8] |
| 3: 6p vs Builders | 600 / 600 | 22.2% [18.7, 25.7] | 16.7% [16.7, 16.7] | 16.7% | +5.5 [+2.0, +9.0] | +5.5 [+2.0, +9.0] |
| 4(i): 4p lone default vs 3 tuned | 600 / 600 | 82.8% [79.8, 85.7] | 17.2% [14.3, 20.2] | 75.0% / 25.0% | +7.8 [+4.8, +10.7] | - |
| 4(ii): 4p tuned pair vs default pair | 600 / 600 | 61.8% [58.5, 65.2] | 38.2% [34.8, 41.5] | 50.0% | +11.8 [+8.5, +15.2] | - |
| 5: external AlphaBeta 3p | 600 / 600 | 58.7% [54.5, 62.8] | 50.7% [46.7, 54.7] | 33.3% | +8.0 [+2.8, +13.2] | +8.0 [+2.8, +13.2] |

### Integrity

| Panel | Arm | Run | Status | Completed | Truncated | Errored | Box not ok |
|---|---|---|---|---|---|---|---|
| 1: 4p vs MCTS v2 | tuned | `builder-robustness-4p-fixed-vs-mcts` | official | 1000 | 0 | 0 | 0 |
| 1: 4p vs MCTS v2 | default | `builder-robustness-4p-default-vs-mcts` | official | 1000 | 0 | 0 | 0 |
| 2: 3p vs MCTS v2 | tuned | `builder-robustness-3p-fixed-vs-mcts` | official | 600 | 0 | 0 | 0 |
| 2: 3p vs MCTS v2 | default | `builder-robustness-3p-default-vs-mcts` | official | 600 | 0 | 0 | 0 |
| 3: 5p vs Builders | tuned | `builder-robustness-5p-fixed-vs-builder` | official | 500 | 0 | 0 | 0 |
| 3: 5p vs Builders | default | `builder-robustness-5p-default-vs-builder` | official | 500 | 0 | 0 | 0 |
| 3: 6p vs Builders | tuned | `builder-robustness-6p-fixed-vs-builder` | official | 600 | 0 | 0 | 0 |
| 3: 6p vs Builders | default | `builder-robustness-6p-default-vs-builder` | official | 600 | 0 | 0 | 0 |
| 4(i): 4p lone default vs 3 tuned | tuned | `builder-robustness-4p-default-vs-fixed` | official | 600 | 0 | 0 | 0 |
| 4(i): 4p lone default vs 3 tuned | default | `builder-robustness-4p-default-vs-fixed` | official | 600 | 0 | 0 | 0 |
| 4(ii): 4p tuned pair vs default pair | tuned | `builder-robustness-4p-pair` | official | 600 | 0 | 0 | 0 |
| 4(ii): 4p tuned pair vs default pair | default | `builder-robustness-4p-pair` | official | 600 | 0 | 0 | 0 |
| 5: external AlphaBeta 3p | tuned | `fixed` | external | 600 | 0 | 0 | 0 |
| 5: external AlphaBeta 3p | default | `default` | external | 600 | 0 | 0 | 0 |

### Seat position (focal win rate by seat)

| Panel | Arm | seat 0 | seat 1 | seat 2 | seat 3 | seat 4 | seat 5 |
|---|---|---|---|---|---|---|---|
| 1: 4p vs MCTS v2 | tuned | 40.0% (250) | 30.4% (250) | 39.6% (250) | 37.2% (250) |  |  |
| 1: 4p vs MCTS v2 | default | 32.4% (250) | 24.8% (250) | 28.0% (250) | 28.8% (250) |  |  |
| 2: 3p vs MCTS v2 | tuned | 51.5% (200) | 45.5% (200) | 52.5% (200) |  |  |  |
| 2: 3p vs MCTS v2 | default | 43.0% (200) | 36.0% (200) | 38.0% (200) |  |  |  |
| 3: 5p vs Builders | tuned | 23.0% (100) | 23.0% (100) | 19.0% (100) | 12.0% (100) | 17.0% (100) |  |
| 3: 5p vs Builders | default | 24.0% (100) | 20.0% (100) | 23.0% (100) | 17.0% (100) | 16.0% (100) |  |
| 3: 6p vs Builders | tuned | 23.0% (100) | 25.0% (100) | 24.0% (100) | 22.0% (100) | 21.0% (100) | 18.0% (100) |
| 3: 6p vs Builders | default | 17.0% (100) | 22.0% (100) | 23.0% (100) | 12.0% (100) | 12.0% (100) | 14.0% (100) |
| 4(i): 4p lone default vs 3 tuned | tuned | 35.1% (450) | 26.9% (450) | 24.7% (450) | 23.8% (450) |  |  |
| 4(i): 4p lone default vs 3 tuned | default | 24.7% (150) | 13.3% (150) | 15.3% (150) | 15.3% (150) |  |  |
| 4(ii): 4p tuned pair vs default pair | tuned | 35.3% (300) | 32.3% (300) | 26.3% (300) | 29.7% (300) |  |  |
| 4(ii): 4p tuned pair vs default pair | default | 24.0% (300) | 17.3% (300) | 19.7% (300) | 15.3% (300) |  |  |
| 5: external AlphaBeta 3p | tuned | 62.5% (200) | 60.0% (200) | 53.5% (200) |  |  |  |
| 5: external AlphaBeta 3p | default | 55.0% (200) | 49.5% (200) | 47.5% (200) |  |  |  |

### Behaviour mediators (means per focal seat-game, box scores)

| Panel | Arm | n | discards | turns >7 | hand | roads | LR VP | LR held | dev | knights | settl. | cities | setup pips | own turns | VP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1: 4p vs MCTS v2 | tuned | 1000 | 7.88 | 0.59 | 3.94 | 3.91 | 0.32 | 0.16 | 5.86 | 2.91 | 1.65 | 1.70 | 19.8 | 20.6 | 7.76 |
| 1: 4p vs MCTS v2 | default | 1000 | 10.89 | 1.55 | 4.56 | 2.23 | 0.16 | 0.08 | 6.68 | 3.16 | 1.24 | 1.59 | 19.0 | 20.9 | 7.38 |
| 2: 3p vs MCTS v2 | tuned | 600 | 5.89 | 0.86 | 3.97 | 4.18 | 0.53 | 0.26 | 6.23 | 3.08 | 1.88 | 1.57 | 21.0 | 25.8 | 8.29 |
| 2: 3p vs MCTS v2 | default | 600 | 9.09 | 1.82 | 4.57 | 2.53 | 0.23 | 0.12 | 6.99 | 3.46 | 1.55 | 1.49 | 20.3 | 26.2 | 7.90 |
| 3: 5p vs Builders | tuned | 500 | 4.19 | 0.37 | 3.94 | 5.00 | 0.62 | 0.31 | 4.87 | 2.72 | 1.73 | 1.14 | 21.7 | 14.9 | 6.61 |
| 3: 5p vs Builders | default | 500 | 6.05 | 0.99 | 4.41 | 3.40 | 0.40 | 0.20 | 5.23 | 2.87 | 1.73 | 1.30 | 20.0 | 14.8 | 6.63 |
| 3: 6p vs Builders | tuned | 600 | 5.10 | 0.41 | 3.92 | 5.13 | 0.67 | 0.34 | 4.36 | 2.42 | 1.73 | 1.38 | 21.4 | 13.1 | 6.76 |
| 3: 6p vs Builders | default | 600 | 7.79 | 1.07 | 4.47 | 3.15 | 0.33 | 0.17 | 4.71 | 2.62 | 1.50 | 1.38 | 19.5 | 12.9 | 6.25 |
| 4(i): 4p lone default vs 3 tuned | tuned | 1800 | 7.80 | 0.75 | 4.03 | 4.12 | 0.60 | 0.30 | 5.05 | 2.65 | 1.68 | 1.45 | 20.3 | 21.2 | 7.20 |
| 4(i): 4p lone default vs 3 tuned | default | 600 | 10.91 | 1.72 | 4.60 | 2.24 | 0.20 | 0.10 | 5.81 | 3.02 | 1.27 | 1.43 | 19.0 | 21.2 | 6.63 |
| 4(ii): 4p tuned pair vs default pair | tuned | 1200 | 8.22 | 0.74 | 4.00 | 4.25 | 0.71 | 0.36 | 5.03 | 2.67 | 1.73 | 1.53 | 20.5 | 21.4 | 7.39 |
| 4(ii): 4p tuned pair vs default pair | default | 1200 | 10.62 | 1.70 | 4.62 | 2.35 | 0.28 | 0.14 | 5.60 | 2.90 | 1.31 | 1.41 | 19.1 | 21.3 | 6.70 |
| 5: external AlphaBeta 3p | tuned | 600 | 6.25 |  | 4.05 |  |  |  |  |  |  |  |  | 25.5 | 8.66 |
| 5: external AlphaBeta 3p | default | 600 | 8.77 |  | 4.57 |  |  |  |  |  |  |  |  | 26.0 | 8.31 |

### Promotion rule

- 1: 4p vs MCTS v2: paired tuned minus default +8.3 [+4.6, +11.9] -> passed
- 2: 3p vs MCTS v2: paired tuned minus default +10.8 [+5.8, +15.8] -> passed
- Panels with a tuned-advantage interval entirely below 0: none
- **Recommend promotion: yes** (both primary checks passed and no panel is significantly negative)


Notes on the mediator table: external (panel 5) rows have only the
adapter's own counters (discards, mean end-of-turn hand, total game turns/3
as "own turns", final score); the framework rows are from the verified box
scores. Cross-engine mediator values are not comparable with each other.

### Panel 5: external AlphaBeta 3p

Pinned Catanatron, 200 fresh boards (`Random(773000000 + i)`), both focals in
every seat (600 games each), two upstream AlphaBeta rivals, every game
replay-verified, none truncated; 46 min at 3 workers after the 10-board pilot
(mean 7.4 s per game). Seal commit `381b17c`, seal sha256 `e31cf511...`,
rows `work/builder-robustness-20261008/external/rows-alphabeta3.jsonl.gz`.

| focal | games | wins | win rate [board bootstrap 95%] | excess over 1/3 | by seat 0 / 1 / 2 |
|---|---|---|---|---|---|
| default (stock Builder) | 600 | 304 | 50.7% [46.7, 54.7] | +17.3 | 55.0 / 49.5 / 47.5% |
| tuned fixed | 600 | 352 | 58.7% [54.5, 62.8] | +25.3 | 62.5 / 60.0 / 53.5% |

Paired tuned minus default over the 200 boards: **+8.0pp [+2.8, +13.2]**.
The tuning study's 80-board estimate was +4.2 [-3.8, +11.7]; at 200 boards
the sign is decided. Adapter counters: the tuned focal discards 6.2 cards per
game to the default's 8.8 and ends turns with 4.05 cards to 4.57; final
scores 8.66 vs 8.31.

### Reading the panels

- **(a) Scale vs MCTS v2.** On 250 fresh 4p boards the tuned Builder wins
  36.8% to the default's 28.5% against three MCTS v2 rivals, paired
  difference **+8.3pp [+4.6, +11.9]**; on 200 fresh 3p boards 49.8% vs 39.0%,
  **+10.8pp [+5.8, +15.8]**. Both intervals exclude 0 and both estimates sit
  inside the tuning study's intervals (+10.0 [+5.4, +14.6] and +8.9 [+3.6,
  +14.0]), so the earlier result replicates on new boards at about twice the
  scale. Notably the default Builder itself beats MCTS v2 (+3.5pp and +5.7pp
  over fair share), and MCTS falls to 21-25% per seat against the tuned
  focal.
- **(b) 5 and 6 players.** Mixed; **H2 is not supported at 5p**. At 6p the
  tuned focal wins 22.2% against five default Builders (fair 16.7%):
  **+5.5pp [+2.0, +9.0]**. At 5p it wins 18.8% (fair 20.0%): **-1.2pp [-5.0,
  +2.8]**, a point estimate below fair share with an interval that permits
  anything from a 5pp loss to a 3pp gain; "not significantly worse" is not
  equivalence or demonstrated safety at 5p. The 5p seat breakdown is uneven
  (23/23/19/12/17% across seats), and the behaviour shift is the same as
  elsewhere (fewer discards, more roads, Longest Road 31% vs 20%), but it
  builds fewer cities (1.14 vs 1.30) and ends on the same VP (6.61 vs 6.63).
  With 100 boards per count these two panels are each about +/-4pp.
- **(c) Crowding.** A lone default among three tuned players wins 17.2%
  (fair 25%): tuned advantage **+7.8pp [+4.8, +10.7]**; the tuned pair against
  a default pair wins 61.8% of games (fair 50%): **+11.8pp [+8.5, +15.2]**. The
  advantage is not an artefact of being the only deviant; it persists when
  opponents have the same weights.
- **(d) AlphaBeta.** Positive and now decided: +8.0pp [+2.8, +13.2] on
  200 boards in the other engine, with the tuned focal ahead in every seat.
  Both Builders beat two AlphaBeta players comfortably (50.7% and 58.7% vs a
  fair 33.3%).
- **Mediators.** Every framework panel shows the tuning study's pattern:
  the tuned focal discards 23-35% fewer cards to 7s, ends about one fewer
  turn per game over the hand limit, holds ~0.6 fewer cards, builds 47-84%
  more roads and holds Longest Road about twice as often, buys 7-12% fewer
  development cards and plays fewer knights, and places on 0.7-1.9 more setup
  pips. Settlements built are up in the MCTS and 4p panels (+0.3-0.4) but
  flat at 5p; cities are mixed (+0.1 in the MCTS and pair panels, -0.16 at 5p,
  flat at 6p). Own turns per game are essentially unchanged, so these are
  per-turn shifts, not game-length effects.

## Limitations

- Only the fixed tuned weights vs the default Builder were tested; no new
  training, no phased weights, no human playtest.
- 5p/6p: 100 boards each, Builder rivals only (MCTS v2 at 5-6p untested);
  intervals ±4pp. The 5p null and the 6p positive are each single panels and
  their marginal intervals are not multiplicity-adjusted; 5p and 6p use the
  larger 5-6 player base layout with two deserts and the `paired` turn rule
  (not `classic`).
- Panel 4 arms share games, so there is no paired difference; their
  intervals come from the one run's board bootstrap. The two arms' rates are
  complementary only because every one of the 600 games had a winner (a
  truncated game would be a non-win for both).
- The identity reference is degenerate (exactly 1/n, see the log); the seat
  effects it shows are of a single game per board repeated n times.
- The external panel uses another engine and rule set (Catanatron, no
  domestic trade, its own board generator and road counting) and only 3p.
- Seat-position cells (100-250 games each) are descriptive only.

## Verdict

Applying the registered promotion rule literally
(`scripts/report_builder_robustness.py`, `verdict`):

- Panel 1 (4p vs MCTS v2): paired tuned minus default **+8.3pp [+4.6,
  +11.9]**, positive, interval excludes 0: passed.
- Panel 2 (3p vs MCTS v2): **+10.8pp [+5.8, +15.8]**: passed.
- No other panel has a tuned-advantage interval entirely below 0: 5p
  -1.2 [-5.0, +2.8], 6p +5.5 [+2.0, +9.0], 4(i) +7.8 [+4.8, +10.7], 4(ii)
  +11.8 [+8.5, +15.2], AlphaBeta 3p +8.0 [+2.8, +13.2].
- Every registered panel ran to its registered size; no game was truncated
  or errored anywhere (6600 framework games, 1200 external games).

**Recommendation: promote `tuned_fixed` to the playable `builder` default.**
The rule is met. Hypotheses: H1 (a) supported at both counts; H3 (c)
supported; H4 (d) supported; H2 (b) supported at 6p but **not at 5p**
(18.8% vs fair 20.0%, interval [-5.0, +2.8]), which the rule tolerates
because it is not significantly negative. Promotion should therefore be
accompanied by a note that the 5-player advantage is unshown, and a human
playtest (the tuning study's other ask) remains outstanding. The behavioural
story is unchanged: the tuned weights stop the Builder hoarding (fewer
discards, smaller hands), spend on roads and Longest Road, and buy fewer
development cards; this holds against MCTS v2, against AlphaBeta in another
engine, against tuned opponents, and at 5-6 players.

Not done here: the promotion itself (changing what `builder` resolves to,
updating docs/BUILDER.md and the policy changelog with the new behaviour
hashes) is a separate change for the owner to make or decline.
