# Setup x play factorial (2026-12-03)

Branch `setup-play-factorial` (from `integration-20261202` 96d01f7). Tool built, tested and smoke-run;
**the full runs below are pre-registered.** Base 4p, Base 3p, C&K 4p and C&K 3p were launched in that order on
2026-12-03 by `work/setup-play-factorial-20261203/runs/run-specs.sh` (outputs `runs/<tag>/`, analyses
`runs/<tag>/factorial/report.md`); New Shores is not run yet (its look-ahead needs a quiet machine). Results: TBD.

**Question.** How much of a bot's win rate comes from its initial placement (setup) logic, how much from its
post-setup play algorithm, and how much from their interaction? Answers decide where bot work should go: if the
interaction is small, setup can be developed with cheap Builder play and dropped onto any play policy; if it is
large, setup has to be tuned per play policy.

## Tool

- `catan_engine.setup_play_factorial.SetupComposite(setup_policy, play_policy)`: every decision before the first
  normal turn goes to `setup_policy`, everything else to `play_policy` (`is_setup_decision`: the
  `setup_settlement` / `setup_route` phases, plus any other decision while turn = 0, no die has been rolled and
  the game is not at the first roll, e.g. a gold pick after a setup ship finds fog gold). `bind_env` is
  forwarded to both, `game_report` combines both, other attributes come from the play policy.
- Cells are experiment factories `catan_engine.setup_play_factorial:<mode>_<S>__<P>`:

  | mode | setup sources S | play sources P |
  |---|---|---|
  | `base` (4p, random boards) | `generic` = ExpansionBuilder default-weight setup (exactly what SearchPolicy plays in setup; tested), `tuned` = port_route_tuned's setup, `learned` = LearnedSetup `base-builder` (settlements; routes by port_route_tuned) | `tuned` = port_route_tuned, `mcts` = SearchPolicy |
  | `ck` (Base + C&K, random boards; added for the C&K and 3-player design below) | `generic` = the C&K checkpoint Builder's own setup without LearnedSetup (identical to the default-weight ExpansionBuilder setup SearchPolicy plays; tested), `learned` = LearnedSetup `ck-builder` (settlements; routes by the checkpoint Builder) | `room` = the checkpoint Builder with the room's Aqueduct need-pick and no setup wrapper (the play of the frozen `ck_room_builder`), `full` = the play of `ck_room_builder_full` (full C&K stack), `mcts` = SearchPolicy |
  | `ns` (New Shores 4p, random boards) | `generic` = room Builder setup without the learned setup, `learned` = LearnedSetup `seafarers-builder-random` over the room Builder (settlements; routes by the room Builder) | `room` = Seafarers room Builder (marginal routes, fog exploration, printed island regions), `lookahead` = `seafarers_search_capped_islands`, `mcts` = SearchPolicy |

  A cell whose setup and play are one existing bot is that bot (one instance: base `generic__mcts` =
  SearchPolicy, `tuned__tuned` = port_route_tuned, `learned__tuned` = learned_base_builder; ns `generic__room`,
  `learned__room` = the room Builder without / with its learned setup). Other cells hold two instances with the
  same seat seed. Setup decisions depend only on S (tested: same setup moves under `learned__tuned` and
  `learned__mcts`); a crossed cell's play instance starts its tie-break random stream fresh after setup.
  Every C&K cell is an existing bot, one instance (tested decision for decision): `generic__room` /
  `generic__full` = the room / full-stack Builder unwrapped, `learned__room` = `ck_room_builder`, `learned__full`
  = `ck_room_builder_full`, `generic__mcts` = SearchPolicy, `learned__mcts` = `ck_room_mcts`. This works because
  the checkpoint, full-stack and default ExpansionBuilder setups are move-for-move identical (tested at 3 and 4
  players), so setup still depends only on S.
- Framework extension: `seating: "cyclic_windows"` (docs/EXPERIMENTS.md). The lineup is the pool of 6 cells; each
  board plays 6 games on one board and dice seed, game r seating cells r, r+1, r+2, r+3 (mod 6) in seats 0-3.
  Every cell sits in every seat exactly once per board (a cyclic 6 x 4 Latin rectangle) and plays 4 of the 6
  games. Opponent pairs are not perfectly balanced (cells 1 apart in the pool meet 3 times per board, 2 or 3
  apart twice); the conditional logit adjusts for who sat at the table.
- Analysis: `PYTHONPATH=src python -m catan_engine.setup_play_factorial analyze RUN_DIR... --output DIR
  [--draws 2000] [--workers N]` replays every stored game and writes `report.md` + `summary.json`:
  - conditional logit on the winning seat (one choice set per decided game; `initial_placement_fit.clogit_fit`)
    with S dummies + P dummies + S x P dummies (saturated over cells) + setup-position dummies;
  - main effects (mean over the other factor of the cell log-odds differences) as log-odds, Elo
    (x 400 / ln 10) and win-share pp (average marginal effect: every observed decided seat-game re-predicted
    with its cell replaced, opponents and positions as observed);
  - every interaction contrast (setup gain under one P minus under another), log-odds and pp;
  - variance of the cell strengths split into S, P and S x P shares (two-way ANOVA sums of squares on the
    fitted cell log-odds; noise inflates every share, most the interaction's);
  - board-cluster bootstrap 95% percentile intervals (resample boards, refit);
  - per cell: raw win rate, VP after round 19, game length, end-of-setup total and ore+grain pips, share
    holding Longest Road / Largest Army at the end, Seafarers new-island reach;
  - "how much does setup decide" per play policy: held-out (board-grouped 5-fold) McFadden pseudo-R^2 of a
    per-seat logistic model of winning on the seat's end-of-setup features minus its opponents' mean.
  - The estimator is unit-tested on synthetic games with known cell strengths (recovers main effects and the
    interaction; unbiased over 8 seeds).

## Design (pre-registered; written before any official game)

Specs, committed before running: `experiments/specs/setup-play-factorial-base4p-2026-12-03.json` and
`experiments/specs/setup-play-factorial-ns4p-2026-12-03.json`. 4 players, domestic trade on, paired turns,
5000-step cap, random boards, 1 dice seed per board, `cyclic_windows` over the 6 cells, 2 workers.

- Fresh board seeds: `boards.seed` 2026120361 (Base) and 2026120362 (New Shores); no spec on any branch uses
  a seed with the prefix 202612036 (checked with `git grep` over all local branches; this branch has no
  holdout ledger). The smoke used 2026120368 and 2026120369, so the official boards stay unplayed.
- **Size.** Target: setup main effect 95% CI half-width about +-2 pp. Simulated with the estimator on synthetic
  games of the same design (40 replicates at 200 boards, plausible effects): the SD of a pairwise S main effect
  in pp is 1.52-1.63 (Base, 3 S levels) and 1.30 (New Shores, 2 S levels) at 200 boards, i.e. 470-510 and
  ~330 boards for +-2 pp; plus about 10% for board-to-board heterogeneity that the synthetic data lacks.
  **Base 540 boards = 3,240 games; New Shores 360 boards = 2,160 games.** Interaction contrasts will be about
  twice as wide (simulated +-3.5 to +-5 pp); they are powered only for large interactions.
- **Primary statistics** (win-share pp, board-cluster bootstrap 95% CI, 2000 draws, seed 20261203):
  - Base: S main effects `learned - tuned` and `tuned - generic`; P main effect `mcts - tuned`; interaction
    `(tuned - generic) under mcts minus under tuned` (does MCTS lose through its setup?).
  - New Shores: S main effect `learned - generic`; P main effect `lookahead - room`; interaction
    `(learned - generic) under lookahead minus under room` (does the learned setup, fitted on Builder play,
    help the look-ahead as much as the Builder?).
  - Headline decomposition (secondary, descriptive): the S / P / S x P variance shares with their CIs.
- **Decision rules.**
  - An effect is *established* when its 95% CI excludes 0; otherwise it is reported as "within +-half-width".
  - *Setup matters* in a mode if any primary S main effect is established; *setup is the bigger lever* if the
    largest |S main effect| exceeds the largest |P main effect| and their difference's CI excludes 0
    (computed from the same bootstrap draws).
  - *Additive* if the primary interaction's CI includes 0 and its half-width is <= 5 pp: then setup work may be
    developed with Builder play and transferred. *Interaction* if the CI excludes 0: setup must be chosen per
    play policy (and the per-P setup gains are the numbers to act on).
  - Nothing is promoted from this study; it directs the next milestone.
- **Known limitations.** The look-ahead's 2 s per-decision cap is wall-clock, so its play depends on machine
  load (run at low load; both appear in the same games as the other cells). Crossed cells' play policies start a
  fresh tie-break stream after setup. The pseudo-R^2 is a per-seat binary model (not a game-level choice model)
  because no game seats a single play policy at every seat.

## Design addendum: Cities & Knights and 3 players (pre-registered 2026-12-03, before any official game)

Added after the Base / New Shores specs, before any official game of any spec.

**Questions.** (1) The same setup x play decomposition for Base + C&K. (2) The user's hypothesis that **the last
setup picker is punished less at 3 players than at 4**, and whether the setup and play effects differ between
player counts.

- Specs: `experiments/specs/setup-play-factorial-{base3p,ck4p,ck3p}-2026-12-03.json`. Rules as the Base 4p spec
  (domestic trade on, paired turns, 5000-step cap, random boards, 1 dice seed per board, 2 workers); C&K specs set
  `cities_knights: true` and record the `ck-builder` weights as an artifact.
- **3-player seating.** `cyclic_windows` with the new optional `window_offsets` (docs/EXPERIMENTS.md): game r of a
  board seats pool cells r, r+1, r+3 (mod 6) in seats 0-2. Every cell still sits in every seat once per board
  (each cell plays 3 of the 6 games), and every pair of cells meets: distance 1 and 2 pairs once per board,
  distance 3 pairs twice. Plain windows (r, r+1, r+2) would never seat cells 3 apart together, which in the C&K
  pool (S-major order) are exactly the same-play, other-setup pairs. The 4p specs keep the default windows.
- Fresh board seeds: 2026120363 (Base 3p), 2026120364 (C&K 4p), 2026120365 (C&K 3p); `git grep` over every local
  branch finds none of them (nor any other worktree file); the C&K timing smoke below used 2026120367.
- **Size** (same target and method as above: setup main effect 95% CI half-width about +-2 pp; synthetic games of
  each design, 200 boards, 60-90 replicates; SD of a pairwise S main effect in pp, then +10% for board
  heterogeneity): Base 3p 1.63-1.86 (570-660 boards; win-share pp are larger at 3 players because the base rate is
  1/3) -> **720 boards = 4,320 games**; C&K 4p 1.30 (325 boards) -> **360 boards = 2,160 games**; C&K 3p 1.18-1.25
  (270-300 boards) -> **360 boards = 2,160 games** (kept equal to C&K 4p for the cross-player-count comparison).
- **Primary statistics** (win-share pp, board-cluster bootstrap 95% CI, 2000 draws, seed 20261203):
  - Base 3p: the Base 4p primaries.
  - C&K 4p and 3p: S main effect `learned - generic`; P main effects `full - room` and `mcts - room`;
    interaction `(learned - generic) under mcts minus under room` (does the learned setup, fitted on Builder play,
    transfer to MCTS?).
- **Pick position (new analysis output, both player counts).** Raw win rate by setup pick position (0 = first
  pick) overall and per (S, P), its excess over the fair share 1/n, and the setup gain per pick position (per P and
  pooled over P), all with board-cluster bootstrap intervals; plus a likelihood-ratio test of S x position dummies
  added to the win model. Every n-specific quantity (positions, fair share, choice-set size) comes from the run's
  own player count; the analysis refuses runs that mix player counts.
  - *Last picker punished less at 3p* (descriptive, secondary): compare the last position's excess over the fair
    share, and its win-model position coefficient, between the 3p and 4p run of a mode; "less punished" is called
    only if the 3p last-position deficit (pp) is smaller and the two bootstrap intervals do not overlap; otherwise
    "not distinguishable at this size".
  - *Setup helps more from some positions*: the S x position LR test (p < 0.05, games treated as independent) and
    the pooled per-position setup gains' intervals; secondary, not a decision rule.
  - *Cross-player-count effects*: S and P main effects of the 3p run next to the 4p run of the same mode,
    descriptive (separate fits; their CIs are independent).
- Decision rules for the primaries are the ones above. Nothing is promoted.

## Smoke and cost (exploratory, not evidence)

2 boards x 6 windows = 12 games per mode, 1 worker, `nice -n 19`, machine load 9-12 on 8 cores from other
sessions, seeds 2026120368 (Base) / 2026120369 (New Shores), output `work/setup-play-factorial-20261203/smoke-{base,ns}/`
(not committed). All 24 games completed with `ok` box scores; `analyze` ran end to end on both
(`smoke-*/factorial/report.md`) and, as it should with 12 games, flags the fit as not estimable (separation).

| mode | mean s/game (min-max) | decision s per seat-game by cell | full spec | CPU-h | wall at 2 workers |
|---|---|---|---|---|---|
| Base | 1.5 (0.8-2.8) | tuned play 0.17-0.26, mcts play 0.30-0.41 | 3,240 games | ~1.4 | ~0.7 h |
| New Shores | 20.5 (4.0-43.8) | room 0.06, mcts 0.95-1.17, lookahead 11.8-15.8 | 2,160 games | ~12.3 | ~6.1 h |

C&K timing (2026-12-03, 1 board x 6 windows per player count, 1 worker, `nice -n 19`, load 6-10 on 8 cores, seed
2026120367, output `work/setup-play-factorial-20261203/smoke-ck{4p,3p}/`, not committed; all 12 games completed
and `analyze` ran end to end on both, including the pick-position tables):

| spec | mean s/game (min-max) | decision ms (room / full / mcts) | full spec | CPU-h | wall at 2 workers |
|---|---|---|---|---|---|
| C&K 4p | 1.46 (0.77-1.95) | 0.2-0.3 / 0.2-0.3 / 4.2-4.3 | 2,160 games | ~0.9 | ~0.5 h |
| C&K 3p | 0.86 (0.36-1.63) | similar | 2,160 games | ~0.5 | ~0.3 h |
| Base 3p (est. from Base 4p x 3/4) | ~1.1 | - | 4,320 games | ~1.3 | ~0.7 h |

C&K 4p + 3p together are about 1.4 CPU-h, far under the 10 CPU-h budget, so both run. Probes and fingerprints add
about 40 s per C&K directory.

Plus one-time policy probes and behaviour fingerprints per directory (about 20 s Base, about 3 min New Shores,
mostly the look-ahead on the ad hoc bank) and the analysis's replays (about 0.1 s per game). The look-ahead
cells dominate New Shores; its time per searched decision is capped by wall clock, so on a loaded machine the
games are not much slower, but the look-ahead plays weaker.

## Results

TBD.
