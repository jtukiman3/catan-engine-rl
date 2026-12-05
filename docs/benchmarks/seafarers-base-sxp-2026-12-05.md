# Seafarers + Base setup v2 / SnakeSetup and setup x play independence (2026-12-05)

Branch `seafarers-base-sxp` (from `ck-setup-and-anatomy` @ 079d5c0).

## Pre-registration (committed before any F1-F3 game was played)

**Code.**

- `catan_engine.initial_placement_seafarers_v2`: Seafarers v2 opening features (`sea_extended_features`, the
  training-row and serving code), `SeaPairScorer` (every (settlement 1, settlement 2) pair of a Seafarers board at
  once; matches `w . sea_extended_features` on the routes-free pair view to < 1e-9, tested on 3 boards, including the
  island / gold BFS distances and expansion space), `SeaSnakeSetup` (second settlement and `lookahead=False`: the
  exact LearnedSetup rule, which with the v1 weights reproduces the room's LearnedSetup decision-for-decision
  (tested); first settlement at the turn-around seat: best legal pair; earlier seats: the 1-ply snake simulation of
  `initial_placement_snake.snake_values`).
- `catan_engine.initial_placement_seafarers_v2_fit`: setup-only replay extraction + 5-fold board-grouped OOF
  conditional-logit block selection; weights `initial_placement_weights/seafarers-builder-v2.json`.
- `catan_engine.seafarers_base_sxp`: the F1-F3 cells as `SetupComposite(S, P)` factories (`sxpns_*`, `sxpbase_*`),
  registered in `setup_play_factorial.DESIGNS` at import (`setup_play_factorial.py` itself is unchanged).
- `setup_play_factorial_analysis`: imports a cell's module before parsing its name; new per-seat downstream metrics
  (Lumber+Wool pips, first ship round, ships built, gold received, settlements / cities built, 3:1 / 2:1 port trades,
  setup port) from the stored box score.
- Base uses the existing, unchanged `initial_placement_snake.SnakeSetup` / `base_v1_snake`.

**Frozen bots unchanged.** No module loaded by a frozen bot was edited (`tests/test_seafarers_base_sxp.py::
test_frozen_bots_load_only_unchanged_modules`). Policy hashes on the base commit and after the change are identical:
`port_route_tuned` 662b94543212, `learned_base_builder` c426ea1a0e49, `ck_room_builder` 30769ceef176,
`ck_room_builder_full` 2ec9594eb5e7, `ck_room_mcts` b85f5c30ae08, `learned_ck_builder` 08622ef030e7,
`base_generic__tuned` cf58d41d3a76, New Shores room Builder with / without learned setup (`ns_learned__room` /
`ns_generic__room`) 86be866979b0 / 3e8d12e78c08.

**seafarers-builder-v2** (fit before the runs, `results/fit-sea-v2/FIT_SEA_V2.md`): reused the local 4,000-game
random-board New Shores exploration run `ip-seafarers-builder-random` (16,000 seat openings; seeds disjoint from every
head-to-head). Candidate blocks on top of the v1 schema (refit): diminishing returns (`sqrt_pips_*`), synergies
(`syn_brick_lumber`, `syn_ore_grain`, `syn_lumber_wool`), coastal (`coastal_count`, `coastal_lumber_wool`), expansion
space, gold distance / reachable, number shape (`distinct_numbers`, 6/8 and 2/3/11/12 pips), port-pip matching,
Turn-0 starting hand. A block was eligible only if its alone-on-v1 OOF gain had a board-bootstrap 95% CI above zero;
forward selection then kept a block while its paired gain over the current set stayed CI-positive.

| feature set (4,000 games, 5-fold board-grouped OOF) | OOF gain over v1, millinats/game [95%] |
|---|---|
| + synergy | +27.6 [+20.2, +34.9] |
| + sqrt (diminishing returns) | +25.5 [+18.5, +32.1] |
| + expansion space | +5.3 [+1.8, +8.8] |
| + port-pip matching | +1.3 [-0.4, +3.1] (dropped) |
| + coastal / gold / number shape / starting hand | +0.2 to +0.6, CIs straddle 0 (dropped) |
| **selected: synergy + expansion + sqrt** (lambda 0.3) | **+37.2 [+29.0, +45.9]** |

No block was degenerate (gold distance does vary within games). Setup anatomy of the same data
(`results/anatomy-explore-seafarers`): breadth 53%, resource mix 25%, spatial (ships / sea access / island distance)
11%, dots 10%, ports 1%, number shape 0%, city/start role 0% of 241.5 millinats/game; a full quadratic model adds
+7.3 millinats/game (3%) over the linear index.

**Studies** (random boards, 4 players, domestic trade on, paired turns, 5,000-step cap, one dice stream per board,
`workers` 3 under `nice -n 10`, `OMP_NUM_THREADS=2`; board seeds 2026120541-43 appear in no commit on any branch
and no spec):

| study | spec | cells | seating | games |
|---|---|---|---|---|
| F1 | `seafarers-base-sxp-f1-ns4p-2026-12-05` | S {generic, v1_myopic, v2_snake} x P {room, mcts} | cyclic_windows, 240 boards x 6 | 1,440 |
| F2 | `seafarers-base-sxp-f2-ns4p-2026-12-05` | {v1, v2} weights x {myopic, snake}, P = room | cyclic_windows, 180 boards x 4 | 720 |
| F3 | `seafarers-base-sxp-f3-base4p-2026-12-05` | S {v1_myopic, v1_snake} x P {tuned, mcts, classic} | cyclic_windows, 240 boards x 6 | 1,440 |

F2 deviation from the brief: 4 cells rotate through 4 seats, so a board yields 4 games, not 6; the 720-game total is
kept (180 boards).

**Analysis.** `measure decouple --luck` (luck-adjusted conditional logit, board-cluster bootstrap, Elo = log-odds x
400 / ln 10) and `setup_play_factorial analyze` (2000 draws, seed 20261203): main effects and S x P contrasts in pp
and log-odds, ANOVA variance shares of the cell strengths, raw win rate by setup pick position 0-3 per cell,
downstream metrics per cell. Every table reports games and plain win rates.

**Decision rules.**

- F1 primary: S main effect `v2_snake - v1_myopic`. `seafarers-builder-v2` + SeaSnakeSetup is a Seafarers room
  candidate only if its luck-adjusted CI is above zero (and the raw win-share CI is not below zero).
- F2: weights main effect, lookahead main effect and their interaction, reported with CIs; no decision rule.
- F3 (a): the turn-around fix holds if `v1_snake - v1_myopic` at pick position 3 (pooled over P) has a CI above
  zero; position 2 reported the same way. (b) S main effect and the S x P contrasts.
- Independence verdict, per study: "coupled" if any S x P interaction CI (pp or log-odds) excludes 0; "additive" if
  every interaction CI lies within +-5 pp; otherwise "not resolved (no evidence of coupling, CI too wide)".
