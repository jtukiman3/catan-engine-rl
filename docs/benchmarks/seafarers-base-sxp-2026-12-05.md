# Seafarers + Base setup v2 / SnakeSetup and setup x play independence (2026-12-05)

Branch `seafarers-base-sxp` (from `ck-setup-and-anatomy` @ 079d5c0).

## Summary

All 3,600 pre-registered games completed (F1 1,440 + F2 720 + F3 1,440; 0 errors, 0 truncations). Frozen bot
policy hashes are unchanged. Elo is luck-adjusted (`measure decouple --luck`, board-cluster bootstrap 2000, 95% CI),
and plain win rates are shown next to it. Fair share at 4 players is 25%.

| headline (games) | plain win rate | luck-adj. Elo [95%] | verdict |
|---|---|---|---|
| F1 Seafarers: v2_snake vs v1_myopic (room bot's setup), pooled over P (1,440) | 26.7% -> 31.4% (+4.7 pp) | **+38 [+16, +61]** | **passes** pre-registered rule (model win share +4.1 pp [+1.3, +7.0]) |
| F1 same, under the room Builder's play (960 + 960 seat-games) | 25.1% -> 30.9% | +58 [+28, +89] | room candidate |
| F1 same, under MCTS play (960 + 960 seat-games) | 28.2% -> 31.9% | +19 [-10, +48] | not resolved |
| F1 v1_myopic vs generic (learned setup vs room Builder setup) (1,440) | 16.9% -> 26.7% | +111 [+80, +144] | v1 learned setup is a big gain |
| F2 lookahead main effect, snake vs myopic (720) | 21.0% -> 29.0% | +64 [+39, +91] | real |
| F2 weights main effect, v2 vs v1 (720) | 22.7% -> 27.3% | +41 [+15, +68] | real |
| F2 interaction, weights x lookahead (720) | raw +0.6 pp | -18 [-65, +28] | additive point estimate; CI too wide to resolve |
| F3 Base: v1_snake vs v1_myopic, pooled over P (1,440) | 23.6% -> 26.4% | +23 [+6, +41] | small gain |
| F3 turn-around fix: position 3, pooled over P (720 + 720 seat-games) | +1.7 pp [-2.4, +5.7] | opponent-adj. +2.5 pp [-2.8, +7.2] | **fails** the pre-registered rule |
| F3 turn-around under tuned play only (240 + 240 seat-games) | 19.6% -> 29.6% (+10.0 pp [+2.1, +17.5]) | - | collapse reproduced and fixed under tuned; reversed under MCTS (-7.1 pp) |

**Is setup independent of play? No. S x P is coupled in both modes, and in the same direction.** Setup gains are
**smaller under MCTS play**:

- **F1 Seafarers.** Under room-Builder play, the full setup gain over generic is +199 Elo (12.8% -> 30.9%); under MCTS
  it is +100 Elo (21.0% -> 31.9%). Interaction -99 Elo [-148, -51], model -7.6 pp [-12.2, -3.0]. For v2_snake vs
  v1_myopic the interaction is -39 Elo [-80, -0], right at the edge. MCTS partly makes up for a bad setup: it adds
  +8.2 pp with the generic setup but only +1.0 pp with v2_snake. Even so, S is the dominant lever in Seafarers. It
  accounts for 78% of the debiased cell-strength variance, versus 8% for P and 7% for S x P.
- **F3 Base.** SnakeSetup helps under tuned play (+34 Elo, 29.3% -> 35.2%) and under classic play (+39 Elo,
  17.7% -> 21.6%), but not under MCTS (-4 Elo, 23.8% -> 22.5%). The mcts-vs-tuned interaction is -38 Elo [-74, -2]
  (model -5.0 pp [-9.7, -0.4]). The classic-vs-mcts interaction is +43 Elo [+3, +85]. Classic vs tuned is +5 Elo
  [-37, +47], so the gain carries between the two Builder-style players and only MCTS breaks it. In Base, play is the
  dominant lever: P accounts for 76% of the variance, S for 6% and S x P for 3%.
- Under the pre-registered rule, both F1 and F3 are **coupled**: an interaction CI excludes 0. The coupling is a
  *magnitude* effect, though, not a sign flip. No setup that helps one play policy hurts another beyond noise (worst
  simple effect: F3 under MCTS, -4 Elo [-30, +23]). In practice, setup improvements carry over to MCTS at about half
  strength. These are a few contrasts per study, not a multiple-comparison-corrected family. F3's mcts-vs-tuned upper
  bound of -2 Elo is marginal.

**Seat 0-3 / turn-around.** In all three studies the *last* picker is behind, the opposite of C&K. Last minus first:
F1 -41 Elo [-67, -15] (raw 26.2% -> 20.9%), F2 -54 [-93, -17], F3 -53 [-81, -25] (30.1% -> 21.1%).

- Seafarers (F1): v2_snake's gain over v1_myopic comes at picks 0-1 (+13.3 / +10.6 pp raw pooled). It is nil at picks
  2-3. Opponent-adjusted, no position differs (S x position Wald p = 0.21).
- Seafarers (F2): snake lookahead alone (v1 weights) gains +10.6 / +9.4 pp at picks 2 / 3 and nothing at pick 0. That
  is the turn-around repair. The v2 weights add their gain at pick 0 (v2_snake vs v1_snake +16.1 pp at pick 0).
- Base (F3): the Dec 3 collapse reproduces exactly where it was measured. v1_myopic (= learned_base_builder) under
  tuned play wins 19.6% at pick 3, versus 36.7% at pick 0. SnakeSetup brings pick 3 to 29.6% (+10.0 pp [+2.1, +17.5]).
  Under MCTS play the pick-3 change is -7.1 pp, and pooled over the three play families the fix is +1.7 pp
  [-2.4, +5.7]. The pre-registered (pooled) test fails, and the turn-around repair is specific to the play family.

**Downstream (F1, room play).** v2_snake vs v1_myopic:

| metric | v1_myopic | v2_snake |
|---|---|---|
| foreign-island reach (+2 VP) | 47.1% | 58.1% |
| first paid ship (round) | 11.8 | 10.1 |
| VP at round 19 | 7.32 | 7.83 |
| gold cards | 0.84 | 1.18 |
| Largest Army | 28.4% | 30.8% |

Setup pips are equal (18.7 vs 18.8). v2 buys breadth, ore+grain and expansion room, not dots. Under MCTS play the
island-reach gain shrinks (42.7% -> 49.8%), which matches the interaction. The generic setup takes more raw pips
(21.6) and Lumber+Wool (10.4 vs 6.2) but reaches islands least (31%). The learned setups trade Lumber/Wool for
Ore/Grain (7.0 -> ~10 pips).

**Recommendation (user decides).** `seafarers-builder-v2` + SeaSnakeSetup (`sxpns_v2_snake__room`) is a candidate for
the Seafarers-only room Builder: +58 Elo over the current room setup under room play, and it passed the pre-registered
rule. It still needs a holdout run before promotion. Base SnakeSetup stays an option, not a default. It helps
tuned / classic play (+34 / +39 Elo) and fixes the tuned last-pick collapse, but it is null with MCTS. For the room MCTS
the setup source matters about half as much as for Builder play.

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

## Results

### Implementation checks

SnakeSetup decision time (setup phase of 50 boards per row, all four seats the same bot, 4p; ms):

| bot | decision kind | decisions | median ms | p95 ms | max ms |
|---|---|---|---|---|---|
| seafarers v2_snake | snake | 150 | 3.4 | 5.2 | 18.4 |
| seafarers v2_snake | second | 200 | 14.5 | 17.0 | 21.5 |
| seafarers v2_snake | pair | 50 | 1.6 | 1.7 | 1.8 |
| seafarers v1_snake | snake | 150 | 3.4 | 5.3 | 5.9 |
| seafarers v1_snake | second | 200 | 14.7 | 17.2 | 18.1 |
| seafarers v1_snake | pair | 50 | 1.6 | 1.7 | 1.8 |
| seafarers v2_myopic | myopic | 200 | 18.9 | 21.6 | 21.9 |
| seafarers v2_myopic | second | 200 | 14.9 | 17.4 | 18.0 |
| base v1_snake | snake | 150 | 2.2 | 3.0 | 3.1 |
| base v1_snake | second | 200 | 0.5 | 0.5 | 0.6 |
| base v1_snake | pair | 50 | 0.6 | 0.6 | 0.6 |

Lookahead picks (snake / pair) are under 10 ms: Seafarers median 3.4 ms, p95 5.2 ms; Base median 2.2 ms. Seafarers `second` / `myopic` picks score each legal vertex with the exact reference features (the LearnedSetup rule, about 15-19 ms, the same work the room's LearnedSetup already does). They are above the 10 ms target; a vectorized second pick would bring them down but would no longer be decision-identical to LearnedSetup.

Tests: `tests/test_seafarers_base_sxp.py` (27 tests: v2 weights load / selection, SeaPairScorer = reference features < 1e-9, v1 myopic rule = LearnedSetup decision-for-decision, determinism, speed, Seat-3 best-pair and snake lookahead, Base turn-around pair, SetupComposite setup-invariance across every P of both modes, frozen bots load only unchanged modules, fresh seeds, box-score metrics). All pass, together with the C&K v2, factorial, anatomy, initial placement and decouple suites (native extension built locally, not committed).

Runs: `work/seafarers-base-sxp-20261205/runs/` (tree 45a6af1). Analysis: `results/decouple-*`, `results/factorial-*` (analysis code 8677224 + table script). F2 uses 180 boards x 4 rotations = 720 games (see the pre-registration). Seating is cyclic_windows, so each (cell, position) meets one opponent set per board rotation. The raw per-position gains are opponent-confounded; the opponent-adjusted column (decouple, S x position) is the cleaner read.

### F1 New Shores 4p, S x P (1,440 games on 240 boards = 5,760 seat-games)

Cells (1,440 games; each cell 960 seat-games). Raw win % = wins / seat-games; luck-adjusted strength = conditional-logit theta (luck pseudo-outcomes), centred, in Elo.

| cell (S / P) | seat-games | raw win % | luck-adj. strength Elo [95%] | model win share % |
|---|---|---|---|---|
| generic / room | 960 | 12.8 | -133 [-167, -104] | 13.9 |
| generic / mcts | 960 | 21.0 | -40 [-63, -20] | 20.8 |
| v1_myopic / room | 960 | 25.1 | +8 [-14, +28] | 24.8 |
| v1_myopic / mcts | 960 | 28.2 | +41 [+22, +61] | 28.4 |
| v2_snake / room | 960 | 30.9 | +65 [+45, +85] | 31.1 |
| v2_snake / mcts | 960 | 31.9 | +60 [+41, +79] | 30.4 |

Main effects (1,440 games). Raw win % per level = mean of its cells' raw win rates (1,920 seat-games per S level); luck-adjusted Elo and equal-table win share (AME_sym) from `measure decouple --luck` (board bootstrap 2000; variance reduction vs raw outcomes 1.17x).

| factor: b vs a | raw win % a -> b | raw diff pp | luck-adj. Elo (b - a) [95%] | luck-adj. win share pp [95%] |
|---|---|---|---|---|
| S: v1_myopic vs generic | 16.9 -> 26.7 | +9.7 | +111 [+80, +144] | +10.0 [+7.7, +12.3] |
| S: v2_snake vs generic | 16.9 -> 31.4 | +14.5 | +149 [+121, +181] | +12.6 [+10.7, +14.5] |
| S: v2_snake vs v1_myopic | 26.7 -> 31.4 | +4.7 | +38 [+16, +61] | +3.9 [+1.7, +6.0] |
| P: mcts vs room | 23.0 -> 27.0 | +4.1 | +40 [+23, +58] | +4.1 [+2.4, +5.7] |

Setup gain under each play policy (1,440 games; each S x P cell 960 seat-games): raw win % of the two cells, luck-adjusted Elo, model win-share pp (factorial).

| S: b vs a | P | raw win % a -> b | luck-adj. Elo [95%] | model win share pp [95%] |
|---|---|---|---|---|
| v1_myopic vs generic | room | 12.8 -> 25.1 | +141 [+97, +189] | +10.9 [+7.3, +14.6] |
| v1_myopic vs generic | mcts | 21.0 -> 28.2 | +81 [+51, +114] | +7.6 [+3.6, +11.4] |
| v2_snake vs generic | room | 12.8 -> 30.9 | +199 [+157, +246] | +17.2 [+13.5, +20.8] |
| v2_snake vs generic | mcts | 21.0 -> 31.9 | +100 [+68, +133] | +9.6 [+5.8, +13.2] |
| v2_snake vs v1_myopic | room | 25.1 -> 30.9 | +58 [+28, +89] | +6.3 [+2.5, +10.0] |
| v2_snake vs v1_myopic | mcts | 28.2 -> 31.9 | +19 [-10, +48] | +2.0 [-1.6, +5.9] |

Interaction contrasts (1,440 games): (S gain under P2) - (S gain under P1). Raw = difference of raw win-rate gains; luck-adj. Elo from `decouple --luck`; model pp from the factorial win model (board bootstrap 2000).

| S pair (b vs a) | P pair (P2 vs P1) | raw pp | luck-adj. Elo [95%] | luck-adj. log-odds [95%] | model pp [95%] |
|---|---|---|---|---|---|
| v1_myopic vs generic | mcts vs room | -5.1 | -60 [-108, -14] | -0.345 [-0.623, -0.078] | -3.3 [-8.0, +1.3] |
| v2_snake vs generic | mcts vs room | -7.3 | -99 [-148, -51] | -0.568 [-0.851, -0.296] | -7.6 [-12.2, -3.0] |
| v2_snake vs v1_myopic | mcts vs room | -2.2 | -39 [-80, -0] | -0.223 [-0.461, -0.001] | -4.3 [-9.1, +0.6] |

Variance of cell strengths (1,440 games): `decouple` luck-adjusted, debiased for sampling noise (position = seat-order component); factorial two-way ANOVA of the fitted (raw-outcome) cell log-odds, S / P / SxP only, board bootstrap 95%.

| source | decouple debiased share | SD Elo | factorial ANOVA share [95%] |
|---|---|---|---|
| S | 78.0% | 63 | 82.4% [67.3, 91.8] |
| P | 7.7% | 20 | 8.8% [2.6, 19.3] |
| SxP | 7.2% | 19 | 8.8% [2.7, 19.6] |
| position | 7.1% | 19 | - |

Win rate by setup pick position (0 = first pick, 3 = last pick / turn-around; 1,440 games, 1,440 seat-games per position, 240 per cell and position; fair share 25%). Raw rates, board bootstrap 95%.

| position | all cells | generic / room | generic / mcts | v1_myopic / room | v1_myopic / mcts | v2_snake / room | v2_snake / mcts |
|---|---|---|---|---|---|---|---|
| 0 | 26.2 [23.8, 28.5] | 17.5 (n=240) | 21.2 (n=240) | 19.2 (n=240) | 26.7 (n=240) | 32.5 (n=240) | 40.0 (n=240) |
| 1 | 28.3 [26.1, 30.6] | 14.6 (n=240) | 23.3 (n=240) | 24.6 (n=240) | 30.8 (n=240) | 38.3 (n=240) | 38.3 (n=240) |
| 2 | 24.6 [22.3, 26.8] | 10.8 (n=240) | 21.2 (n=240) | 32.5 (n=240) | 28.7 (n=240) | 27.5 (n=240) | 26.7 (n=240) |
| 3 | 20.9 [18.8, 23.0] | 8.3 (n=240) | 18.3 (n=240) | 24.2 (n=240) | 26.7 (n=240) | 25.4 (n=240) | 22.5 (n=240) |

Setup gain by pick position (raw win-rate difference b - a, pp, 1,440 games; pooled over P = 480 vs 480 seat-games per position), board bootstrap 95%; opponent-adjusted = conditional logit with S x position (`decouple`), AME pp.

| S: b vs a | position | P=room raw pp | P=mcts raw pp | pooled raw pp [95%] | opponent-adj. pp [95%] |
|---|---|---|---|---|---|
| v1_myopic vs generic | 0 | +1.7 | +5.4 | +3.5 [-1.9, +9.2] | +5.3 [-1.3, +10.9] |
| v1_myopic vs generic | 1 | +10.0 | +7.5 | +8.8 [+3.1, +14.0] | +12.1 [+7.1, +15.9] |
| v1_myopic vs generic | 2 | +21.7 | +7.5 | +14.6 [+9.0, +19.8] | +12.9 [+7.5, +16.7] |
| v1_myopic vs generic | 3 | +15.8 | +8.3 | +12.1 [+7.1, +17.1] | +7.2 [+1.1, +12.0] |
| v2_snake vs generic | 0 | +15.0 | +18.8 | +16.9 [+10.6, +22.9] | +7.8 [+1.2, +13.0] |
| v2_snake vs generic | 1 | +23.8 | +15.0 | +19.4 [+13.3, +25.2] | +14.1 [+10.3, +17.1] |
| v2_snake vs generic | 2 | +16.7 | +5.4 | +11.0 [+5.6, +16.3] | +13.1 [+8.3, +17.0] |
| v2_snake vs generic | 3 | +17.1 | +4.2 | +10.6 [+5.8, +15.6] | +11.8 [+6.8, +15.9] |
| v2_snake vs v1_myopic | 0 | +13.3 | +13.3 | +13.3 [+7.3, +19.0] | +2.9 [-4.1, +8.6] |
| v2_snake vs v1_myopic | 1 | +13.8 | +7.5 | +10.6 [+4.4, +16.9] | +3.3 [-2.9, +8.5] |
| v2_snake vs v1_myopic | 2 | -5.0 | -2.1 | -3.5 [-9.4, +2.7] | +0.5 [-6.8, +6.6] |
| v2_snake vs v1_myopic | 3 | +1.2 | -4.2 | -1.5 [-7.1, +4.0] | +6.1 [-0.4, +11.1] |

Downstream metrics per cell (means over 960 seat-games per cell, 1,440 games). LR / LA = holder at the end; foreign island = settled an island other than its home (+2 VP); *1st ship round = own-round index of the first paid ship, seats that built one. 

| cell (S / P) | raw win % | VP r19 | game turns | setup pips | L+W pips | O+G pips | foreign island % | 1st ship round* | ships built | gold cards | LR % | LA % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| generic / room | 12.8 | 6.62 | 98.9 | 21.6 | 10.4 | 7.0 | 31.2 | 13.1 | 4.29 | 0.56 | 27.1 | 20.4 |
| generic / mcts | 21.0 | 6.91 | 98.8 | 21.5 | 10.2 | 7.0 | 28.2 | 15.3 | 2.53 | 0.32 | 35.1 | 14.6 |
| v1_myopic / room | 25.1 | 7.32 | 98.1 | 18.8 | 6.2 | 10.2 | 47.1 | 11.8 | 3.14 | 0.84 | 17.4 | 28.4 |
| v1_myopic / mcts | 28.2 | 7.38 | 97.4 | 18.7 | 6.3 | 9.8 | 42.7 | 12.5 | 2.33 | 0.90 | 27.6 | 17.4 |
| v2_snake / room | 30.9 | 7.83 | 97.0 | 18.7 | 6.2 | 9.9 | 58.1 | 10.1 | 3.09 | 1.18 | 15.5 | 30.8 |
| v2_snake / mcts | 31.9 | 7.75 | 97.9 | 18.4 | 6.2 | 9.7 | 49.8 | 11.2 | 2.47 | 1.07 | 27.3 | 18.4 |

### F2 New Shores 4p, setup ingredient ablation (P = room) (720 games on 180 boards = 2,880 seat-games)

Cells (720 games; each cell 720 seat-games). Raw win % = wins / seat-games; luck-adjusted strength = conditional-logit theta (luck pseudo-outcomes), centred, in Elo.

| cell (S / P) | seat-games | raw win % | luck-adj. strength Elo [95%] | model win share % |
|---|---|---|---|---|
| v1_myopic / room | 720 | 18.9 | -57 [-84, -33] | 20.2 |
| v1_snake / room | 720 | 26.5 | +16 [-5, +35] | 26.2 |
| v2_myopic / room | 720 | 23.2 | -6 [-28, +15] | 23.7 |
| v2_snake / room | 720 | 31.4 | +48 [+28, +69] | 29.6 |

Main effects (720 games). Raw win % per level = mean of its cells' raw win rates (1,440 seat-games per S level); luck-adjusted Elo and equal-table win share (AME_sym) from `measure decouple --luck` (board bootstrap 2000; variance reduction vs raw outcomes 1.10x).

| factor: b vs a | raw win % a -> b | raw diff pp | luck-adj. Elo (b - a) [95%] | luck-adj. win share pp [95%] |
|---|---|---|---|---|
| weights: v2 vs v1 | 22.7 -> 27.3 | +4.6 | +41 [+15, +68] | +4.2 [+1.6, +6.6] |
| first-pick rule: snake vs myopic | 21.0 -> 29.0 | +7.9 | +64 [+39, +91] | +6.2 [+3.9, +8.5] |

(F2: S = weights v1 / v2, P = first-pick rule myopic / snake.)

Interaction contrasts (720 games): (S gain under P2) - (S gain under P1). Raw = difference of raw win-rate gains; luck-adj. Elo from `decouple --luck`; model pp from the factorial win model (board bootstrap 2000).

| S pair (b vs a) | P pair (P2 vs P1) | raw pp | luck-adj. Elo [95%] | luck-adj. log-odds [95%] | model pp [95%] |
|---|---|---|---|---|---|
| v2 vs v1 | snake vs myopic | +0.6 | -18 [-65, +28] | -0.105 [-0.376, +0.162] | - |

Variance of cell strengths (720 games): `decouple` luck-adjusted, debiased for sampling noise (position = seat-order component); factorial two-way ANOVA of the fitted (raw-outcome) cell log-odds, S / P / SxP only, board bootstrap 95%.

| source | decouple debiased share | SD Elo | factorial ANOVA share [95%] |
|---|---|---|---|
| S | 22.9% | 20 | - |
| P | 57.3% | 31 | - |
| SxP | 0.0% | 0 | - |
| position | 19.8% | 18 | - |

Win rate by setup pick position (0 = first pick, 3 = last pick / turn-around; 720 games, 720 seat-games per position, 180 per cell and position; fair share 25%). Raw rates, board bootstrap 95%.

| position | all cells | v1_myopic / room | v1_snake / room | v2_myopic / room | v2_snake / room |
|---|---|---|---|---|---|
| 0 | 30.1 [26.7, 33.8] | 26.1 (n=180) | 24.4 (n=180) | 29.4 (n=180) | 40.6 (n=180) |
| 1 | 25.4 [22.2, 28.6] | 17.8 (n=180) | 30.0 (n=180) | 24.4 (n=180) | 29.4 (n=180) |
| 2 | 22.8 [19.7, 26.0] | 13.3 (n=180) | 23.9 (n=180) | 21.1 (n=180) | 32.8 (n=180) |
| 3 | 21.7 [18.3, 25.0] | 18.3 (n=180) | 27.8 (n=180) | 17.8 (n=180) | 22.8 (n=180) |

Setup gain by pick position (raw win-rate difference b - a, pp, 720 games; pooled over P = 180 vs 180 seat-games per position), board bootstrap 95%; opponent-adjusted = conditional logit with S x position (`decouple`), AME pp.

| S: b vs a | position | P=room raw pp | pooled raw pp [95%] |
|---|---|---|---|
| v1_snake vs v1_myopic | 0 | -1.7 | -1.7 [-8.9, +6.1] |
| v1_snake vs v1_myopic | 1 | +12.2 | +12.2 [+3.9, +20.6] |
| v1_snake vs v1_myopic | 2 | +10.6 | +10.6 [+2.8, +18.9] |
| v1_snake vs v1_myopic | 3 | +9.4 | +9.4 [+1.1, +17.8] |
| v2_myopic vs v1_myopic | 0 | +3.3 | +3.3 [-6.1, +12.2] |
| v2_myopic vs v1_myopic | 1 | +6.7 | +6.7 [-0.6, +15.0] |
| v2_myopic vs v1_myopic | 2 | +7.8 | +7.8 [+0.6, +15.0] |
| v2_myopic vs v1_myopic | 3 | -0.6 | -0.6 [-7.8, +7.2] |
| v2_snake vs v1_myopic | 0 | +14.4 | +14.4 [+5.0, +23.3] |
| v2_snake vs v1_myopic | 1 | +11.7 | +11.7 [+2.2, +20.6] |
| v2_snake vs v1_myopic | 2 | +19.4 | +19.4 [+10.6, +27.8] |
| v2_snake vs v1_myopic | 3 | +4.4 | +4.4 [-3.3, +11.7] |
| v2_myopic vs v1_snake | 0 | +5.0 | +5.0 [-4.4, +13.9] |
| v2_myopic vs v1_snake | 1 | -5.6 | -5.6 [-14.4, +3.9] |
| v2_myopic vs v1_snake | 2 | -2.8 | -2.8 [-11.1, +5.6] |
| v2_myopic vs v1_snake | 3 | -10.0 | -10.0 [-18.3, -1.7] |
| v2_snake vs v1_snake | 0 | +16.1 | +16.1 [+7.2, +25.0] |
| v2_snake vs v1_snake | 1 | -0.6 | -0.6 [-10.0, +8.9] |
| v2_snake vs v1_snake | 2 | +8.9 | +8.9 [+0.0, +17.2] |
| v2_snake vs v1_snake | 3 | -5.0 | -5.0 [-13.9, +3.3] |
| v2_snake vs v2_myopic | 0 | +11.1 | +11.1 [+1.1, +21.1] |
| v2_snake vs v2_myopic | 1 | +5.0 | +5.0 [-3.9, +12.8] |
| v2_snake vs v2_myopic | 2 | +11.7 | +11.7 [+1.7, +20.6] |
| v2_snake vs v2_myopic | 3 | +5.0 | +5.0 [-2.8, +12.2] |

Downstream metrics per cell (means over 720 seat-games per cell, 720 games). LR / LA = holder at the end; foreign island = settled an island other than its home (+2 VP); *1st ship round = own-round index of the first paid ship, seats that built one. 

| cell (S / P) | raw win % | VP r19 | game turns | setup pips | L+W pips | O+G pips | foreign island % | 1st ship round* | ships built | gold cards | LR % | LA % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1_myopic / room | 18.9 | 6.96 | 99.1 | 18.6 | 6.7 | 9.4 | 46.4 | 11.7 | 3.57 | 0.72 | 24.4 | 18.8 |
| v1_snake / room | 26.5 | 7.57 | 99.1 | 18.8 | 6.5 | 9.6 | 54.2 | 10.1 | 3.34 | 1.10 | 25.0 | 20.8 |
| v2_myopic / room | 23.2 | 7.01 | 99.1 | 18.4 | 7.2 | 8.7 | 44.7 | 12.4 | 3.18 | 0.81 | 23.9 | 24.7 |
| v2_snake / room | 31.4 | 7.66 | 99.1 | 19.2 | 7.0 | 9.4 | 54.0 | 11.1 | 3.38 | 0.92 | 25.8 | 26.5 |

### F3 Base 4p, S x P (1,440 games on 240 boards = 5,760 seat-games)

Cells (1,440 games; each cell 960 seat-games). Raw win % = wins / seat-games; luck-adjusted strength = conditional-logit theta (luck pseudo-outcomes), centred, in Elo.

| cell (S / P) | seat-games | raw win % | luck-adj. strength Elo [95%] | model win share % |
|---|---|---|---|---|
| v1_myopic / tuned | 960 | 29.3 | +34 [+14, +53] | 28.3 |
| v1_myopic / mcts | 960 | 23.8 | -4 [-21, +13] | 23.8 |
| v1_myopic / classic | 960 | 17.7 | -65 [-88, -44] | 19.0 |
| v1_snake / tuned | 960 | 35.2 | +68 [+51, +86] | 32.7 |
| v1_snake / mcts | 960 | 22.5 | -8 [-25, +10] | 23.2 |
| v1_snake / classic | 960 | 21.6 | -26 [-45, -7] | 22.1 |

Main effects (1,440 games). Raw win % per level = mean of its cells' raw win rates (2,880 seat-games per S level); luck-adjusted Elo and equal-table win share (AME_sym) from `measure decouple --luck` (board bootstrap 2000; variance reduction vs raw outcomes 1.19x).

| factor: b vs a | raw win % a -> b | raw diff pp | luck-adj. Elo (b - a) [95%] | luck-adj. win share pp [95%] |
|---|---|---|---|---|
| S: v1_snake vs v1_myopic | 23.6 -> 26.4 | +2.8 | +23 [+6, +41] | +2.4 [+0.6, +4.2] |
| P: mcts vs tuned | 32.2 -> 23.1 | -9.1 | -57 [-76, -38] | -6.6 [-9.1, -4.3] |
| P: classic vs tuned | 32.2 -> 19.6 | -12.6 | -96 [-119, -74] | -11.7 [-14.9, -8.8] |
| P: classic vs mcts | 23.1 -> 19.6 | -3.5 | -39 [-60, -19] | -4.5 [-7.0, -2.1] |

Setup gain under each play policy (1,440 games; each S x P cell 960 seat-games): raw win % of the two cells, luck-adjusted Elo, model win-share pp (factorial).

| S: b vs a | P | raw win % a -> b | luck-adj. Elo [95%] | model win share pp [95%] |
|---|---|---|---|---|
| v1_snake vs v1_myopic | tuned | 29.3 -> 35.2 | +34 [+6, +64] | +4.4 [+0.5, +8.2] |
| v1_snake vs v1_myopic | mcts | 23.8 -> 22.5 | -4 [-30, +23] | -0.6 [-4.0, +2.8] |
| v1_snake vs v1_myopic | classic | 17.7 -> 21.6 | +39 [+9, +72] | +3.1 [+0.0, +6.2] |

Interaction contrasts (1,440 games): (S gain under P2) - (S gain under P1). Raw = difference of raw win-rate gains; luck-adj. Elo from `decouple --luck`; model pp from the factorial win model (board bootstrap 2000).

| S pair (b vs a) | P pair (P2 vs P1) | raw pp | luck-adj. Elo [95%] | luck-adj. log-odds [95%] | model pp [95%] |
|---|---|---|---|---|---|
| v1_snake vs v1_myopic | mcts vs tuned | -7.2 | -38 [-74, -2] | -0.218 [-0.425, -0.013] | -5.0 [-9.7, -0.4] |
| v1_snake vs v1_myopic | classic vs tuned | -2.1 | +5 [-37, +47] | +0.029 [-0.215, +0.273] | -1.3 [-6.2, +3.8] |
| v1_snake vs v1_myopic | classic vs mcts | +5.1 | +43 [+3, +85] | +0.247 [+0.016, +0.487] | +3.7 [-0.8, +8.1] |

Variance of cell strengths (1,440 games): `decouple` luck-adjusted, debiased for sampling noise (position = seat-order component); factorial two-way ANOVA of the fitted (raw-outcome) cell log-odds, S / P / SxP only, board bootstrap 95%.

| source | decouple debiased share | SD Elo | factorial ANOVA share [95%] |
|---|---|---|---|
| S | 5.7% | 11 | 6.7% [0.1, 22.6] |
| P | 76.1% | 39 | 87.8% [68.1, 96.7] |
| SxP | 2.9% | 8 | 5.4% [0.6, 20.3] |
| position | 15.3% | 17 | - |

Win rate by setup pick position (0 = first pick, 3 = last pick / turn-around; 1,440 games, 1,440 seat-games per position, 240 per cell and position; fair share 25%). Raw rates, board bootstrap 95%.

| position | all cells | v1_myopic / tuned | v1_myopic / mcts | v1_myopic / classic | v1_snake / tuned | v1_snake / mcts | v1_snake / classic |
|---|---|---|---|---|---|---|---|
| 0 | 30.1 [27.1, 33.2] | 36.7 (n=240) | 27.9 (n=240) | 22.1 (n=240) | 37.1 (n=240) | 27.5 (n=240) | 29.2 (n=240) |
| 1 | 25.5 [23.1, 28.1] | 32.9 (n=240) | 19.6 (n=240) | 18.8 (n=240) | 39.2 (n=240) | 23.3 (n=240) | 19.2 (n=240) |
| 2 | 23.3 [20.8, 25.8] | 27.9 (n=240) | 22.1 (n=240) | 14.2 (n=240) | 35.0 (n=240) | 20.8 (n=240) | 20.0 (n=240) |
| 3 | 21.1 [18.7, 23.5] | 19.6 (n=240) | 25.4 (n=240) | 15.8 (n=240) | 29.6 (n=240) | 18.3 (n=240) | 17.9 (n=240) |

Setup gain by pick position (raw win-rate difference b - a, pp, 1,440 games; pooled over P = 720 vs 720 seat-games per position), board bootstrap 95%; opponent-adjusted = conditional logit with S x position (`decouple`), AME pp.

| S: b vs a | position | P=tuned raw pp | P=mcts raw pp | P=classic raw pp | pooled raw pp [95%] | opponent-adj. pp [95%] |
|---|---|---|---|---|---|---|
| v1_snake vs v1_myopic | 0 | +0.4 | -0.4 | +7.1 | +2.4 [-2.8, +7.8] | +0.0 [-6.2, +5.5] |
| v1_snake vs v1_myopic | 1 | +6.2 | +3.8 | +0.4 | +3.5 [-1.0, +8.1] | +2.8 [-1.8, +6.8] |
| v1_snake vs v1_myopic | 2 | +7.1 | -1.2 | +5.8 | +3.9 [-0.4, +8.1] | +4.6 [-0.1, +8.7] |
| v1_snake vs v1_myopic | 3 | +10.0 | -7.1 | +2.1 | +1.7 [-2.4, +5.7] | +2.5 [-2.8, +7.2] |

Downstream metrics per cell (means over 960 seat-games per cell, 1,440 games). LR / LA = holder at the end; setup port = a setup settlement on a port; used a port = at least one 3:1 / 2:1 bank trade. 

| cell (S / P) | raw win % | VP r19 | game turns | setup pips | O+G pips | LR % | LA % | setup port % | used a port % | settlements built | cities built |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1_myopic / tuned | 29.3 | 6.46 | 80.8 | 19.8 | 8.6 | 20.4 | 37.3 | 23.6 | 36.6 | 1.62 | 1.34 |
| v1_myopic / mcts | 23.8 | 6.15 | 80.1 | 19.7 | 8.5 | 30.7 | 10.7 | 23.4 | 30.6 | 2.02 | 1.40 |
| v1_myopic / classic | 17.7 | 5.80 | 79.9 | 19.7 | 8.3 | 23.4 | 17.7 | 23.1 | 31.4 | 1.75 | 1.11 |
| v1_snake / tuned | 35.2 | 6.84 | 79.2 | 20.0 | 8.8 | 22.7 | 35.9 | 25.0 | 38.8 | 1.80 | 1.50 |
| v1_snake / mcts | 22.5 | 6.20 | 79.1 | 19.8 | 8.5 | 30.6 | 13.8 | 24.9 | 29.9 | 1.96 | 1.37 |
| v1_snake / classic | 21.6 | 5.76 | 80.4 | 19.8 | 8.6 | 20.4 | 18.8 | 24.4 | 31.8 | 1.82 | 1.17 |
