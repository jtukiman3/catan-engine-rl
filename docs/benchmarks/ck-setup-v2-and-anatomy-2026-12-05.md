# C&K setup v2 + polar setup anatomy (2026-12-05)

Branch `ck-setup-and-anatomy` (from `bias-decoupling-suite` @ 198f4a9).

## Summary

- **C&K setup v2 works, but only as the full package.** `ck_v2_snake` ('ck-builder-v2' weights + SnakeSetup) beats
  the frozen room bot `ck_room_builder_full` at 4p by **+0.209 log-odds [+0.085, +0.339] = +36 Elo** (luck-adjusted
  conditional logit; raw win rate 29.7% vs 22.9%, +6.9 pp [+3.3, +10.4]) and at 3p by **+0.315 [+0.129, +0.507] =
  +55 Elo** (34.7% vs 27.2%). It passes the pre-registered rule (4p CI above zero, 3p not negative). At 4p neither
  ingredient helps alone (v1_snake +3 Elo, v2_myopic -2 Elo, both CIs straddle 0; interaction +36 Elo [+3, +68]). At
  3p each ingredient alone already gives the whole gain (v1_snake +59, v2_myopic +56, v2_snake +55 Elo;
  interaction -60 Elo [-101, -16]), so the two fixes overlap there rather than adding up.
- **The gain carries over to MCTS play with no interaction (D3).** S main effect (v2_snake - v1_myopic) +66 Elo
  [+45, +89]; under full-stack play +71 Elo, under MCTS +61 Elo [+27, +99]; S x P -10 Elo [-53, +33]. MCTS's
  Attack #1 city-loss rate falls from 48.3% to 37.0%.
- **The mechanism is the barbarian cliff.** v2_snake loses a city at Attack #1 in 25.6% of seat-games vs 38.6% for
  the control at 4p (24.6% vs 31.5% at 3p). It holds the knight trio 92-95% of the time, gets a larger Turn-0
  {wool, ore, grain} hand (1.58 vs 1.30 at 4p) and takes ports 42% vs 12% of the time, at -1.4 dots of
  total production. In the anatomy KHB, the city/starting-hand block alone accounts for 97% (4p) and 105% (3p) of
  the v2 - v1 weights effect.
- **Snake lookahead removes the Settlement/City swap at the turn-around seat**: 0.0% swap error under the
  arm's own weights at the last pick position (LearnedSetup control: 41% at 4p, 44% at 3p). Earlier seats
  still "swap" 20-78% of the time, as they should: by their second pick the better city spot is usually gone.
- **Base probe (D4): 3p positive, 4p null.** `base_v1_snake` beats `learned_base_builder` at 3p by +35 Elo
  [+5, +68] and `port_route_tuned` by +42 Elo [+11, +71], but at 4p it is +9 Elo [-16, +35] / +7 [-19, +33].
  It is not a room candidate under the pre-registered rule.
- **Anatomy: breadth (which resources you touch) is the biggest block in every data set**, then dots and resource
  mix. The city/starting-hand role is 17-24% of setup signal in C&K and 1-4% in Base. In C&K, the linear conditional
  logit is close to sufficient: a full quadratic model adds at most +6 millinats/game (0-4%). One supervised
  direction (PLS d=1) keeps 70-84% of the gain. Base openings are more nonlinear: quadratic terms add +7 to +19
  millinats/game (8-34%).
- Seat bias: C&K keeps its last-picker tilt (4p last - first +40 Elo [+13, +70], 3p +44 [+18, +72]). The v2 gain
  does not differ by pick position beyond noise (S x position Wald p = 0.68 at 4p, 0.11 at 3p, 0.67 in D3), so
  SnakeSetup neither creates nor removes the U-shape / last-picker edge.
- Frozen controls: hash-identical in every run (`ck_room_builder_full` 2ec9594eb5e7, `ck_room_mcts`
  b85f5c30ae08, `port_route_tuned` 662b94543212, `learned_base_builder` c426ea1a0e49, `base_generic__tuned`
  cf58d41d3a76). All 4,920 games completed with box scores verified and no truncations.
  SnakeSetup costs 2.2-2.6 ms per snake decision (p95 2.7-3.7 ms, max 7.5 ms) and <1 ms for pair and second picks.

**Recommendation (user decides):** `ck_v2_snake` is the first C&K setup change that holds up at both
counts and under both play policies. It is a candidate for the Base + C&K room Builder (wrap the full stack's
play) and the room MCTS. Base SnakeSetup should stay an option: 3p only, and 3p was already where
LearnedSetup underperformed.

## Pre-registration (committed before any D1-D4 game was played)

**Code.** `catan_engine.initial_placement_snake` (v2 features, exact vectorized `PairScorer`, `SnakeSetup`,
factories), `catan_engine.initial_placement_v2_fit` (extraction + board-grouped OOF fit), weights
`initial_placement_weights/ck-builder-v2.json`, `catan_engine.measure.setup_anatomy` (+ `measure setup-anatomy`).
No module loaded by an existing bot was edited, so `ck_room_builder`, `ck_room_builder_full`, `ck_room_mcts`,
`learned_ck_builder`, `learned_base_builder`, `port_route_tuned` (and `base_generic__tuned`) keep their policy
hashes (verified: 2ec9594eb5e7, b85f5c30ae08, 662b94543212, c426ea1a0e49, cf58d41d3a76 in the specs below equal
the pre-change values; `tests/test_ck_setup_v2.py::test_frozen_bots_load_only_unchanged_modules`).

**v2 weights** (fit before the runs, `results/fit-v2/FIT_V2.md`): 8,000 `ip-ck-builder` exploration games, 5-fold
board-grouped OOF conditional logit, ridge chosen out of fold, forward selection over feature groups keeping a
group only while its paired OOF gain has a board-bootstrap CI above zero. Kept: knight trio (`has_knight_trio`,
`min_wog_pips`), Turn-0 starting hand (`start_<resource>`), `start_wog_distinct`; dropped: commodity focus,
number shape. OOF gain over the refit v1 schema: +14.7 [+10.8, +18.5] millinats/game.

**Studies** (balanced_subsets, paired turns, random boards, seeds 20261205xx disjoint from every earlier spec):

| study | spec | arms | games |
|---|---|---|---|
| D1 | `ck-setup-v2-4p-2026-12-05` | ck_room_builder_full (= v1_myopic), ck_v1_snake, ck_v2_myopic, ck_v2_snake | 360 x 4 = 1,440 |
| D2 | `ck-setup-v2-3p-2026-12-05` | same 4 at 3p | 320 x 3 = 960 |
| D3 | `ck-setup-v2-play-transfer-4p-2026-12-05` | {v1_myopic, v2_snake} x {full, mcts} | 240 x 4 = 960 |
| D4a | `base-snake-setup-3p-2026-12-05` | port_route_tuned, learned_base_builder, base_v1_snake | 200 x 3 = 600 |
| D4b | `base-snake-setup-4p-2026-12-05` | base_generic__tuned, port_route_tuned, learned_base_builder, base_v1_snake | 240 x 4 = 960 |

**Primary contrasts** (conditional logit log-odds / Elo with board-cluster bootstrap 95% CIs, `measure decouple
--luck`): D1/D2 `v2_snake - v1_myopic`, plus weights (v2 - v1) and lookahead (snake - myopic) main effects and their
interaction; D3 S main effect, P main effect and S x P; D4 `base_v1_snake - learned_base_builder` and
`- port_route_tuned`. Decision rule: a setup arm is a candidate for the room only if its gain over the frozen
control has a CI above zero in the 4p study and is not negative at 3p. Secondary: Attack #1 city-loss rate,
early city wipes, `has_knight_trio`, `start_wog_count`, Settlement/City swap error, seat-bias L1/L2 shift,
`measure setup-anatomy` blocks, `experiments dynamics`.

## Results

### v2 weights (fit, `results/fit-v2/FIT_V2.md`)

8,000 exploration games (32,000 seat openings), 5-fold board-grouped OOF conditional logit, ridge chosen out of
fold (lambda = 10 on standardized features in every set):

| feature set | OOF gain (millinats/game over uniform) | vs v1 [board 95%] |
|---|---|---|
| v1 schema (refit) | 155.1 | - |
| + starting hand (`start_<r>`) | 161.9 | +6.7 [+4.2, +9.3] |
| + `start_wog_distinct` | 162.2 | +7.1 [+4.5, +9.6] |
| + knight trio (`has_knight_trio`, `min_wog_pips`) | 162.8 | +7.6 [+4.8, +10.2] |
| + commodity focus | 156.1 | +0.9 [-0.1, +1.9] |
| + number shape (6/8, 2/3/11/12 pips) | 156.1 | +0.9 [-0.1, +2.0] |
| **selected: trio + start + start_wog** | **169.8** | **+14.7 [+10.8, +18.5]** |

Attack #1 city loss (seats in the 84.8% of games where Catan lost A1): OOF log loss 0.689 (base rate) -> 0.620
(v1 features) -> 0.581 (v2 features). Loss rate by Turn-0 {wool, ore, grain} kinds held: 0: 80.9%, 1: 63.3%,
2: 40.4%, 3: 6.5% (exploration play).

### D1 / D2: 2 x 2 setup factorial (luck-adjusted conditional logit, board bootstrap 2000)

| contrast (Elo, 95%) | 4p (1,440 games) | 3p (960 games) |
|---|---|---|
| v1_snake - control | +3 [-22, +28] | +59 [+28, +89] |
| v2_myopic - control | -2 [-26, +21] | +56 [+23, +89] |
| **v2_snake - control** | **+36 [+15, +59]** | **+55 [+22, +88]** |
| weights main effect (v2 - v1) | +16 [-1, +32] | +26 [+4, +48] |
| lookahead main effect (snake - myopic) | +21 [+5, +37] | +29 [+8, +50] |
| interaction | +36 [+3, +68] (synergy) | -60 [-101, -16] (overlap) |
| raw win rate control / v1_snake / v2_myopic / v2_snake | 22.9 / 24.3 / 23.1 / 29.7% | 27.2 / 36.5 / 34.9 / 34.7% |

Dynamics (v2_snake - control, 4p): mean VP +0.77 [+0.50, +1.05], disaster losses -8.4 pp [-12.2, -4.9],
comebacks from 2 VP down +6.0 pp, Defender VP +0.15, metropolis VP +0.20 (all CIs exclude 0). At 3p: mean VP +0.54,
disaster losses -6.7 pp.

### D3: setup x play transfer (4p, 960 games)

| contrast | log-odds | Elo |
|---|---|---|
| S: v2_snake - v1_myopic (main) | +0.381 [+0.258, +0.514] | +66 [+45, +89] |
| P: full - mcts (main) | +0.419 [+0.310, +0.538] | +73 [+54, +93] |
| S x P | -0.059 [-0.303, +0.191] | -10 [-53, +33] |
| v2_snake - ck_room_builder_full (full play) | +0.411 [+0.268, +0.568] | +71 [+47, +99] |
| v2_snake_mcts - ck_room_mcts (MCTS play) | +0.351 [+0.156, +0.568] | +61 [+27, +99] |

Debiased variance shares: S 40%, P 49%, S x P 0%, position 10%.

### D4: Base SnakeSetup probe (all port_route_tuned play)

| contrast (Elo) | 3p (600 games) | 4p (960 games) |
|---|---|---|
| base_v1_snake - learned_base_builder | +35 [+5, +68] | +9 [-16, +35] |
| base_v1_snake - port_route_tuned | +42 [+11, +71] | +7 [-19, +33] |
| learned_base_builder - port_route_tuned | +7 [-28, +39] | -2 [-27, +25] |
| port_route_tuned - base_generic__tuned | - | +47 [+16, +77] |

### Attack #1 and swap diagnostics (`scripts/ck_setup_v2_diagnostics.py`)

| run / arm | A1 city loss | A1 loss given Catan lost | loss at A1 or A2 | knight trio | Turn-0 WOG kinds | dots | swap error at turn-around (own weights) |
|---|---|---|---|---|---|---|---|
| D1 control (v1 myopic) | 38.6% | 58.8% | 43.1% | 78.7% | 1.30 | 20.3 | 41% |
| D1 v1_snake | 34.9% | 53.2% | 39.5% | 81.9% | 1.36 | 19.9 | 0% |
| D1 v2_myopic | 31.5% | 48.0% | 36.2% | 84.6% | 1.48 | 19.7 | 34% |
| D1 v2_snake | **25.6%** | **39.0%** | 31.2% | 92.4% | 1.58 | 18.9 | **0%** |
| D2 control | 31.5% | 61.2% | 37.1% | 81.9% | 1.45 | 21.3 | 44% |
| D2 v2_snake | 24.6% | 46.8% | 31.4% | 95.1% | 1.70 | 20.0 | 0% |
| D3 ck_room_mcts | 48.3% | 64.2% | 52.7% | 75.8% | 1.31 | 20.2 | 40% |
| D3 v2_snake_mcts | 37.0% | 49.1% | 42.5% | 91.8% | 1.56 | 18.9 | 0% |

Catan lost Attack #1 in 65.6% (D1), 51.7% (D2) and 75.3% (D3) of games. Swap error = the two placements would
score higher with the city and the settlement exchanged, under the arm's own weights (v1 for v1 arms, v2 for v2
arms). The turn-around seat is the only one that can always realize the swap.

Raw win rate by pick position (first..last), D1: control 20.8 / 20.3 / 25.0 / 25.3%, v2_snake 24.2 / 27.8 / 31.4 /
35.6%. Pooled seat effects: 4p beta_lin +0.186 [+0.074, +0.300], beta_quad -0.013; 3p beta_lin +0.181, beta_quad
-0.074 [-0.182, +0.031]. The opponent-adjusted S x position gains are flat within noise (Wald p above).

### Setup anatomy (`measure setup-anatomy`; Shapley over setup blocks with position dummies as control)

OOF log-likelihood gain of all setup blocks and the exact Shapley split (millinats/game):

| data | games | all blocks | dots | breadth | res_mix | number | ports | city/start | spatial |
|---|---|---|---|---|---|---|---|---|---|
| explore Base 4p | 8,000 | 188.0 | 54.6 | 108.4 | 17.3 | 1.0 | 5.3 | 1.4 | - |
| explore C&K 4p (v2 rows, per-hex) | 8,000 | 170.8 | 36.9 | 60.7 | 25.1 | 2.8 | 4.1 | 41.1 | - |
| explore New Shores (random) | 4,000 | 241.5 | 23.1 | 127.6 | 60.8 | 0.3 | 3.2 | 0.2 | 26.4 |
| explore combined (random) | 2,000 | 180.4 | 42.4 | 73.4 | 22.0 | 1.2 | 2.8 | 28.1 | 10.5 |
| factorial Base 4p | 3,240 | 86.0 | 10.2 | 48.6 | 16.0 | 5.2 | 2.6 | 3.4 | - |
| factorial Base 3p | 4,320 | 52.2 | 5.9 | 39.9 | 8.2 | 3.2 | -5.4 | 0.4 | - |
| factorial C&K 4p | 2,160 | 96.9 | 6.3 | 41.9 | 19.5 | 4.4 | 1.4 | 23.4 | - |
| factorial C&K 3p | 2,160 | 73.2 | 5.2 | 33.1 | 23.3 | 0.2 | -5.2 | 16.6 | - |
| New Shores fast 4p (C1) | 1,440 | 82.8 | 4.6 | 66.6 | 6.8 | -0.5 | -1.8 | -1.1 | 8.2 |
| D1 C&K 4p | 1,440 | 42.1 | 3.4 | 8.1 | 7.6 | 2.6 | -7.7 | 28.0 | - |
| D2 C&K 3p | 960 | 38.5 | 15.2 | 9.4 | 3.1 | -1.9 | -3.1 | 15.7 | - |

In the exploration data (where openings vary widely), dots carry a fifth to a third of the signal. In tables of
strong setup bots, everyone has similar dots, so breadth, mix and the city role carry it. In the D runs, where
every arm already uses a learned setup, the city/start role becomes the largest block. Ports are slightly negative
OOF in several runs: they are traded for dots and over-fit in-sample.

Bottleneck (OOF millinats/game): explore C&K: linear index 167.8, PLS d=1 141.6, PLS d=2 + quadratic 158.7,
full quadratic 174.0 (+6.2); explore Base: 188.0 / 155.2 / 179.7 / 207.1 (+19.1); factorial C&K 4p: 96.9 / 67.7 /
89.4 / 97.7. A per-seat linear index is nearly sufficient in C&K; Base exploration openings have real nonlinearity
(diminishing returns per resource) that a quadratic term captures.

Dot equivalents (raw-unit full linear model, explore C&K v2 rows, holding the other polar features fixed): a 2:1
port matching your production is worth 2.2 dots, a 3:1 port 2.0, having both ore and grain 2.3, one more distinct
resource 1.3. The per-run tables (with board-bootstrap 95% CIs) are in the JSON under `anatomy_stored` and in
`results/anatomy-*/SETUP_ANATOMY.md`. Because breadth, trio and share features overlap, single exchange rates are
conditional and can change sign between data sets.

KHB (D1/D2): the weights contrast (v2 - v1) is mediated by the city/starting-hand block (97% at 4p, 105% at 3p) and
by all blocks together (96% / 106%). The lookahead contrast (snake - myopic) is only 30% / 66% mediated by all
blocks: the snake arms spend dots on pair structure (which vertex is the city) that the per-seat blocks only
partly summarize.

## Caveats

- One seed per study, pre-registered. The 3p interaction (overlap) and the 4p synergy differ in sign. The robust
  claim is about v2_snake vs control, not about either ingredient alone.
- SnakeSetup's opponent model assumes every opponent uses the same weights (myopic in round 1 except at the
  turn-around). It is still the best arm against myopic opponents and against itself, but other setups were not
  tested as opponents.
- v2 weights were fitted on exploration openings with the Aqueduct-only checkpoint's play, as v1 was. The
  evaluated arms play the full stack or MCTS.
- The full test suite was not run to completion (it exceeds the 10-minute background limit). Passed: the new tests
  (26) plus the initial-placement and decouple suites (60 tests in total).

## Reproduce

```
PYTHONPATH=src python -m catan_engine.initial_placement_v2_fit extract <ip-ck-builder run> --output rows.csv
PYTHONPATH=src python -m catan_engine.initial_placement_v2_fit fit rows.csv --output fit-v2 --export ck-builder-v2
PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/<spec>.json --workers 4
PYTHONPATH=src python -m catan_engine.measure decouple RUN --luck --factor-map fm.json
PYTHONPATH=src python -m catan_engine.measure setup-anatomy RUN_OR_CSV --out DIR
PYTHONPATH=src python scripts/ck_setup_v2_diagnostics.py RUN... --benchmark --out diag.json
```
Runs, logs and analysis outputs: `work/ck-setup-anatomy-20261205/{runs,results}` (not committed). Companion JSON:
`docs/benchmarks/ck-setup-v2-and-anatomy-2026-12-05.json`.
