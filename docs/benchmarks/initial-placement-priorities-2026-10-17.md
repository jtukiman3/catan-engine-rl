# Opening resource priorities by mode (initial placement, rung 1b)

Status: **3 of 6 conditions fitted, 17 October 2026** (Base, C&K and
Seafarers with the room Builder), branch `initial-placement`. The combined
Builder condition and both MCTS conditions were still generating; their
sections below are marked PENDING. See `docs/INITIAL_PLACEMENT.md` for the
data design and row schema.

Code: `src/catan_engine/initial_placement_fit.py`, tests
`tests/test_initial_placement_fit.py`. Fit outputs for this note:
`docs/benchmarks/initial-placement-priorities-2026-10-17/`
(`coefficients.csv`, `summary.json`, `priorities.png`).

Rerun on all six conditions (one command, from the worktree root; the three
Builder conditions took 45 s with 400 resamples):

```
PYTHONPATH=src python -m catan_engine.initial_placement_fit \
  ../runs/full/ip-base-builder-rows.csv ../runs/full/ip-ck-builder-rows.csv \
  ../runs/full/ip-seafarers-builder-rows.csv ../runs/full/ip-combined-builder-rows.csv \
  ../runs/full/ip-base-mcts-rows.csv ../runs/full/ip-seafarers-mcts-rows.csv \
  --output ../runs/fit-all
```

It writes `coefficients.csv`, `summary.json`, `tables.md` (every table in this
note, regenerated) and `priorities.png`.

## Data

| condition | mode | boards | post-setup policy | games | seat-rows |
|---|---|---|---|---|---|
| base-builder | Base | random | room Base Builder | 8000 | 32000 |
| ck-builder | C&K on Base | random | room C&K expansion Builder | 8000 | 32000 |
| seafarers-builder | Seafarers | New Shores, fixed layout | room Seafarers Builder (`route_policy=marginal`) | 4000 | 16000 |
| combined-builder | SF + C&K | New Shores, fixed layout | room combined Builder | PENDING | |
| base-mcts | Base | random | `expansion_mcts.SearchPolicy` | PENDING | |
| seafarers-mcts | Seafarers | New Shores, fixed layout | `expansion_mcts.SearchPolicy` | PENDING | |

Every seat's setup (both settlements, or settlement + city in C&K, and both
setup routes) was sampled by the same softmax wrapper over the expansion
Builder's setup score in every mode. All 20,000 games completed with exactly
one winner; none were dropped.

## Method

One schema, fitted separately per condition. Features per seat: pips per
resource (brick, lumber, wool, grain, ore, gold), C&K city-terrain pips
(`city_pips_*`: pips under the setup city by terrain, on top of the resource
pips where the city counts once), distinct resources, duplicate numbers,
3:1 port, any 2:1 port, matching 2:1 port, Seafarers sea access and island
distance, and setup-position dummies (position 0 = reference). Total pips is
left out because it is exactly the sum of the resource pips. A column is
dropped in a condition when it is all zero, has no within-game variation, or
is collinear with earlier columns (`island_reachable` is 1 for every
Seafarers seat, so it drops).

- **Win model.** Conditional logit: each game is one choice set of four seats
  and the outcome is which seat won. Only differences between seats in the
  same game identify the coefficients, so board quality, dice and game length
  shared by the table cancel. Coefficients are log-odds of winning per unit
  (per pip for production).
- **Pace model.** VP after round 19 regressed on the same features with game
  fixed effects (within-game demeaning), cluster-robust standard errors by
  game.
- **Uncertainty.** Analytic standard errors (inverse information; CR1 cluster
  SEs for pace) and a 400-resample game-level bootstrap (whole games
  resampled). Intervals in this note are bootstrap percentile 95% CIs; the
  analytic ones in `coefficients.csv` agree closely.
- **Relative priorities.** Overall pip value differs by mode (C&K and
  Seafarers games are longer and noisier), so cross-mode comparison of raw
  coefficients mixes "pips matter less here" with "this resource matters
  less". The relative coefficient is each resource's coefficient minus the
  mean of the five resource coefficients in that condition: the shape of the
  priorities. The five relative values sum to zero, so one resource rising
  means others fall.
- **Cross-mode contrasts.** Conditions are independent samples, so pairing
  the i-th bootstrap resample of each gives draws of the difference. A
  verdict is "higher" or "lower" when the 95% CI excludes zero.
- **Prediction.** 5-fold cross-validation with games as the unit, held-out
  log loss of the winner. Baselines: setup position only; total pips +
  position; per-resource pips + position (the resource mix without ports or
  diversity terms).

## Results: per-pip win coefficients

![Per-pip win coefficients by resource and mode](initial-placement-priorities-2026-10-17/priorities.png)

**Raw** (log-odds of winning per pip; estimate [95% CI])

| resource | Base | C&K | Seafarers (New Shores) | SF+C&K | Base MCTS | Seafarers MCTS |
|---|---|---|---|---|---|---|
| brick | +0.194 [+0.177, +0.212] | +0.012 [-0.012, +0.036] | -0.014 [-0.046, +0.019] | PENDING | PENDING | PENDING |
| lumber | +0.178 [+0.161, +0.196] | +0.102 [+0.079, +0.125] | +0.040 [+0.017, +0.066] | PENDING | PENDING | PENDING |
| wool | +0.180 [+0.163, +0.196] | +0.104 [+0.081, +0.125] | -0.037 [-0.063, -0.015] | PENDING | PENDING | PENDING |
| grain | +0.262 [+0.245, +0.281] | +0.176 [+0.152, +0.196] | +0.194 [+0.162, +0.233] | PENDING | PENDING | PENDING |
| ore | +0.273 [+0.254, +0.291] | +0.176 [+0.152, +0.198] | +0.330 [+0.301, +0.357] | PENDING | PENDING | PENDING |

**Relative** (coefficient minus the condition's mean resource coefficient)

| resource | Base | C&K | Seafarers (New Shores) | SF+C&K | Base MCTS | Seafarers MCTS |
|---|---|---|---|---|---|---|
| brick | -0.024 [-0.032, -0.015] | -0.102 [-0.112, -0.091] | -0.117 [-0.135, -0.099] | PENDING | PENDING | PENDING |
| lumber | -0.039 [-0.047, -0.031] | -0.012 [-0.022, -0.004] | -0.062 [-0.076, -0.050] | PENDING | PENDING | PENDING |
| wool | -0.038 [-0.046, -0.029] | -0.010 [-0.019, -0.001] | -0.139 [-0.157, -0.122] | PENDING | PENDING | PENDING |
| grain | +0.045 [+0.037, +0.054] | +0.062 [+0.054, +0.071] | +0.092 [+0.073, +0.111] | PENDING | PENDING | PENDING |
| ore | +0.055 [+0.046, +0.065] | +0.062 [+0.052, +0.072] | +0.227 [+0.207, +0.247] | PENDING | PENDING | PENDING |

For scale: the gap between Base ore and Base wool, 0.09 per pip, is about
1.7 percentage points of win probability per pip at a 25% baseline.

**Other win-model terms**

| term | Base | C&K | Seafarers (New Shores) |
|---|---|---|---|
| city_pips_hills | - | +0.056 [+0.026, +0.090] | - |
| city_pips_forest | - | +0.163 [+0.133, +0.193] | - |
| city_pips_pasture | - | +0.150 [+0.122, +0.180] | - |
| city_pips_fields | - | +0.112 [+0.085, +0.143] | - |
| city_pips_mountains | - | +0.144 [+0.118, +0.175] | - |
| distinct_resources | +0.853 [+0.803, +0.903] | +0.490 [+0.438, +0.535] | +0.349 [+0.272, +0.428] |
| duplicate_numbers | +0.015 [-0.026, +0.053] | +0.030 [-0.010, +0.067] | -0.034 [-0.098, +0.030] |
| port_3to1 | +0.523 [+0.437, +0.644] | +0.291 [+0.193, +0.407] | -0.098 [-0.273, +0.055] |
| port_2to1_any | -0.183 [-0.441, +0.046] | -0.365 [-0.619, -0.115] | -0.476 [-0.816, -0.161] |
| port_2to1_matching | +0.549 [+0.270, +0.826] | +0.686 [+0.427, +0.955] | +0.503 [+0.166, +0.860] |
| sea_access | - | - | -0.194 [-0.300, -0.102] |
| island_distance | - | - | -0.234 [-0.277, -0.192] |
| pos_1 | -0.015 [-0.069, +0.055] | +0.042 [-0.025, +0.115] | +0.024 [-0.080, +0.121] |
| pos_2 | +0.019 [-0.046, +0.083] | +0.049 [-0.027, +0.121] | +0.116 [+0.016, +0.216] |
| pos_3 | +0.071 [+0.007, +0.135] | +0.026 [-0.048, +0.097] | +0.181 [+0.077, +0.280] |

Reading the table:

- **Base.** Ore and grain are worth about 50% more per pip than brick,
  lumber or wool. Producing each extra distinct resource is worth +0.85
  log-odds, more than four pips of any single resource. A 3:1 port helps; a
  2:1 port helps only for a resource the seat produces.
- **C&K.** Every raw pip coefficient is smaller than in Base: with a setup
  city and barbarians, the setup production decides less. Brick is close to
  worthless at the margin. The city terms show where the setup city pays
  most: forest, pasture and mountains (the commodity terrains, +0.14 to +0.16
  extra per pip under the city) ahead of fields (+0.11) and hills (+0.06). A
  pip under the city therefore totals roughly ore 0.32, grain 0.29, lumber
  0.27, wool 0.25, brick 0.07 (point sums; no joint CI computed).
- **Seafarers (New Shores).** Ore dominates (+0.33 per pip) and grain is
  second. Both are scarce on this board's home island (mean 2.4 ore and 3.0
  grain pips per seat against 5.4 wool). Wool and brick pips have no
  positive value at the margin. Each step of island distance costs 0.23
  log-odds; sea access is negative once distance is held fixed. Later setup
  positions win more (position 3 vs 0: +0.18), unlike Base.

## Hypothesis verdicts

Primary scale is relative (priority shape); raw differences are listed
because they answer a different question ("is an X pip worth more in this
mode").

**C&K vs Base: wool, ore, grain higher?**

| resource | win, relative: C&K - Base [95% CI] | verdict | win, raw | pace, relative | verdict |
|---|---|---|---|---|---|
| wool | +0.027 [+0.015, +0.040] | higher | -0.076 [-0.106, -0.048] | +0.001 [-0.011, +0.015] | inconclusive |
| ore | +0.007 [-0.007, +0.020] | inconclusive | -0.097 [-0.124, -0.070] | -0.029 [-0.043, -0.014] | lower |
| grain | +0.017 [+0.005, +0.029] | higher | -0.086 [-0.119, -0.060] | +0.015 [+0.002, +0.028] | higher |

Partly supported. In the shape of priorities, C&K moves weight from brick to
wool and grain (and lumber); ore holds its share rather than gaining. The
effects are small (0.02-0.03 log-odds per pip). The largest C&K shift is
brick falling (-0.078 relative), not any of the three resources rising. Raw
per-pip value of every resource is lower in C&K. The city-terrain terms add
a C&K-specific preference for commodity terrain under the city (mountains
and pasture included), which the resource-pip contrast does not capture.

**Seafarers vs Base: lumber, wool higher?**

| resource | win, relative: SF - Base [95% CI] | verdict | win, raw | pace, relative | verdict |
|---|---|---|---|---|---|
| lumber | -0.023 [-0.040, -0.008] | lower | -0.138 [-0.170, -0.110] | +0.050 [+0.033, +0.066] | higher |
| wool | -0.102 [-0.122, -0.082] | lower | -0.217 [-0.249, -0.188] | -0.026 [-0.048, -0.004] | lower |

Not supported on New Shores for winning: lumber and wool are relatively
less valuable than in Base, and wool much less. Lumber helps round-19 VP
relative to other resources (pace +0.050) but that does not carry through
to wins. This is one board whose home island is rich in wool and poor in
ore and grain, so the result says "on New Shores the scarce resources
decide openings", not that ships do not matter in Seafarers in general.

**SF+C&K vs Seafarers: wool, ore, grain higher?** PENDING (combined-builder).
Both conditions use the same fixed New Shores layout, so this is the cleanest
C&K contrast in the design.

**Builder vs MCTS sensitivity** (does the priority shape depend on the
post-setup bot?) PENDING (base-mcts vs base-builder, seafarers-mcts vs
seafarers-builder). The contrast table in `tables.md` only pairs conditions
with the same policy kind, so MCTS-vs-Builder comparisons need to be read off
the per-condition tables.

## Does it predict?

Held-out win log loss (5-fold, game-grouped; uniform guess = ln 4 = 1.3863;
lower is better). Differences are paired per game, SE across games.

| condition | games | position only | total pips + position | resource pips + position | full | resource - total (SE) | full - total (SE) |
|---|---|---|---|---|---|---|---|
| base-builder | 8000 | 1.3860 | 1.3238 | 1.2950 | 1.2010 | -0.0287 (0.0026) | -0.1228 (0.0051) |
| ck-builder | 8000 | 1.3845 | 1.3337 | 1.2791 | 1.2315 | -0.0546 (0.0036) | -0.1022 (0.0049) |
| seafarers-builder | 4000 | 1.3726 | 1.3524 | 1.2119 | 1.1901 | -0.1404 (0.0078) | -0.1623 (0.0084) |
| combined-builder | PENDING | | | | | | |
| base-mcts | PENDING | | | | | | |
| seafarers-mcts | PENDING | | | | | | |

The resource mix predicts the winner beyond raw pips in all three modes. In
Base the extra comes mostly from diversity and ports (full vs resource-only
-0.094), less from which resources (resource vs total -0.029). In Seafarers
almost all of it is the resource mix (-0.140), and total pips barely beat
position alone. The full model is still a weak predictor of single games:
log loss 1.19-1.23 against 1.386 for a uniform guess.

## Pace model (VP at round 19, relative)

| resource | Base | C&K | Seafarers (New Shores) |
|---|---|---|---|
| brick | -0.065 [-0.072, -0.058] | -0.088 [-0.101, -0.074] | -0.080 [-0.097, -0.060] |
| lumber | -0.066 [-0.073, -0.060] | -0.030 [-0.041, -0.019] | -0.017 [-0.031, -0.001] |
| wool | -0.027 [-0.034, -0.021] | -0.026 [-0.037, -0.015] | -0.052 [-0.074, -0.032] |
| grain | +0.081 [+0.074, +0.089] | +0.096 [+0.085, +0.107] | +0.149 [+0.126, +0.171] |
| ore | +0.077 [+0.070, +0.085] | +0.048 [+0.035, +0.060] | -0.000 [-0.022, +0.022] |

Raw pace coefficients and the PENDING conditions are in `tables.md` of the
rerun. Pace mostly agrees with the win model in Base and C&K. In Seafarers
it disagrees on ore: an ore pip adds little VP by round 19 but strongly
predicts winning, so ore pays off late on New Shores.

## Caveats

- **Priorities are for this bot's post-setup play.** The outcome is
  produced by the room Builder after setup. A resource the bot uses badly
  (C&K knights, Seafarers ships) will look less valuable than it is for a
  strong player. The MCTS conditions are the check on this and are pending.
- **Seafarers is one fixed board.** New Shores' home island is short of ore
  and grain. Resource coefficients there also partly encode which of a few
  dozen vertices are good (each resource's pips come from specific spots),
  so they do not generalise to Seafarers boards.
- **Observational within sampled openings.** Openings were randomised by a
  softmax over the Builder's own score, not uniformly, so the comparisons are
  among openings that score reasonably well; very poor openings are rare. All
  seats' openings depend on each other (later seats choose from what is
  left). The features are a fixed linear summary; interactions (for example
  ore x grain, or resource value given board scarcity) are not modelled.
- **Relative coefficients sum to zero** across the five resources, so a
  "higher" verdict for one resource always comes with a fall somewhere else.
- **C&K resource pips count the city once.** The extra production of the
  city sits in the `city_pips_*` terms, so the C&K resource coefficients are
  the value of settlement-level production.
- Analytic and bootstrap standard errors agree within 10% for every
  coefficient; no verdict above changes between them.
