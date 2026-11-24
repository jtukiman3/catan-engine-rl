# Opening resource priorities by mode (initial placement, rung 1b)

Status: **all 6 conditions fitted, 18 October 2026** (Base, C&K, Seafarers
and Seafarers + C&K with the room Builder; Base and Seafarers with MCTS after
setup), branch `initial-placement`. See `docs/INITIAL_PLACEMENT.md` for the
data design and row schema.

Code: `src/catan_engine/initial_placement_fit.py` (needs numpy, pandas,
matplotlib: `pip install .[analysis]`), tests
`tests/test_initial_placement_fit.py`. Fit outputs for this note, including
every table for all six conditions with more scales than shown here:
`docs/benchmarks/initial-placement-priorities-2026-10-17/`
(`coefficients.csv`, `summary.json`, `tables.md`, `priorities.png`).

Rerun on all six conditions (one command, from the worktree root; the three
Builder conditions took under 3 minutes with 1000 resamples):

```
PYTHONPATH=src python -m catan_engine.initial_placement_fit \
  ../runs/full/ip-base-builder-rows.csv ../runs/full/ip-ck-builder-rows.csv \
  ../runs/full/ip-seafarers-builder-rows.csv ../runs/full/ip-combined-builder-rows.csv \
  ../runs/full/ip-base-mcts-rows.csv ../runs/full/ip-seafarers-mcts-rows.csv \
  --output ../runs/fit-all
```

## Data

| condition | mode | boards | post-setup policy | games | seat-rows |
|---|---|---|---|---|---|
| base-builder | Base | random | room Base Builder | 8000 | 32000 |
| ck-builder | C&K on Base | random | room C&K expansion Builder | 8000 | 32000 |
| seafarers-builder | Seafarers | New Shores, fixed layout | room Seafarers Builder (`route_policy=marginal`) | 4000 | 16000 |
| combined-builder | SF + C&K | New Shores, fixed layout | room combined Builder | 4000 | 16000 |
| base-mcts | Base | random | `expansion_mcts.SearchPolicy` | 2000 | 8000 |
| seafarers-mcts | Seafarers | New Shores, fixed layout | `expansion_mcts.SearchPolicy` | 1200 | 4800 |

Every seat's setup (both settlements, or settlement + city in C&K, and both
setup routes) was sampled by the same softmax wrapper over the expansion
Builder's setup score in every mode. All 27,200 games completed with exactly
one winner; none were dropped.

## Method

One schema, fitted separately per condition. Features per seat: pips per
resource (brick, lumber, wool, grain, ore, gold), C&K city-terrain pips
(`city_pips_*`, the pips under the setup city by terrain; the resource pips
count the city once, so these terms carry the city's extra production),
distinct resources, duplicate numbers, 3:1 port, any 2:1 port, matching 2:1
port, Seafarers sea access and island distance, and setup-position dummies
(position 0 = reference). Total pips is left out because it is exactly the
sum of the resource pips. A column is dropped in a condition when it is all
zero, has no within-game variation, or is collinear with earlier columns
(`island_reachable` is 1 for every Seafarers seat, so it drops; no gold
appears on these boards).

- **Win model.** Conditional logit: each game is one choice set of four seats
  and the outcome is which seat won. Only differences between seats in the
  same game identify the coefficients, so anything shared by the table
  (board quality, overall dice volume, game length) cancels. Coefficients
  are log-odds of winning per unit. They are conditional predictive
  associations under this setup sampler and this post-setup bot, not causal
  values of a resource.
- **Pace model.** VP at the end of round 19 regressed on the same features
  with game fixed effects (within-game demeaning), cluster-robust (CR1)
  standard errors by game. Games that ended sooner contribute final VP
  (Base 2139 of 8000 games, C&K 1743 of 8000, Seafarers 198 of 4000,
  SF+C&K 308 of 4000, Base MCTS 766 of 2000, Seafarers MCTS 69 of 1200), so
  this is "VP at round 19 or at the end", not a common-time snapshot.
- **Uncertainty.** Analytic standard errors (inverse information; delta
  method for derived quantities) and a 1000-resample game-level bootstrap
  (whole games resampled). Intervals in this note are bootstrap percentile
  95% CIs. Analytic and bootstrap SEs agree within 8% for every reported
  quantity; a second bootstrap seed changed no verdict. Every fit
  (including all bootstrap refits) converged.
- **Resource scales.** Raw per-pip coefficients mix two things across
  modes: how much setup production matters at all in that mode, and which
  resources matter. Two derived scales compare the mix:
  - *mean-centred*: each resource's coefficient minus the mean of the five.
    The five values sum to zero. A common rescaling of all coefficients (for
    example a noisier outcome in one mode) rescales these values too, so
    they are not scale-free.
  - *ratio to mean*: each coefficient divided by the mean of the five. This
    is invariant to a common rescaling, but unstable where the mean is small
    (Seafarers).
- **Pip under the setup city (C&K).** A C&K opening is one settlement and
  one city. A pip under the city has value `pips_r + city_pips_terrain(r)`
  (brick-hills, lumber-forest, wool-pasture, grain-fields, ore-mountains).
  The same three scales are computed for those totals. In cross-mode
  contrasts, a mode without a setup city contributes its ordinary pip.
- **Cross-mode contrasts.** Conditions are independent samples, so the i-th
  bootstrap resample of each, combined, gives a draw of the difference. A
  verdict is "higher" or "lower" when the 95% CI excludes zero; verdicts are
  per comparison. The primary family is the win model, mean-centred scale,
  settlement and city pips: 8 contrasts. Every "higher"/"lower" verdict in
  that family also clears a Bonferroni threshold of 0.05/8 on the analytic
  z-scores.
- **Prediction.** 5-fold cross-validation with games as the unit, held-out
  log loss of the winner. Baselines: setup position only; total pips +
  position; per-resource pips + position (total pips with a separate slope
  per resource). Per-game paired SEs are descriptive (they ignore
  dependence between overlapping training folds).

## Results: per-pip win coefficients

![Per-pip win coefficients by resource and mode](initial-placement-priorities-2026-10-17/priorities.png)

**Raw** (log-odds of winning per pip; estimate [95% CI])

| resource | Base | C&K, settlement pip | C&K, pip under city | Seafarers (New Shores) | SF+C&K | Base MCTS | Seafarers MCTS |
|---|---|---|---|---|---|---|---|
| brick | +0.194 [+0.176, +0.212] | +0.012 [-0.012, +0.036] | +0.068 [+0.045, +0.093] | -0.014 [-0.047, +0.018] | -0.055 [-0.105, -0.003] | +0.162 [+0.127, +0.201] | +0.062 [-0.003, +0.122] |
| lumber | +0.178 [+0.161, +0.196] | +0.102 [+0.079, +0.125] | +0.265 [+0.243, +0.288] | +0.040 [+0.014, +0.066] | +0.027 [-0.020, +0.077] | +0.144 [+0.108, +0.180] | +0.074 [+0.027, +0.122] |
| wool | +0.180 [+0.163, +0.198] | +0.104 [+0.082, +0.125] | +0.254 [+0.232, +0.276] | -0.037 [-0.062, -0.012] | +0.022 [-0.013, +0.058] | +0.105 [+0.072, +0.140] | -0.006 [-0.048, +0.036] |
| grain | +0.262 [+0.243, +0.280] | +0.176 [+0.153, +0.198] | +0.288 [+0.267, +0.311] | +0.194 [+0.159, +0.233] | +0.148 [+0.088, +0.208] | +0.269 [+0.234, +0.302] | +0.210 [+0.143, +0.277] |
| ore | +0.273 [+0.255, +0.293] | +0.176 [+0.152, +0.200] | +0.320 [+0.299, +0.345] | +0.330 [+0.303, +0.358] | +0.118 [+0.071, +0.170] | +0.269 [+0.231, +0.306] | +0.233 [+0.183, +0.285] |

**Mean-centred** (coefficient minus the condition's mean resource coefficient)

| resource | Base | C&K, settlement pip | C&K, pip under city | Seafarers (New Shores) | SF+C&K | Base MCTS | Seafarers MCTS |
|---|---|---|---|---|---|---|---|
| brick | -0.024 [-0.032, -0.015] | -0.102 [-0.112, -0.091] | -0.171 [-0.183, -0.158] | -0.117 [-0.135, -0.100] | -0.107 [-0.132, -0.082] | -0.028 [-0.044, -0.010] | -0.053 [-0.088, -0.024] |
| lumber | -0.039 [-0.047, -0.031] | -0.012 [-0.021, -0.003] | +0.026 [+0.015, +0.036] | -0.062 [-0.076, -0.048] | -0.025 [-0.041, -0.008] | -0.046 [-0.063, -0.029] | -0.040 [-0.062, -0.017] |
| wool | -0.038 [-0.046, -0.029] | -0.010 [-0.019, -0.001] | +0.015 [+0.005, +0.024] | -0.139 [-0.158, -0.121] | -0.031 [-0.055, -0.006] | -0.085 [-0.102, -0.068] | -0.121 [-0.155, -0.086] |
| grain | +0.045 [+0.037, +0.053] | +0.062 [+0.054, +0.071] | +0.049 [+0.040, +0.058] | +0.092 [+0.073, +0.111] | +0.096 [+0.067, +0.124] | +0.079 [+0.064, +0.094] | +0.096 [+0.061, +0.130] |
| ore | +0.055 [+0.046, +0.064] | +0.062 [+0.052, +0.072] | +0.081 [+0.072, +0.092] | +0.227 [+0.207, +0.249] | +0.066 [+0.037, +0.098] | +0.079 [+0.064, +0.097] | +0.118 [+0.081, +0.160] |

For scale: at a 25% win rate, 0.09 log-odds (Base ore minus Base wool, per
pip) is about 1.7 percentage points of win probability.

**Other win-model terms**

| term | Base | C&K | Seafarers (New Shores) |
|---|---|---|---|
| city_pips_hills | - | +0.056 [+0.025, +0.089] | - |
| city_pips_forest | - | +0.163 [+0.134, +0.193] | - |
| city_pips_pasture | - | +0.150 [+0.122, +0.180] | - |
| city_pips_fields | - | +0.112 [+0.082, +0.144] | - |
| city_pips_mountains | - | +0.144 [+0.118, +0.175] | - |
| distinct_resources | +0.853 [+0.807, +0.901] | +0.490 [+0.442, +0.535] | +0.349 [+0.272, +0.435] |
| duplicate_numbers | +0.015 [-0.026, +0.056] | +0.030 [-0.011, +0.069] | -0.034 [-0.107, +0.033] |
| port_3to1 | +0.523 [+0.432, +0.637] | +0.291 [+0.180, +0.407] | -0.098 [-0.272, +0.060] |
| 2:1 port, matching (any + matching) | +0.366 [+0.254, +0.479] | +0.321 [+0.203, +0.427] | +0.027 [-0.131, +0.184] |
| 2:1 port, not matching (any) | -0.183 [-0.448, +0.046] | -0.365 [-0.623, -0.126] | -0.476 [-0.856, -0.159] |
| sea_access | - | - | -0.194 [-0.292, -0.102] |
| island_distance | - | - | -0.234 [-0.279, -0.190] |
| pos_1 | -0.015 [-0.077, +0.052] | +0.042 [-0.026, +0.110] | +0.024 [-0.075, +0.129] |
| pos_2 | +0.019 [-0.049, +0.087] | +0.049 [-0.024, +0.120] | +0.116 [+0.010, +0.217] |
| pos_3 | +0.071 [+0.005, +0.140] | +0.026 [-0.051, +0.099] | +0.181 [+0.074, +0.277] |

Reading the tables (all statements are associations, given the other
features):

- **Base.** Ore and grain pips are associated with about 50% more win
  log-odds than brick, lumber or wool pips. `distinct_resources` is a
  function of the pips (count of resources with any pips), so its +0.85 is
  the extra association of a resource's *first* pip: in this model,
  replacing a pip of a resource the seat already has with the first pip of
  a missing one goes with roughly +0.85 log-odds. A 3:1 port and a matching
  2:1 port are positive; a non-matching 2:1 port is not distinguishable
  from zero.
- **C&K.** Settlement-level pips are associated with less than in Base for
  every resource, and brick is near zero. The city terms are largest on the
  commodity terrains (forest +0.16, pasture +0.15, mountains +0.14), then
  fields (+0.11) and hills (+0.06). Under the city, ore (0.32) and grain
  (0.29) still lead, but lumber (0.27) and wool (0.25) are close behind and
  brick (0.07) falls far behind.
- **Seafarers (New Shores).** Ore (+0.33 per pip) and grain (+0.19) lead;
  both are scarce on this board's home island (mean 2.4 ore and 3.0 grain
  pips per seat against 5.4 wool). Wool pips have a negative association
  and brick shows no clear association. Each step of island distance is
  associated with -0.23 log-odds; sea access is negative once distance is
  held fixed. Later setup positions do better (position 3 vs 0: +0.18);
  in Base position 3 also does better, by less (+0.07), and in C&K no
  position effect is distinguishable.

## Hypothesis verdicts

**C&K vs Base: wool, ore, grain higher?** C&K minus Base, win model.

| resource | mean-centred, settlement pip | mean-centred, pip under city | ratio, settlement pip | ratio, pip under city | raw, settlement pip |
|---|---|---|---|---|---|
| wool | +0.027 [+0.015, +0.040] higher | +0.052 [+0.040, +0.065] higher | +0.083 [-0.002, +0.178] incon. | +0.235 [+0.179, +0.290] higher | -0.076 [-0.105, -0.048] lower |
| ore | +0.007 [-0.007, +0.020] incon. | +0.026 [+0.013, +0.040] higher | +0.289 [+0.162, +0.444] higher | +0.086 [+0.023, +0.157] higher | -0.097 [-0.127, -0.068] lower |
| grain | +0.017 [+0.006, +0.029] higher | +0.004 [-0.008, +0.016] incon. | +0.338 [+0.224, +0.484] higher | -0.002 [-0.058, +0.055] incon. | -0.086 [-0.117, -0.058] lower |

Mostly supported for the shape of priorities, not for raw value. In C&K,
weight moves away from brick toward the other four resources. Wool gains
share on both the settlement and the city (the settlement ratio CI just
reaches zero). Ore gains share under the city and on the settlement ratio
scale; the settlement mean-centred contrast includes no change. Grain gains
share on the settlement; under the city it does not differ from Base (the
fields city term is smaller than the commodity-terrain terms). The largest
single shift is brick losing share (-0.078 settlement, -0.147 under the
city, mean-centred), so part of the gain for wool, ore and grain is the
sum-to-zero bookkeeping of brick's fall; lumber gains too. On the raw scale
every settlement pip is associated with less in C&K than in Base.

Pace model (VP at round 19 or at the end, mean-centred): wool flat on the
settlement and higher under the city; ore lower on the settlement and higher
under the city; grain higher on the settlement and lower under the city.
Full table in `tables.md`.

**Seafarers vs Base: lumber, wool higher?** Seafarers minus Base, win model.

| resource | mean-centred | ratio | raw |
|---|---|---|---|
| lumber | -0.023 [-0.040, -0.007] lower | -0.426 [-0.646, -0.264] lower | -0.138 [-0.171, -0.106] lower |
| wool | -0.102 [-0.122, -0.082] lower | -1.187 [-1.578, -0.936] lower | -0.217 [-0.249, -0.188] lower |

Not supported on New Shores for winning: lumber and wool have a smaller
share than in Base on every scale, wool much smaller. Lumber has a larger
share of the pace association (mean-centred +0.050 [+0.033, +0.067]), so
lumber pips go with more VP by round 19 but not with more wins. This is one
board whose home island is rich in wool and poor in ore and grain; the
result reads "on New Shores, openings on the scarce resources go with
winning", not that ship resources do not matter in Seafarers in general.

**SF+C&K vs Seafarers: wool, ore, grain higher?** SF+C&K minus Seafarers,
win model, both on the same fixed New Shores layout.

| resource | mean-centred, settlement pip | mean-centred, pip under city | raw, settlement pip |
|---|---|---|---|
| wool | +0.109 [+0.078, +0.141] higher | +0.087 [+0.058, +0.114] higher | +0.058 [+0.016, +0.103] higher |
| ore | -0.161 [-0.198, -0.123] lower | -0.017 [-0.052, +0.020] incon. | -0.211 [-0.266, -0.158] lower |
| grain | +0.005 [-0.028, +0.040] incon. | -0.012 [-0.042, +0.018] incon. | -0.046 [-0.116, +0.027] incon. |

Wool: supported. Adding C&K to New Shores lifts wool from a negative raw
coefficient to about zero on the settlement and gives it a clear share
under the city. Ore and grain: not supported as "higher". With C&K most of
the opening's value sits in the setup city, and the city terms are large on
every terrain, largest on mountains (+0.45 per pip, against +0.32 forest,
+0.29 pasture and fields, +0.20 hills). Under the city, ore (+0.57) and
grain (+0.44) still lead, then lumber (+0.35), wool (+0.31) and brick
(+0.14); ore's share under the city is the same as in Seafarers. On the
settlement alone ore loses share. Island distance matters much less with
C&K (-0.03 per step, CI includes zero, against -0.23 in Seafarers). Wool
and ore pips do not differ at the ratio scale, which is unstable here
because the mean settlement coefficient is near zero.

**Builder vs MCTS sensitivity** (does the priority shape depend on the
post-setup bot?) MCTS minus Builder, win model, same mode. The two
conditions are independent samples; the 95% interval is a normal
approximation from the two bootstrap SEs (the script's contrast table only
pairs conditions with the same post-setup policy).

| mode | resource | Builder, mean-centred | MCTS, mean-centred | MCTS - Builder | MCTS - Builder, raw |
|---|---|---|---|---|---|
| Base | brick | -0.024 | -0.028 | -0.004 [-0.023, +0.015] incon. | -0.032 [-0.072, +0.009] incon. |
| Base | lumber | -0.039 | -0.046 | -0.007 [-0.025, +0.012] incon. | -0.035 [-0.074, +0.005] incon. |
| Base | wool | -0.038 | -0.085 | -0.047 [-0.066, -0.028] lower | -0.075 [-0.113, -0.036] lower |
| Base | grain | +0.045 | +0.079 | +0.034 [+0.017, +0.051] higher | +0.006 [-0.033, +0.046] incon. |
| Base | ore | +0.055 | +0.079 | +0.024 [+0.005, +0.043] higher | -0.004 [-0.045, +0.038] incon. |
| New Shores | brick | -0.117 | -0.053 | +0.064 [+0.028, +0.101] higher | +0.076 [+0.005, +0.148] higher |
| New Shores | lumber | -0.062 | -0.040 | +0.022 [-0.005, +0.049] incon. | +0.034 [-0.021, +0.089] incon. |
| New Shores | wool | -0.139 | -0.121 | +0.019 [-0.020, +0.058] incon. | +0.031 [-0.017, +0.079] incon. |
| New Shores | grain | +0.092 | +0.096 | +0.004 [-0.036, +0.044] incon. | +0.016 [-0.061, +0.092] incon. |
| New Shores | ore | +0.227 | +0.118 | -0.109 [-0.154, -0.064] lower | -0.097 [-0.157, -0.037] lower |

The shape holds under both bots: ore and grain lead and wool is near the
bottom in both modes. The size of the tilt depends on the bot. In Base,
MCTS gives wool a smaller share (raw wool per pip 0.105 against 0.180) and
grain and ore a slightly larger one; the raw grain and ore coefficients are
the same. On New Shores, MCTS gives ore a smaller lead (+0.23 raw per pip
against +0.33) and brick a larger share; wool is about zero raw under both
bots. So the Builder-specific part is mostly how far ore leads on New
Shores, not which resources lead. The MCTS conditions are smaller (2000 and
1200 games), so their intervals are wider.

## Does it predict?

Held-out win log loss (5-fold, game-grouped; uniform guess = ln 4 = 1.3863;
lower is better). Differences are paired per game.

| condition | games | position only | total pips + position | resource pips + position | full | resource - total (SE) | full - resource (SE) |
|---|---|---|---|---|---|---|---|
| base-builder | 8000 | 1.3860 | 1.3238 | 1.2950 | 1.2010 | -0.0287 (0.0026) | -0.0940 (0.0046) |
| ck-builder | 8000 | 1.3845 | 1.3337 | 1.2791 | 1.2315 | -0.0546 (0.0036) | -0.0476 (0.0035) |
| seafarers-builder | 4000 | 1.3726 | 1.3524 | 1.2119 | 1.1901 | -0.1404 (0.0078) | -0.0219 (0.0034) |
| combined-builder | 4000 | 1.3593 | 1.2590 | 1.1323 | 1.0836 | -0.1266 (0.0076) | -0.0487 (0.0051) |
| base-mcts | 2000 | 1.3856 | 1.3422 | 1.2794 | 1.2161 | -0.0628 (0.0077) | -0.0632 (0.0079) |
| seafarers-mcts | 1200 | 1.3736 | 1.3615 | 1.2913 | 1.2730 | -0.0702 (0.0110) | -0.0183 (0.0062) |

Letting each resource have its own slope improves held-out prediction over
total pips in every mode, so the resource mix carries signal beyond raw
pips. The size differs: small in Base (-0.029), larger in C&K (-0.055),
large in Seafarers (-0.140, where total pips alone barely beat position).
In Base most of the full model's gain comes from the other terms
(diversity and ports, -0.094). All models remain weak predictors of a
single game: 1.19-1.23 against 1.386 for a uniform guess.

## Pace model (mean-centred, settlement pip)

| resource | Base | C&K | Seafarers (New Shores) |
|---|---|---|---|
| brick | -0.065 [-0.073, -0.057] | -0.088 [-0.101, -0.074] | -0.080 [-0.097, -0.061] |
| lumber | -0.066 [-0.073, -0.060] | -0.030 [-0.041, -0.019] | -0.017 [-0.031, -0.001] |
| wool | -0.027 [-0.034, -0.020] | -0.026 [-0.037, -0.014] | -0.052 [-0.074, -0.032] |
| grain | +0.081 [+0.073, +0.088] | +0.096 [+0.084, +0.107] | +0.149 [+0.126, +0.171] |
| ore | +0.077 [+0.069, +0.086] | +0.048 [+0.036, +0.061] | -0.000 [-0.023, +0.022] |

Pace and win models agree on the ordering in Base. In Seafarers they
disagree on ore: ore pips go with little extra VP at round 19 but strongly
with winning. That pattern is consistent with ore paying off later in the
game, but this design cannot separate that from other explanations (for
example, the outcome mixes round-19 VP with final VP for the 5% of games
that ended sooner, or ore spots differing in unmeasured ways).

## Caveats

- **Priorities are for this bot's post-setup play.** The outcome is
  produced by the room Builder after setup. A resource the bot uses badly
  (C&K knights, Seafarers ships) will look less valuable than it is for a
  strong player. The MCTS conditions check this: the ordering holds, the
  size of the ore and wool tilts depends on the bot (see above).
- **Associations, not causal values.** Within-game comparison removes only
  what the four seats share. Seat-specific dice luck, the quality of a
  location beyond its pips (expansion room, blocking), opponents'
  interference, and interactions such as resource value given board
  scarcity are not modelled. The conditional logit also assumes the odds of
  seat A over seat B do not depend on seats C and D except through the
  denominator.
- **Seafarers is one fixed board.** New Shores' home island is short of ore
  and grain. Resource coefficients there also partly encode which of a few
  dozen vertices are good (each resource's pips come from specific spots),
  so they do not generalise to Seafarers boards. Web rooms now start New
  Shores on a seeded random board, so rung 2 refits Seafarers and SF+C&K on
  random New Shores boards.
- **Sampled openings.** Openings came from a softmax over the Builder's own
  score, not a uniform draw, so comparisons are among openings that score
  reasonably well and the features are correlated by the sampler (pips and
  diversity are both in its score). Very poor openings are rare.
- **Scale choice matters for some verdicts.** Mean-centred values sum to
  zero, so one resource rising forces others down; ratios are scale-free
  but noisy where the mean resource coefficient is small. Where the two
  scales disagree (C&K settlement wool and ore) the verdict above says so.
- **Pace outcome** is VP at round 19 or final VP for games that ended
  sooner (21-27% of Base and C&K games, 5% of Seafarers games), which
  differs by mode.
