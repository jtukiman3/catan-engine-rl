# Compressed-state sample reduction (2026-12-04)

Branch `compressed-sample-reduction` (from `bot-integration` @ 2ef76fc). Question: can state compression plus
martingale (chance-only) control variates cut the number of full games an experiment needs for the same CI
width, without bias, where `catan_engine.measure` gave 1.00x (docs/benchmarks/measurement-module-2026-12-03.md)?
Three methods were built, unit-tested and measured on the same 15 stored runs as `scripts/measure_validation.py`
plus four new live runs. Raw results: `compressed-sample-reduction-2026-12-04.json` (next to this note).

## Verdict

| method | unbiased? | variance reduction (games saved for the same CI) | use it? |
|---|---|---|---|
| `luck` (zero-mean chance terms, total + per round window) | yes: A/A coverage tracks naive, zero-mean z-checks pass, MLMC/A-A biases within noise | **1.09x-1.23x** on the 9 real A/B runs (Base 1.12-1.23x, NS 1.09-1.10x, C&K 1.14-1.15x); live 1.16x (Base) / 1.04x (C&K) | **yes**: legal at every treatment point, free after a cached replay pass |
| `state_luck` (window luck x compressed-state value slope, PLS-d4 or ridge) | yes (same checks) | 1.09x-1.24x: within -0.03x..+0.03x of `luck` | optional; `luck` gets nearly all of it |
| `mlmc` (finish alpha of boards, round-10/15 compressed surrogate) | yes: bias/MC-SE z has mean z^2 0.73 (plain) / 0.98 (with luck), max abs z 2.2 over 72 settings; the uncorrected surrogate is biased by -0.3 to -5.6 pp | **worse** than naive at equal compute: 0.31x-0.89x; Neyman alpha* = 1.00 everywhere | **no** with these surrogates (see why below) |
| `isolated_dice_rng` (common random numbers) | yes (no RNG change by default; no future-roll leak) | **none measurable**: 0.94x on Base 4p and C&K 4p (joint-bootstrap CIs [0.70, 1.28] / [0.67, 1.36]); with `state_luck` 1.03x / 0.97x vs the shared-stream naive | no for rotated runs; kept as an opt-in rule |

Bottom line: the combined, unbiased iteration-reduction multiplier available today is **about 1.1x-1.25x
(`luck`)**: a 3000-game run is worth 3550-3700 naive games. The large R^2 of mid/late-game compressed states
(1.23x-1.64x in the A/A of the measurement note) cannot be used directly after the treatment point, and the
legal routes to it measured here (martingale transforms, MLMC) do not recover it: the chance part of the
outcome that is predictable from luck is about 10-25% of a seat's win variance, and only a fraction of that
survives seat rotation.

## What was built

1. **Martingale covariates** (`catan_engine/measure/martingale.py`, wired into `measure.adjust.fit` and
   `points.resolve`). Every game is replayed once with `LuckTracker` (`catan_engine.luck`; cached as
   `luck-<run>-<key>.json.gz`, 0.04-0.1 s per game) recording each seat's cumulative 12 luck terms at every turn
   start (the moment `compression.extract` records the compressed state). Windows are cut at **stopping times**
   `T_r` = first turn start at or after round r in (0, 5, 10, 15, 20), or the game's end when it ended sooner
   (then later windows are empty).
   - `luck`: 12 total terms + card- and VP-unit luck per window, own and opponents' mean (44 columns).
   - `state_luck[:pls|:ridge]`: `luck` + per window `w = p(1-p)` times own card/VP window luck, opponents'
     sum of the same, and the first two PLS coordinates of the window-start state times own window luck
     (40 more columns). `p` is a compressed win-probability model of the state at `T_r` (Builder-56 on Base,
     pooled state tokens on NS / C&K; PLS-d4 -> logistic or ridge logistic) trained on the other board folds.
   - Estimator: `m = m_pre + M @ beta`, `beta` a zero-intercept ridge of `y - m_pre` on `M` (scaled, never
     centred), fitted for fold f on folds other than f and f+1 with `m_pre` from the fold-f static model, lambda
     on f+1. Nothing fitted for fold f sees fold f's outcomes; every column of `M` has mean 0 for every seat
     under any policies, so `own(y - m) + all(m)` stays unbiased at `board`, `setup`, `play` and `turn:N`.
   - `points`: `luck`, `state_luck`, `state_luck:pls`, `state_luck:ridge` are accepted at every point (one at a
     time, listed explicitly; `auto` is unchanged); static `post_setup` / `round:N` after the point and raw
     `dice` are still refused with `LeakageError`. CLI: `--covariates seat,board,luck`.
2. **MLMC** (`catan_engine/measure/mlmc.py`): `theta = mean_all V_b + mean_{S_full}(Y_b - V_b)`, `V` a
   cross-fitted (board folds over ALL boards, trained on finished boards only) PLS-d4 win model of the round-R
   state, optional zero-intercept after-R luck correction on finished boards, analytic two-phase variance
   `(Var V + 2 Cov(V, D)) / B + Var D / m`, two-phase board bootstrap, Neyman `alpha*`, and decision counts
   (from the luck replay) for the compute saved.
3. **`isolated_dice_rng`** (`SeafarersGame`, `SeafarersEnv`, `headless.make_env` / `play_game`, replay records,
   `game_stats`, `compression.extract`, `experiments` rules). When on, every roll draws (d1, d2, event die) from
   `random.Random(seed ^ 0xD1CE5EED)`: three draws per roll even without C&K and for Alchemist (whose dice are
   chosen; its event die is still rolled), so the k-th roll is identical across arms and rotations.
   `counterfactual.reseed` and `decision_bank.determinize_game` reseed it (native search policies already
   determinize from observations, which never contain it); the rust backend refuses it. When off (default):
   the attribute does not exist, no draw changes, records/rows carry no new key and resolved specs keep their
   identity (stored replays re-verify their fingerprints; see Validation).

## Validation

- **Unit / synthetic** (`tests/test_measure_compressed_martingale.py`, 35 tests): leakage refusals intact
  (`post_setup` at setup, `round:15` / `round:5` at play, `board` at board); every martingale family legal at
  board / setup / play / turn:7; synthetic rotated games with a setup effect that shifts every later state:
  static `round:10` absorbs over half the effect while `luck`, `state_luck`, `state_luck:ridge` stay centred on
  the naive estimate with VR > 1.2; pure-luck A/A covers 0; window boundaries are stopping times; MLMC with a
  late effect invisible at round 10: alpha = 1 reproduces naive exactly, the surrogate alone is biased, random
  halves are centred (with and without the luck correction, which also shrinks the spread); variance formula
  vs bootstrap and Neyman limits; isolated dice: default games have no stream and identical state, stored
  replays (port-route-base-3p) still reproduce their fingerprints, the k-th roll (and C&K event die) is the
  same under different policies while the shared stream de-synchronises, isolated records replay, the stream
  ignores main-stream draws, `reseed` / `determinize_game` give fresh future rolls without touching the real
  game's stream, observations never carry it, specs keep identities, rust refused, `run_task` records it.
- **Default engine unchanged**: the luck replay pass re-executed all 30,600 stored games of the 15 runs
  (recorded with the pre-change engine) with the new code and every one reproduced its stored fingerprint
  (0 errors, 0 dropped); the 1,200 `isolated_dice_rng` live games replay and verify too. As with any engine
  edit, resolved specs' `code.source_fingerprints` (and so identities) change with the source files; the
  rules dict of a spec without `isolated_dice_rng` (or with it false) is unchanged.
- **A bug the checks caught**: a first version cut windows at "the last turn start before the end" for games
  that ended early. That boundary is not a stopping time: the game-ending turn's VP luck (the winning VP card)
  got its own window with a positive mean (VP window z = +3.7 on robber-value-base4p-need, -2.4 for the window
  before). Cutting at stopping times fixed it (max |z| 2.0 there); the variance-reduction numbers barely moved.
- **Zero-mean columns**: on all 15 stored runs, mean z^2 of the 74-76 martingale columns is 0.74-1.43 by
  seat group (columns are strongly correlated, so this is not a chi-square), max |z| 2.0-3.15.
- **A/A coverage** (one random rotation per board so the focal sits in a random seat; truth exactly 0; 40
  random halves of the boards): every method's coverage equals or tracks the naive estimator's run by run
  (martingale methods 0.90-0.97 on five runs where naive is 0.88-0.95; on r2-ns4p every method undercovers,
  naive included, 0.80-0.85, because its board SE is 3.5 pp against a 4.2 pp spread; differences from naive
  are within 0.05, about 1.5 binomial SE at 40 subsets). Biases are within about 2 MC SE of 0 (the largest,
  2.0 SE, is the naive estimator's own on r2-ck4p) and within 0.4 pp of naive's. Full rotation (identical
  games): every method returns exactly 0 (|estimate| < 5e-18).
- **Balance** on the real runs: 3 of 45 martingale balance CIs exclude 0 (two are one run at two points), as
  expected at 95%; the static `round:10` forced past the treatment point fails balance on 5 of 9 runs and moves
  the four b1 estimates by 1.5-3.5 pp (e.g. +7.7 -> +5.0 pp), which `state_luck` leaves at +7.7.

- **Test suite**: full `pytest tests` on system Python 3.14 (native module built with
  `scripts/build_native.py`): 2128 passed, 14 skipped, 14 failed; the same 14 fail identically on an untouched
  export of the base commit 2ef76fc (`expansion_builder.py:1201` UnboundLocalError `held` in the C&K card
  tests and the speed/island identity tests that play those bots, plus `seafarers_testing` step), so none
  comes from this branch. The scipy-dependent modules (`test_measure*`, `test_luck`, all `test_compression_*`)
  pass under `uv run --with scipy --with scikit-learn`.

## Why MLMC does not pay here

MLMC beats naive only if the round-R surrogate explains more of the board-level outcome variance than the
share of compute spent reaching round R: with `rho^2 = (Var V + 2 Cov(V, D)) / Var Y`, the Neyman optimum is
below 1 (a gain) iff `rho^2 > c_early / (c_early + c_late)`. On b1-pls-vs-builder-3p the round-10 surrogate
explains 8% of board-level variance (Var V 0.0056, Var D 0.055) for 37% of the decisions; at round 15, 17% for
55%. So alpha* = 1 everywhere, and finishing a quarter or half of the boards costs 1.1x-3.2x the variance per
decision. It stays unbiased, and the uncorrected round-R surrogate
is clearly biased (-5.4 pp on a +7.7 pp effect), so the estimator is correct; it needs a far better (or much
cheaper-to-reach) surrogate, e.g. slow MCTS arms where c_early / c_total is small.

## Why common random numbers did not help

Under `all_rotations` the control seats' per-board mean is 1/n by construction, so pairing arms across runs
cannot remove anything at board level; CRN could only help through negative correlation between a board's
rotations (the focal sits in every seat under the same dice). That correlation is negligible: the dice's
effect on a seat depends on where that seat built, which differs by rotation and policy. Point estimates
0.94x on both scenarios with wide CIs (150 boards). `isolated_dice_rng` stays useful for fixed-seating paired
designs and for reproducing a dice sequence across arms; it is opt-in and does not change anything else.

## Reproduce

```
PYTHONPATH=src uv run --no-project --with numpy --with scipy --with scikit-learn python \
    scripts/compressed_sample_reduction_study.py --out RESULTS --cache CACHE \
    --stage real zero aa mlmc live --workers 2          # live needs RESULTS/live/<run> (specs below)
python scripts/compressed_sample_reduction_tables.py RESULTS/study.json
CATAN_EXPERIMENTS_DIR=RESULTS/live PYTHONPATH=src python -m catan_engine.experiments run \
    RESULTS/live/specs/crn-base4p-iso.json --output RESULTS/live/crn-base4p-iso --workers 4
```

Live specs: Base 4p `builder_params:port_route_tuned` + 3 `builder` (BuildPolicy), C&K 4p
`ck_room_builder_full` + 3 `ck_room_builder`; 150 random boards (seeds 2026120401 / 2026120402) x 4
rotations, shared stream vs `rules.isolated_dice_rng: true` (2400 games, all completed). This session's run
used `/home/meta_arcuz/code/catan/work/compressed-eval-20261204/{cache,results}` (the state cache copied
read-only from the state-compression worktree). Study wall time about 15 minutes on 4 processes; live games
about 12 minutes on 4 workers.

## Tables

### Real A/B runs: variance reduction at legal treatment points

| run | point | games | naive (pp) | measure | luck | state_luck PLS-d4 | state_luck ridge |
|---|---|---|---|---|---|---|---|
| b1-pls-vs-builder-3p | setup | 3000 | +7.7 [+6.2, +9.2] 1.00x | 1.00x | 1.18x | +7.7 [+6.3, +9.0] 1.20x | 1.21x |
| b1-pls-vs-builder-3p | play | 3000 | +7.7 [+6.2, +9.2] 1.00x | 1.00x | 1.18x | +7.7 [+6.4, +9.1] 1.20x | 1.20x |
| b1-pls-vs-room-3p | setup | 3000 | +0.4 [-1.2, +2.0] 1.00x | 1.00x | 1.23x | +0.6 [-0.9, +2.0] 1.23x | 1.24x |
| b1-logit56-vs-builder-3p | setup | 3000 | +8.6 [+7.1, +10.1] 1.00x | 1.00x | 1.19x | +8.9 [+7.5, +10.3] 1.19x | 1.19x |
| b1-logit56-vs-builder-3p | play | 3000 | +8.6 [+7.1, +10.1] 1.00x | 1.00x | 1.19x | +8.9 [+7.5, +10.3] 1.19x | 1.19x |
| b1-logit56-vs-room-3p | setup | 3000 | -0.7 [-2.3, +0.8] 1.00x | 1.00x | 1.23x | -0.6 [-2.0, +0.7] 1.24x | 1.24x |
| port-route-base-3p | setup | 900 | +2.0 [-0.1, +4.3] 1.00x | 1.00x | 1.12x | +2.7 [+0.7, +5.0] 1.10x BAL! | 1.09x |
| robber-value-base4p-need | setup | 2000 | +1.3 [-0.3, +2.9] 1.00x | 1.00x BAL! | 1.16x | +0.9 [-0.6, +2.3] 1.16x | 1.16x |
| robber-value-base4p-need | play | 2000 | +1.3 [-0.3, +2.9] 1.00x | 1.00x | 1.16x | +0.9 [-0.6, +2.4] 1.16x | 1.16x |
| robber-value-ns4p-need | setup | 1200 | +2.3 [+0.6, +4.2] 1.00x | 1.00x | 1.10x | +2.5 [+0.7, +4.3] 1.11x | 1.11x |
| robber-value-ns4p-need | play | 1200 | +2.3 [+0.6, +4.2] 1.00x | 1.00x | 1.09x | +2.5 [+0.7, +4.3] 1.11x | 1.11x |
| robber-value-ck4p-need | setup | 1200 | +1.7 [-0.0, +3.4] 1.00x | 1.00x | 1.15x | +1.2 [-0.3, +2.9] 1.14x | 1.15x BAL! |
| robber-value-ck4p-need | play | 1200 | +1.7 [-0.0, +3.4] 1.00x | 1.00x | 1.14x | +1.2 [-0.3, +2.9] 1.15x | 1.14x BAL! |
| b2-q30-vs-room-3p | setup | 4500 | +0.2 [-0.6, +1.1] 1.00x | 1.00x | 1.19x | -0.1 [-0.8, +0.8] 1.19x | 1.19x |
| b2-q30-vs-room-3p | play | 4500 | +0.2 [-0.6, +1.1] 1.00x | 1.00x | 1.19x | -0.1 [-0.8, +0.7] 1.19x | 1.19x |

### Leakage contrast: static round:10 (refused) vs state_luck at the legal point

| run | legal point | naive | state_luck (PLS) | equiv. games | forced static round:10 | round:10 balance |
|---|---|---|---|---|---|---|
| b1-pls-vs-builder-3p | play | +7.7 [+6.2, +9.2] | +7.7 [+6.4, +9.1] | 3598 | +5.0 [+3.5, +6.4] | +2.7 [+2.3, +3.2] FAIL |
| b1-pls-vs-room-3p | setup | +0.4 [-1.2, +2.0] | +0.6 [-0.9, +2.0] | 3705 | +1.9 [+0.5, +3.4] | -1.6 [-2.2, -1.0] FAIL |
| b1-logit56-vs-builder-3p | play | +8.6 [+7.1, +10.1] | +8.9 [+7.5, +10.3] | 3567 | +5.1 [+3.6, +6.5] | +3.5 [+2.9, +4.0] FAIL |
| b1-logit56-vs-room-3p | setup | -0.7 [-2.3, +0.8] | -0.6 [-2.0, +0.7] | 3710 | +1.4 [-0.1, +2.9] | -2.1 [-2.7, -1.5] FAIL |
| port-route-base-3p | setup | +2.0 [-0.1, +4.3] | +2.7 [+0.7, +5.0] | 989 | +1.6 [-0.4, +3.9] | +0.4 [-0.3, +1.0] |
| robber-value-base4p-need | play | +1.3 [-0.3, +2.9] | +0.9 [-0.6, +2.4] | 2327 | +0.9 [-0.6, +2.4] | +0.4 [-0.1, +0.9] |
| robber-value-ns4p-need | play | +2.3 [+0.6, +4.2] | +2.5 [+0.7, +4.3] | 1326 | +1.9 [+0.1, +3.6] | +0.4 [-0.1, +1.0] |
| robber-value-ck4p-need | play | +1.7 [-0.0, +3.4] | +1.2 [-0.3, +2.9] | 1376 | +1.4 [-0.3, +3.1] | +0.3 [-0.1, +0.6] |
| b2-q30-vs-room-3p | play | +0.2 [-0.6, +1.1] | -0.1 [-0.8, +0.7] | 5364 | +0.4 [-0.5, +1.2] | -0.2 [-0.3, -0.0] FAIL |

### Martingale columns have mean 0 (z-scores by seat group)

| run | seats | columns | max |z| | share |z| > 1.96 | mean z^2 |
|---|---|---|---|---|---|
| robber-value-base4p-control | focal | 74 | 3.07 | 0.041 | 0.99 |
| robber-value-base4p-control | others | 74 | 3.07 | 0.041 | 0.99 |
| robber-value-r2-base4p-control | focal | 74 | 2.91 | 0.041 | 1.43 |
| robber-value-r2-base4p-control | others | 74 | 2.91 | 0.041 | 1.43 |
| robber-value-ns4p-control | focal | 74 | 2.68 | 0.041 | 0.94 |
| robber-value-ns4p-control | others | 74 | 2.68 | 0.041 | 0.94 |
| robber-value-r2-ns4p-control | focal | 74 | 2.11 | 0.027 | 0.75 |
| robber-value-r2-ns4p-control | others | 74 | 2.11 | 0.027 | 0.75 |
| robber-value-ck4p-control | focal | 76 | 2.25 | 0.013 | 0.75 |
| robber-value-ck4p-control | others | 76 | 2.25 | 0.013 | 0.75 |
| robber-value-r2-ck4p-control | focal | 76 | 2.57 | 0.013 | 0.77 |
| robber-value-r2-ck4p-control | others | 76 | 2.57 | 0.013 | 0.77 |
| b1-pls-vs-builder-3p | focal | 74 | 2.28 | 0.027 | 0.74 |
| b1-pls-vs-builder-3p | others | 74 | 2.19 | 0.041 | 0.83 |
| b1-pls-vs-room-3p | focal | 74 | 3.15 | 0.054 | 1.09 |
| b1-pls-vs-room-3p | others | 74 | 3.15 | 0.081 | 1.12 |
| b1-logit56-vs-builder-3p | focal | 74 | 2.27 | 0.027 | 0.88 |
| b1-logit56-vs-builder-3p | others | 74 | 2.56 | 0.054 | 0.99 |
| b1-logit56-vs-room-3p | focal | 74 | 3.12 | 0.068 | 1.03 |
| b1-logit56-vs-room-3p | others | 74 | 3.06 | 0.081 | 1.17 |
| port-route-base-3p | focal | 74 | 3.04 | 0.054 | 0.97 |
| port-route-base-3p | others | 74 | 2.66 | 0.027 | 0.83 |
| robber-value-base4p-need | focal | 74 | 2.00 | 0.027 | 0.87 |
| robber-value-base4p-need | others | 74 | 3.03 | 0.054 | 0.81 |
| robber-value-ns4p-need | focal | 74 | 2.67 | 0.041 | 0.89 |
| robber-value-ns4p-need | others | 74 | 2.31 | 0.068 | 0.87 |
| robber-value-ck4p-need | focal | 76 | 2.12 | 0.026 | 0.77 |
| robber-value-ck4p-need | others | 76 | 2.69 | 0.039 | 0.81 |
| b2-q30-vs-room-3p | focal | 74 | 2.41 | 0.054 | 0.94 |
| b2-q30-vs-room-3p | others | 74 | 2.34 | 0.041 | 0.98 |

### A/A (one random rotation per board, half the boards, setup point)

| run | method | coverage | bias (pp) | sd (pp) | mean SE (pp) | VR (reported) | VR (empirical sd^2) |
|---|---|---|---|---|---|---|---|
| robber-value-base4p-control | naive | 0.95 | -0.02 +- 0.45 | 2.85 | 2.74 | 1.00x | 1.00x |
| robber-value-base4p-control | measure | 0.95 | -0.03 +- 0.44 | 2.80 | 2.75 | 0.99x | 1.03x |
| robber-value-base4p-control | luck | 0.93 | -0.31 +- 0.40 | 2.56 | 2.49 | 1.21x | 1.24x |
| robber-value-base4p-control | state_luck_pls | 0.90 | -0.23 +- 0.42 | 2.67 | 2.50 | 1.20x | 1.14x |
| robber-value-base4p-control | state_luck_ridge | 0.90 | -0.25 +- 0.43 | 2.69 | 2.50 | 1.20x | 1.12x |
| robber-value-r2-base4p-control | naive | 0.95 | +0.66 +- 0.47 | 2.96 | 2.76 | 1.00x | 1.00x |
| robber-value-r2-base4p-control | measure | 0.95 | +0.68 +- 0.46 | 2.93 | 2.77 | 0.99x | 1.02x |
| robber-value-r2-base4p-control | luck | 0.95 | +0.66 +- 0.42 | 2.63 | 2.51 | 1.21x | 1.27x |
| robber-value-r2-base4p-control | state_luck_pls | 0.95 | +0.63 +- 0.41 | 2.58 | 2.52 | 1.21x | 1.32x |
| robber-value-r2-base4p-control | state_luck_ridge | 0.95 | +0.63 +- 0.41 | 2.60 | 2.51 | 1.21x | 1.30x |
| robber-value-ns4p-control | naive | 0.93 | -0.35 +- 0.57 | 3.60 | 3.51 | 1.00x | 1.00x |
| robber-value-ns4p-control | measure | 0.95 | -0.29 +- 0.54 | 3.41 | 3.55 | 0.98x | 1.11x |
| robber-value-ns4p-control | luck | 0.97 | -0.14 +- 0.51 | 3.25 | 3.49 | 1.02x | 1.23x |
| robber-value-ns4p-control | state_luck_pls | 0.95 | -0.21 +- 0.53 | 3.36 | 3.48 | 1.02x | 1.14x |
| robber-value-ns4p-control | state_luck_ridge | 0.95 | -0.21 +- 0.54 | 3.43 | 3.49 | 1.02x | 1.10x |
| robber-value-r2-ns4p-control | naive | 0.85 | -0.38 +- 0.67 | 4.21 | 3.51 | 1.00x | 1.00x |
| robber-value-r2-ns4p-control | measure | 0.85 | -0.54 +- 0.67 | 4.24 | 3.54 | 0.98x | 0.98x |
| robber-value-r2-ns4p-control | luck | 0.82 | -0.51 +- 0.64 | 4.04 | 3.43 | 1.05x | 1.08x |
| robber-value-r2-ns4p-control | state_luck_pls | 0.85 | -0.69 +- 0.66 | 4.18 | 3.42 | 1.05x | 1.01x |
| robber-value-r2-ns4p-control | state_luck_ridge | 0.80 | -0.70 +- 0.66 | 4.16 | 3.42 | 1.05x | 1.02x |
| robber-value-ck4p-control | naive | 0.88 | -1.12 +- 0.63 | 3.99 | 3.47 | 1.00x | 1.00x |
| robber-value-ck4p-control | measure | 0.90 | -1.21 +- 0.65 | 4.08 | 3.51 | 0.98x | 0.95x |
| robber-value-ck4p-control | luck | 0.93 | -0.72 +- 0.60 | 3.82 | 3.33 | 1.09x | 1.09x |
| robber-value-ck4p-control | state_luck_pls | 0.93 | -1.01 +- 0.62 | 3.90 | 3.37 | 1.07x | 1.05x |
| robber-value-ck4p-control | state_luck_ridge | 0.93 | -0.99 +- 0.60 | 3.82 | 3.40 | 1.05x | 1.09x |
| robber-value-r2-ck4p-control | naive | 0.93 | +1.20 +- 0.59 | 3.70 | 3.59 | 1.00x | 1.00x |
| robber-value-r2-ck4p-control | measure | 0.93 | +1.22 +- 0.59 | 3.71 | 3.61 | 0.99x | 0.99x |
| robber-value-r2-ck4p-control | luck | 0.95 | +1.05 +- 0.55 | 3.49 | 3.46 | 1.08x | 1.13x |
| robber-value-r2-ck4p-control | state_luck_pls | 0.95 | +1.08 +- 0.57 | 3.58 | 3.50 | 1.05x | 1.07x |
| robber-value-r2-ck4p-control | state_luck_ridge | 0.95 | +1.05 +- 0.59 | 3.75 | 3.50 | 1.05x | 0.98x |

Full-rotation A/A (identical games): largest |estimate| over the methods

| run | max |estimate| |
|---|---|
| robber-value-base4p-control | 3.14e-18 |
| robber-value-r2-base4p-control | 2.60e-18 |
| robber-value-ns4p-control | 4.35e-18 |
| robber-value-r2-ns4p-control | 4.49e-18 |
| robber-value-ck4p-control | 2.10e-18 |
| robber-value-r2-ck4p-control | 4.72e-18 |

### MLMC (finish a random alpha of the boards; surrogate = cross-fitted PLS-d4 win model at round R)

| run | R | alpha | luck after R | bias vs alpha=1 (pp) | surrogate-only bias (pp) | decisions saved | SE (pp) | full naive SE (pp) | efficiency at equal compute | alpha* |
|---|---|---|---|---|---|---|---|---|---|---|
| b1-pls-vs-builder-3p | 10 | 0.25 | no | -0.12 +- 0.09 | -5.41 | 0.47 | 1.55 | 0.77 | 0.47x | 1.00 |
| b1-pls-vs-builder-3p | 10 | 0.5 | no | +0.04 +- 0.06 | -5.30 | 0.31 | 1.14 | 0.77 | 0.67x | 1.00 |
| b1-pls-vs-builder-3p | 10 | 0.25 | yes | +0.07 +- 0.08 | -5.27 | 0.47 | 1.35 | 0.77 | 0.62x | 1.00 |
| b1-pls-vs-builder-3p | 10 | 0.5 | yes | -0.10 +- 0.05 | -5.37 | 0.31 | 1.06 | 0.77 | 0.77x | 1.00 |
| b1-pls-vs-builder-3p | 15 | 0.25 | no | +0.06 +- 0.09 | -4.01 | 0.34 | 1.43 | 0.77 | 0.44x | 1.00 |
| b1-pls-vs-builder-3p | 15 | 0.5 | no | -0.04 +- 0.05 | -4.14 | 0.22 | 1.07 | 0.77 | 0.68x | 1.00 |
| b1-pls-vs-builder-3p | 15 | 0.25 | yes | -0.02 +- 0.08 | -4.02 | 0.34 | 1.40 | 0.77 | 0.46x | 1.00 |
| b1-pls-vs-builder-3p | 15 | 0.5 | yes | +0.07 +- 0.04 | -4.10 | 0.22 | 0.99 | 0.77 | 0.78x | 1.00 |
| b1-pls-vs-room-3p | 10 | 0.25 | no | -0.19 +- 0.08 | -2.07 | 0.46 | 1.45 | 0.82 | 0.59x | 1.00 |
| b1-pls-vs-room-3p | 10 | 0.5 | no | -0.00 +- 0.05 | -1.99 | 0.31 | 1.08 | 0.82 | 0.83x | 1.00 |
| b1-pls-vs-room-3p | 10 | 0.25 | yes | +0.06 +- 0.08 | -1.95 | 0.46 | 1.39 | 0.82 | 0.64x | 1.00 |
| b1-pls-vs-room-3p | 10 | 0.5 | yes | +0.05 +- 0.05 | -2.00 | 0.31 | 1.05 | 0.82 | 0.87x | 1.00 |
| b1-pls-vs-room-3p | 15 | 0.25 | no | -0.08 +- 0.09 | -2.56 | 0.32 | 1.47 | 0.82 | 0.46x | 1.00 |
| b1-pls-vs-room-3p | 15 | 0.5 | no | -0.07 +- 0.05 | -2.55 | 0.21 | 1.08 | 0.82 | 0.73x | 1.00 |
| b1-pls-vs-room-3p | 15 | 0.25 | yes | +0.00 +- 0.07 | -2.56 | 0.32 | 1.33 | 0.82 | 0.56x | 1.00 |
| b1-pls-vs-room-3p | 15 | 0.5 | yes | +0.02 +- 0.05 | -2.52 | 0.21 | 1.06 | 0.82 | 0.75x | 1.00 |
| b1-logit56-vs-builder-3p | 10 | 0.25 | no | +0.09 +- 0.09 | -5.57 | 0.47 | 1.55 | 0.79 | 0.49x | 1.00 |
| b1-logit56-vs-builder-3p | 10 | 0.5 | no | +0.01 +- 0.06 | -5.58 | 0.31 | 1.13 | 0.79 | 0.70x | 1.00 |
| b1-logit56-vs-builder-3p | 10 | 0.25 | yes | +0.08 +- 0.08 | -5.42 | 0.47 | 1.42 | 0.79 | 0.57x | 1.00 |
| b1-logit56-vs-builder-3p | 10 | 0.5 | yes | +0.03 +- 0.05 | -5.60 | 0.31 | 1.04 | 0.79 | 0.83x | 1.00 |
| b1-logit56-vs-builder-3p | 15 | 0.25 | no | +0.04 +- 0.08 | -4.08 | 0.33 | 1.38 | 0.79 | 0.49x | 1.00 |
| b1-logit56-vs-builder-3p | 15 | 0.5 | no | +0.02 +- 0.05 | -4.08 | 0.22 | 1.07 | 0.79 | 0.69x | 1.00 |
| b1-logit56-vs-builder-3p | 15 | 0.25 | yes | +0.08 +- 0.08 | -3.98 | 0.33 | 1.43 | 0.79 | 0.45x | 1.00 |
| b1-logit56-vs-builder-3p | 15 | 0.5 | yes | +0.05 +- 0.04 | -4.09 | 0.22 | 1.00 | 0.79 | 0.79x | 1.00 |
| b1-logit56-vs-room-3p | 10 | 0.25 | no | -0.12 +- 0.09 | -1.49 | 0.46 | 1.53 | 0.82 | 0.53x | 1.00 |
| b1-logit56-vs-room-3p | 10 | 0.5 | no | +0.09 +- 0.05 | -1.48 | 0.30 | 1.10 | 0.82 | 0.80x | 1.00 |
| b1-logit56-vs-room-3p | 10 | 0.25 | yes | -0.09 +- 0.08 | -1.55 | 0.46 | 1.42 | 0.82 | 0.62x | 1.00 |
| b1-logit56-vs-room-3p | 10 | 0.5 | yes | +0.01 +- 0.05 | -1.50 | 0.30 | 1.04 | 0.82 | 0.89x | 1.00 |
| b1-logit56-vs-room-3p | 15 | 0.25 | no | -0.00 +- 0.09 | -1.65 | 0.32 | 1.50 | 0.82 | 0.44x | 1.00 |
| b1-logit56-vs-room-3p | 15 | 0.5 | no | -0.02 +- 0.05 | -1.66 | 0.21 | 1.11 | 0.82 | 0.70x | 1.00 |
| b1-logit56-vs-room-3p | 15 | 0.25 | yes | -0.06 +- 0.08 | -1.65 | 0.32 | 1.41 | 0.82 | 0.50x | 1.00 |
| b1-logit56-vs-room-3p | 15 | 0.5 | yes | -0.02 +- 0.04 | -1.59 | 0.21 | 1.02 | 0.82 | 0.82x | 1.00 |
| port-route-base-3p | 10 | 0.25 | no | -0.21 +- 0.14 | -1.74 | 0.46 | 2.23 | 1.12 | 0.47x | 1.00 |
| port-route-base-3p | 10 | 0.5 | no | +0.02 +- 0.07 | -1.73 | 0.31 | 1.50 | 1.12 | 0.81x | 1.00 |
| port-route-base-3p | 10 | 0.25 | yes | +0.08 +- 0.13 | -1.81 | 0.46 | 2.13 | 1.12 | 0.51x | 1.00 |
| port-route-base-3p | 10 | 0.5 | yes | +0.01 +- 0.08 | -1.73 | 0.31 | 1.56 | 1.12 | 0.74x | 1.00 |
| port-route-base-3p | 15 | 0.25 | no | -0.19 +- 0.12 | -1.57 | 0.33 | 2.02 | 1.12 | 0.46x | 1.00 |
| port-route-base-3p | 15 | 0.5 | no | -0.01 +- 0.07 | -1.42 | 0.22 | 1.48 | 1.12 | 0.73x | 1.00 |
| port-route-base-3p | 15 | 0.25 | yes | +0.05 +- 0.12 | -1.54 | 0.33 | 2.06 | 1.12 | 0.44x | 1.00 |
| port-route-base-3p | 15 | 0.5 | yes | +0.12 +- 0.07 | -1.49 | 0.22 | 1.49 | 1.12 | 0.72x | 1.00 |
| robber-value-base4p-need | 10 | 0.25 | no | -0.07 +- 0.09 | -0.93 | 0.39 | 1.53 | 0.82 | 0.47x | 1.00 |
| robber-value-base4p-need | 10 | 0.5 | no | -0.01 +- 0.06 | -0.93 | 0.26 | 1.14 | 0.82 | 0.69x | 1.00 |
| robber-value-base4p-need | 10 | 0.25 | yes | -0.04 +- 0.09 | -0.92 | 0.39 | 1.55 | 0.82 | 0.45x | 1.00 |
| robber-value-base4p-need | 10 | 0.5 | yes | -0.03 +- 0.05 | -0.93 | 0.26 | 1.12 | 0.82 | 0.72x | 1.00 |
| robber-value-base4p-need | 15 | 0.25 | no | +0.06 +- 0.10 | -0.30 | 0.21 | 1.58 | 0.82 | 0.34x | 1.00 |
| robber-value-base4p-need | 15 | 0.5 | no | -0.04 +- 0.05 | -0.28 | 0.14 | 1.07 | 0.82 | 0.67x | 1.00 |
| robber-value-base4p-need | 15 | 0.25 | yes | +0.16 +- 0.09 | -0.29 | 0.21 | 1.50 | 0.82 | 0.38x | 1.00 |
| robber-value-base4p-need | 15 | 0.5 | yes | -0.02 +- 0.05 | -0.27 | 0.14 | 1.11 | 0.82 | 0.63x | 1.00 |
| robber-value-ns4p-need | 10 | 0.25 | no | -0.03 +- 0.11 | -1.83 | 0.49 | 1.87 | 0.94 | 0.49x | 1.00 |
| robber-value-ns4p-need | 10 | 0.5 | no | -0.00 +- 0.06 | -1.78 | 0.33 | 1.30 | 0.94 | 0.77x | 1.00 |
| robber-value-ns4p-need | 10 | 0.25 | yes | +0.03 +- 0.11 | -1.83 | 0.49 | 1.87 | 0.94 | 0.49x | 1.00 |
| robber-value-ns4p-need | 10 | 0.5 | yes | -0.01 +- 0.06 | -1.79 | 0.33 | 1.31 | 0.94 | 0.77x | 1.00 |
| robber-value-ns4p-need | 15 | 0.25 | no | -0.05 +- 0.11 | -1.29 | 0.36 | 1.86 | 0.94 | 0.40x | 1.00 |
| robber-value-ns4p-need | 15 | 0.5 | no | -0.03 +- 0.06 | -1.24 | 0.24 | 1.31 | 0.94 | 0.68x | 1.00 |
| robber-value-ns4p-need | 15 | 0.25 | yes | +0.11 +- 0.12 | -1.30 | 0.36 | 1.93 | 0.94 | 0.37x | 1.00 |
| robber-value-ns4p-need | 15 | 0.5 | yes | +0.01 +- 0.06 | -1.25 | 0.24 | 1.26 | 0.94 | 0.73x | 1.00 |
| robber-value-ck4p-need | 10 | 0.25 | no | +0.05 +- 0.10 | -1.50 | 0.44 | 1.66 | 0.88 | 0.50x | 1.00 |
| robber-value-ck4p-need | 10 | 0.5 | no | -0.02 +- 0.06 | -1.49 | 0.30 | 1.22 | 0.88 | 0.73x | 1.00 |
| robber-value-ck4p-need | 10 | 0.25 | yes | +0.09 +- 0.11 | -1.49 | 0.44 | 1.74 | 0.88 | 0.46x | 1.00 |
| robber-value-ck4p-need | 10 | 0.5 | yes | +0.08 +- 0.06 | -1.49 | 0.30 | 1.19 | 0.88 | 0.77x | 1.00 |
| robber-value-ck4p-need | 15 | 0.25 | no | -0.06 +- 0.11 | -1.30 | 0.27 | 1.75 | 0.88 | 0.35x | 1.00 |
| robber-value-ck4p-need | 15 | 0.5 | no | +0.06 +- 0.06 | -1.29 | 0.18 | 1.21 | 0.88 | 0.64x | 1.00 |
| robber-value-ck4p-need | 15 | 0.25 | yes | +0.25 +- 0.11 | -1.23 | 0.27 | 1.84 | 0.88 | 0.31x | 1.00 |
| robber-value-ck4p-need | 15 | 0.5 | yes | +0.03 +- 0.06 | -1.31 | 0.18 | 1.21 | 0.88 | 0.64x | 1.00 |
| b2-q30-vs-room-3p | 10 | 0.25 | no | +0.03 +- 0.05 | -0.39 | 0.45 | 0.83 | 0.43 | 0.49x | 1.00 |
| b2-q30-vs-room-3p | 10 | 0.5 | no | -0.01 +- 0.03 | -0.40 | 0.30 | 0.61 | 0.43 | 0.71x | 1.00 |
| b2-q30-vs-room-3p | 10 | 0.25 | yes | -0.06 +- 0.05 | -0.39 | 0.45 | 0.81 | 0.43 | 0.51x | 1.00 |
| b2-q30-vs-room-3p | 10 | 0.5 | yes | +0.00 +- 0.03 | -0.40 | 0.30 | 0.60 | 0.43 | 0.73x | 1.00 |
| b2-q30-vs-room-3p | 15 | 0.25 | no | +0.02 +- 0.05 | -0.33 | 0.31 | 0.82 | 0.43 | 0.40x | 1.00 |
| b2-q30-vs-room-3p | 15 | 0.5 | no | -0.00 +- 0.03 | -0.33 | 0.21 | 0.62 | 0.43 | 0.61x | 1.00 |
| b2-q30-vs-room-3p | 15 | 0.25 | yes | -0.05 +- 0.04 | -0.33 | 0.31 | 0.74 | 0.43 | 0.48x | 1.00 |
| b2-q30-vs-room-3p | 15 | 0.5 | yes | -0.03 +- 0.02 | -0.33 | 0.21 | 0.55 | 0.43 | 0.76x | 1.00 |

### Live CRN runs (150 boards x 4 rotations each)

| scenario | dice stream | method | estimate (pp) | SE (pp) | multiplier vs shared naive | board-variance ratio [95% joint bootstrap] |
|---|---|---|---|---|---|---|
| base4p | shared | naive | +14.7 [+10.5, +18.7] | 1.97 | 1.00x | 1.00x [1.00, 1.00] |
| base4p | shared | measure | +14.7 [+10.5, +18.7] | 1.97 | 1.00x | 1.00x [1.00, 1.00] |
| base4p | shared | luck | +14.5 [+10.8, +18.0] | 1.83 | 1.16x | 1.16x [1.04, 1.29] |
| base4p | shared | state_luck_pls | +14.5 [+11.0, +18.0] | 1.80 | 1.20x | 1.20x [1.07, 1.34] |
| base4p | shared | state_luck_ridge | +14.4 [+10.8, +18.0] | 1.80 | 1.20x | 1.20x [1.08, 1.33] |
| base4p | isolated | naive | +12.2 [+8.0, +16.2] | 2.03 | 0.94x | 0.94x [0.70, 1.28] |
| base4p | isolated | measure | +12.2 [+8.0, +16.2] | 2.03 | 0.94x | 0.94x [0.70, 1.28] |
| base4p | isolated | luck | +12.2 [+8.4, +15.9] | 1.90 | 1.08x | 1.08x [0.80, 1.47] |
| base4p | isolated | state_luck_pls | +12.0 [+8.0, +15.7] | 1.94 | 1.03x | 1.03x [0.77, 1.40] |
| base4p | isolated | state_luck_ridge | +11.9 [+8.0, +15.7] | 1.93 | 1.03x | 1.03x [0.77, 1.41] |
| ck4p | shared | naive | +4.3 [+1.7, +7.2] | 1.45 | 1.00x | 1.00x [1.00, 1.00] |
| ck4p | shared | measure | +4.3 [+1.7, +7.2] | 1.45 | 1.00x | 1.00x [1.00, 1.00] |
| ck4p | shared | luck | +4.6 [+2.0, +7.5] | 1.42 | 1.04x | 1.04x [0.94, 1.15] |
| ck4p | shared | state_luck_pls | +4.4 [+1.8, +7.4] | 1.43 | 1.03x | 1.03x [0.94, 1.13] |
| ck4p | shared | state_luck_ridge | +4.4 [+1.8, +7.3] | 1.43 | 1.03x | 1.03x [0.94, 1.13] |
| ck4p | isolated | naive | +5.0 [+2.0, +8.0] | 1.50 | 0.94x | 0.94x [0.67, 1.36] |
| ck4p | isolated | measure | +5.0 [+2.0, +8.0] | 1.50 | 0.94x | 0.94x [0.67, 1.36] |
| ck4p | isolated | luck | +5.1 [+2.1, +7.9] | 1.48 | 0.96x | 0.96x [0.70, 1.34] |
| ck4p | isolated | state_luck_pls | +5.3 [+2.4, +8.1] | 1.47 | 0.97x | 0.97x [0.70, 1.36] |
| ck4p | isolated | state_luck_ridge | +5.1 [+2.2, +8.0] | 1.45 | 1.00x | 1.00x [0.72, 1.40] |

