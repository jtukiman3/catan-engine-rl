# Measurement module (catan_engine.measure): validation, 2026-12-03

Spec: docs/superpowers/specs/2026-12-03-measurement-module-design.md. Code: `src/catan_engine/measure/`
(commit 88d4f0a). Reproduce: `PYTHONPATH=src python scripts/measure_validation.py --out OUT --cache CACHE`
(about 95 minutes with 4 replay workers, peak about 1.4 GB). Raw results:
`work/state-compression-20261130/measure/validation.json` and `validation-tables.txt`.

## Summary

- **The estimator is sound.** A/A coverage of the adjusted 95% CI is 0.94-0.96 at every treatment point
  (naive 0.94), bias at most 0.05 SD (pooled over 360 subsets). Adjusted estimates on random halves agree with
  the naive full-run estimate at the legal point. A post-treatment covariate is refused with a reason.
- **The gains are small on our runs, and they are zero at board, setup and play.** Every run is fully
  seat-rotated, and policies are seeded by seat. So every function of (board, seat), and with a shared
  deterministic setup policy also the whole post-setup position, is already balanced within each board. The
  control variate then equals the naive estimate *exactly* (factor 1.00 at board/setup/play on all 9 runs).
  Even with one random seat per game (the A/A design, where nothing is balanced), seat, board and
  post-setup state buy at most 1.01x, because the post-setup win model has out-of-fold R2 of only -0.02 to 0.06.
  The spec's expected 1.1-1.3x at setup does not appear.
- **Real gains need a late treatment point:** 1.1-1.2x at turn:10 and 1.2-1.6x at turn:15 (A/A, Base and C&K;
  less on New Shores and the search run). That is only valid when the arms are identical before round N, which
  none of these experiments is.
- **The balance check found a mis-declared treatment point in real data.** In b1-*-vs-room the focal policy
  (Builder setup) and the room bots (port_route_tuned setup) place differently, so the true point is
  **setup**, not play. Declared as play, the balance check fails (-1.5 to -1.7pp) and the "adjusted"
  excess moves by +1.5 to +1.7pp. The b1-*-vs-builder runs share Builder's setup and pass.

## A/A coverage and bias

Arms identical: the robber-value control runs (`*_control` has the same behaviour hash as the room bot).
In a fully rotated run of identical, seat-seeded policies, the rotations of a board are the *same game*, so the
excess is exactly 0 with zero variance. That check is degenerate. Each subset therefore keeps **one random
rotation per board**: the control policy sits in a uniformly random seat, its true excess is exactly 0, and
the estimator faces real noise. Each row covers 60 subsets of half the boards, each with a fresh seat draw.
Subsets overlap, so the bias SE is optimistic.

| run | point | coverage adj | coverage naive | bias adj (pp) ± SE | SD adj / naive (pp) | mean SE adj (pp) | mean VR |
|---|---|---|---|---|---|---|---|
| base4p-control | board | 0.92 | 0.92 | -0.29 ± 0.37 | 2.89 / 2.92 | 2.73 | 1.00 |
| base4p-control | setup | 0.90 | 0.92 | -0.34 ± 0.37 | 2.90 / 2.92 | 2.73 | 0.99 |
| base4p-control | play | 0.90 | 0.92 | -0.35 ± 0.38 | 2.91 / 2.92 | 2.71 | 1.01 |
| base4p-control | turn:5 | 0.93 | 0.92 | -0.45 ± 0.35 | 2.75 / 2.92 | 2.61 | 1.09 |
| base4p-control | turn:10 | 0.90 | 0.92 | -0.38 ± 0.34 | 2.61 / 2.92 | 2.48 | 1.21 |
| base4p-control | turn:15 | 0.92 | 0.92 | -0.09 ± 0.29 | 2.26 / 2.92 | 2.26 | 1.46 |
| r2-base4p-control | board | 0.95 | 0.93 | -0.52 ± 0.30 | 2.36 / 2.38 | 2.72 | 1.00 |
| r2-base4p-control | setup | 0.95 | 0.93 | -0.55 ± 0.31 | 2.37 / 2.38 | 2.73 | 0.99 |
| r2-base4p-control | play | 0.95 | 0.93 | -0.53 ± 0.30 | 2.35 / 2.38 | 2.70 | 1.01 |
| r2-base4p-control | turn:5 | 0.97 | 0.93 | -0.49 ± 0.28 | 2.18 / 2.38 | 2.56 | 1.13 |
| r2-base4p-control | turn:10 | 0.97 | 0.93 | -0.37 ± 0.27 | 2.13 / 2.38 | 2.38 | 1.31 |
| r2-base4p-control | turn:15 | 1.00 | 0.93 | -0.35 ± 0.23 | 1.80 / 2.38 | 2.16 | 1.60 |
| ns4p-control | board | 0.93 | 0.93 | +0.37 ± 0.44 | 3.39 / 3.40 | 3.56 | 1.00 |
| ns4p-control | setup | 0.92 | 0.93 | +0.36 ± 0.44 | 3.44 / 3.40 | 3.58 | 0.99 |
| ns4p-control | play | 0.92 | 0.93 | +0.35 ± 0.44 | 3.44 / 3.40 | 3.55 | 1.00 |
| ns4p-control | turn:5 | 0.90 | 0.93 | +0.44 ± 0.43 | 3.35 / 3.40 | 3.49 | 1.04 |
| ns4p-control | turn:10 | 0.93 | 0.93 | +0.37 ± 0.41 | 3.21 / 3.40 | 3.32 | 1.15 |
| ns4p-control | turn:15 | 0.95 | 0.93 | +0.35 ± 0.38 | 2.92 / 3.40 | 3.12 | 1.30 |
| r2-ns4p-control | board | 0.93 | 0.93 | -0.05 ± 0.48 | 3.75 / 3.74 | 3.53 | 1.00 |
| r2-ns4p-control | setup | 0.98 | 0.93 | -0.05 ± 0.48 | 3.73 / 3.74 | 3.55 | 0.99 |
| r2-ns4p-control | play | 0.97 | 0.93 | -0.05 ± 0.47 | 3.68 / 3.74 | 3.55 | 0.99 |
| r2-ns4p-control | turn:5 | 0.98 | 0.93 | -0.01 ± 0.48 | 3.70 / 3.74 | 3.51 | 1.01 |
| r2-ns4p-control | turn:10 | 0.95 | 0.93 | -0.20 ± 0.47 | 3.68 / 3.74 | 3.40 | 1.08 |
| r2-ns4p-control | turn:15 | 0.97 | 0.93 | +0.09 ± 0.45 | 3.49 / 3.74 | 3.22 | 1.20 |
| ck4p-control | board | 0.95 | 0.95 | -0.23 ± 0.41 | 3.19 / 3.19 | 3.53 | 1.00 |
| ck4p-control | setup | 0.95 | 0.95 | -0.17 ± 0.42 | 3.22 / 3.19 | 3.55 | 0.99 |
| ck4p-control | play | 0.93 | 0.95 | -0.21 ± 0.43 | 3.35 / 3.19 | 3.55 | 0.99 |
| ck4p-control | turn:5 | 0.95 | 0.95 | -0.21 ± 0.39 | 3.04 / 3.19 | 3.26 | 1.17 |
| ck4p-control | turn:10 | 0.95 | 0.95 | +0.12 ± 0.33 | 2.58 / 3.19 | 3.01 | 1.38 |
| ck4p-control | turn:15 | 0.98 | 0.95 | -0.07 ± 0.30 | 2.34 / 3.19 | 2.76 | 1.64 |
| r2-ck4p-control | board | 0.95 | 0.95 | +0.11 ± 0.38 | 2.91 / 2.91 | 3.55 | 1.00 |
| r2-ck4p-control | setup | 0.95 | 0.95 | +0.13 ± 0.38 | 2.95 / 2.91 | 3.56 | 0.99 |
| r2-ck4p-control | play | 0.95 | 0.95 | +0.15 ± 0.39 | 3.03 / 2.91 | 3.56 | 0.99 |
| r2-ck4p-control | turn:5 | 0.97 | 0.95 | +0.03 ± 0.36 | 2.82 / 2.91 | 3.34 | 1.13 |
| r2-ck4p-control | turn:10 | 0.95 | 0.95 | +0.14 ± 0.36 | 2.79 / 2.91 | 3.16 | 1.26 |
| r2-ck4p-control | turn:15 | 0.95 | 0.95 | +0.22 ± 0.35 | 2.70 / 2.91 | 2.85 | 1.55 |

Pooled over the 6 runs (360 subsets per point):

| point | coverage adjusted | coverage naive | bias / SD | mean variance reduction |
|---|---|---|---|---|
| board | 0.939 | 0.936 | -0.04 | 1.00 |
| setup | 0.942 | 0.936 | -0.05 | 0.99 |
| play | 0.936 | 0.936 | -0.05 | 1.00 |
| turn:5 | 0.950 | 0.936 | -0.05 | 1.09 |
| turn:10 | 0.942 | 0.936 | -0.03 | 1.23 |
| turn:15 | 0.961 | 0.936 | -0.01 | 1.46 |

The reported SE tracks the realised SD across subsets (for example Base r1 turn:15: SE 2.26pp, SD 2.26pp).

## Variance reduction per treatment point on real runs

Each cell gives the variance-reduction factor for the focal policy's (lineup slot 0) win-rate excess, with
equivalent naive games in parentheses. Only the legal point and earlier ones are valid estimates for the run.
Later columns show what the covariates *would* buy if the arms were identical up to that round. Games in
the setup-play-factorial experiment home are only 12-game smokes (read, not used). The vs-room "legal"
column was run as play; see the leakage section: the true point is setup.

| run | legal | games | board | setup | play | turn:5 | turn:10 | turn:15 |
|---|---|---|---|---|---|---|---|---|
| b1-pls-vs-builder-3p | play | 3000 | 1.00x (3000) | 1.00x (3000) | 1.00x (3000) | 1.01x (3040) | 1.08x (3244) | 1.20x (3593) |
| b1-pls-vs-room-3p | play | 3000 | 1.00x (3000) | 1.00x (3000) | 1.04x (3121) | 1.09x (3261) | 1.20x (3611) | 1.45x (4344) |
| b1-logit56-vs-builder-3p | play | 3000 | 1.00x (3000) | 1.00x (3000) | 1.00x (3000) | 1.03x (3083) | 1.12x (3372) | 1.24x (3726) |
| b1-logit56-vs-room-3p | play | 3000 | 1.00x (3000) | 1.00x (3000) | 1.04x (3120) | 1.10x (3312) | 1.22x (3672) | 1.46x (4389) |
| port-route-base-3p | setup | 900 | 1.00x (900) | 1.00x (900) | 1.00x (902) | 1.04x (938) | 1.09x (985) | 1.26x (1134) |
| robber-value-base4p-need | play | 2000 | 1.00x (2000) | 1.00x (2000) | 1.00x (2000) | 1.03x (2068) | 1.09x (2181) | 1.27x (2538) |
| robber-value-ns4p-need | play | 1200 | 1.00x (1200) | 1.00x (1200) | 1.00x (1200) | 1.01x (1214) | 1.06x (1267) | 1.12x (1339) |
| robber-value-ck4p-need | play | 1200 | 1.00x (1200) | 1.00x (1200) | 1.00x (1200) | 1.00x (1194) | 1.03x (1238) | 1.07x (1281) |
| b2-q30-vs-room-3p | play | 4500 | 1.00x (4500) | 1.00x (4500) | 1.00x (4500) | 1.01x (4525) | 1.03x (4657) | 1.05x (4731) |

Out-of-fold R2 of the covariate win model: about 0.00 at setup, -0.02 to 0.06 at play (post-setup Builder-56 or
pooled state), about 0.2 at turn:10, and higher by turn:15. The factor follows R2, after the rotation has
already removed the part of R2 that is balanced within boards.

Power, from `games_needed` (alpha 0.05, power 0.8; one run's excess):

| run | naive SE | games for 2pp | games for 1pp | 2pp if turn:15 were legal |
|---|---|---|---|---|
| b1-pls-vs-builder-3p | 0.77pp | 3511 | 14042 | 2932 |
| robber-value-base4p-need | 0.82pp | 2622 | 10486 | 2066 |
| robber-value-ns4p-need | 0.94pp | 2090 | 8360 | 1874 |
| b2-q30-vs-room-3p | 0.43pp | 1610 | 6440 | 1532 |

## Half-sample agreement

For each of 40 random halves of the boards, the adjusted estimate at the run's declared point was checked: is the
naive full-run estimate inside its CI? Share within: b1-pls-vs-builder 0.975, b1-logit56-vs-builder 0.975,
port-route-base-3p 1.00, robber-value base/ns/ck-need 1.00 / 1.00 / 1.00, b2-q30 0.975 (mean gaps <= 0.16pp).
Exception: b1-pls-vs-room 0.90 and b1-logit56-vs-room 0.85, with a mean gap of +1.5 to +1.6pp. That is the
mis-declared point below, not estimator noise. At their true point (setup) the adjusted estimate is the naive
one exactly.

## Leakage: refusal and what it would have cost

CLI: `python -m catan_engine.measure estimate port-route-base-3p --treatment-point setup --covariates
seat,board,post_setup` exits with code 3:

> refused: refused covariate(s) post_setup at treatment point setup -- post_setup: the post-setup state (round 0)
> is measured after the treatment point setup: the arms' initial placements differ, so it already contains the
> treatment's effect and adjusting for it would absorb (bias) the effect. Allowed at setup: seat, board.

The same check runs in spec validation (`analysis.measure`), and dice luck is refused with its reason (below).
To show what the refusal prevents, the round-15 state was fitted directly (bypassing the check) on runs
whose arms differ from play on:

| run | legal adjusted excess | with round-15 state | balance (should be 0) |
|---|---|---|---|
| b1-pls-vs-builder-3p | +7.7pp | +3.8pp | +4.0pp FAIL |
| b1-logit56-vs-builder-3p | +8.6pp | +4.1pp | +4.5pp FAIL |
| robber-value-base4p-need | +1.3pp | +0.3pp | +1.0pp FAIL |
| robber-value-ns4p-need | +2.3pp | +1.3pp | +1.0pp FAIL |
| robber-value-ck4p-need | +1.7pp | +1.3pp | +0.4pp ok |
| b2-q30-vs-room-3p | +0.2pp | +0.3pp | -0.1pp ok |

A post-treatment state absorbs half or more of a real effect. The balance check catches it when the effect is
large. It is a diagnostic, not a proof: small leaks pass it (C&K, b2).

## Dice luck: left out

The spec allowed the exogenous dice form of the luck-eval measure (luck-eval 28397e8, `luck.py`). It is not used,
for two reasons. The engine draws dice from the same `random.Random` stream as steals, so after the first steal
the rolls a game sees depend on the policies. The luck-eval terms are per-seat production, which depends on
placement. They are zero-mean martingales, so they would in fact be unbiased control variates at any point,
but that is a different argument from "pre-treatment". It also needs a second replay hook, so it is left as a
follow-up. Asking for `dice` is refused with this reason.

## Map axes (Base, 1000 boards of the b1 runs)

`python -m catan_engine.measure maps b1/b1-*-3p` (MAPS.md in `measure/maps-base-b1`). 18 board features
(adjacent 6/8 is constant on this generator, so it is dropped). Only the first two axes are stable:

| axis | name (top loadings) | variance | stability |
|---|---|---|---|
| 1 | **resource balance**: pip spread (CV) +0.57 vs scarcest resource's share -0.55, ore pips -0.36 | 15% | 0.97 |
| 2 | **spot richness**: top-5 spot pips +0.59, spot spread +0.56, best spot +0.48 | 13% | 0.97 |
| 3 | wool vs lumber (+ 3:1 port) | 8% | 0.64 unstable |
| 4 | grain vs wool + lumber | 7% | 0.44 unstable |
| 5 | brick vs ore + grain | 7% | 0.28 unstable |

Heterogeneity: no effect holds after Bonferroni correction across the 5 axes. Best nominal lead: builder_pls's
excess over Builder falls on spot-rich maps, -1.6pp per SD [-3.0, -0.3] (sign share 0.99). The terciles run
+8.9 / +8.3 / +6.0, so the value picker helps least when the best spots are obvious. On New Shores
(robber-value ns4p runs, Seafarers group included), the first seat's advantage rises +5.0pp per SD along
"ore + lumber vs wool" (Bonferroni holds), but that axis itself is unstable (0.12). Read it as a lead, not a
finding.

## What this means for running experiments

- With full rotation and seat-seeded policies, keep using the naive estimate for board/setup/play
  treatments: rotation already does the blocking. The module confirms this (factor 1.00) instead of
  promising gains.
- Declare the treatment point honestly, and read the balance line. It caught the vs-room setup difference here.
- Bigger savings would need either a stronger early-state value model (post-setup R2 is the ceiling: 0.06
  gives about nothing) or designs that branch late (common random numbers up to round N, then the arms). The
  latter is where turn:N covariates give 1.2-1.6x.
