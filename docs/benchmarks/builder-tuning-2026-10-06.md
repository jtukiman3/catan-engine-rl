# Builder value-weight tuning (CMA-ES, fixed vs phased) — 6 October 2026

Status: completed 7 October 2026. Design registered before the first
training game; results below. Branch `builder-tuning`, not merged. No
playable default is changed. Numbers: [builder-tuning-2026-10-06.json](builder-tuning-2026-10-06.json)
(`scripts/report_builder_tuning.py`).

**Headline.** CMA-ES-tuned *fixed* weights beat the default Builder on fresh
boards on the registered primary composite (3p/4p x Builder/MCTS rivals):
**+9.7pp [+7.5, +11.9]**. Point estimates are positive against every rival
tried; the intervals exclude 0 against Builder and MCTS v2 (+8.9pp 3p,
+10.0pp 4p; MCTS was never in training) and ValueFunction 4p (+9.5pp), but
ValueFunction 3p (+3.6pp) and AlphaBeta 3p (+4.2pp) remain inconclusive.
The *phased* schedule did **not** beat fixed (composite -2.2pp [-4.6, +0.3]).
Secondary: the tuned fixed weights beat the 2026-10-05 prior weights (+4.2pp
composite [+1.8, +6.5]). Behaviour shifted consistently with the weights:
the tuned Builder holds fewer cards, discards 30-45% fewer cards, builds ~60%
more roads (more Longest Road) and buys fewer development cards.

## Question and hypotheses

The Base Builder (`BuildPolicy.value`) scores afterstates with a fixed linear
formula: VP x 20 plus ten hand-set coefficients (income, variety, expansion,
road, knight, development, hand, discard, city, settlement), the same at every
stage of the game. A crude 2026-10-05 search (random mutation, 3 generations
x 5 candidates, 24 screening games each) reported +10.6pp (3p) and +8.8pp (4p)
over the default Builder on 60 holdout boards, but only in the pinned
Catanatron engine, only against Builder, and not against ValueFunction.

- H1: a well-founded optimizer (CMA-ES, common random numbers, hundreds of
  games per candidate, mixed opponents) finds fixed weights that beat the
  default Builder on fresh boards in this engine, against Builder rivals and
  against rivals it never trained against (MCTS v2, Catanatron AlphaBeta).
- H2: letting each coefficient move between an early and a late value (phase
  schedule) beats the best fixed weights for the same game budget.
- Null results are acceptable outcomes.

## Method

Parametrization (`src/catan_engine/builder_params.py`): `ParamBuildPolicy`
is `BuildPolicy` with `value()` coefficients read from data, same terms and
evaluation order; with the default weights it is bit-identical (same
behaviour hashes `f800da8b0329` base3p / `02764900fa9e` base4p as `builder`;
`builder.py` untouched). Phased weights are `early + p (late - early)`, with
progress `p = clamp((m - 2) / (target - 3), 0, 1)`, `m` the highest score at the
table (own score with own hidden VP cards, opponents' public scores). `p` is
fixed once per decision from the decision's own observation, so all candidate
actions of a decision are scored with one weight vector. 0 through setup and
at the start of play (everyone has 2), 1 when someone is a point from winning.

Optimizer (`scripts/tune_builder_cma.py`, `scripts/builder_cma.py`): CMA-ES
on log multipliers of the default weights (`w = default * exp(clip(x, -3, 3))`),
x0 = 0 (default Builder), sigma0 = 0.5, lambda = 12 in both arms (fixed: 10
parameters; phased: 20, early then late). Generation 0 injects the 2026-10-05
3p and 4p weights (phased: early = late = prior) in place of two samples
(Mahalanobis step clipped). The CMA mean ("center") is evaluated each
generation alongside the population but never enters the update.

Fitness: mean over four panels of the candidate's win-rate excess over fair
share (truncated/errored games are non-wins), the candidate in one seat:

| Panel | Engine | Players | Rivals | Boards x seats | Games |
|---|---|---|---|---|---|
| local3 | this engine (Python), seeded random boards | 3 | 2 default Builders | 50 x 3 rotations | 150 |
| local4 | this engine (Python), seeded random boards | 4 | 3 default Builders | 40 x 4 rotations | 160 |
| ext3 | pinned Catanatron (2026-10-05 adapter) | 3 | 2 ValueFunction | 34 x 3 seats | 102 |
| ext4 | pinned Catanatron | 4 | 3 ValueFunction | 25 x 4 seats | 100 |

512 games per candidate per generation; 13 candidates (12 + center) per arm per
generation. Every candidate of a generation, in both arms, plays the same
boards, dice seeds and seats (common random numbers); boards are fresh every
generation. MCTS is never in the fitness. Local rules: base, 10 VP, domestic
trade on (Builder neither proposes nor accepts), paired turns, 5000-step cap,
policy seed `seed*1009+seat` as `headless`; board/dice seeds from the
framework's `_derive(base, "board|i")` / `"dice|i|0"` with base
71000000+g (3p) and 72000000+g (4p). Catanatron: board from
`Random(seed)`, seed 760000000+1000g+i (3p) / 761000000+1000g+i (4p).

Selection: after training, a validation set (fresh, 1024 games per candidate,
bases 73000000/74000000, 765000000/766000000) compares the default, the two
prior weight sets and, per arm, the final CMA mean and the best-scoring
generation center. The best validated candidate per arm is frozen into
`src/catan_engine/builder_weights/` and committed before any holdout game.

Holdout (THE result), fresh boards disjoint from training and validation
(checked by `tune_builder_cma.py check-seeds`):

- Experiment framework, official runs (committed specs, clean `src/`), base
  3p (boards.seed 20261063) and 4p (20261064), every seat rotation: focal in
  {prior 3p, prior 4p, tuned fixed, tuned phased} vs default Builder rivals
  (the default focal is exactly 1/n there); focal in {default, prior 3p,
  prior 4p, fixed, phased} vs MCTS v2 rivals (`catan_engine.expansion_mcts:SearchPolicy`).
- Outside the framework (different engine): pinned Catanatron, every seat,
  vs ValueFunction 3p (150 boards) and 4p (100), vs AlphaBeta 3p (80), each
  game replay-verified.
- Statistic: paired gain in focal win rate vs the default Builder,
  board-clustered bootstrap 95% CI (10000 draws). Behaviour from the
  framework's box scores.

Decision rule (registered before any holdout game, after Codex review):

- Two primary contrasts, each on the *composite* = mean of the four framework
  holdout panels (3p and 4p, Builder rivals and MCTS rivals), bootstrapping
  boards independently per player count: **P1** tuned fixed (A) minus default;
  **P2** phased (B) minus fixed (A). A claim needs the 95% CI above 0.
- Everything else (each panel alone, Catanatron ValueFunction/AlphaBeta, the
  prior weights, phased minus default) is secondary and descriptive; marginal
  intervals there are not multiplicity-adjusted.
- A promotion recommendation additionally requires that no secondary panel's
  CI lies entirely below 0.
- P2 is "does phasing win under this fixed search budget"; 20 parameters get
  the same games as 10, so a null P2 is inconclusive about phase schedules in
  general, not evidence that they cannot help.
- Truncated games (5000-step cap locally, 500 turns externally) are non-wins
  in the training fitness; the holdout follows the framework (truncated games
  censored and counted). Truncation rates are reported per candidate; more
  than 1% would be investigated before any claim.

Budget: about 5 generations per arm (wall clock), 5 workers on a shared 8-core
machine.

## Execution log and deviations from the registered design

- First launch (15:40) stopped after ~1400 games for the Codex review fixes
  (content-addressed cache, sealed external holdout, decision rule); all
  training data was discarded and training restarted from scratch at 15:52.
- Training ran 5 generations per arm, interleaved (fixed g, phased g), with 5
  workers; at the orchestrator's request workers went to 7 at the phased
  generation-4 boundary (resumed from its saved candidates; worker count does
  not change any game).
- Before any holdout game the MCTS-rival specs were halved (first 150 / 125
  boards of the same board seeds) to fit the time budget, as the user asked
  that the Builder and ValueFunction panels be finished first.
- Validation (about 2 h 10 min) and the 3p phased-vs-MCTS holdout run (about
  2 h 20 min) were paused by the user (SIGSTOP) and resumed; no game or seed
  changed (a few in-flight rows' live timing includes the pause). All
  framework holdout runs used 7 workers.
- The first AlphaBeta invocation refused to start (before any game) because
  `scripts/report_builder_tuning.py` had an uncommitted edit, as the seal
  requires; the edit was set aside and a second invocation at the same sealed
  commit (`7f18bfe`) ran all 1200 games. No AlphaBeta outcome existed before
  the refusal.
- Holdout truncation: the analysis follows the framework (a truncated game
  would be censored and counted, not scored); none occurred anywhere
  (training, validation, framework or external holdout).

## Results

### Training (5 generations per arm, 13 x 512 games per generation)

Fitness = mean of the four panels' win-rate excess over fair share. The
default Builder scores 0 on the two Builder panels by construction and about
+0.2 against ValueFunction, so the default's fitness is about 0.10. Boards
change every generation, so centers of different generations are not on the
same games; both arms share every generation's games.

| gen | fixed center | fixed best | fixed pop mean | phased center | phased best | phased pop mean |
|---|---|---|---|---|---|---|
| 0 | 0.111 (default) | 0.192 (prior 3p/4p) | 0.125 | 0.111 (default) | 0.192 (prior) | 0.105 |
| 1 | 0.124 | 0.178 | 0.135 | 0.149 | 0.189 | 0.127 |
| 2 | 0.159 | 0.197 | 0.151 | 0.188 | 0.202 | 0.166 |
| 3 | 0.190 | 0.211 | 0.130 | 0.180 | 0.178 | 0.141 |
| 4 | 0.202 | 0.193 | 0.146 | 0.152 | 0.210 | 0.160 |

Sigma stayed near 0.5 (fixed 0.49 -> 0.56; phased 0.47 -> 0.45): with ~2pp
fitness noise per candidate the search had not converged after 5 generations.
No truncated or errored training game.

### Validation (fresh seeds, 1024 games per candidate)

| candidate | fitness | local3 | local4 | ext3 (VF) | ext4 (VF) |
|---|---|---|---|---|---|
| default | 0.090 | 0 | 0 | +0.201 | +0.160 |
| prior 3p | 0.201 | +0.103 | +0.106 | +0.319 | +0.275 |
| prior 4p | 0.175 | +0.080 | +0.075 | +0.279 | +0.265 |
| fixed final mean (**selected A**) | 0.193 | +0.077 | +0.125 | +0.299 | +0.270 |
| fixed center g4 | 0.189 | +0.087 | +0.091 | +0.314 | +0.265 |
| phased final mean | 0.195 | +0.103 | +0.097 | +0.324 | +0.255 |
| phased center g2 (**selected B**) | 0.201 | +0.127 | +0.088 | +0.324 | +0.265 |

On validation the prior 3p weights tied the best tuned candidates; the
holdout separates them (below).

### Selected weights

Multipliers of the default in brackets. Files:
`src/catan_engine/builder_weights/tuned-{fixed,phased}-20261006.json`,
factories `catan_engine.builder_params:tuned_fixed` / `:tuned_phased`.

| weight | default | fixed (A) | phased early | phased late | prior 3p | prior 4p |
|---|---|---|---|---|---|---|
| income | 8 | 26 (x3.25) | 10.7 (x1.34) | 12.7 (x1.58) | 7.42 (x0.93) | 27.4 (x3.42) |
| variety | 2 | 1.69 (x0.85) | 1.37 (x0.68) | 1.53 (x0.77) | 1.14 (x0.57) | 6.55 (x3.28) |
| expansion | 0.08 | 0.111 (x1.39) | 0.106 (x1.33) | 0.165 (x2.06) | 0.101 (x1.27) | 0.137 (x1.72) |
| road | 0.3 | 0.246 (x0.82) | 0.199 (x0.66) | 0.266 (x0.89) | 0.263 (x0.88) | 0.358 (x1.19) |
| knight | 0.7 | 2.12 (x3.03) | 1.01 (x1.44) | 0.665 (x0.95) | 0.671 (x0.96) | 1.15 (x1.64) |
| development | 0.6 | 0.491 (x0.82) | 0.424 (x0.71) | 0.4 (x0.67) | 0.337 (x0.56) | 0.753 (x1.26) |
| hand | 0.1 | 0.0447 (x0.45) | 0.112 (x1.12) | 0.0719 (x0.72) | 0.065 (x0.65) | 0.0877 (x0.88) |
| discard | 0.25 | 0.547 (x2.19) | 0.335 (x1.34) | 0.497 (x1.99) | 0.356 (x1.42) | 0.939 (x3.76) |
| city | 0.25 | 0.324 (x1.30) | 0.136 (x0.54) | 0.136 (x0.54) | 0.105 (x0.42) | 0.208 (x0.83) |
| settlement | 0.35 | 0.14 (x0.40) | 0.251 (x0.72) | 0.197 (x0.56) | 0.233 (x0.67) | 0.198 (x0.57) |

Common to every strong candidate: discard risk penalised more, hand size and
the settlement-affordability penalty weighted less, development cards less,
expansion quality more. The phased winner mostly scales income, expansion
and discard up late. Individual coefficients are weakly identified (VP is
fixed at 20, so the whole vector also sets the exchange rate against VP).

### Holdout: framework runs (official; THE result)

All 20 runs official (clean `src/`, committed specs, commit `7f18bfe`), every
game completed (no truncation, no error), every box score `ok`. Directories:
`work/builder-tuning-20261006/tree/work/experiments/builder-tuning-{3p,4p}-<focal>-vs-<rival>/`
(report.md, report.json, games.jsonl.gz, replays). Builder rivals: 300 (3p)
and 250 (4p) boards x every rotation; MCTS v2 rivals: the first 150 / 125 of
the same boards. Focal win rate; paired gain vs the default focal on the same
boards (vs Builder rivals the default is exactly 1/n), board bootstrap 95%.

| focal | 3p vs Builder | 4p vs Builder | 3p vs MCTS v2 | 4p vs MCTS v2 |
|---|---|---|---|---|
| default | 33.3% | 25.0% | 41.1% | 28.6% |
| prior 3p | 41.2%, +7.9 [+4.9, +10.9] | 33.1%, +8.1 [+5.4, +10.7] | 45.3%, +4.2 [-1.5, +10.1] | 30.6%, +2.0 [-2.2, +6.3] |
| prior 4p | 39.9%, +6.6 [+3.7, +9.4] | 33.8%, +8.8 [+6.1, +11.5] | 43.1%, +2.0 [-3.4, +7.4] | 33.0%, +4.4 [-0.6, +9.5] |
| **fixed (A)** | 41.7%, **+8.3 [+5.2, +11.4]** | 36.6%, **+11.6 [+9.0, +14.2]** | 50.0%, **+8.9 [+3.6, +14.0]** | 38.6%, **+10.0 [+5.4, +14.6]** |
| phased (B) | 42.3%, +9.0 [+6.1, +11.9] | 36.0%, +11.0 [+8.2, +13.8] | 44.2%, +3.1 [-2.2, +8.4] | 35.6%, +7.0 [+2.4, +11.7] |

Registered composites (mean of the four panels; boards resampled per player
count, jointly across rival panels):

| contrast | estimate | 95% CI | |
|---|---|---|---|
| **P1: fixed (A) - default** | **+9.7pp** | **[+7.5, +11.9]** | primary, supported |
| **P2: phased (B) - fixed (A)** | **-2.2pp** | **[-4.6, +0.3]** | primary, not supported |
| phased - default | +7.5pp | [+5.5, +9.6] | secondary |
| prior 3p - default | +5.6pp | [+3.5, +7.7] | secondary |
| prior 4p - default | +5.4pp | [+3.3, +7.6] | secondary |
| fixed - prior 3p | +4.2pp | [+1.8, +6.5] | secondary |
| fixed - prior 4p | +4.3pp | [+2.2, +6.4] | secondary |

### Holdout: pinned Catanatron (outside the framework)

Different engine and rules (Catanatron 10 VP, no domestic trade, its own
board generator), so it cannot run through the framework; it uses the
2026-10-05 adapter unchanged plus `scripts/builder_tuning_external.py`.
Sealed manifest (`experiments/builder-tuning-external-holdout.json`, seal
`work/builder-tuning-20261006/external-holdout/seal.json`, sha256
3ac9aabd...), every game replay-verified in the upstream engine, no
truncation. Every seat; paired vs default by board seed, board bootstrap 95%.

| focal | ValueFunction 3p (150 boards) | ValueFunction 4p (100) | AlphaBeta 3p (80) |
|---|---|---|---|
| default | 52.2% | 43.0% | 46.3% |
| prior 3p | 58.2%, +6.0 [+0.7, +11.1] | 51.0%, +8.0 [+2.5, +13.8] | 53.3%, +7.1 [-0.4, +14.2] |
| prior 4p | 55.1%, +2.9 [-2.4, +8.2] | 49.8%, +6.8 [+1.3, +12.3] | 47.1%, +0.8 [-5.8, +7.5] |
| **fixed (A)** | 55.8%, +3.6 [-2.2, +9.1] | 52.5%, **+9.5 [+3.5, +15.5]** | 50.4%, +4.2 [-3.8, +11.7] |
| phased (B) | 54.0%, +1.8 [-3.1, +6.7] | 52.0%, +9.0 [+3.8, +14.3] | 52.9%, +6.7 [-0.0, +13.3] |

Phased minus fixed: VF3p -1.8 [-7.6, +4.0], VF4p -0.5 [-6.0, +5.0], AB3p
+2.5 [-4.6, +9.6]. No secondary panel's CI lies entirely below 0 for the
fixed weights.

### What changed behaviourally (framework box scores)

Means per seat-game; default vs Builder rivals comes from the all-Builder
reference tables on the same boards. Vs MCTS rivals the comparison is paired
(same boards, same rivals).

| per seat-game | 3p default | 3p fixed | 3p phased | 4p default | 4p fixed | 4p phased |
|---|---|---|---|---|---|---|
| *vs Builder rivals* | | | | | | |
| cards in hand at end of own turn | 4.59 | 3.99 | 4.05 | 4.62 | 4.03 | 4.10 |
| own turns ending over 7 cards | 1.97 | 0.87 | 0.96 | 1.99 | 0.80 | 0.95 |
| cards discarded to a 7 | 8.29 | 5.48 | 5.67 | 11.88 | 8.34 | 8.41 |
| roads built (after setup) | 2.71 | 4.31 | 4.67 | 2.58 | 4.30 | 4.40 |
| longest route | 4.13 | 4.89 | 4.98 | 4.05 | 4.90 | 4.93 |
| VP from Longest Road | 0.66 | 0.99 | 0.99 | 0.50 | 0.90 | 0.87 |
| settlements built (after setup) | 1.60 | 1.83 | 2.02 | 1.41 | 1.80 | 1.93 |
| cities built | 1.18 | 1.21 | 1.13 | 1.48 | 1.56 | 1.38 |
| development cards bought | 6.14 | 5.53 | 5.48 | 5.55 | 5.05 | 5.08 |
| knights played | 3.19 | 2.88 | 2.87 | 2.92 | 2.70 | 2.71 |
| VP from Largest Army | 0.64 | 0.54 | 0.60 | 0.50 | 0.43 | 0.43 |
| bank cards given | 17.0 | 18.2 | 17.3 | 17.3 | 20.0 | 19.1 |
| setup pips (2 settlements) | 20.4 | 21.6 | 20.9 | 19.6 | 20.8 | 20.0 |
| setup resource diversity | 4.87 | 4.59 | 4.79 | 4.76 | 4.52 | 4.71 |
| own turns per game | 26.4 | 25.9 | 26.0 | 22.2 | 21.8 | 21.8 |
| *vs MCTS v2 rivals* | | | | | | |
| cards discarded to a 7 | 9.35 | 5.26 | 5.97 | 11.02 | 7.65 | 8.40 |
| own turns ending over 7 cards | 2.01 | 0.76 | 0.95 | 1.41 | 0.54 | 0.76 |
| roads built | 2.56 | 4.16 | 4.31 | 2.31 | 3.81 | 3.72 |
| VP from Longest Road | 0.28 | 0.54 | 0.52 | 0.12 | 0.33 | 0.26 |
| development cards bought | 7.27 | 6.38 | 6.30 | 6.68 | 5.96 | 5.88 |
| own turns per game | 26.4 | 25.2 | 25.5 | 20.7 | 20.2 | 20.3 |

The story (descriptive; ten weights changed together, so individual
coefficients are not identified without ablations): the default Builder
hoards. It ends about two of its turns per game over the 7-card limit and
loses 8-12 cards per game to discards. With discard risk penalised about 2x
and cards in hand valued about half as much, the tuned policy spends instead,
mostly on roads (+60%, about 1.6 more per game). That coincides with Longest
Road far more often and a few more settlements (+0.2-0.5), and with fewer
development cards (-0.5 to -0.9) and knights. The fixed winner's openings
are richer but less diverse (+1.2 setup pips, -0.3 resource types),
consistent with its tripled income weight. The focal plays 0.4-1.2 fewer own
turns per game; this does not explain the shifts: per own turn, roads are
still +62-70%, discards -29-41%, development purchases -7-9% (Codex
recomputation). The phased winner shifts behaviour the same way with smaller
setup effects; its late-game weights (more income, expansion and discard
aversion) did not translate into more wins.

## Limitations

- One training run per arm, 5 generations; CMA-ES had not converged (sigma
  ~0.5), and validation could not separate the best tuned candidates from the
  prior 3p weights. The fixed winner's coefficients are one point in a broad
  good region, not an identified optimum.
- The fitness rival set was default Builder plus ValueFunction. The gains
  transfer to MCTS v2 (unseen) in this engine, but AlphaBeta (3p, 80 boards)
  intervals include 0, and the VF 3p gain for the fixed weights is not
  significant. External panels use another engine and rule set (no domestic
  trade, Catanatron road counting and determinised hidden state).
- MCTS-rival panels were halved (150/125 boards) to fit the time budget; their
  intervals are about 5pp half-width. AlphaBeta: 3p only, 80 boards.
- Phased (20 parameters) had the same game budget as fixed (10), so P2's null
  is about this budget, not phase schedules in general. Progress is a single
  lead-VP signal with linear interpolation.
- Only Base 3p/4p, 10 VP, paired turns. 2p and 5-6p are untested here.
- Secondary intervals are marginal, not multiplicity-adjusted.
- Incidental: one of six Builder-only 4p test games diverged between the
  Python and Rust backends for the same seeds (seed 102, board seed 502);
  this study used the Python backend only. Not investigated.

## Recommendation

Do not change the playable default from this study alone, but the fixed
weights (`tuned_fixed`) are the strongest promotion candidate so far: they
meet the registered rule (P1 CI above 0 and no secondary panel significantly
negative) and beat the prior tuned weights. Before promoting, the cheapest
useful next step is a confirmation run of `tuned_fixed` vs default at larger
MCTS/AlphaBeta scale (and 5-6p, 2p if those matter), plus a human playtest.
Phase schedules are not worth pursuing further with this optimizer budget.
