# Builder value-weight tuning (CMA-ES, fixed vs phased) — 6 October 2026

Status: design registered before the first training game (this section);
results are added below when the runs finish. Branch `builder-tuning`, not
merged. No playable default is changed.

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
- Validation was paused for a while by the user (SIGSTOP); no game or seed
  changed.
