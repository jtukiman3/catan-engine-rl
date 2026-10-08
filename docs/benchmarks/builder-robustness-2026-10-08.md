# Builder tuned-weight robustness confirmation — 8 October 2026

Status: **registered 8 October 2026 before the first game**; results are
filled in below as panels finish. Branch `experiments-20261008`
(`builder-tuning` merged with `main`). Follows the Builder tuning study
[builder-tuning-2026-10-06.md](builder-tuning-2026-10-06.md), whose
recommendation asked for a confirmation run before promoting the tuned fixed
weights. Numbers: [builder-robustness-2026-10-08.json](builder-robustness-2026-10-08.json)
(`scripts/report_builder_robustness.py`).

## Question

Does the CMA-ES tuned fixed Builder (`catan_engine.builder_params:tuned_fixed`,
weights `src/catan_engine/builder_weights/tuned-fixed-20261006.json`) keep its
advantage over the default Builder (`builder`)

- (a) at larger scale against MCTS v2 rivals (`catan_engine.expansion_mcts:SearchPolicy`),
- (b) at 5 and 6 players (untested so far; the base scenario has no 2p),
- (c) when the opponents also carry the tuned weights (crowding / transitivity),
- (d) against Catanatron AlphaBeta at a scale that can decide the sign?

The decision at stake: whether `tuned_fixed` becomes the playable `builder`
default. Null or negative results are acceptable outcomes.

## Hypotheses

- H1 (a): the tuned minus default difference vs MCTS v2 is positive with an
  interval excluding 0 at both 4p and 3p (previous: +10.0 [+5.4, +14.6] on 125
  boards and +8.9 [+3.6, +14.0] on 150 boards).
- H2 (b): the tuned focal wins more than its fair share (1/5, 1/6) against
  default Builders at 5p and 6p.
- H3 (c): the advantage is not an artefact of a lone deviant: a lone default
  among three tuned players wins less than 1/4, and a tuned pair against a
  default pair wins more than 1/2.
- H4 (d): tuned minus default vs AlphaBeta 3p is positive (previous +4.2
  [-3.8, +11.7] on 80 boards); at 200 boards the interval half-width should be
  about 4.5pp, enough to decide the sign if the true gain is near +4pp or more.

## Panels

All framework panels: `base`, 10 VP, domestic trade on (the Builder neither
proposes nor accepts), `paired` turn rule, 5000-step cap, seeded random
boards, `all_rotations` (every cyclic rotation of the lineup on every board,
so each board contributes one game per seat), Python backend, replays and
decision timing recorded, `workers: 3` (the machine is shared). Specs in
`experiments/specs/builder-robustness-*.json`, committed before the first
game; runs are official only if `src/` was clean. Board seeds are fresh:
20261091-20261095 have not been used by any earlier study (prior studies used
20261006, 20261063, 20261064 and the CMA bases 71000000-74000000).

| # | Spec (`builder-robustness-`) | Players | Lineup (focal first) | Boards | Games | boards.seed |
|---|---|---|---|---|---|---|
| 1 | `4p-fixed-vs-mcts` | 4 | tuned_fixed + 3 MCTS v2 | 250 | 1000 | 20261091 |
| 1 | `4p-default-vs-mcts` (paired control) | 4 | builder + 3 MCTS v2 | 250 | 1000 | 20261091 |
| 2 | `3p-fixed-vs-mcts` | 3 | tuned_fixed + 2 MCTS v2 | 200 | 600 | 20261092 |
| 2 | `3p-default-vs-mcts` (paired control) | 3 | builder + 2 MCTS v2 | 200 | 600 | 20261092 |
| 3 | `5p-fixed-vs-builder` | 5 | tuned_fixed + 4 builder | 100 | 500 | 20261093 |
| 3 | `5p-default-vs-builder` (identity reference) | 5 | default_params + 4 builder | 100 | 500 | 20261093 |
| 3 | `6p-fixed-vs-builder` | 6 | tuned_fixed + 5 builder | 100 | 600 | 20261094 |
| 3 | `6p-default-vs-builder` (identity reference) | 6 | default_params + 5 builder | 100 | 600 | 20261094 |
| 4(i) | `4p-default-vs-fixed` (mirror) | 4 | builder + 3 tuned_fixed | 150 | 600 | 20261095 |
| 4(ii) | `4p-pair` | 4 | tuned_fixed, tuned_fixed, builder, builder | 150 | 600 | 20261095 |
| 5 | external AlphaBeta 3p (`scripts/builder_robustness_external.py`) | 3 | focal + 2 Catanatron AlphaBeta | 200 x 3 seats | 600 per focal (tuned, default) | Catanatron board `Random(773000000 + i)` |

`catan_engine.builder_params:default_params` is `ParamBuildPolicy` with the
default weights: bit-identical in behaviour to `builder` (same behaviour
hashes in the tuning study). Its win rate in the focal seat shows what an
identical policy gets on these boards (exactly 1/n over all rotations, by
symmetry, up to the policy-seed difference `seed*1009+seat` which is the same
for both) and gives the seat-position baseline and the behaviour baseline
for the mediators; it is cheap (Builder-only games).

Panel 5 runs outside the framework in the pinned Catanatron engine (2026-10-05
adapter: `scripts/benchmark_external_catan.py`, `scripts/benchmark_player_counts.py`,
`scripts/builder_tuning_external.py` `batch`, isolated venv
`work/external-benchmark-20261005/venv`, `PYTHONHASHSEED=0`), its own rules
(Catanatron 10 VP, no domestic trade, 500 turns / 5000 decisions cap, every
game replay-verified with `--verify`). Fresh board seeds 773000000 + i
(the tuning study used 770000000-772000000 + i). Both focals (default =
stock adapter Builder; tuned = `tuned-fixed-20261006.json` loaded onto the
frozen package) play every seat of every board. Scale: target 200 boards x 3
seats x 2 focals = 1200 games **if a 10-board pilot (60 games) projects the
full panel at about an hour or less**; otherwise as many boards as fit in
about an hour, the count stated here before the main batch starts. The pilot
boards are the first 10 of the same seed range and are kept (resume), not
discarded. If the pinned adapter cannot run, the panel is skipped and said so.

Run order: 1, 2, 4, 3, then 5 (last). No pilot for panels 1-4 (costs known
from the tuning study: 500 4p MCTS games took about 218 s at 8 workers).

## Statistics (registered)

- **Unit**: a board. A policy's board win rate is its wins over its seat-games
  on that board (all rotations of the board together; in panel 4(ii) the
  tuned pair's two seats pool into one rate per board).
- **Primary metric per panel**: win-rate excess over fair share 1/players,
  95% interval from a board-clustered bootstrap (resample boards with
  replacement, 10000 draws, `numpy.random.default_rng(20261008)`).
- **Paired comparison** (panels 1, 2, 3, 5): tuned and default arms use the
  same `boards.seed` and count, so board *i* is the same terrain and numbers
  (and the same dice seed) in both arms. The statistic is the mean over boards
  of (tuned board rate - default board rate), with the same board-clustered
  bootstrap (both arms' rates of a board resampled together), 10000 draws,
  seed 20261008. In panel 5 the default arm is the stock Builder on the same
  Catanatron seeds and seats.
- **Panel 4 orientation**: every panel statistic is reported as a *tuned
  advantage* so that "significantly negative" means the same thing
  everywhere: 4(i) tuned advantage = 1/4 - default win rate (how much a lone
  default loses against three tuned); 4(ii) tuned advantage = tuned pair's
  combined win rate - 1/2. Panel 3 tuned advantage = tuned win rate - 1/n
  (primary) and tuned minus the identity reference on the same boards
  (secondary; both are reported).
- **Exclusions**: none. Truncated (5000-step cap; 500 turns externally) and
  errored games are **non-wins** for every policy in the registered
  statistics (they stay in the denominator); their counts are reported per
  panel, and more than 1% in any panel is discussed before any claim. The
  framework's own `report.md` censors truncated games instead; the registered
  numbers come from `scripts/report_builder_robustness.py` on the raw
  `games.jsonl.gz` rows.
- **Secondary / descriptive**: seat-position breakdown (win rate by policy x
  seat); behaviour mediators per seat-game from the verified box scores
  (cards discarded to a 7, roads built after setup, Longest Road VP and the
  share of games holding Longest Road at the end, development cards bought,
  mean hand size at end of own turn, own turns ending over 7 cards,
  settlements and cities built, knights played, setup pips); the framework's
  `report.md` per run (Wilson and bootstrap intervals, censoring truncation).
  Marginal intervals are not multiplicity-adjusted.

## Promotion rule (registered)

Recommend promoting `tuned_fixed` to the playable `builder` default **only
if** both MCTS panels' paired tuned-minus-default differences (panel 1 at 4p
and panel 2 at 3p) are positive with 95% intervals excluding 0, **and** no
other panel's tuned-advantage statistic (panels 3, 4(i), 4(ii), 5) has a 95%
interval entirely below 0. Anything else: do not promote from this study;
report what failed. A failure of the external panel to run leaves the rule
evaluable on the remaining panels, stated as such.

## Execution log

(filled in as the study runs)

## Results

(filled in by `scripts/report_builder_robustness.py`)

## Verdict

(filled in after the runs)
