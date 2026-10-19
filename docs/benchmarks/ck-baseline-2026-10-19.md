# Cities & Knights baseline after the learned-setup promotion

Status: **official** run, completed 19 October 2026. Spec
`experiments/specs/ck-baseline-2026-10-19.json`, run directory
`work/ck-baseline-20261019/runs/ck-baseline-2026-10-19`, which is not committed.
This is the reference for later C&K experiments. It replaces
`ck-card-value-2026-10-16`.

## What changed

Both Base + C&K room bots now choose their setup settlements with the
learned `ck-builder` weights (`LearnedSetup`). Every later decision is the
same bot as before.

- **Builder:** `builder_models.playable_builder`, the C&K checkpoint Builder
  with scored cards. The learned setup gives +8.7pp [+6.5, +11.0] over 2000
  games; see `initial-placement-learned-setup-2026-10-18.md`.
- **MCTS:** `builder_models.playable_mcts`, `SearchPolicy` with 16
  iterations. The learned setup gives +12.8pp [+7.5, +17.8] over plain MCTS in
  400 games; see `ck-search-2026-10-19.md` on branch `ck-search`.

Experiment factories: `catan_engine.builder_models:ck_room_builder` and
`catan_engine.builder_models:ck_room_mcts`.

## Setup

- 200 random 4-player C&K boards, seed 2026101950, all four seat rotations,
  one dice seed per board: 800 games, 1600 seat-games per bot.
- Rules: 13 VP, paired turns, domestic trade on, cap 5000 decisions, Python
  backend, 8 workers.
- Lineup: 2 room Builders and 2 room MCTS.
- Integrity: 800 completed, 0 truncated, 0 errored.

## Results (per seat-game)

| | Room Builder | Room MCTS |
|---|---|---|
| Win rate | 23.6% | 26.4% |
| Builder − MCTS | **−2.9pp** [−5.9, +0.1] (board bootstrap) | |
| Win rate in seat 0 | 22.2% | 27.0% |
| Mean final VP | 8.37 | 8.62 |
| Cities lost | 0.69 | 0.92 |
| Lost attacks while holding a city | 1.62 | 1.56 |
| Of those, kept all cities | 0.93 | 0.64 |
| Defender VP | 0.61 | 0.84 |
| Knights built / promoted / activations | 1.80 / 1.52 / 6.76 | 1.72 / 1.31 / 5.72 |
| Knight strength over attacks | 8.58 | 7.44 |
| Knights moved | 0 | 0 |
| Walls | 0.42 | 0.41 |
| Metropolises | 0.33 | 0.51 |
| Top track reaching level 3+ (Sci / Trade / Pol) | 23 / 18 / 33% | 23 / 15 / 31% |
| Progress cards drawn / played / discarded | 15.6 / 13.8 / 0.14 | 15.6 / 12.6 / 0.69 |
| Mean time per decision (ms) | 1.38 | 13.09 |

Game level:
- Mean game length is 90 turns.
- There are 6.08 barbarian attacks per game. Catan loses 1.81 of them (30%).
- Seat 0 wins 24.6% of games, so there is no first-move advantage.

### Win rate by barbarian outcome

| Seat-game | Builder | MCTS |
|---|---|---|
| Lost at least one city | 12.0% (n=894) | 19.0% (n=1097) |
| Exposed to a lost attack, kept every city | 39.8% (n=616) | 47.1% (n=412) |
| Never exposed | 27.8% (n=90) | 23.1% (n=91) |
| Holds Defender of Catan | 45.5% (n=580) | 41.8% (n=686) |
| No Defender | 11.1% | 14.9% |

These are associations, not effects.

### Most and least played progress cards (per seat-game)

- **Builder:** most played are Merchant 1.73, Resource Monopoly 1.17, Spy 0.82;
  least played are Engineer 0.27 and Intrigue 0.11.
- **MCTS:** most played are Merchant 1.56, Resource Monopoly 1.09, Spy 0.88;
  least played are Engineer 0.25 and Intrigue 0.12.

## Reading

- The two room bots are about even. MCTS is ahead by 2.9pp, with a CI that
  just touches 0.
- The two bots reach similar results differently. MCTS loses more cities but
  takes Defender more often and builds more metropolises.
- No bot moves knights. The user judged knight movement not worth pursuing,
  2026-10-19.
- Tested in the same session against this bot pair, none of which helped:
  CMA-ES weight tuning (`ck-builder-tuning`), metropolis planning
  (`ck-metro`) and 64-iteration search (`ck-search`). The setup was the only
  lever that moved the win rate.
