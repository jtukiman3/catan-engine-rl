### ip-h2h-base (weights base-builder)

2000 games on 500 boards (2000 decided).

| metric | learned | current | learned - current [board-bootstrap 95%] |
|---|---|---|---|
| win rate | 0.270 | 0.231 | +0.039 [+0.018, +0.059] |
| VP at round 19 | 6.189 | 5.950 | +0.239 [+0.148, +0.333] |
| cities lost to barbarians | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| reached a new island | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| first new-island turn (if reached) | - | - | - [-, -] |

Openings above the training data's 99th percentile (share of seat-games):

| arm | pips_brick | pips_lumber | pips_wool | pips_grain | pips_ore | total_pips | any resource |
|---|---|---|---|---|---|---|---|
| learned | 0.005 | 0.002 | 0.004 | 0.013 | 0.014 | 0.008 | 0.038 |
| current | 0.003 | 0.003 | 0.004 | 0.002 | 0.002 | 0.002 | 0.013 |
| p99 | 10 | 12 | 12 | 12 | 10 | 24 | |
