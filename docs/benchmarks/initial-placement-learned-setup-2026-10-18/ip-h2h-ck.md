### ip-h2h-ck (weights ck-builder)

2000 games on 500 boards (2000 decided).

| metric | learned | current | learned - current [board-bootstrap 95%] |
|---|---|---|---|
| win rate | 0.293 | 0.206 | +0.087 [+0.065, +0.110] |
| VP at round 19 | 6.938 | 6.553 | +0.385 [+0.239, +0.538] |
| cities lost to barbarians | 0.701 | 0.779 | -0.078 [-0.111, -0.046] |
| reached a new island | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| first new-island turn (if reached) | - | - | - [-, -] |

Openings above the training data's 99th percentile (share of seat-games):

| arm | pips_brick | pips_lumber | pips_wool | pips_grain | pips_ore | total_pips | any resource |
|---|---|---|---|---|---|---|---|
| learned | 0.000 | 0.006 | 0.004 | 0.014 | 0.018 | 0.000 | 0.043 |
| current | 0.022 | 0.006 | 0.007 | 0.003 | 0.004 | 0.003 | 0.043 |
| p99 | 10 | 12 | 12 | 12 | 10 | 24 | |
