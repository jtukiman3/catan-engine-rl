### ip-h2h-combined-fixedw (weights combined-builder)

1500 games on 375 boards (1500 decided).

| metric | learned | current | learned - current [board-bootstrap 95%] |
|---|---|---|---|
| win rate | 0.280 | 0.220 | +0.059 [+0.031, +0.089] |
| VP at round 19 | 6.925 | 6.847 | +0.078 [-0.117, +0.273] |
| cities lost to barbarians | 0.830 | 0.832 | -0.003 [-0.048, +0.039] |
| reached a new island | 0.259 | 0.333 | -0.074 [-0.103, -0.045] |
| first new-island turn (if reached) | 89.190 | 80.691 | +8.499 [+5.360, +11.629] |

Openings above the training data's 99th percentile (share of seat-games):

| arm | pips_brick | pips_lumber | pips_wool | pips_grain | pips_ore | total_pips | any resource |
|---|---|---|---|---|---|---|---|
| learned | 0.000 | 0.015 | 0.002 | 0.267 | 0.350 | 0.003 | 0.606 |
| current | 0.042 | 0.029 | 0.041 | 0.108 | 0.080 | 0.053 | 0.289 |
| p99 | 9 | 10 | 10 | 7 | 6 | 23 | |
