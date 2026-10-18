### ip-h2h-combined-randomw (weights combined-builder-random)

1500 games on 375 boards (1500 decided).

| metric | learned | current | learned - current [board-bootstrap 95%] |
|---|---|---|---|
| win rate | 0.290 | 0.210 | +0.079 [+0.052, +0.106] |
| VP at round 19 | 7.132 | 6.832 | +0.300 [+0.113, +0.491] |
| cities lost to barbarians | 0.785 | 0.829 | -0.044 [-0.088, +0.001] |
| reached a new island | 0.316 | 0.286 | +0.031 [+0.002, +0.059] |
| first new-island turn (if reached) | 85.375 | 78.078 | +7.297 [+4.307, +10.654] |

Openings above the training data's 99th percentile (share of seat-games):

| arm | pips_brick | pips_lumber | pips_wool | pips_grain | pips_ore | total_pips | any resource |
|---|---|---|---|---|---|---|---|
| learned | 0.000 | 0.006 | 0.004 | 0.026 | 0.013 | 0.000 | 0.048 |
| current | 0.013 | 0.007 | 0.011 | 0.008 | 0.007 | 0.003 | 0.047 |
| p99 | 10 | 12 | 12 | 11 | 10 | 24 | |
