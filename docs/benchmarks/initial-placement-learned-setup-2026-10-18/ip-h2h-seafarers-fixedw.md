### ip-h2h-seafarers-fixedw (weights seafarers-builder)

2000 games on 500 boards (2000 decided).

| metric | learned | current | learned - current [board-bootstrap 95%] |
|---|---|---|---|
| win rate | 0.283 | 0.217 | +0.066 [+0.040, +0.091] |
| VP at round 19 | 6.294 | 6.936 | -0.643 [-0.791, -0.489] |
| cities lost to barbarians | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| reached a new island | 0.496 | 0.381 | +0.116 [+0.084, +0.146] |
| first new-island turn (if reached) | 80.434 | 73.355 | +7.079 [+4.562, +9.636] |

Openings above the training data's 99th percentile (share of seat-games):

| arm | pips_brick | pips_lumber | pips_wool | pips_grain | pips_ore | total_pips | any resource |
|---|---|---|---|---|---|---|---|
| learned | 0.000 | 0.000 | 0.000 | 0.223 | 0.605 | 0.001 | 0.784 |
| current | 0.022 | 0.028 | 0.038 | 0.144 | 0.050 | 0.083 | 0.278 |
| p99 | 9 | 10 | 10 | 7 | 6 | 23 | |
