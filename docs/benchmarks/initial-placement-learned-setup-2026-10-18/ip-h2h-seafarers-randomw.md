### ip-h2h-seafarers-randomw (weights seafarers-builder-random)

2000 games on 500 boards (2000 decided).

| metric | learned | current | learned - current [board-bootstrap 95%] |
|---|---|---|---|
| win rate | 0.323 | 0.177 | +0.145 [+0.122, +0.168] |
| VP at round 19 | 7.200 | 6.624 | +0.577 [+0.430, +0.723] |
| cities lost to barbarians | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| reached a new island | 0.552 | 0.356 | +0.196 [+0.168, +0.225] |
| first new-island turn (if reached) | 68.772 | 70.806 | -2.034 [-4.403, +0.566] |

Openings above the training data's 99th percentile (share of seat-games):

| arm | pips_brick | pips_lumber | pips_wool | pips_grain | pips_ore | total_pips | any resource |
|---|---|---|---|---|---|---|---|
| learned | 0.000 | 0.000 | 0.000 | 0.008 | 0.020 | 0.000 | 0.028 |
| current | 0.009 | 0.010 | 0.013 | 0.006 | 0.005 | 0.005 | 0.043 |
| p99 | 10 | 12 | 12 | 12 | 10 | 24 | |
