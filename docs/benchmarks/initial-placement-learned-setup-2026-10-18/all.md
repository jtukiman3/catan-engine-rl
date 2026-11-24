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
### ip-h2h-fourislands-randomw (weights seafarers-builder-random)

1000 games on 250 boards (1000 decided).

| metric | learned | current | learned - current [board-bootstrap 95%] |
|---|---|---|---|
| win rate | 0.329 | 0.171 | +0.158 [+0.123, +0.191] |
| VP at round 19 | 7.007 | 6.569 | +0.438 [+0.238, +0.640] |
| cities lost to barbarians | 0.000 | 0.000 | +0.000 [+0.000, +0.000] |
| reached a new island | 0.538 | 0.392 | +0.146 [+0.108, +0.188] |
| first new-island turn (if reached) | 61.942 | 61.638 | +0.305 [-3.244, +3.786] |

Openings above the training data's 99th percentile (share of seat-games):

| arm | pips_brick | pips_lumber | pips_wool | pips_grain | pips_ore | total_pips | any resource |
|---|---|---|---|---|---|---|---|
| learned | 0.000 | 0.000 | 0.000 | 0.004 | 0.020 | 0.000 | 0.025 |
| current | 0.009 | 0.009 | 0.003 | 0.004 | 0.001 | 0.002 | 0.026 |
| p99 | 10 | 12 | 12 | 12 | 10 | 24 | |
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
