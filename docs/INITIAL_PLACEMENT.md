# Initial placement experiment

Started 17 October 2026 on branch `initial-placement`. Code:
`src/catan_engine/initial_placement.py`, tests `tests/test_initial_placement.py`,
specs `experiments/specs/ip-*.json`.

## Question

How do opening resource priorities shift between game modes? One learning
method (a conditional-logit / linear setup-value model on per-seat setup
features; outcome = which seat won a game, plus VP after round 19 for pace),
fitted separately per mode. Hypotheses: Cities & Knights favours wool, ore
and grain (knights, cities); Seafarers favours lumber and wool (ships) more
than Base. Scope is bot setup placement only: both setup settlements (in C&K
the second is a city) and both free setup routes. Post-setup play is the
unchanged existing bots.

Rung 1 (this document) generates the data. Fitting is a later task.

## Behaviour policy

`ExploringSetup` wraps a post-setup policy. At every `setup_settlement` and
`setup_route` decision it samples from a softmax over the expansion Builder's
setup score (`expansion_builder._Context.score`, default weights: pips/3 plus
a diversity term for settlements, reachable-site value for routes). The same
scorer and temperatures are used in every mode, including Base, so the
openings are produced by one behaviour policy and mode differences come from
outcomes, not from different samplers. All four seats use the wrapper.

Temperatures: settlements 0.75, routes 1.0. Measured on 25 setups per mode
(4 seats, 2 picks each): the top-scored settlement is taken 41-47% of the
time (ties count as top), mean top probability 0.38, median chosen rank 2,
90th percentile rank 8 of ~41 legal vertices; routes take the top choice
47-61% of the time out of ~3 candidates. The wrapper samples with its own
RNG (`seed ^ 0x5E7A9`), so the wrapped policy's random stream is unchanged.

Propensities are not written by the policy: `extract` replays each stored
game and recomputes the softmax at each setup decision (the scorer is a pure
function of the observation; a test checks recomputed equals live).

## Conditions

All 4 players, paired turns, domestic trade on, `seating: fixed` (all seats
play the same policy, so rotations would be duplicates).

| spec | mode | boards | post-setup policy | games |
|---|---|---|---|---|
| ip-base-builder | Base | random | room Base Builder (`builder.BuildPolicy`) | 8000 |
| ip-ck-builder | C&K on Base | random | room C&K expansion Builder | 8000 |
| ip-seafarers-builder | Seafarers | New Shores (fixed layout) | room Seafarers Builder (`route_policy=marginal`) | 4000 |
| ip-combined-builder | Seafarers + C&K | New Shores (fixed layout, room default) | room combined Builder | 4000 |
| ip-base-mcts | Base | random | `expansion_mcts.SearchPolicy` | 2000 |
| ip-seafarers-mcts | Seafarers | New Shores (fixed layout) | `expansion_mcts.SearchPolicy` | 1200 |

Each spec has its own `boards.seed`, so conditions are independent draws.
Random boards for Seafarers were not supported by the framework when these
ran (they are now, on every Seafarers map), so the Seafarers conditions use one layout: their fitted weights describe priorities
on that board (its home island is short of grain and ore), not Seafarers in
general. MCTS needs the native backend (`python scripts/build_native.py`).

## Per-seat rows

```
PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/ip-base-builder.json --output DIR
PYTHONPATH=src python -m catan_engine.initial_placement extract DIR --output rows.csv --workers 8
```

One row per seat per stored game, the same columns in every mode
(inapplicable ones are 0):

- Identity: `task_id`, `game_seed`, `board_seed`, `board_index`,
  `layout_hash`, `mode` (`base`, `ck`, `seafarers`, `combined`), `scenario`,
  `players`, `policy`, `policy_hash`, `outcome`, `seat`, `setup_position`
  (0..3, first-round order).
- Production: `pips_{brick,lumber,wool,grain,ore,gold}` over both placements
  (a C&K city counts once here), `settle1_pips`, `settle2_pips`,
  `total_pips`, `distinct_resources`, `duplicate_numbers` (adjacent number
  tokens repeated across the seat's placements).
- C&K city: `second_is_city`, `city_pips_{hills,forest,pasture,fields,mountains,gold}`
  (pips under the setup city by terrain; forest, pasture and mountains also
  pay paper, cloth and coin).
- Ports at setup vertices: `port_3to1`, `port_2to1_any`,
  `port_2to1_matching` (a 2:1 port for a resource the seat produces),
  `port_2to1_{resource}`.
- Seafarers: `setup_ships`, `sea_access` (a setup vertex touches an edge a
  ship may use that no opponent holds), `island_distance` (fewest new routes
  from the setup network to an open site on an island where the seat has no
  building; road/ship transfer rules ignored; 15 = none reachable),
  `island_reachable`.
- Board scarcity: `board_pips_{resource}`.
- Exploration: `prop_settle1`, `prop_settle2`, `prop_route1`, `prop_route2`,
  `cands_settle1`, `cands_settle2`, `rank_settle1`, `rank_settle2` (score
  rank, 1 = best), `log_propensity` (sum over the seat's four choices).
- Outcomes: `won`, `final_vp` (true VP), `vp_round19` (true VP once 19 rounds
  of normal turns have ended, from the replay; final VP if the game was won
  sooner, empty if it was cut off sooner; matches the box score's round-19
  snapshot on all 1200 pilot seat-rows),
  `turns`, `rounds`, `first_new_island_turn` (empty if never),
  `ships_built` (bought, not setup), `cities_pillaged`, `defender_points`,
  `barbarian_attacks`, `barbarian_attacks_defended` (game-level).

## Pilot (50 games per condition, 8 workers)

Seconds per game (one worker): Base Builder 1.6, C&K Builder 1.6, Seafarers
Builder 7.2, combined Builder 9.9, Base MCTS 3.4, Seafarers MCTS 15.7. Every
game completed with an `ok` box score. Checks on the extracted rows: total
pips equals the per-resource sum and the two placements' sum in every row;
exactly one winner per game; C&K rows always have `second_is_city = 1`;
the top-scored settlement was taken 42-53% of the time; every resource is
the dominant one in some openings (ore least often: 5-25 of 200 seats).

## Rung 2: learned setup head-to-heads

Code: `src/catan_engine/initial_placement_learned.py`, tests
`tests/test_initial_placement_learned.py`, weights
`src/catan_engine/initial_placement_weights/*.json`, specs
`experiments/specs/ip-h2h-*.json` and `ip-*-builder-random.json`.

**Wrapper.** `LearnedSetup` scores every legal `setup_settlement` vertex by
`w . phi`: `phi` is `setup_features` (the code that writes training rows) on
the seat's view with the piece placed there (in C&K the second piece is a
city), `w` the per-mode win-model point estimates without the
setup-position dummies (they do not depend on the choice). It takes the
argmax; ties go to its own seeded RNG. Setup routes and every later decision
are the room bot's. Train/serve match: a test checks that the features
logged for the chosen vertex equal `setup_features` on the engine's real view
after the placement, and that all non-network features equal the extracted
row. Sea access and island distance are taken at decision time (before the
seat's next route and later seats' pieces), while training rows take them at
the end of setup; that is a known skew for those two Seafarers terms. The
first settlement is scored alone (greedy; the second is not anticipated).

**Weights.** `python -m catan_engine.initial_placement_fit export FIT_DIR
--output-dir src/catan_engine/initial_placement_weights` writes
`<condition>.json` (format `catan-initial-placement-weights` v1): weights,
excluded position terms, dropped features, source hashes, and the training
rows' 99th-percentile and maximum pips per resource (the support check).
`base-builder`, `ck-builder`, `seafarers-builder` and `combined-builder` come
from the rung-1 refit (`runs/fit-all`); `seafarers-builder-random` and
`combined-builder-random` from rung-2 data on random New Shores boards
(4000 and 2000 games), refitted together with `base-builder` so the
Seafarers vs Base contrast is also available on random boards. A
`-random` condition suffix names the boards, not the post-setup policy.

**Head-to-heads.** 4 players, random boards, 2 learned seats
(`learned_<mode>_builder[_random]`) vs 2 room-bot seats
(`room_<mode>_builder`, the room bot under the same mode guard), all four
rotations per board on shared board and dice seeds, room Builder after setup
everywhere. Base and C&K 2000 games each; New Shores with fixed-board and
random-board weights 2000 each, SF+C&K 1500 each (each pair plays the same
boards); Four Islands with the random New Shores weights 1000 (transfer
check). Training specs share no board or dice seed with any other `ip-*`
spec (tested).

`python -m catan_engine.initial_placement_learned summarize ROWS --weights
NAME --output OUT.json` reads the extracted rows of a head-to-head and
writes learned minus current (win rate, VP at round 19, cities lost to
barbarians, share reaching a new island and first new-island turn) with
board-clustered bootstrap 95% CIs, plus the share of openings above the
training data's 99th-percentile pips per resource. Driver:
`runs/rung2/run_all.sh` (outside the repository).

## Rung 2b: robustness (majority learned, absolute pace, MCTS post-setup)

Same scope as rung 2: only setup settlements change. Random boards; board seeds
disjoint from every earlier `ip-*` spec (`test_rung2b_specs_are_disjoint_except_paired_pace_arms`).
Weights: `base-builder`, `ck-builder`, and `seafarers-builder-random` /
`combined-builder-random` for New Shores, New Shores + C&K and Four Islands.

- **A. Majority learned** `ip-maj-{base,ck,seafarers,combined,fourislands}`: 3 learned
  v 1 current, all 4 rotations, 1000 games each. `summarize` as in rung 2. A smaller
  gain than at 2 v 2 suggests spot-stealing from the current seats.
- **B. Absolute pace** `ip-pace-{mode}-{learned,current}`: all four seats one arm,
  1000 games per arm on identical board and dice seeds. `python -m
  catan_engine.initial_placement_learned pace LEARNED_ROWS CURRENT_ROWS --output X.json`
  pairs games by task id (refusing mismatched seeds/layouts) and reports all-learned
  minus all-current mean seat VP at round 19, game length (completed pairs only),
  new-island reach and first new-island turn, cities lost to barbarians, with
  board-bootstrap CIs.
- **C. MCTS post-setup** `ip-mcts-h2h-{base,seafarers}`: `learned_base_mcts` /
  `learned_seafarers_mcts_random` (the Builder-data weights choosing setup for
  `expansion_mcts.SearchPolicy`) v plain `mcts_base` / `mcts_seafarers`, 2 v 2, all
  rotations, 1000 games each.

Driver: `runs/rung2b/run_all.sh` (summaries in `runs/rung2b/summaries/all.md`).
