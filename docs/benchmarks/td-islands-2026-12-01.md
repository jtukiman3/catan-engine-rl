# Through the Desert: islands as the engine's scoring regions (2026-12-01)

Branch `td-islands` (from `overnight-seafarers-search` 6d5beb8 = main 6a9ac97 + the Seafarers look-ahead).
Nothing is promoted.

**Question.** The Seafarers Builder groups land into islands by land connectivity. On Through the Desert
the desert is land, so the Builder sees the home island and the bonus strip beyond the desert
(`foreign-strip`, 14 vertices, 2 VP the first time a seat builds there) as one 67-vertex island. It
never values crossing the desert. Does counting islands as the engine's printed scoring regions fix that,
and does it win more?

## What changed

- **Where the regions come from.** The printed scoring regions are public map information. The Builder reads
  them from the map definition: `seafarers_maps.build_scenario(map, players, seed=0).island_by_vertex`, cached
  per (map, player count) in `expansion_builder._printed_regions`. The bot never reads the game object. The
  regions are positional: for every map and player count they are identical for game seeds 0-14, and random
  boards only move terrain and numbers (tested). Greater Catan's regions depend on the seed, so `'scenario'`
  refuses it. A first version published the regions in the view's layout instead. The Codex review found that
  this changed every layout, so state fingerprints, committed behaviour banks and v1 snapshots broke. That
  version was dropped before any official game; views are unchanged.
- **Builder option** `ExpansionBuilder(island_regions='land'|'scenario')`, default `'land'` (unchanged).
  `'scenario'` replaces the island grouping used by `new_island` / `island_of`: one island per printed
  region (`expansion_builder._scenario_islands`). This drives the bonus terms `w['island'] * island_points`,
  `island_site`, the route search's other-island targets and the fog/sea-access values that use them.
  **Land in no printed region** (on the current maps that is only land revealed from fog, and those maps pay
  no bonus) is grouped by land connectivity. It joins every printed region it touches by a land edge. This
  approximates the engine's discovery rule (`SeafarersGame._map_discovered_land`: a revealed hex joins the
  regions it shares an edge with, else it becomes its own `fog-<hex>` region). Corner-only contacts and
  discovery-order merges can differ; that does not matter while those maps pay 0 bonus. If the map
  definition's vertices are not on the board, `'scenario'` raises `ValueError`.
- **Factories.** `expansion_builder.seafarers_islands` is the Seafarers room Builder (`seafarers_explore`)
  with `island_regions='scenario'`. `seafarers_search.seafarers_search_capped_islands` is
  `seafarers_search_capped` with the same option, applied to its Builder, its candidate ranking and its
  rollout policy (every seat in a rollout).
- **Look-ahead scope.** `through-the-desert` is added to `seafarers_search.SUPPORTED`.
  `test_determinize_reproduces_the_public_view` now covers it too: every own action-phase position of a
  room-Builder game rebuilds with a matching public view.

## Where land and regions disagree (4 players, start of game)

| Map | bonus | Builder land islands (vertices: region) | Agree? |
|---|---|---|---|
| New Shores | 2 | 54 main, 21 small-2, 10 small-3, 10 small-1 | yes, 1:1 |
| Four Islands | 2 | 28, 25, 17, 17 (one region each) | yes, 1:1 |
| Through the Desert | 2 | **67 = 53 main + 14 foreign-strip**, 14, 10, 10 | no: strip merged into home |
| Oceania | 0 | 35 east, 25 west; with `explore_weight=0`: also 43 unprinted | see below |
| Fog Islands | 0 | 35 lower, 25 upper; with `explore_weight=0`: 67 = 25 upper + 42 unprinted | see below |

**Oceania.** The 43-vertex component in no region is the undiscovered fog. A Builder with
`explore_weight=0` treats hidden fog as land; the room Builder (`explore_weight=2`) treats it as water, so it
never sees that component. The engine pays no island bonus on Oceania (`bonus_points = 0`, like Fog Islands).
Land revealed from fog joins the region it shares an edge with, or becomes a new `fog-<hex>` region, which
also pays 0. In paired traces (3 room-Builder games per map, a `'scenario'` twin asked at every decision)
the two modes chose identically at all 1,377 Oceania and 1,286 Fog Islands decisions. **The Oceania
mismatch does not change decisions, so arm C is not run.** On Through the Desert the twin differed at 25 of
1,056 decisions (2.4%) in 3 games.

**Guard (New Shores / Four Islands).** Trace identity instead of games: `tests/test_island_regions.py`
plays room-Builder games on New Shores and Four Islands (random and printed boards) and asks a
`'scenario'` twin at every decision. All decisions are identical. The component sets are equal too.

## Pre-registered runs and decision rule (written before any official game)

Specs, committed before running: `experiments/specs/td-islands-a.json` and `experiments/specs/td-islands-b.json`.
Through the Desert 4 players, domestic trade on, paired turns, every seat rotation. TD has no random-board
mode: the map is printed, and ports and dice follow the game seed. The control is `seafarers_explore` (the
Seafarers room Builder) in every run.

- **(A) PRIMARY:** `seafarers_islands` in 1 seat vs 3 control seats, 1000 seeds x 4 rotations = 4000 games.
  Metric: the arm's `win_rate_excess` (seat win rate minus the 25% fair share) with the report's
  board-clustered bootstrap 95% CI (with 1 arm seat, arm minus control = 4/3 x excess, so the sign is the
  same). **PASS** if the CI lower bound is > 0. **NON-INFERIOR** if it is > -2 pp (the option is then a
  rules-correct change with no measurable cost). **FAIL** otherwise.
- **(B) SECONDARY:** `seafarers_search_capped_islands` in 2 seats vs 2 control seats, 250 x 4 = 1000 games
  (sized for <= 3 h at 4 workers, ~20 s per game). Metric: arm minus control seat win rate,
  board-clustered 95% CI (`scripts/seafarers_explore_pooled.py`). Reported only. B mixes the look-ahead's own
  effect with the islands option, because no plain look-ahead arm runs on TD.
- **(C) Oceania:** not run (see above).
- **Mechanism (reported, not part of the rule):** `scripts/td_islands_stats.py` replays every game and gives,
  per policy, the island-bonus VP per seat-game, the share of seat-games that build beyond the desert
  (`foreign-strip`), the share that earn any bonus and the bonus regions per seat-game, with arm-minus-control
  board-clustered CIs.
- Workers: 4 (another experiment uses 3 of the 8 cores). The look-ahead's 2 s cap is wall-clock, so its
  play depends on machine load.

## Results (2026-12-02)

Both runs are official (clean `src/`, committed specs, git aac239e). 0 truncated, 0 errored, box scores reproduce.
Raw data is in `work/td-islands/runs/td-islands-{a,b}` (gitignored). Mechanism stats are in `work/td-islands/stats-{a,b}.json`.

**(A) PRIMARY: PASS.** `seafarers_islands` (1 seat vs 3 room Builders, 4000 games, 1000 seeds):

| | seat win rate | excess (board bootstrap 95%) | mean VP |
|---|---|---|---|
| `seafarers_islands` | 28.8% | **+3.9 pp [+2.8, +4.9]** | 10.27 |
| `seafarers_explore` (control) | 23.7% | -1.3 pp [-1.6, -0.9] | 9.72 |

Arm minus control is +5.1 pp [+3.7, +6.5].

**(B) SECONDARY (reported only).** `seafarers_search_capped_islands` (2 seats vs 2 room Builders, 1000 games, 250 seeds):

| | seat win rate | excess (board bootstrap 95%) | mean VP |
|---|---|---|---|
| look-ahead + islands | 30.1% | +5.1 pp [+3.7, +6.6] | 10.39 |
| `seafarers_explore` (control) | 19.9% | -5.1 pp [-6.6, -3.7] | 9.33 |

Arm minus control is **+10.3 pp [+7.4, +13.2]**. This is in line with the look-ahead's gains on the other maps
(New Shores +10.8, Oceania +7.2, Four Islands +5.8), so Through the Desert is no longer a weak or unsupported map
for the look-ahead. B mixes the search effect with the islands option (no plain look-ahead arm ran on TD).
Decision time: mean 113 ms, p95 756 ms (median game), max 2.25 s.

**Mechanism** (`scripts/td_islands_stats.py`; arm minus control per seat-game, board-clustered 95%):

| | strip built: arm vs control | bonus VP diff | any-bonus diff | bonus regions diff |
|---|---|---|---|---|
| A | 53.6% vs 22.0% (+31.6 pp [+30.2, +32.9]) | +0.31 [+0.29, +0.34] | +12.8 pp [+11.7, +13.8] | +0.16 [+0.14, +0.17] |
| B | 52.8% vs 20.3% (+32.5 pp [+30.1, +35.0]) | +0.45 [+0.39, +0.51] | +17.0 pp [+14.6, +19.3] | +0.23 [+0.20, +0.26] |

The fix does what it was built for: a bot that sees the strip as a separate island crosses the desert to it about
2.5 times as often and collects the 2 VP bonus.

**Codex review** of aac239e: "No actionable correctness defects were identified"; the relevant test suites pass.

**Recommendation (the user decides):** make `island_regions='scenario'` the Seafarers room default. It changes
play only on Through the Desert (identical decisions on New Shores, Four Islands, Fog and Oceania). When the
look-ahead is merged, ship it with the option on and `through-the-desert` in `SUPPORTED`.
