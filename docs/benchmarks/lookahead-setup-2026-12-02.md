# Learned setup for the Seafarers look-ahead (2026-12-02)

Branch `lookahead-setup` (from `td-islands` aac239e). Nothing is promoted.

**Question.** The Seafarers look-ahead (`seafarers_search.SearchBuilder`) searches only in the action phase,
so its setup settlements are the plain Builder's. The learned Seafarers setup model
(`initial_placement_learned.LearnedSetup`, weights `seafarers-builder-random`, a conditional-logit win model
fitted on random New Shores boards with Builder post-setup play) beat the Builder's setup by +14.5 pp on New
Shores and +15.8 pp on Four Islands when wrapped around the Builder (`docs/benchmarks/initial-placement-learned-setup-2026-10-18.md`). Does it
also help the look-ahead, and on which maps? The weights were fitted on New Shores only, so transfer to the
other maps is the real question.

## What changed

- **Factory** `seafarers_search.seafarers_search_learned_setup(seed)` =
  `LearnedSetup(seafarers_search_capped_islands(seed), seed, 'seafarers-builder-random', mode='seafarers')`.
  The wrapper intercepts only `setup_settlement` decisions; setup routes and every later decision go to the
  inner `SearchBuilder`, whose search, determinization and rollouts use its own state (attribute reads on the
  wrapper fall through to it). `initial_placement.game_mode` returns `'seafarers'` for every non-base scenario
  without C&K, so the mode guard accepts all five maps.
- **Test** `tests/test_seafarers_search.py::test_learned_setup_lookahead_plays_and_changes_setup`: a full
  New Shores game with four wrapped look-aheads finishes, the inner look-ahead searches, each seat logs two
  learned setup choices, and at least one setup choice differs from the plain look-ahead's on the same position.
- **Known limitation going in.** The weights have no gold term (`pips_gold` was all zero in the New Shores
  training data, where no setup vertex touches gold, and was dropped), so a setup vertex on gold gets 0 value
  for it (printed maps with gold at 4 players: New Shores 2, Through the Desert 2 hexes). The
  `island_distance` / `sea_access` terms were also fitted on one map shape.

## Pre-registered runs and decision rule (written before any official game)

Specs, committed before running: `experiments/specs/lookahead-setup-{ns,fi,td,oc,fog}4p.json`.

- Arm = `seafarers_search_learned_setup`; control = `seafarers_search_capped_islands` (same look-ahead, plain
  Builder setup). 2 arm seats vs 2 control seats, every seat rotation (`all_rotations`, 4 games per board),
  4 players, domestic trade on, paired turns, 5000-step cap.
- Maps = every map in `seafarers_search.SUPPORTED`: New Shores and Four Islands on random boards (as in the
  earlier look-ahead runs); Through the Desert, Oceania and Fog Islands on the printed map (game seed varies
  ports, dice and fog). 55 boards per map = 220 games per map, 1,100 games in all.
- **Primary:** pooled over the five maps, arm-minus-control seat win rate over completed games, with
  `scripts/seafarers_explore_pooled.py` (board-clustered percentile bootstrap, clusters = (run, board),
  10,000 draws, seed 20261006). **PASS** if the 95% CI lower bound is > 0, else **FAIL**.
- **Secondary (reported, no decision):** the same difference per map with its own board-clustered 95% CI,
  to see where setup matters and where the New Shores weights hurt. With 55 boards per map these CIs will be
  wide (about +-10 pp); only large per-map effects are readable.
- **Sizing.** A timing smoke (1 board x 4 rotations per map, 3 workers, machine also loaded by other jobs)
  took 17-103 s per game, mean about 51 s (Four Islands ~29, New Shores ~43, Through the Desert ~49,
  Oceania ~57, Fog Islands ~78). 1,100 games x 51 s / 3 workers is about 5.2 h. Maps run one after another in
  the order NS, FI, TD, OC, Fog. If time runs out, the unfinished map is analysed on complete boards only
  (`--complete-boards`) and that is stated.
- Workers: 3. The look-ahead's 2 s per-decision cap is wall-clock, so capped play depends on machine load;
  both arms share the load within a game.

## Results

All 1,100 games completed (none truncated or errored); every map ran its full 55 boards x 4 rotations
(wall time NS 62 min, FI 40, TD 54, OC 62, Fog 67; 4.8 h in all). Raw rows: `work/experiments/lookahead-setup-*4p/`
(not committed). Analysis: `PYTHONPATH=src python scripts/seafarers_explore_pooled.py
catan_engine.seafarers_search:seafarers_search_learned_setup catan_engine.seafarers_search:seafarers_search_capped_islands
DIR...` (pooled: all five directories; per map: one).

**Primary: PASS.** Pooled over the five maps (275 boards, 2,200 seat-games per arm): arm win rate 32.5%,
control 17.5%, **arm - control = +15.0 pp [+11.8, +18.1]** (board-clustered 95% CI). Lower bound > 0.

| map | boards | arm win | control win | arm - control [95% CI] |
|---|---|---|---|---|
| New Shores (random boards) | 55 | 32.3% | 17.7% | +14.5 pp [+6.8, +21.8] |
| Four Islands (random boards) | 55 | 33.2% | 16.8% | +16.4 pp [+9.5, +22.7] |
| Through the Desert (printed) | 55 | 32.0% | 18.0% | +14.1 pp [+6.8, +21.4] |
| Oceania (printed) | 55 | 39.3% | 10.7% | +28.6 pp [+23.6, +33.6] |
| Fog Islands (printed) | 55 | 25.7% | 24.3% | +1.4 pp [-5.0, +7.3] |

Reading (secondary, no decision):

- The setup gain carries over to the look-ahead almost unchanged: on New Shores and Four Islands it matches
  what the same weights gave the plain Builder (+14.5 / +15.8 pp). The action-phase search does not make up
  for a weaker opening, and the learned opening does not interfere with the search.
- **Transfer beyond New Shores is good on four of five maps**, including Through the Desert (gold on the map,
  no gold weight) and Oceania, where the gain is largest (+28.6 pp).
- **Fog Islands is the exception: null.** It is not that the wrapper agrees with the Builder there. In an
  offline check (15 room-Builder setups per map, the learned choice asked at every setup settlement), the
  learned vertex differed from the Builder's at 90/120 Fog positions (NS 94, FI 94, TD 67, OC 75 of 120),
  and when it differed it gave up about 1.5 total pips (NS -1.8, FI -1.5, TD -1.7, OC -0.6, Fog -1.5).
  The learned weights trade raw pips for resource spread, ports and a short distance to another island; on
  Fog Islands, where the other land is hidden and the map pays no island bonus, that trade seems not to pay.
  Not tested further.

Not tested: 3-player games; the learned setup in the Seafarers room (not promoted; the user decides);
whether Fog-specific weights would help.
