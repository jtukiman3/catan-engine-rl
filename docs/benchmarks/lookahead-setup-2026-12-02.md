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

(Pending.)
