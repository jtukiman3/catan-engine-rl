# C&K setup v2 + polar setup anatomy (2026-12-05)

Branch `ck-setup-and-anatomy` (from `bias-decoupling-suite` @ 198f4a9).

## Pre-registration (committed before any D1-D4 game was played)

**Code.** `catan_engine.initial_placement_snake` (v2 features, exact vectorized `PairScorer`, `SnakeSetup`,
factories), `catan_engine.initial_placement_v2_fit` (extraction + board-grouped OOF fit), weights
`initial_placement_weights/ck-builder-v2.json`, `catan_engine.measure.setup_anatomy` (+ `measure setup-anatomy`).
No module loaded by an existing bot was edited, so `ck_room_builder`, `ck_room_builder_full`, `ck_room_mcts`,
`learned_ck_builder`, `learned_base_builder`, `port_route_tuned` (and `base_generic__tuned`) keep their policy
hashes (verified: 2ec9594eb5e7, b85f5c30ae08, 662b94543212, c426ea1a0e49, cf58d41d3a76 in the specs below equal
the pre-change values; `tests/test_ck_setup_v2.py::test_frozen_bots_load_only_unchanged_modules`).

**v2 weights** (fit before the runs, `results/fit-v2/FIT_V2.md`): 8,000 `ip-ck-builder` exploration games, 5-fold
board-grouped OOF conditional logit, ridge chosen out of fold, forward selection over feature groups keeping a
group only while its paired OOF gain has a board-bootstrap CI above zero. Kept: knight trio (`has_knight_trio`,
`min_wog_pips`), Turn-0 starting hand (`start_<resource>`), `start_wog_distinct`; dropped: commodity focus,
number shape. OOF gain over the refit v1 schema: +14.7 [+10.8, +18.5] millinats/game.

**Studies** (balanced_subsets, paired turns, random boards, seeds 20261205xx disjoint from every earlier spec):

| study | spec | arms | games |
|---|---|---|---|
| D1 | `ck-setup-v2-4p-2026-12-05` | ck_room_builder_full (= v1_myopic), ck_v1_snake, ck_v2_myopic, ck_v2_snake | 360 x 4 = 1,440 |
| D2 | `ck-setup-v2-3p-2026-12-05` | same 4 at 3p | 320 x 3 = 960 |
| D3 | `ck-setup-v2-play-transfer-4p-2026-12-05` | {v1_myopic, v2_snake} x {full, mcts} | 240 x 4 = 960 |
| D4a | `base-snake-setup-3p-2026-12-05` | port_route_tuned, learned_base_builder, base_v1_snake | 200 x 3 = 600 |
| D4b | `base-snake-setup-4p-2026-12-05` | base_generic__tuned, port_route_tuned, learned_base_builder, base_v1_snake | 240 x 4 = 960 |

**Primary contrasts** (conditional logit log-odds / Elo with board-cluster bootstrap 95% CIs, `measure decouple
--luck`): D1/D2 `v2_snake - v1_myopic`, plus weights (v2 - v1) and lookahead (snake - myopic) main effects and their
interaction; D3 S main effect, P main effect and S x P; D4 `base_v1_snake - learned_base_builder` and
`- port_route_tuned`. Decision rule: a setup arm is a candidate for the room only if its gain over the frozen
control has a CI above zero in the 4p study and is not negative at 3p. Secondary: Attack #1 city-loss rate,
early city wipes, `has_knight_trio`, `start_wog_count`, Settlement/City swap error, seat-bias L1/L2 shift,
`measure setup-anatomy` blocks, `experiments dynamics`.

## Results

(Filled in after the runs.)
