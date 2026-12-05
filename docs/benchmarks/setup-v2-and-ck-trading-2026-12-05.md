# Base setup v2, setup-only arena, and C&K domestic trading (2026-12-05)

Branch `setup-and-trade` (from `ck-setup-and-anatomy` @ 079d5c0). Results: pending (this section is the
pre-registration, committed before any E1-E4 game was played).

## Pre-registration

**Code.**

- `catan_engine.measure.setup_arena` (`python -m catan_engine.measure setup-arena`): setup-only drafts (no dice),
  openings scored by the offline win models (implied equal-table win share) + structural metrics.
- `catan_engine.measure.proxy` (`python -m catan_engine.measure proxy`): early-milestone proxy check on stored runs.
- `catan_engine.initial_placement_base_v2` (Base v2 features, exact vectorized `BasePairScorer`, `BaseSnakeSetup`,
  `base_v2_myopic` / `base_v2_snake` over `port_route_tuned`) and `initial_placement_base_v2_fit`; weights
  `initial_placement_weights/base-builder-v2.json` (version 3 schema).
- `catan_engine.ck_trader` (`CKNegotiator`, `CKTradeWrapper`, `*__trade` factories) and `catan_engine.setup_trade`
  (Base `TradeWrapper(..., TurnsToBuildNegotiator())` factories).
- `scripts/setup_trade_diagnostics.py` (player-trade counts, Attack #1 arrival-speed buckets).

New code lives in new modules: `trader.py`, `initial_placement_snake.py` and every module a frozen bot loads are
byte-identical to 079d5c0 (`tests/test_base_setup_v2.py::test_frozen_bots_load_only_unchanged_modules`,
`::test_trader_module_is_byte_identical_to_branch_point`). Policy hashes recomputed before the runs:
`ck_room_builder` 30769ceef176, `ck_room_builder_full` 2ec9594eb5e7, `ck_room_mcts` b85f5c30ae08,
`learned_ck_builder` 08622ef030e7, `learned_base_builder` c426ea1a0e49, `port_route_tuned` 662b94543212,
`base_generic__tuned` cf58d41d3a76, `base_v1_snake` 4ad7db632738, `ck_v2_snake` 267dfaade5e6 (all equal to the
values recorded in the D1-D4 runs / the ck-setup-anatomy baseline).

**base-builder-v2 weights** (fit before the runs; 8,000 `ip-base-builder` exploration games = 32,000
seat-openings, 4p, board seeds disjoint from every new spec; 5-fold board-grouped OOF conditional logit, ridge
lambda chosen out of fold, forward selection over feature groups keeping a group only while its paired OOF gain
has a board-bootstrap 95% CI above zero). Kept, in order: `sqrt` (sqrt pips per resource) +16.4, `expansion`
(static distance-2 sites) +8.7, `brick_lumber` +4.5, `numbers` (6/8 and 2/3/11/12 pips) +3.1, `ore_grain` +2.5,
`port_pips` (pips on matching 2:1 ports) +2.0 millinats/game; `start` (Turn-0 hand) was the next candidate and
failed (+0.8 [-0.5, +2.1]). Selected set vs refit v1: **+37.2 [+31.4, +43.1] millinats/game** (OOF), and +13.7
[+8.7, +18.4] above a full quadratic model on the v1 features (+23.5). Full table: `results/fit-base-v2/FIT_BASE_V2.md`.

**C&K trading** (`CKNegotiator`): ETB over the 8 C&K materials (commodities are tradable between players in the
engine), targets city / settlement / road+settlement / knight / knight+activate / activate / promote / wall / next
improvement level (metropolis level ranked with VP builds), C&K production and bank rates (Trading House 2:1).
Barbarian urgency (distance <= 3, Catan losing, seat exposed): knight targets -10 rolls, 1:1 offers, 2-for-1 at
distance <= 1. Guard: a safe seat refuses to give WOOL/ORE/GRAIN to an exposed rival near an attack and addresses
its own W/O/G offers only to non-exposed opponents. Leader block at target - 2 VP. Max 2 offers per turn.
Measured 0.30 ms per proposal and 0.10 ms per response (mean).

**Studies** (paired turns, random boards, replays recorded; seeds 2026120521-25, fresh against every earlier spec;
E2 deliberately reuses E1a's boards and dice):

| study | spec | arms | games |
|---|---|---|---|
| E1a | `setup-trade-base4p-notrade` | base_generic__tuned, port_route_tuned, base_v1_snake, base_v2_snake | 240 x 4 = 960 |
| E1b | `setup-trade-base3p-notrade` | port_route_tuned, base_v1_snake, base_v2_snake | 240 x 3 = 720 |
| E2 | `setup-trade-base4p-trade` | the E1a arms, every seat `TradeWrapper(..., TurnsToBuildNegotiator())` | 240 x 4 = 960 |
| E3 | `setup-trade-ck4p-factorial` | ck_room_builder_full (v1_myopic), ck_v2_snake, ck_v1_myopic__trade, ck_v2_snake__trade | 240 x 4 = 960 |
| E4a | `setup-trade-ck4p-alltrade` | 2 ck_v2_snake__trade + 2 ck_v1_myopic__trade, all_rotations | 200 x 4 = 800 |
| E4b | `setup-trade-ck3p-alltrade` | ck_v1_myopic__trade, ck_v1_snake__trade, ck_v2_snake__trade | 200 x 3 = 600 |

Total 5,000 games.

**Primary contrasts** (`measure decouple --luck` conditional logit log-odds / Elo, board-cluster bootstrap 2000
draws): E1 `base_v2_snake - port_route_tuned` and `- base_v1_snake` (4p and 3p); E2 the same contrasts with
trading and the setup x trade interaction against E1a (board-paired, same dice seeds); E3 trade main effect,
setup main effect and setup x trade interaction (factor map S = v1/v2, P = notrade/trade); E4 `v2_snake -
v1_myopic` at all-trading tables. Decision rule: `base_v2_snake` is a Base room candidate only if it beats
`port_route_tuned` with a CI above zero at 4p and is not negative at 3p; C&K trading is a room candidate only if
its E3 main effect is not negative and E4 shows no collapse of the setup v2 edge. Secondary: player trades per game
(total and before Attack #1), Attack #1 city-loss rates overall and by arrival speed (Fast T7-10 / Normal T11-15 /
Slow T16+) with speed-normalized ratios, against the no-trade D1/D2 baselines; `measure setup-anatomy`,
`measure setup-arena` on the study boards, `experiments dynamics`.
