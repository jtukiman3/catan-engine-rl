# Base setup v2, setup-only arena, and C&K domestic trading (2026-12-05)

Branch `setup-and-trade` (from `ck-setup-and-anatomy` @ 079d5c0). Code, weights, tests and specs committed at
c04b38f **before** any E1-E4 game; 5,000 new games, all completed (0 errors, 0 truncations, box scores verified),
frozen bot hashes identical in every run. Companion data: `setup-v2-and-ck-trading-2026-12-05.json`.
Elo = luck-adjusted conditional logit (`measure decouple --luck`, board-cluster bootstrap 2000 draws) unless marked
raw; win % is raw.

## Summary

- **Base setup v2 passes the pre-registered rule, but only without player trading.** `base_v2_snake` beats the room
  control `port_route_tuned` by **+30 Elo [+3, +58]** at 4p (960 games; raw 31.9% vs 25.4%) and **+37 Elo
  [+11, +64]** at 3p (720 games; 38.3% vs 33.1%), and beats `base_v1_snake` by +38 / +51 Elo. With every seat
  trading (E2, same 960 boards and dice) the edge disappears: **-1 Elo [-28, +27]** vs `port_route_tuned`
  (27.4% vs 25.0% raw). The board-paired raw interaction is -4.1 pp [-10.2, +1.9] (not significant on its own),
  and trading cuts how much the opening explains the winner from 70 to 30 millinats/game (setup-anatomy). Base
  bots trade a lot (15.1 accepted trades/game), and trading evidently repairs bad openings.
- **C&K trading works and helps a little; it does not erode setup v2.** Before this branch C&K bots made 0 player
  trades. `CKNegotiator` gives 1.6 trades/game at a half-trading table and 6.8 (4p) / 5.3 (3p) at all-trading
  tables, 0 illegal actions. E3 factorial (960 games): setup v2 main effect **+41 Elo [+21, +63]**, trading main
  effect **+20 Elo [0, +41]** (CI touches 0), interaction +9 Elo [-29, +45] (no sign that trading shrinks the
  setup edge). At all-trading tables `ck_v2_snake__trade` still beats `ck_v1_myopic__trade`: **+28 Elo [+5, +49]**
  at 4p (800 games) and **+44 Elo [+14, +75]** at 3p (600 games).
- **Trading lowers Attack #1 city losses at equal arrival speed.** Standardized to the D1 no-trade speed mix, the
  4p table loses a city at A1 in 26.7% of seat-games with everyone trading vs 32.7% without; `ck_v1_myopic` 30.8%
  vs 38.6%, `ck_v2_snake` 22.6% vs 25.6%. 3p: 21.9% vs 27.3%. Speed-normalized ratios keep v2_snake at 0.69-0.85 of
  its table's rate in every run. Yet only 0.6-0.9 trades/game happen before A1, so most of the effect is indirect.
- **Setup arena:** 500-board setup-only drafts in 4.3-9.0 s on 4 workers (C&K and snake-only lineups ~4.3 s;
  lineups with the slow `port_route_tuned` setup 8.5-9.0 s). Each win model prefers the policy fit to it (v1 model
  ranks v1_snake first, v2 model ranks v2_snake first), so the arena is a fast structural screen, not a verdict;
  the game results sided with the newer model in both Base and C&K.
- **Early-milestone proxies:** in Base, VP + economy at Round 8 already carries 233 millinats/game of OOF win
  signal (AUC 0.755) vs 52 for the setup alone; adding income/cities/settlements to VP adds +72 [+60, +85]. In C&K,
  whether a seat lost a city at Attack #1 alone carries 131-164 millinats/game (AUC 0.68-0.71), 30x the setup-only
  income signal, and beats VP at the same moment; the full post-A1 state reaches 252-278 (AUC 0.76-0.78).

**Recommendation (user decides):** (1) C&K: `ck_v2_snake` (now confirmed at 4p and 3p, with and without trading)
plus C&K trading is the strongest C&K room candidate; trading is a small, uncertain gain on its own but makes bot
tables more human-like and saves cities. (2) Base: `base_v2_snake` is a candidate only for no-trade rooms; in
rooms where bots trade it gives nothing measurable, so keep `port_route_tuned` as the Base default unless rooms
disable bot trading. (3) Use the arena as the first screen for future setup work, but judge with a model the
candidate was not fit to.

## Results

### Deliverable 2: base-builder-v2 fit (8,000 games = 32,000 seat-openings, 4p, OOF)

| feature set | games | OOF gain vs null (millinats/game) | vs v1 [board 95%] |
|---|---|---|---|
| v1 (refit) | 8,000 | 185.6 | - |
| v1 + sqrt pips | 8,000 | 202.0 | +16.4 [+12.4, +20.5] |
| v1 + ore_grain | 8,000 | 197.8 | +12.2 [+8.7, +15.7] |
| v1 + expansion sites | 8,000 | 195.1 | +9.5 [+6.5, +12.5] |
| v1 + balance (2nd/3rd smallest pips) | 8,000 | 192.9 | +7.3 [+4.5, +9.8] |
| v1 + numbers (6/8, craps pips) | 8,000 | 189.5 | +3.9 [+1.9, +6.1] |
| v1 + brick_lumber | 8,000 | 189.4 | +3.8 [+1.8, +5.9] |
| v1 + port_pips | 8,000 | 187.5 | +1.9 [+0.5, +3.3] |
| v1 + start (Turn-0 hand) | 8,000 | 186.7 | +1.1 [-0.5, +2.6] |
| v1 + start_combo | 8,000 | 185.9 | +0.3 [-0.5, +1.2] |
| quadratic on v1 features | 8,000 | 209.1 | +23.5 [+18.1, +29.0] |
| **selected** (sqrt, expansion, brick_lumber, numbers, ore_grain, port_pips) | 8,000 | 222.8 | **+37.2 [+31.4, +43.1]** |

The selected linear set beats the quadratic bound by +13.7 [+8.7, +18.4]: the "+19 millinats nonlinear headroom"
from the anatomy check is recovered and exceeded by concave pips plus geometry (expansion sites). The Turn-0
starting hand, which matters in C&K, does not in Base.

### Deliverable 1a: setup-only arena (implied equal-table win share; drafts with no dice)

| arena | boards | drafts | seat-openings | seconds (4 workers) | policy | win share v1 model | win share v2 model | dots | breadth | port |
|---|---|---|---|---|---|---|---|---|---|---|
| Base 3p | 500 | 500 | 1,500 | 8.5 | port_route_tuned | 31.0% | 27.8% | 21.6 | 4.53 | 9% |
| | | | | | base_v1_snake | 37.6% | 33.5% | 20.7 | 4.85 | 15% |
| | | | | | base_v2_snake | 31.4% | 38.6% | 20.4 | 4.67 | 19% |
| Base 4p | 500 | 500 | 2,000 | 9.0 | base_generic__tuned | 17.1% | 16.4% | 21.3 | 3.88 | 9% |
| | | | | | port_route_tuned | 27.2% | 25.5% | 20.3 | 4.57 | 16% |
| | | | | | base_v1_snake | 30.9% | 28.0% | 19.5 | 4.78 | 29% |
| | | | | | base_v2_snake | 24.8% | 30.0% | 19.2 | 4.54 | 30% |
| C&K 4p | 500 | 500 | 2,000 | 4.3 | ck_room_builder_full | 24.9% | 22.6% | 20.3 | 4.27 | 12% |
| | | | | | ck_v1_snake | 27.5% | 24.8% | 19.7 | 4.45 | 22% |
| | | | | | ck_v2_myopic | 22.8% | 24.6% | 19.7 | 4.15 | 23% |
| | | | | | ck_v2_snake | 24.8% | 27.9% | 18.9 | 4.26 | 43% |

C&K turn-around City/Settlement swap error (v2 model; 125 turn-around openings per arm): ck_room_builder_full
51.2%, ck_v2_myopic 39.2%, ck_v1_snake 8.0%, ck_v2_snake 0.0%. Knight trio: 76% / 88% / 81% / 91%. In Base the swap
metric is n/a (neither Base model has a role-dependent feature once the starting hand was dropped). Base v2 trades
~0.3 dots and some brick+lumber coverage (74% vs 90%) for ports, ore+grain and expansion room. Paired win-share
differences with board-bootstrap CIs: `results/arena-*/SETUP_ARENA.md` and the JSON. Arena on the exact E1a / E1b
/ E3 boards (960 / 720 / 960 drafts, all rotations): same ordering.

### Deliverable 1b: early-milestone proxies (stored runs, 5-fold board-grouped OOF conditional logit)

| run | games | seat-games | checkpoint | model | OOF gain (mn/g) | AUC | richer - simpler [95%] |
|---|---|---|---|---|---|---|---|
| setup-play-factorial base4p | 3,240 | 12,960 | setup | income + breadth | 52.2 | 0.619 | |
| | | | Round 8 | VP | 160.5 | 0.712 | |
| | | | Round 8 | VP + income + cities + settlements | 232.7 | 0.755 | +72.2 [+59.9, +84.5] |
| | | | Round 10 | VP | 239.6 | 0.756 | |
| | | | Round 10 | VP + economy | 314.3 | 0.792 | +74.7 [+62.4, +87.4] |
| setup-play-factorial ck4p | 2,160 | 8,640 | setup | income + breadth | 4.7 | 0.539 | |
| | | | post-A1 | survived A1 | 164.1 | 0.708 | |
| | | | post-A1 | VP | 117.5 | 0.687 | |
| | | | post-A1 | A1 + cities + tracks + VP + income | 277.5 | 0.776 | +113.4 [+90.7, +136.1] vs A1 |
| | | | Round 6 | full | 336.4 | 0.801 | +173.7 [+147.7, +200.0] vs A1 |
| | | | Round 10 | full | 484.0 | 0.856 | +319.8 [+287.8, +351.9] vs A1 |
| ck-setup-v2-4p (D1) | 1,440 | 5,760 | setup | income + breadth | 4.1 | 0.537 | |
| | | | post-A1 | survived A1 | 131.4 | 0.684 | |
| | | | post-A1 | full | 251.7 | 0.762 | +120.2 [+93.8, +145.8] vs A1 |
| | | | Round 10 | full | 497.8 | 0.861 | +366.4 [+328.9, +402.0] vs A1 |

Games that ended before Round 10: 6 / 3,240 (Base), 1 / 2,160 and 1 / 1,440 (C&K). The post-A1 snapshot is the
first round snapshot after the attack turn (96% of A1 losers' city loss appears exactly there). Reading: a C&K
setup proxy should target Attack #1 survival (which setup v2 does), and a Base proxy can use Round-8 economy.

### Deliverable 2 + 4: Base studies E1 / E2

| study | games | arm | raw win % (seat-games) | Elo vs port_route_tuned [95%] | Elo vs base_v1_snake [95%] |
|---|---|---|---|---|---|
| E1a Base 4p, no trade | 960 | base_generic__tuned | 18.0% (960) | -59 [-87, -35] | |
| | | port_route_tuned | 25.4% (960) | - | +8 [-19, +36] |
| | | base_v1_snake | 24.7% (960) | -8 [-36, +19] | - |
| | | **base_v2_snake** | **31.9% (960)** | **+30 [+3, +58]** | **+38 [+11, +64]** |
| E1b Base 3p, no trade | 720 | port_route_tuned | 33.1% (720) | - | +14 [-16, +44] |
| | | base_v1_snake | 28.6% (720) | -14 [-44, +16] | - |
| | | **base_v2_snake** | **38.3% (720)** | **+37 [+11, +64]** | **+51 [+23, +79]** |
| E2 Base 4p, all trade (E1a boards + dice) | 960 | base_generic__tuned__trade | 21.5% (960) | -38 [-70, -9] | |
| | | port_route_tuned__trade | 25.0% (960) | - | +8 [-19, +34] |
| | | base_v1_snake__trade | 26.1% (960) | -8 [-34, +19] | - |
| | | base_v2_snake__trade | 27.4% (960) | +1 [-27, +28] | +9 [-19, +38] |

Setup x trade (E2 - E1a, board-paired raw win-share difference over 240 boards, 960 + 960 games):
v2_snake - port_route_tuned -4.1 pp [-10.2, +1.9]; v2_snake - v1_snake -5.9 pp [-12.2, 0.0]; v1_snake -
port_route_tuned +1.9 pp [-3.5, +7.3]. Trading also shrinks the generic setup's deficit (-59 -> -38 Elo).
E2: 15.1 accepted player trades per game; games 4 turns shorter (75.9 vs 79.9). Seat-bias shape is unchanged by
trading (paired d beta_lin +0.008 [-0.133, +0.154]). Setup-anatomy: all setup blocks add 70.0 millinats/game of OOF
win signal without trading vs 30.4 with trading (960 games each). Dynamics (E1a, v2_snake vs port_route_tuned):
lead-at-R12 conversion +8.3 pp [-0.4, +15.8]; in E2 +0.9 pp [-7.3, +8.5].

### Deliverable 3 + 4: C&K studies E3 / E4

| study | games | arm | raw win % (seat-games) | Elo [95%] | trades / seat-game (before A1) | A1 city loss (raw) | speed-normalized ratio [95%] |
|---|---|---|---|---|---|---|---|
| E3 C&K 4p factorial | 960 | ck_v1_myopic (= ck_room_builder_full) | 21.7% (960) | reference | 0 | 35.3% | 1.23 [1.11, 1.35] |
| | | ck_v2_snake | 26.6% (960) | +37 [+8, +67] | 0 | 24.4% | 0.85 [0.73, 0.96] |
| | | ck_v1_myopic__trade | 22.4% (960) | +16 [-13, +47] | 1.55 (0.18) | 33.6% | 1.17 [1.05, 1.29] |
| | | ck_v2_snake__trade | 29.4% (960) | +62 [+34, +91] | 1.55 (0.18) | 21.4% | 0.74 [0.64, 0.85] |
| E4a C&K 4p all trade | 800 | ck_v1_myopic__trade | 22.8% (1,600) | reference | 3.47 (0.46) | 31.8% | 1.15 [1.03, 1.26] |
| | | ck_v2_snake__trade | 27.3% (1,600) | +28 [+5, +49] | 3.34 (0.41) | 23.5% | 0.85 [0.75, 0.95] |
| E4b C&K 3p all trade | 600 | ck_v1_myopic__trade | 31.2% (600) | reference | 3.65 (0.46) | 26.2% | 1.16 [0.98, 1.33] |
| | | ck_v1_snake__trade | 31.0% (600) | +12 [-21, +44] | 3.55 (0.42) | 26.0% | 1.15 [0.98, 1.32] |
| | | ck_v2_snake__trade | 37.8% (600) | +44 [+14, +75] | 3.47 (0.40) | 15.7% | 0.69 [0.56, 0.82] |

(Per-seat trade counts count each trade for both parties; per game: E3 1.55 (0.18 before A1), E4a 6.81 (0.86),
E4b 5.34 (0.64).)

E3 factorial (luck-adjusted, 960 games): S (v2 - v1) **+41 Elo [+21, +63]**, P (trade - notrade) **+20 Elo
[0, +41]**, S x P +9 Elo [-29, +45]; debiased variance shares S 84%, P 16%, S x P 0%, position 0%. Dynamics: v2_snake
__trade converts a Round-12 lead 54.1% vs 42.8% for the control (+11.3 pp [+3.6, +19.3]); E4a +9.3 pp [+3.3, +15.2].

**Attack #1 by arrival speed** (table A1 city-loss rate per seat-game; per-arm rate and ratio to the table in the
same bucket):

| run | trading | games | bucket | games in bucket | Catan lost A1 | table loss rate | v1_myopic rate (ratio) | v2_snake rate (ratio) |
|---|---|---|---|---|---|---|---|---|
| D1 4p (baseline) | none | 1,440 | Fast T7-10 | 419 | 86% | 48.3% | 54.9% (1.14) | 38.9% (0.81) |
| | | | Normal T11-15 | 732 | 64% | 30.1% | 36.5% (1.21) | 23.2% (0.77) |
| | | | Slow T16+ | 289 | 40% | 16.7% | 20.4% (1.22) | 12.5% (0.75) |
| E3 4p | half the seats | 960 | Fast | 242 | 88% | 48.1% | 60.7% (1.26) / trade 52.9% (1.10) | 43.0% (0.89) / trade 36.0% (0.75) |
| | | | Normal | 452 | 60% | 26.5% | 32.3% (1.22) / trade 32.1% (1.21) | 21.7% (0.82) / trade 19.9% (0.75) |
| | | | Slow | 266 | 33% | 14.7% | 17.3% (1.18) / trade 18.8% (1.28) | 12.0% (0.82) / trade 10.5% (0.72) |
| E4a 4p | all seats | 800 | Fast | 281 | 85% | 40.7% | 47.2% (1.16) | 34.3% (0.84) |
| | | | Normal | 345 | 56% | 23.3% | 27.7% (1.19) | 18.8% (0.81) |
| | | | Slow | 174 | 36% | 15.2% | 15.2% (1.00) | 15.2% (1.00) |
| D2 3p (baseline) | none | 960 | Fast | 264 | 74% | 40.8% | 50.7% (1.24) | 35.2% (0.86) |
| | | | Normal | 481 | 47% | 23.6% | 25.5% (1.08) | 22.2% (0.94) |
| | | | Slow | 215 | 35% | 18.9% | 20.6% (1.09) | 16.2% (0.85) |
| E4b 3p | all seats | 600 | Fast | 187 | 70% | 34.2% | 42.8% (1.25) | 26.2% (0.77) |
| | | | Normal | 307 | 40% | 17.8% | 18.6% (1.04) | 10.4% (0.59) |
| | | | Slow | 106 | 30% | 16.0% | 18.9% (1.18) | 12.3% (0.76) |

Standardized to the baseline speed mix (D1 4p: 29% / 51% / 20%; D2 3p: 28% / 50% / 22%), A1 city-loss per
seat-game: 4p table 32.7% (D1, 1,440 games) -> 30.4% (E3, 960) -> **26.7% (E4a, 800)**; v1_myopic 38.6% -> 30.8%
(all trade), v2_snake 25.6% -> 22.6%. 3p table 27.3% (D2, 960) -> **21.9% (E4b, 600)**; v1_myopic 31.3% -> 25.3%,
v2_snake 24.4% -> 15.2%. Barbarian speed itself is luck; the Fast bucket is where both setup v2 and trading matter
most (Catan loses 85-88% of Fast first attacks at 4p).

## Caveats

- E2 vs E1a is a pre-registered paired comparison, but its interaction CI (raw -4.1 pp [-10.2, +1.9]) includes 0:
  the evidence is "the v2 edge is not detectable with Base trading", not a proven reversal.
- `base_v1_snake` vs `port_route_tuned` at 3p flipped sign vs D4a (+42 Elo then, -14 [-44, +16] now): 3p Base setup
  gains of this size are noisy across board samples; v2's 3p result (+37) should be replicated on holdout boards
  before promotion.
- `expansion_sites` is static geometry (ignores other seats' buildings), chosen so the fast scorer stays exact.
- C&K trading parameters (urgency bonus 10, distance 3, guard) were set by hand and unit-tested, not tuned; the
  urgency/guard rules fire rarely (0.6-0.9 trades/game before A1), so the A1 improvement is mostly not from them.
- Brief asked to wire `base_v2_snake` into `initial_placement_snake.py`; it lives in `initial_placement_base_v2.py`
  instead because editing that module would change the frozen `base_v1_snake` / `ck_v2_snake` policy hashes.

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
