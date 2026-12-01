# Seafarers domestic trading: the trader layer on New Shores and Four Islands (2026-12-01)

**Question.** Seafarers bots never trade with other players: `ExpansionBuilder.choose_action` drops
`propose_trade` and `accept_trade`, so it rejects every offer. In a human playtest on 2026-12-01
(New Shores, domestic trade on) the room bots rejected all 5 of the user's offers. Main already has a
Base-only trade layer (`src/catan_engine/trader.py`, docs/TRADER.md: 2 traders +3.9 pp each on 800
random Base boards). Milestone M1: extend it to Seafarers-only games and measure, bot against bot,
whether trading pays and whether it is stable. Nothing is promoted and no room changes.

## What changed (`src/catan_engine/trader.py`)

`TurnsToBuildNegotiator(seafarers=True)` opts into Seafarers-only games (no C&K) at 3–4 players on the
maps the native engine supports (every Seafarers map except Greater Catan). The default stays
Base-only, and anything unsupported still raises `UnsupportedGame` (or passes through when the wrapper
is built with `unsupported="passthrough"`). Base code paths are unchanged: the 42 existing trader and
trade-audit tests pass as they were, and on Base the opted-in negotiator gives the same scores and
offers as the default.

- **Production.** As in Base, from the seat's own settlements (×1) and cities (×2) on numbered hexes,
  the robber hex counting 0. Sea produces nothing, and undiscovered fog (`hidden` in the view) has no
  terrain or number, so it produces nothing until a ship reveals it; discovered fog then counts.
- **Gold is a wildcard** (`gold_production`). Expected gold cards per roll go into ETB as `wild`: at
  roll `t` the whole part of `t × gold` fills that many missing cards of any kind before bank
  conversions. `wild = 0` is exactly the Base function, and ETB stays monotone (property-tested).
- **Rates.** Unchanged: 4:1, 3:1 generic port, 2:1 resource port, from the seat's own ports.
- **Targets** (`seafarers_targets`), following the Builder's targets where possible: city
  (city limit from the scenario), settlement on a legal site touching an own road or ship; otherwise
  `road+settlement` and/or `ship+settlement` (a legal site one buildable road / ship away; cost
  includes the route); otherwise, if an open site exists anywhere, a buildable `ship` (lumber + wool)
  and/or `road` (the Builder's ROAD/SHIP route targets); development card while the public deck bound
  is positive (same bound and deduction as Base). Route legality is read from the public layout as the
  engine builds it: an edge takes a road if it borders land, a ship if it borders sea, undiscovered fog
  or the board edge and is not a side of the pirate hex; a road (ship) extends from an own building
  or from an own road (ship) end without an opponent's building. Tested against the engine's
  `_can_settle` / `_can_place_route` on New Shores, Four Islands, Fog Islands, Oceania and Through the
  Desert.
- **Accept / propose rules** are Base's: accept iff the seat holds the cards, the proposer's public VP
  is below target − 2 (target 14 on New Shores, 13 on Four Islands) and the (best, second-best) ETB
  score strictly improves; propose 1–2 surplus cards for 1 missing card of the current target, at most
  2 offers per turn in the post-roll window, offered to all.
- **Factory:** `catan_engine.trader:seafarers_trader` =
  `TradeWrapper(expansion_builder.seafarers_explore(seed), TurnsToBuildNegotiator(seafarers=True))`.
  `seafarers_explore` is the Seafarers room bot (`builder_models.playable_builder` for Seafarers-only
  rooms: marginal routes, fog exploration at `EXPLORE_WEIGHT`).

**Base-policy parity.** The wrapper still consults the Builder on every offer it answers, so the
trader's Builder sees exactly what it would unwrapped. `test_lone_seafarers_trader_does_not_perturb_its_base_policy`
checks that a lone trader whose offers are all refused replays control's non-trade actions exactly.
One difference from Base: the room `ExpansionBuilder` draws one tie-break random number per legal
action even when answering an offer (Base's `BuildPolicy` rejects before drawing). So a plain room
Builder that refuses an offer advances its RNG, and a lone trader among plain room Builders does not
replay control exactly (the test uses non-traders that refuse without consulting their Builder). This
changes only tie-breaks of the non-traders, not their strategy.

## Pre-registered experiment (written before any counted game)

Specs `experiments/specs/seafarers-trader-{ns,fi}4p-{2t,ctl,4t}.json`, written by
`scripts/make_seafarers_trader_specs.py`. Python engine, 4 players, domestic trade on, paired turn
rule (the room default), cap 5000 decisions, standard target VP. 250 seeded random boards per map
(`seafarers-island-groups-v1`; New Shores board seed 2026120101, Four Islands 2026120102), one dice
seed per board, the same boards and dice in every configuration of a map. 3 workers.

- **(a) `-2t`:** 2 `seafarers_trader` + 2 room Builders (`seafarers_explore`), all 4 cyclic
  rotations (adjacent trader pairs; the opposite-seat arrangements of TRADER.md's 6 seatings are not
  run). 1000 games per map.
- **(control) `-ctl`:** 4 room Builders. Identical rotations dedupe to one game per board: 250 games.
- **(b) `-4t`:** 4 traders, one game per board: 250 games.

**Primary metric:** trader win-rate change = trader seats' win rate in (a) minus the win rate of the
same seats in the control game on the same board and dice, pooled over both maps, with a
board-clustered bootstrap 95% interval (10,000 draws, boards as clusters; `scripts/analyze_seafarers_trader.py`).
Because every seat holds the trader role in exactly 2 of the 4 rotations, the control term is 25%
by construction, so this equals the trader excess over a fair share; non-trader change is its mirror
image.

**Decision rule.** "Trading pays in Seafarers (bot vs bot)" only if the pooled 95% CI of the trader
change excludes 0 on the positive side; per-map results are reported either way and are secondary. No
default or room change follows from this run.

**Stability (b), pass/fail:** every 4T game completes (no truncation at 5000 decisions, no error), no
turn has more than 2 offers, and mean length stays within a few turns of control.

**Also reported:** proposals per game, acceptance rate (accepted / proposals), trades and cards moved
per game, trades by partner role (trader↔non-trader must be 0), mean turns.

Lone-trader configurations (TRADER.md's (b) 1T) are not run: non-traders never accept, so it can only
measure the RNG perturbation above. Bot-vs-bot numbers only measure trades between traders; a human's
offers to a trader are a different question (see M2 below).

## Results

(Filled in after the run.)
