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

Code `4f9979a` (branch `seafarers-trader`), `PYTHONHASHSEED=0`, Python 3.14.8, 3 workers. All six
reports are **official** (clean `src/`, committed specs). 3000 games in 21 min wall (control 86 + 122 s,
4T 136 + 132 s, 2T 420 + 388 s); every game completed with an `ok` box score, 0 truncated, 0 errors,
0 unattributed cards, 250 distinct layouts per map. Outputs: `work/seafarers-trader-20261201/`
(not tracked); the paired analysis is `docs/benchmarks/seafarers-trader-2026-12-01.json`, from
`python scripts/analyze_seafarers_trader.py work/seafarers-trader-20261201 --json ...`.

### (a) 2 traders + 2 room Builders vs the all-Builder control

Win-rate change against the same seats in control (25.0% by construction, confirmed); brackets are
board-clustered bootstrap 95% intervals.

| Map | Seat-games per role | Trader win rate | Trader change | Non-trader win rate | Non-trader change |
|---|---|---|---|---|---|
| New Shores | 2000 | 29.0% | +4.0 pp [+2.7, +5.3] | 21.0% | −4.0 pp [−5.3, −2.7] |
| Four Islands | 2000 | 28.0% | +3.0 pp [+1.7, +4.4] | 22.0% | −3.0 pp [−4.4, −1.7] |
| **Pooled (primary)** | 4000 | 28.5% | **+3.5 pp [+2.6, +4.5]** | 21.5% | −3.5 pp [−4.5, −2.6] |

The framework's own report agrees (trader `win_rate_excess` +4.0% [+2.7, +5.3] on New Shores, +3.0%
[+1.6, +4.3] on Four Islands). Mean final VP: traders 10.18 vs Builders 9.27 (New Shores), 9.48 vs
8.69 (Four Islands).

**Verdict (pre-registered rule): trading pays in Seafarers, bot vs bot.** The pooled CI excludes 0
on the positive side, and both maps agree. The size matches Base on random boards (+3.9 pp for 2
traders, docs/TRADER.md). As in Base, the gain comes entirely from trader↔trader swaps the
non-traders cannot join.

### Trades actually happen

| Config | Games | Proposals / game | Trades / game | Acceptance (trades / proposals) | Cards moved / game | Games with ≥1 trade | Trader↔non-trader trades | Most offers in one turn |
|---|---|---|---|---|---|---|---|---|
| NS 2T | 1000 | 46.0 | 4.91 | 10.7% | 10.2 | 987 | 0 | 2 |
| FI 2T | 1000 | 49.4 | 5.01 | 10.1% | 10.4 | 991 | 0 | 2 |
| NS 4T | 250 | 81.5 | 20.0 | 24.6% | 41.5 | 250 | — | 2 |
| FI 4T | 250 | 85.6 | 20.2 | 23.6% | 41.9 | 250 | — | 2 |

Base had 4.0 trades per 2T game at 10.1% acceptance and 16.5 per 4T game at 22.7%; Seafarers games
are longer (about 105 turns against 88) and trade slightly more. Most offers are 1-for-1 or 2-for-1,
so about 2 cards move per trade.

### (b) 4 traders: stable

| Map | Config | Mean turns | Mean decisions | Truncated | Errors | Within-game VP SD | First − last VP |
|---|---|---|---|---|---|---|---|
| New Shores | control | 105.5 | 429 | 0 | 0 | 3.29 [3.20, 3.38] | 8.54 |
| New Shores | 2T | 102.5 | 600 | 0 | 0 | 3.12 [3.07, 3.18] | 8.09 |
| New Shores | 4T | 95.2 | 706 | 0 | 0 | 2.90 [2.80, 3.00] | 7.50 |
| Four Islands | control | 105.6 | 409 | 0 | 0 | 2.92 [2.82, 3.01] | 7.51 |
| Four Islands | 2T | 101.3 | 589 | 0 | 0 | 2.84 [2.78, 2.89] | 7.36 |
| Four Islands | 4T | 94.3 | 700 | 0 | 0 | 2.57 [2.48, 2.65] | 6.67 |

No loop or stall: every 4T game finished, no turn had more than 2 offers, and decisions per game rose
by about 65% (offers and their 3 responses) while the cap of 5000 was never approached. Against the
pre-registered wording, length did **not** stay "within a few turns": 4T games are about **10 turns
shorter** than control (Base: 4.6 shorter). That criterion was there to catch stalls, which would
make games longer; shorter games are the expected effect of everyone building faster. VP spread
tightens as more seats trade, as in Base.

## Caveats

- **Bot vs bot only measures trades between traders.** Non-traders refuse everything, so the
  +3.5 pp is the value of a trading partner who uses the same rule; it says nothing yet about how the
  negotiator does against a human's offers.
- **Two maps.** New Shores and Four Islands are the only Seafarers maps with random boards. Fog
  Islands, Oceania and Through the Desert are supported and covered by the target tests, but not
  measured.
- **Cyclic rotations only:** the trader pair always sits adjacent. TRADER.md's opposite-seat
  seatings were not run.
- **The negotiator ignores Seafarers specifics beyond targets and gold:** no value for discovery,
  island bonuses or the pirate; bank stock is not modelled (gold included).
- The run finished in 21 min of the ~3 h budget; it was not extended beyond the pre-registered size.

## Next (M2, not done here)

Room integration: offer `seafarers_trader` as the Seafarers room bot (or a toggle), so a human's
offers get a real answer and bots offer to the human. See the final report for what a human would
see.

## Codex review

`codex exec review` of 4f9979a:
- The trader implementation was judged sound.
- One P2 in `scripts/analyze_seafarers_trader.py`: errored or truncated games were counted as losses, and error rows could crash the trade counts. Fixed: incomplete pairs are now excluded from the primary metric and reported as `incomplete_2t_pairs_excluded`. This run had none, and re-running the analysis reproduces every reported number.
