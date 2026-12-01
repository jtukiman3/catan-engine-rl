# Trader: a modular domestic-trade layer

`src/catan_engine/trader.py` adds player-to-player trading to an existing bot
without touching its code. A trader is `TradeWrapper(base_policy, negotiator)`.
A non-trader is the base policy unwrapped. Builder (`builder.py`) and every
other bot are unchanged.

## Design

### How the wrapper hooks in

`TradeWrapper` implements the `Policy` protocol, `choose_action(observation)`.
It handles only domestic-trade decisions and returns the base policy's action
object for every other decision.

- **Responding.** When the observation asks this seat to answer a pending offer
  (phase `trade_response`, `reject_trade` template present), the negotiator
  picks `accept_trade` or `reject_trade`. By default the base policy is still
  called on that observation and its answer is discarded
  (`consult_base_on_response=True`). This keeps the base policy's memory and RNG
  exactly as they would be unwrapped.
- **Proposing (the post-roll window).** The wrapper may propose only on this
  seat's own `action`-phase decisions after the roll and before the base policy
  has been asked to act in that turn. In the base game, `action` is reached only
  after `roll` (and after any 7 resolution). The window closes for the rest of
  the turn when the negotiator has nothing worthwhile, when the cap is reached
  (default 2 offers), or as soon as one action-phase decision goes to the base
  policy. An identical offer is never made twice in a turn. Offers go to `"all"`.
  After the responses the engine returns to the proposer's action phase, so a
  second, different offer may follow. The loop is bounded by the cap.
- **State.** Per-turn state is keyed by `view["turn"]`. Per-game state resets
  when `step == 0` or the step counter goes backwards.
- **Scope.** Base CATAN only. A Seafarers map or Cities & Knights raises
  `UnsupportedGame` by default. `unsupported="passthrough"` delegates
  everything instead. Failing loudly is the default so a "trader" can never
  silently become a non-trader.
  `TurnsToBuildNegotiator(seafarers=True)` (factory `trader:seafarers_trader`)
  opts into Seafarers-only 3–4 player games; see
  `benchmarks/seafarers-trader-2026-12-01.md` (2 traders +3.5 pp pooled on
  New Shores + Four Islands).

### Base-policy memory: what was checked

Builder keeps three kinds of state: `_remember` (public non-knight development
plays, read incrementally from the 64-event `visible_events` window), a
per-turn plan (`plan`, `plan_turn`), and a seeded tie-break RNG.

- **Responses.** Unwrapped, Builder sees every trade-response observation and
  rejects it in `_PositionPolicy.choose_action` before any `rng.random()` call.
  Because the wrapper consults the base on these observations, Builder's
  `_remember` progress, plan clearing and RNG are identical to the unwrapped
  run. With `consult_base_on_response=False` Builder would still catch up
  through the event window. It would only miss a play if more than 64 events
  passed between its observations.
- **Proposals.** Builder never sees the pre-trade action-phase observation. It
  sees the post-trade one instead. This is safe:
  - Builder commits plans only in the action phase and clears them when the
    turn changes, so no plan from this turn exists yet.
  - Its RNG is consumed only when it ranks actions, and that ranking is just
    deferred to the post-trade observation.
  - `_remember` catches up from the event window.
- **Evidence.** In `test_one_trader_does_not_perturb_base_policy`, a lone
  trader whose offers are all rejected reproduces control's sequence of
  non-trade actions exactly. Experiment config (b) checks the same thing at
  scale (see below).

No fix inside the wrapper was needed beyond consulting the base on responses.

### TurnsToBuildNegotiator (JSettlers2-style building speed)

The negotiator is self-contained: it does not use Builder's value function or
`builder_features`. It reads only the acting seat's observation: its own hand
and ports, the public board, public scores and the public event window.

- **Production.** Expected cards of each resource per roll: the sum over own
  settlements (×1) and cities (×2) of `P(dice = number)` for each adjacent
  producing tile. The robber tile counts as 0.
- **Rates.** Each resource's bank rate is 4:1, 3:1 with a generic port, or 2:1
  with that resource's port, from `view["you"]["ports"]`.
- **ETB(hand, build).** The first integer roll `t = 0, 1, …, 40` at which
  `hand + t·production` is affordable (40 if never).
  - The expected hand counts only whole cards per resource. Each missing card
    needs one maritime conversion, and the surplus provides
    `⌊surplus/rate⌋` conversions per resource. So 0.6 wool + 0.6 grain still
    lack two cards.
  - Bank stock is not modelled.
  - ETB is monotone: more cards, more production or better rates never
    increase it (property-tested).
- **Targets** are builds that are possible now, from public geometry and
  remaining pieces:
  - city: an own settlement and fewer than 4 cities;
  - settlement: fewer than 5 settlements and a legal site on the own road
    network; otherwise a legal site one new road away ("road+settlement", whose
    cost includes the road; a road piece must remain);
  - development card: the deck is not known to be empty. The bound is 25 minus
    cards held, knights played and remembered non-knight plays. A funded current
    player who is not offered `buy_development` knows the deck is empty.

  Target geometry is checked against the rules engine in tests.
- **Score.** `(min ETB, second-best ETB)`, compared lexicographically; lower is
  better. The *current target* is the min-ETB build, with ties broken city >
  settlement > road+settlement > development. The second-best ETB is the
  tie-break, so a trade that keeps the nearest build equally near but brings
  the next one closer still counts. Using only the minimum would make many
  sensible trades look neutral.
- **Accept** an offer iff all of these hold:
  - the seat holds the requested cards;
  - the proposer's public VP (`visible_score`, no hidden VP cards) is below
    `target_score − threat_margin` (default 2);
  - the score strictly improves.

  "Don't give away a card the current target needs unless the score still
  improves" is implied by the last condition. The reason string records when
  that case applied.
- **Propose.** Skip if the current target already has ETB 0, which includes
  being affordable through the bank. Otherwise enumerate offers that give 1–2
  cards of surplus over the current target's cost (types the target does not
  need) and receive 1 card the target lacks. Keep the strictly improving
  offers, choose the best resulting score, and on ties give the fewest cards.
  The remaining order is canonical, so the choice is deterministic.

## Usage

```python
from catan_engine.builder import builder_factory
from catan_engine.trader import TradeWrapper, TurnsToBuildNegotiator, trader_factory

trader = TradeWrapper(builder_factory(seed), TurnsToBuildNegotiator(threat_margin=2),
                      max_offers_per_turn=2)
action = trader.choose_action(observation)   # same protocol as any policy
trader.stats                                  # offers / accepted / rejected / reasons
```

The env needs `domestic_trade=True`. With the headless runner, use
`catan_engine.trader:trader_factory` as a `module:factory` policy name.

Builder files: `builder.py` and `builder_features.py` are untracked in the main
checkout as of 2026-10-05. They were copied unmodified into this worktree to
run the tests and the experiment, and were deliberately not committed on this
branch. Their sha256 values are recorded in the experiment JSON.
`trader.py` imports only tracked modules; `trader_factory` imports Builder
lazily. Builder-dependent tests skip when Builder is absent.

## Adversarial review (Codex, before the final run)

Two passes ran: Codex's native `review` of the branch diff and a targeted
read-only `ask` on the six risk areas. Both reported no information leak, no
unbounded offer loop and no Builder state divergence. Their findings and what
was done:

- **Fixed: ETB under-estimate.** Several fractional deficits could share one
  bank conversion; affordability now counts whole cards per resource.
- **Fixed: error rows in win rates.** Error and truncated rows were counted as
  losses. Outcome statistics now use completed games; there were none of the
  other kind in the final run.
- **Fixed: undeclared NumPy.** The bootstrap falls back to the standard
  library when NumPy is missing.
- **Fixed: smaller items.**
  - An explicitly empty hand was ignored by `score()`.
  - Wrapper stats were not reset per game.
  - Malformed custom-negotiator offers are now rejected before reaching the
    engine.
  - The paired overall mean-VP difference was missing.
  - The 1T seed-subset option is now validated.
- **Fixed: test gaps.** Added the multi-deficit ETB case, the hidden
  development-card scramble and a Builder-independent full game.
- **Kept, documented: Wilson intervals.** They treat correlated seat-games as
  independent, so they are reported as nominal next to the seed-cluster
  bootstrap.
- **Not fixable here: responder order.** Ascending responder order with
  first-accept-wins is the engine's protocol. It is documented under Caveats,
  with per-seat counts.
- **Not changed: untracked Builder.** Builder-dependent tests skip on a clean
  checkout of this branch, because Builder is deliberately not committed here.

## Tests

`python -m pytest tests/test_trader.py` runs 23 tests in about 30 s:

- **ETB maths.**
  - Hand-computed cases: an already-affordable build, production-only waits,
    port and bank conversions, and conversions funded by future production.
  - Each missing resource needs a whole card, even when several deficits are
    fractional.
  - A 400-case monotonicity property: more cards, more production or a better
    rate never raise ETB, and ETB is the first affordable roll.
  - Production with settlements, cities and the robber; port rates.
- **Targets vs the rules engine.** Over two full Builder games, city,
  settlement and road+settlement availability for every seat matches an oracle
  built from the engine's own `_can_settle` / `_can_place_route`.
- **Responding.** The tests use real engine offers:
  - an improving trade is accepted, and accepting executes it;
  - a proposer with public VP ≥ target − 2 is rejected, which depends on the
    configurable margin;
  - an offer the seat cannot pay is rejected;
  - giving up a card of the current (affordable) target without improvement is
    rejected.
- **Proposing.** The chosen offer:
  - matches an independent enumeration of the documented rule, including on 60
    random hands and after excluding the first offer;
  - is never made when the target is already affordable or nothing can be
    given.
- **Wrapper.**
  - Non-trade decisions are delegated as the identical object.
  - With a zero cap, the wrapper never proposes.
  - The cap and no-repeat rule hold, and the window stays closed after the base
    acts.
  - Malformed negotiator offers raise before reaching the engine; stats are per
    game.
  - The base is consulted on responses only when configured to be.
  - Seafarers and C&K raise `UnsupportedGame`, or pass through when configured.
- **Full games.**
  - Four mixed 4-player Builder games (2 and 3 traders) and three 3-trader games
    all terminate with no illegal action; resource conservation holds.
  - Trades execute, and only between traders.
  - Every offer is in the post-roll window, at most 2 per turn, never repeated.
  - One Builder-independent full game uses a tracked weighted-random base.
- **Base-policy parity.** With one trader and three Builders (seeds 301 and
  302, trader in seat 0 or 3), the non-trade action sequence equals control's
  exactly.
- **Information boundary.**
  - Over a full game every observation is deep-compared before and after each
    decision; none is mutated.
  - At every trader decision, opponents' hand composition, their held
    development cards and the deck order are re-dealt. The seat's observation
    and the wrapper's decision must not change.
  - `trader.py` contains no reference to engine or env state.

Builder-dependent tests skip when `builder.py` is absent.

Full suite on the final code (worktree at `da99ac4` plus the untracked Builder
files): `python -m pytest` gave **734 passed, 8 skipped, 0 failed** in 214 s. All 8
skips are native-extension tests: the Rust `_catan_native` module is not built
in this worktree.

## Experiment: does trading among traders hurt the non-traders?

**Question.** When 2 or 3 seats trade with each other, how does the win rate
of the seats that never trade change? Added later: how does the VP spread
change in each configuration, including all four seats trading?

**Setup.**
- 4-player base CATAN, 10 VP, `domestic_trade=True`, Python engine (fast env).
- Every seat uses Builder (`builder_factory(seed*1009+seat)`). A trader is
  `TradeWrapper(Builder)` with the default negotiator: 2 offers per turn, ETB
  cap 40, threat margin 2.
- Non-traders are plain Builders. They reject every offer, so a
  trader↔non-trader trade can never happen.
- Paired design: one seed list, 2026100500–2026101499 (1000 seeds). Seat `s`
  has the same base Builder seed in every configuration.
  - (a) control: one game per seed. All seatings are identical games.
  - (b) 1T: all 4 seatings, on the first 250 seeds only. This is a sanity check
    and was cut to fit the time budget.
  - (c) 2T: all 6 seatings.
  - (d) 3T: all 4 seatings.
  - (e) 4T: one game per seed.
- Caps: 500 turns, with a 20,000-step backstop.
- **Board: the shipped base layout, the same for every seed.** Seeds vary
  only dice and decks. A replication with a different board per seed is in
  [Replication on 800 random boards](#replication-on-800-random-boards). The
  conclusions hold there.

**Run.**
- Command:
  `python scripts/experiment_trader.py run --seeds 1000 --one-trader-seeds 250 --workers 4 --raw docs/benchmarks/trader-experiment-2026-10-05-games.jsonl.gz --output docs/benchmarks/trader-experiment-2026-10-05.json`
- Code: commit `da99ac4` on `trade-negotiator`, with `PYTHONHASHSEED=0` and
  Python 3.14.7.
- Builder files (sha256): `builder.py` `d144d549…`,
  `builder_features.py` `3f62e5a7…`. They were untracked at the time. The same
  bytes were later committed to main in `b326eb2`.
- Scale: 13,000 games in 78.5 min on 4 workers, 2.76 games/s, 1.45 CPU-s per
  game.
- Outputs: raw per-game rows in
  `docs/benchmarks/trader-experiment-2026-10-05-games.jsonl.gz`, summary in
  `docs/benchmarks/trader-experiment-2026-10-05.json`. The figure is
  `docs/benchmarks/trader-experiment-2026-10-05-loser-vp.png`, regenerated by
  `python scripts/plot_trader_experiment.py <summary.json> <out.png>`, which
  needs matplotlib.

**Statistics.**
- Win rates pool every seat-game held by a role. Wilson intervals are nominal,
  because they treat correlated seat-games as independent. The seed-cluster
  bootstrap (10,000 draws) is the interval to use for inference.
- "vs control" compares the same seeds and the same seat indices in the control
  game.
- VP is the engine's `_score(seat, reveal_vp=True)` at game end: buildings,
  Longest Road / Largest Army, and VP development cards for every seat. After a
  win, the engine's own `view()` reports exactly this as each player's `score`;
  all 13,000 rows checked that equality. The winner's count includes whatever
  took them to 10.
- Within-game spread is the population SD of the four final VPs.
- No game errored or was truncated, so the statistics use all games.

#### Win rates

| Config | Games (seeds) | Non-trader win rate, Wilson 95% | seed-bootstrap 95% | vs control (paired), 95% | Trader win rate, Wilson 95% | seed-bootstrap 95% | vs control (paired), 95% |
|---|---|---|---|---|---|---|---|
| (a) 0T | 1000 (1000) | 25.0% [23.7, 26.4] (n=4000) | [25.0, 25.0] | — | — | — | — |
| (b) 1T | 1000 (250) | 25.0% [23.5, 26.6] (n=3000) | [25.0, 25.0] | +0.0 pp [+0.0, +0.0] (control 25.0%) | 25.0% [22.4, 27.8] (n=1000) | [25.0, 25.0] | +0.0 pp [+0.0, +0.0] (control 25.0%) |
| (c) 2T | 6000 (1000) | 20.4% [19.7, 21.1] (n=12000) | [19.8, 20.9] | -4.6 pp [-5.2, -4.1] (control 25.0%) | 29.6% [28.8, 30.5] (n=12000) | [29.1, 30.2] | +4.6 pp [+4.1, +5.2] (control 25.0%) |
| (d) 3T | 4000 (1000) | 15.4% [14.3, 16.5] (n=4000) | [14.3, 16.4] | -9.6 pp [-10.7, -8.6] (control 25.0%) | 28.2% [27.4, 29.0] (n=12000) | [27.9, 28.6] | +3.2 pp [+2.9, +3.6] (control 25.0%) |
| (e) 4T | 1000 (1000) | — | — | — | 25.0% [23.7, 26.4] (n=4000) | [25.0, 25.0] | +0.0 pp [+0.0, +0.0] (control 25.0%) |

#### Per-seat win rates (seat index when holding that role)

| Config | Role | seat 0 | seat 1 | seat 2 | seat 3 |
|---|---|---|---|---|---|
| (a) 0T | all | 30.9% [28.1, 33.8] | 31.9% [29.1, 34.8] | 29.0% [26.3, 31.9] | 8.2% [6.7, 10.1] |
| (b) 1T | nontrader | 34.8% [31.5, 38.3] | 28.4% [25.3, 31.7] | 29.6% [26.4, 33.0] | 7.2% [5.6, 9.3] |
| (b) 1T | trader | 34.8% [29.2, 40.9] | 28.4% [23.2, 34.3] | 29.6% [24.3, 35.5] | 7.2% [4.6, 11.1] |
| (c) 2T | nontrader | 25.4% [23.9, 27.0] | 27.0% [25.4, 28.6] | 22.9% [21.5, 24.5] | 6.1% [5.3, 7.0] |
| (c) 2T | trader | 35.8% [34.1, 37.5] | 38.6% [36.9, 40.4] | 33.1% [31.5, 34.8] | 11.1% [10.0, 12.2] |
| (d) 3T | nontrader | 17.7% [15.5, 20.2] | 21.9% [19.4, 24.6] | 16.7% [14.5, 19.1] | 5.2% [4.0, 6.8] |
| (d) 3T | trader | 34.7% [33.0, 36.4] | 38.3% [36.5, 40.0] | 30.2% [28.6, 31.9] | 9.6% [8.6, 10.7] |
| (e) 4T | trader | 28.7% [26.0, 31.6] | 36.1% [33.2, 39.1] | 27.3% [24.6, 30.1] | 7.9% [6.4, 9.7] |

#### Trades, length, truncation

| Config | Offers/game | Executed trader↔trader/game | trader↔non-trader (total) | Offer acceptance | Trades accepted by seat 0/1/2/3 | Mean turns (rounds) | Mean steps | Truncated | Errors | Identical to control (non-trade trace) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) 0T | 0.00 | 0.00 | 0 | — | 0/0/0/0 | 78.7 (19.7) | 308 | 0 (0.0%) | 0 | — |
| (b) 1T | 21.59 | 0.00 | 0 | 0.0% | 0/0/0/0 | 79.2 (19.8) | 397 | 0 (0.0%) | 0 | 1000/1000; no-trade games 1000/1000 |
| (c) 2T | 39.82 | 4.00 | 0 | 10.1% | 6434/6512/6232/4847 | 77.1 (19.3) | 460 | 0 (0.0%) | 0 | 135/6000; no-trade games 124/124 |
| (d) 3T | 56.63 | 9.73 | 0 | 17.2% | 10833/11118/10153/6816 | 75.2 (18.8) | 516 | 0 (0.0%) | 0 | 0/4000; no-trade games 0/0 |
| (e) 4T | 73.90 | 16.79 | 0 | 22.7% | 4776/4970/4360/2683 | 74.6 (18.6) | 578 | 0 (0.0%) | 0 | 0/1000; no-trade games 0/0 |

#### Final VP level and spread (completed games; seed-bootstrap 95%)

| Config | Mean VP all seats | Non-trader mean VP | Trader mean VP | Within-game SD | Winner − runner-up | Winner − last |
|---|---|---|---|---|---|---|
| (a) 0T | 7.16 [7.11, 7.22] | 7.16 [7.11, 7.22] | — | 2.02 [1.99, 2.06] | 2.46 [2.38, 2.54] | 5.23 [5.14, 5.32] |
| (b) 1T | 7.13 [7.02, 7.24] | 7.13 [7.02, 7.24] | 7.13 [7.02, 7.24] | 2.06 [1.99, 2.13] | 2.42 [2.26, 2.60] | 5.33 [5.15, 5.50] |
| (c) 2T | 7.23 [7.20, 7.26] | 6.91 [6.88, 6.95] | 7.54 [7.51, 7.58] | 1.98 [1.96, 2.00] | 2.40 [2.36, 2.44] | 5.12 [5.08, 5.17] |
| (d) 3T | 7.31 [7.28, 7.34] | 6.57 [6.51, 6.63] | 7.56 [7.52, 7.59] | 1.93 [1.91, 1.95] | 2.27 [2.23, 2.31] | 5.00 [4.95, 5.05] |
| (e) 4T | 7.52 [7.47, 7.58] | — | 7.52 [7.47, 7.58] | 1.79 [1.75, 1.82] | 2.09 [2.02, 2.16] | 4.65 [4.56, 4.74] |

#### Paired differences vs control (same seed; role VP on the same seats)

| Config | Δ within-game SD | Δ winner − runner-up | Δ winner − last | Δ mean VP all | Δ non-trader VP | Δ trader VP |
|---|---|---|---|---|---|---|
| (b) 1T | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] | +0.000 [0.000, 0.000] |
| (c) 2T | -0.045 [-0.077, -0.012] | -0.060 [-0.143, 0.019] | -0.103 [-0.186, -0.020] | +0.067 [0.015, 0.118] | -0.248 [-0.304, -0.192] | +0.381 [0.324, 0.440] |
| (d) 3T | -0.092 [-0.130, -0.055] | -0.184 [-0.276, -0.094] | -0.231 [-0.328, -0.136] | +0.150 [0.091, 0.210] | -0.590 [-0.667, -0.512] | +0.396 [0.336, 0.458] |
| (e) 4T | -0.235 [-0.284, -0.187] | -0.368 [-0.476, -0.258] | -0.578 [-0.705, -0.455] | +0.361 [0.288, 0.437] | — | +0.361 [0.288, 0.437] |

#### Loser VP histograms (counts of non-winning seat-games at each final VP)

| Config | Role | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| (a) 0T | all | 36 | 198 | 372 | 454 | 584 | 536 | 459 | 361 |
| (b) 1T | trader | 12 | 51 | 104 | 108 | 142 | 120 | 117 | 96 |
| (b) 1T | nontrader | 36 | 153 | 312 | 324 | 426 | 360 | 351 | 288 |
| (c) 2T | trader | 54 | 382 | 815 | 1270 | 1507 | 1688 | 1496 | 1231 |
| (c) 2T | nontrader | 130 | 645 | 1233 | 1617 | 1797 | 1696 | 1360 | 1079 |
| (d) 3T | trader | 51 | 320 | 776 | 1227 | 1597 | 1697 | 1552 | 1395 |
| (d) 3T | nontrader | 59 | 267 | 498 | 598 | 608 | 590 | 445 | 320 |
| (e) 4T | trader | 12 | 99 | 262 | 380 | 545 | 613 | 566 | 523 |

![Final VP of non-winning seats per configuration](benchmarks/trader-experiment-2026-10-05-loser-vp.png)

### What it shows

- **Sanity check (b) passes exactly.** In all 1000 one-trader games, the
  sequence of non-trade decisions is identical to the control game on the same
  seed. The win rate, length and VP are therefore identical too. The wrapper
  does not perturb Builder. The lone trader made 21.6 offers per game and none
  executed. In (c), all 124 games with no executed trade also replayed control
  exactly.
- **Non-traders lose ground, and more so as traders multiply.** The table
  below gives the role win rates, paired against the same seats in control;
  brackets are seed-bootstrap 95% intervals.

  | Config | Non-trader win rate | Trader win rate |
  | --- | --- | --- |
  | (c) 2 traders | 20.4%, −4.6 pp [−5.2, −4.1] | 29.6%, +4.6 pp |
  | (d) 3 traders | 15.4%, −9.6 pp [−10.7, −8.6] | 28.2%, +3.2 pp [+2.9, +3.6] |

  In (d) the lone non-trader wins less than two-thirds as often as in control.
  Traders gain from mutually improving 1-for-1 or 2-for-1 swaps the non-trader
  cannot join. Games also end sooner: mean length is 77.1 turns with 2 traders and 75.2
  with 3, against 78.7 in control.
- **VP spread: tighter at the top, with the non-traders left behind.**
  - Trading raises the traders' final VP by +0.38 (2T) and +0.40 (3T) relative
    to the same seats in control.
  - Losing traders end closer to the winner. Mean VP of losing seats rises from
    6.20 in control to 6.49 (2T) and 6.59 (3T) for traders, but falls to 6.12
    and 5.94 for non-traders.
  - Non-traders lose −0.25 VP (2T) and −0.59 VP (3T) against the same seats in
    control.
  - Overall, games become slightly more bunched. Paired against control, the
    within-game SD changes by −0.05 (2T), −0.09 (3T) and −0.24 (4T). The
    winner-to-last gap changes by −0.10, −0.23 and −0.58.
  - With everyone trading (e), every seat's VP rises: mean VP goes from 7.16 to
    7.52, games are 4 turns shorter, and the field is the most compressed.

  So trading makes games closer among the traders, while the non-traders fall
  further behind. In (d) the non-traders' loss histogram shifts visibly toward
  low VP.

### Replication on 800 random boards

The shipped `base` scenario has one fixed terrain/number layout, so the run
above is a single-board result. `methodology.md` item 4 already warns about
this. `--random-boards` shuffles terrain and number tokens per seed with
`randomize_board`, keeping 6 and 8 tokens non-adjacent. Every configuration of
a seed shares that seed's board, so the design stays paired.

- Command:
  `python scripts/experiment_trader.py run --seeds 800 --one-trader-seeds 100 --random-boards --workers 4 --raw docs/benchmarks/trader-experiment-random-boards-2026-10-05-games.jsonl.gz --output docs/benchmarks/trader-experiment-random-boards-2026-10-05.json`
- Code: commit `96018b2`, after main was merged in, with `PYTHONHASHSEED=0`.
- Scale: 10,000 games in 68.8 min, 2.42 games/s. There were 800 distinct board
  fingerprints, one per seed, identical across configurations. Every game
  completed, with no errors and no truncations.
- Without the flag, the script reproduces the original rows exactly. This was
  checked on the traces, winners and trades of control and 2T for seed
  2026100500.

**Win rates.** Changes are paired against the same seats in control. Brackets
are seed-bootstrap 95% intervals.

| Config | Games | Non-trader win | Trader win | Trades T↔T per game | Mean turns |
| --- | --- | --- | --- | --- | --- |
| (a) 0T | 800 | 25.0% | — | 0 | 88.0 |
| (b) 1T | 400 | 25.0%, +0.0 pp | 25.0%, +0.0 pp | 0 | 89.2 |
| (c) 2T | 4800 | 21.1%, −3.9 pp [−4.5, −3.3] | 28.9%, +3.9 pp [+3.3, +4.5] | 4.0 | 86.9 |
| (d) 3T | 3200 | 16.6%, −8.4 pp [−9.6, −7.2] | 27.8%, +2.8 pp [+2.4, +3.2] | 9.7 | 84.7 |
| (e) 4T | 800 | — | 25.0% | 16.5 | 83.4 |

- In all 400 one-trader games, the non-trade decisions replayed control
  exactly.
- No trade occurred between a trader and a non-trader.

**VP spread, paired against control.**

| Config | Within-game SD | Winner − runner-up | Winner − last | Mean VP |
| --- | --- | --- | --- | --- |
| (c) 2T | −0.05 [−0.08, −0.01] | −0.08 [−0.16, +0.01] | −0.11 [−0.20, −0.02] | +0.07 |
| (d) 3T | −0.08 [−0.12, −0.03] | −0.11 [−0.21, −0.01] | −0.17 [−0.28, −0.07] | +0.12 |
| (e) 4T | −0.16 [−0.21, −0.10] | −0.15 [−0.28, −0.02] | −0.41 [−0.54, −0.26] | +0.21 |

Control's within-game SD is 2.09, and its winner-to-last gap is 5.41 VP.

Mean final VP by role:

| Config | Traders | Non-traders |
| --- | --- | --- |
| (a) control | — | 7.04 |
| (c) 2T | 7.41 | 6.81 |
| (d) 3T | 7.39 | 6.44 |

**Verdict.** The single-board conclusions replicate with slightly smaller
effects. Non-traders lose 3.9 pp with 2 traders and 8.4 pp with 3. Trading
compresses the field among the traders and shortens games by 1–5 turns. The
non-traders fall behind.

**The single-board seat effect was an artifact.** On the fixed board, the last
seat won 8.2% in control. Two diagnostics separated the cause, each 400
all-Builder games with a random first player:

- On the fixed board, the deficit follows **turn position**, not seat index.
  The last placer wins 7.7%.
- On random boards, the last placer wins 24.2%.

Here, control's per-seat win rates are 30.4 / 22.1 / 25.3 / 22.3%: an ordinary
first-player edge.

### Caveats

- **One base policy.** A non-trader here is a Builder that refuses every
  offer, so the experiment measures the cost of refusing to trade when others
  trade well. It does not compare two negotiation strategies.
- **Strong seat effect on the fixed board only.** In the first run, seat 3
  won only 8.2% in control. It places its two setup settlements back to back
  and moves last. Full rotation balances this across roles.
  This was caused by the fixed board combined with Builder's deterministic
  setup. On random boards the last seat wins at an ordinary rate (see
  [Replication on 800 random boards](#replication-on-800-random-boards)).
- **Responder order is the engine's protocol, not balanced.** Offers to
  `"all"` are answered in ascending seat order, and the first accept executes.
  With 3–4 traders, lower seats get first refusal. Seat 3 accepted far fewer
  trades (2,683 of 16,789 in 4T). Rotating trader membership balances roles
  across seats but not this priority.
  In (e), the per-seat win-rate changes against control are −2.2, +4.2, −1.7
  and −0.3 pp for seats 0–3, against nominal per-seat CIs of about ±2.8 pp.
  Only seat 1's change exceeds that nominal interval, and no formal
  per-seat test was run.
- **The negotiator is greedy and myopic.**
  - It ignores how much a trade helps the partner, apart from the
    public-VP threat rule.
  - It does not replace a planned 4:1 bank trade with a cheaper domestic one
    when the target is already reachable through the bank, because ETB 0 means
    no offer.
  - It models neither bank stock nor robber risk.
- **Scope.** Base game, 4 players, Python engine.
  - First run: one fixed board. Config (b) used 250 seeds (1000 games), and
    the others used 1000 seeds.
  - Replication: 800 random boards, with (b) on 100 seeds.

## Acceptance measurement pilot — 8 October 2026

The next research question is whether evaluating what a trade enables for its
proposer, and what survives until the responder can spend, improves acceptance.
The first milestone adds measurements to existing experiment replays. It does
not change Builder, outgoing offers, acceptance decisions, or playable defaults.
Claude Opus 5.5 implemented the initial audit and pilot under Codex oversight.

`experiments/specs/trade-acceptance-pilot.json` fixes four-player Base, four
random layouts, four dice seeds per layout, normal victory target, and four
existing Trader-wrapped Builders. Identical lineup rotations are deduplicated
by the standard framework: 16 games, not 64 independent games. This development
run is exploratory and cannot rank policies. Its ordinary win-rate report is
retained for framework compatibility; audit correctness and response coverage
are the pilot's acceptance criteria.

Run games and verify them through the existing framework, then add the audit:

```bash
PYTHONPATH=src python -m catan_engine.experiments run experiments/specs/trade-acceptance-pilot.json --output work/my-trade-pilot --workers 4
PYTHONPATH=src python -m catan_engine.experiments verify work/my-trade-pilot --workers 4
PYTHONHASHSEED=0 PYTHONPATH=src python scripts/pilot_trade_acceptance.py work/my-trade-pilot --output work/my-trade-audit
```

The audit retains all encountered responses, legal acceptance opportunities,
forced rejections, unasked responders after someone else accepts, and reasons
reconstructed from the default negotiator's public-event memory. It records
specific shared settlement vertices, distinguishing direct network access from
one-road access. These are geometric opportunities: supply is reported
separately, and affordability or a player's actual intention is not inferred.
Sites made unavailable by adjacent settlements are counted as unavailable too.

Follow-up records measure proposer purchases before the responder's next
normal turn and responder purchases through the end of that turn. They record
the next action-phase start separately from the turn start, including cases
where the game ends or is capped during dice/pending choices. Free roads
are separate from paid purchases. Terminal games and incomplete/capped windows
remain distinct; incomplete windows must not become zero-benefit observations.
Player-visible facts and the responder's own hand are separated from observed
future outcomes and the separate omniscient audit file. These research files
are private offline artifacts, not a public game log.

An observed purchase or lost site does not prove that accepting caused it.
There are no counterfactual continuations or new search policies in this pilot.
Next, validate paired accept/reject branches, retaining other responders after
rejection. Compare the existing acceptance rule, an immediate-threat check,
next-action-phase continuations, and longer continuations in separate arms.
Keep the base policy and offer generator fixed. Use independent evaluation
samples, trading-capable opponents, matched simulation-transition budgets for
horizon comparisons, and board-clustered uncertainty for complete-game wins.
The main experiment budget follows measured runtime and response frequency;
the pilot does not establish strength or trigger automatic policy promotion.

Completed pilot: all 16 games reached victory, with zero caps or errors; the
standard verifier checked all 16 replays and box scores. The audit reproduced
all 3,591 recorded responses: 2,263 forced rejections, 1,328 legal acceptance
opportunities, 265 accepts and 1,063 voluntary rejections. Its 265 completed
trades also match the independently verified box scores. All 42 checks across
the existing Trader, audit, and independent review suites passed. Independent
geometry checks matched engine legality at 96 sampled seat-positions.

Among the 265 accepted trades, 31 involved at least one shared geometric site;
six response windows ended with a relevant site unavailable before the next
normal turn. Four included the proposer settling a decision-time shared site.
These are descriptive observations from four layouts, not causal evidence.
The six response witnesses span five games, with two referring to the same
site in one game; they must not be treated as six independent game outcomes.
Zero accepted-response windows ended with the proposer winning before the
responder's turn; this does not establish that the current safeguard is sufficient.

Artifacts: `work/trade-acceptance-20261008/pilot/` (standard experiment),
`audit/summary.json` and the compressed decision records,
`contested-site-witnesses.json`, and `oversight-verification.json` under the same
work directory. Claude's local command allowlist blocked its pilot launcher;
Codex ran and verified the registered experiment with normal execution tools.
The delegated report's pending-run section is therefore superseded by these
results. Source hashes in the final audit match the reviewed code.

Next milestone: reproduce and branch the saved contested-site decisions before
implementing a new acceptance policy. Pair accept/reject within each sampled
latent world, then evaluate on independent samples; independent sampling of the
two branches is not the proposed paired design. Keep actual hidden-state
counterfactual audits separate from fair player-information estimates. The
longer-horizon evaluator and tactical acceptance guard remain unimplemented.
