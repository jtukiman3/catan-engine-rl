# Cities & Knights progress-card play

Status: **rung 1 completed 15 October 2026**; rung 2 (timed vs scored) and
the both-bots rerun are still to come (plan Tasks 7 and 8). Plan:
`docs/superpowers/plans/2026-10-15-ck-progress-card-play.md`. The file name
and the run directory carry the plan's 2026-10-16 date stamp; the run itself
finished 2026-10-15 09:23 UTC. Spec
`experiments/specs/ck-cards-4p-scored-vs-flat.json`, run directory
`work/experiments/ck-cards-scored-vs-flat-20261016` (not committed), per-arm
card tables `ranking-scored.md` and `ranking-flat.md` in that directory,
produced by `scripts/rank_ck_cards.py RUN_DIR --policy NAME`.

## Question

Rung 1: on fresh 4-player C&K boards, every seat rotation, does the expansion
Builder that scores each progress-card template (`scored_cards`) win more often
than the Builder that scores every template equally (`flat_cards`), and do its
Inventor, Alchemist and Merchant Fleet plays realise more value?

## Setup

- 200 fresh random 4-player C&K boards (seed 20261016), all four seat
  rotations, one dice seed per board: 800 games, 1600 seat-games per arm.
  Paired turns, domestic trade on, default target (13 VP), cap 5000 decisions,
  Python backend, 8 workers.
- Lineup: two `catan_engine.expansion_builder:scored_cards` and two
  `catan_engine.expansion_builder:flat_cards`. Both are the same
  `ExpansionBuilder` with the same weights; only `card_policy` differs.
- Scoring: `scored_cards` adds `choice_bonus` from
  `src/catan_engine/expansion_cards.py` to the flat card weight 2.5 for every
  template. The bonus measures own production gain minus rival gain (Alchemist
  dice, Inventor swaps), 2:1 trades the surplus allows (Merchant Fleet,
  Merchant), purchase shortfall plus rival production (the two monopolies) and
  the strongest rival target (Spy, Master Merchant, Deserter, Diplomat). Crane
  and Medicine score as the discounted improvement or city plus 0.5, and Spy
  picks and Deserter follow-ups use `followup_score`. One change from the
  plan's table: the Bishop scores the production its chosen hex blocks (hex pips
  times rival minus twice own building yield on that hex, over 5, plus 0.3 per
  rival owner holding cards), not the robber-placement score over 5.
  `flat_cards` scores every template 2.5, so the choice among one card's
  templates is a random tie-break (the behaviour before 2026-10-15). Neither
  arm has hold rules.
- Integrity: completed 800, truncated 0, errored 0; box scores ok 800,
  unreproducible 0, unsupported 0, error 0; unattributed cards 0, waterfall
  mismatches 0, unreconciled 0; 200 distinct layouts.
- Status: **exploratory**, not official. The only dirty path under `src/` is
  `src/catan_engine/trade_acceptance_audit.py`, an untracked file from another
  session that no committed code imports. The code under test is committed
  (spec commit `e061c96` on top of `fba4359`), so the run's result stands; it
  just cannot carry the official label.
- Policy versions: `flat_cards@0106611a3a68` (behaviour `ee3f463d336e`),
  `scored_cards@06c62b7b3c40` (behaviour `b661566392bc`).

Pre-registered decision rule (plan, Global Constraints), on the head-to-head
win-rate difference: **detected better** when its board-bootstrap 95% interval
is entirely above zero, **not worse** when the point estimate is at least zero
but the interval touches zero, and **worse** when the point estimate is below
zero. Effect targets on the scored arm: Inventor `pip_delta` at least
+1.0, Alchemist `produced` at least 2.5, Merchant Fleet `trades` at least 0.5
per play.

## Results

**Rung 1, scored vs flat** (`work/experiments/ck-cards-scored-vs-flat-20261016`, 800 games):

| arm | seat-games | wins | win rate | excess | board-bootstrap 95% |
|---|---:|---:|---:|---:|---|
| scored_cards | 1600 | 520 | 32.5% | +7.5pp | [+6.0 , +9.1] |
| flat_cards | 1600 | 280 | 17.5% | -7.5pp | [-9.1 , -6.0] |

Head-to-head scored − flat: +15.0pp, 95% [+12.0 , +18.1]. Verdict against the pre-registered rule: detected better.

| card | metric | flat | scored | target |
|---|---|---:|---:|---:|
| INVENTOR | pip_delta per play | -0.01 | 1.55 | ≥ +1.0 |
| ALCHEMIST | produced per play | 0.97 | 3.39 | ≥ 2.5 |
| MERCHANT_FLEET | trades per play | 0.21 | 0.64 | ≥ 0.5 |
| DIPLOMAT | opponent routes removed per play | 0.78 | 1.00 | ≥ 0.95 |
| RESOURCE_MONOPOLY | benefit per play | 2.26 | 2.52 | higher |
| TRADE_MONOPOLY | benefit per play | 1.00 | 1.09 | higher |
| BISHOP | benefit per play | 1.02 | 1.92 | higher |
| MASTER_MERCHANT | benefit per play | 1.94 | 1.97 | higher |

Spy benefit per play is 1.00 on both arms: a Spy play always takes exactly one
card, and the box score does not value which card it takes.

**Seat position.** Seat win rates over all games are 20.0%, 22.0%, 31.6% and
26.4% for seats 0 to 3. Scored wins 28.0%, 30.2%, 39.8%, 32.0%; flat wins
12.0%, 13.8%, 23.5%, 20.8%. Scored leads in every seat, by 11 to 16
points.

**Other differences.** Mean final VP is 8.98 for scored and 7.74 for flat.
Merchant benefit per play rose from 1.98 to 3.23 (trades per play 0.91 to
1.54). Bank trades per seat rose from 10.98 to 12.70, with 2:1 Merchant trades
going from 1.38 to 2.43, 2:1 Merchant Fleet trades from 0.105 to 0.34, and 4:1
trades falling from 5.05 to 4.81. Medicine was played 643 times by scored
against 347 by flat, which fits Medicine now scoring above a full-price city
build. Mean decision time is 0.62 ms for scored and 0.60 ms for flat.

## What this says

- Choosing progress-card parameters deliberately is worth +15.0 points of
  head-to-head win rate against an otherwise identical bot, and the interval
  ([+12.0, +18.1]) is well clear of zero. This is a direct A/B: board, seat
  and every non-card decision rule are the same for both arms.
- All three pre-registered effect targets are met, as is the Diplomat target.
  Inventor goes from no pip gain (-0.01) to +1.55 per swap, and Alchemist
  from 0.97 to 3.39 cards per chosen roll. Merchant Fleet triples to 0.64
  trades per play, but that is still under one trade per play.
- Bishop (1.02 to 1.92) and Merchant (1.98 to 3.23) gained most among the
  cards outside the targets. Master Merchant (1.94 to 1.97), Trade Monopoly
  (1.00 to 1.09) and Spy (1.00 both) barely moved: the card itself caps what
  they can take, so a better target shows up in which cards are taken, not
  how many.

## Follow-ups (not started)

- Rung 2: timed vs scored on the same 200 boards (plan Task 7).
- Rerun `experiments/specs/ck-card-value-4p-builder-vs-mcts.json` with both
  bots on the new card policy and check the `effect/play` columns move for
  MCTS too (plan Task 8).
- Merchant Fleet is still under one trade per play; a hold rule (rung 2)
  is the next lever.
