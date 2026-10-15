# Cities & Knights progress-card play

Status: **completed 15 October 2026**: rung 1, rung 2 and the both-bots
rerun. Plan:
`docs/superpowers/plans/2026-10-15-ck-progress-card-play.md`. The file name
and the run directories carry the plan's 2026-10-16 date stamp; the runs
themselves finished 2026-10-15 09:23 UTC (rung 1), 09:46 UTC (rung 2) and
09:59 UTC (both bots).
Rung 1: spec `experiments/specs/ck-cards-4p-scored-vs-flat.json`, run
directory `work/experiments/ck-cards-scored-vs-flat-20261016`, per-arm card
tables `ranking-scored.md` and `ranking-flat.md` in that directory. Rung 2:
spec `experiments/specs/ck-cards-4p-timed-vs-scored.json`, run directory
`work/experiments/ck-cards-timed-vs-scored-20261016`, per-arm card tables
`ranking-timed.md` and `ranking-scored.md` there. Both bots: spec
`experiments/specs/ck-card-value-4p-builder-vs-mcts.json`, run directory
`work/experiments/ck-card-value-20261016`, card table
[ck-card-play-2026-10-16-ranking.md](ck-card-play-2026-10-16-ranking.md).
Run directories are not committed; the card tables come from
`scripts/rank_ck_cards.py RUN_DIR [--policy NAME]`.

## Question

Rung 1: on fresh 4-player C&K boards, every seat rotation, does the expansion
Builder that scores each progress-card template (`scored_cards`) win more often
than the Builder that scores every template equally (`flat_cards`), and do its
Inventor, Alchemist and Merchant Fleet plays realise more value?

Rung 2: on the same 200 boards, every seat rotation, does holding Warlord,
Resource Monopoly, Merchant Fleet, Alchemist and Road Building for a use
(`timed_cards`) win more often than playing the scored choices immediately
(`scored_cards`)?

Both bots: with the ExpansionBuilder and the expansion MCTS both on the new
default (`card_policy='scored'`), do the card metrics of the 15 October
card-value run (ck-card-value-2026-10-15.md) move for both bots?

## Setup

- Rung 1: 200 fresh random 4-player C&K boards (seed 20261016), all four seat
  rotations, one dice seed per board: 800 games, 1600 seat-games per arm.
  Paired turns, domestic trade on, default target (13 VP), cap 5000 decisions,
  Python backend, 8 workers.
- Rung 1 lineup: two `catan_engine.expansion_builder:scored_cards` and two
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
- Rung 1 integrity: completed 800, truncated 0, errored 0; box scores ok 800,
  unreproducible 0, unsupported 0, error 0; unattributed cards 0, waterfall
  mismatches 0, unreconciled 0; 200 distinct layouts.
- Rung 1 status: **exploratory**, not official. The only dirty path under
  `src/` is `src/catan_engine/trade_acceptance_audit.py`, an untracked file
  from another session that no committed code imports. The code under test
  is committed (spec commit `e061c96` on top of `fba4359`), so the run's
  result stands; it just cannot carry the official label.
- Rung 1 policy versions: `flat_cards@0106611a3a68` (behaviour
  `ee3f463d336e`), `scored_cards@06c62b7b3c40` (behaviour `b661566392bc`).
- Rung 2 keeps the same rules, boards (seed 20261016), seating, backend and
  workers: 800 games, 1600 seat-games per arm. Lineup: two
  `catan_engine.expansion_builder:timed_cards` and two
  `catan_engine.expansion_builder:scored_cards`.
- Timing: `timed_cards` is `scored_cards` plus `held()` in
  `src/catan_engine/expansion_cards.py`, which skips a card's template for
  now; it never holds when the seat already has four progress cards, since a
  fifth forces a discard. It holds Warlord unless at least two knights are
  inactive, or one is and the barbarians are within two steps; Resource
  Monopoly when rivals hold fewer than one card each on average, or fewer
  than three each and the resource is not needed; Merchant Fleet while its
  choice bonus is not positive; an Alchemist roll that totals 7 or gives the
  seat under two cards; and Road Building while no legal route placement
  scores above zero. Every other card plays as in `scored_cards`.
- Rung 2 integrity: completed 800, truncated 0, errored 0; box scores ok 800,
  unreproducible 0, unsupported 0, error 0; unattributed cards 0, waterfall
  mismatches 0, unreconciled 0; 200 distinct layouts. Also **exploratory**,
  for the same reason: the same untracked
  `src/catan_engine/trade_acceptance_audit.py` is the only dirty path under
  `src/`, and the code under test is committed (spec commit `784de61` on top
  of `3b8faa4`).
- Rung 2 policy versions: `scored_cards@88c0962a47c2` (behaviour
  `b661566392bc`), `timed_cards@147ebb7c7a07` (behaviour `e425b4d11173`).
  The scored arm's code hash differs from rung 1 because the hold rules were
  added to the same files; its behaviour hash is unchanged, so it is the same
  bot as in rung 1.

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

**Rung 2, timed vs scored** (`work/experiments/ck-cards-timed-vs-scored-20261016`, 800 games):

| arm | seat-games | wins | win rate | excess | board-bootstrap 95% |
|---|---:|---:|---:|---:|---|
| timed_cards | 1600 | 392 | 24.5% | -0.5pp | [-1.6 , +0.6] |
| scored_cards | 1600 | 408 | 25.5% | +0.5pp | [-0.6 , +1.6] |

Head-to-head timed − scored: -1.0pp, 95% [-3.1 , +1.1]. Verdict against the pre-registered rule: worse.

The point estimate is below zero, which is what the rule calls worse; the
interval includes zero, so this run does not detect a loss either.

| card | metric | scored | timed |
|---|---|---:|---:|
| WARLORD | benefit per play | 1.24 | 1.53 |
| WARLORD | plays per seat | 0.35 | 0.21 |
| RESOURCE_MONOPOLY | benefit per play | 2.43 | 2.44 |
| MERCHANT_FLEET | trades per play | 0.67 | 1.28 |
| ALCHEMIST | produced per play | 3.29 | 3.32 |
| ROAD_BUILDING | benefit per play | 3.81 | 3.96 |

Plays, forced discards and cards still in hand at game end, from the box
score's `progress_played`, `progress_discarded` and `progress_unplayed`
counts in `stats["seats"][i]["cards"]` (1600 seat-games per arm):

| card | plays scored | plays timed | discarded scored | discarded timed | unplayed scored | unplayed timed |
|---|---:|---:|---:|---:|---:|---:|
| WARLORD | 558 | 343 | 36 | 50 | 217 | 296 |
| RESOURCE_MONOPOLY | 1644 | 1634 | 9 | 11 | 64 | 72 |
| MERCHANT_FLEET | 830 | 692 | 7 | 12 | 36 | 113 |
| ALCHEMIST | 839 | 857 | 6 | 4 | 48 | 40 |
| ROAD_BUILDING | 901 | 832 | 3 | 10 | 37 | 63 |
| the five cards | 4772 | 4358 | 61 | 87 | 402 | 584 |
| all progress cards | 19832 | 19302 | 386 | 423 | 2032 | 2211 |

`progress_played` leaves out Printer and Constitution, which score when
drawn; the card tables count them as plays.

**Rung 2, other numbers.** Totals over 1600 seat-games, scored against
timed: Warlord 691 against 524 cards saved, Road Building 3434 against 3298,
Merchant Fleet 1104 against 1772 (552 against 886 trades), Alchemist 2761
against 2847 cards produced, Resource Monopoly 3987 against 3993 cards
taken. 2:1
Merchant Fleet bank trades per seat go from 0.34 to 0.55. Mean final VP is
8.47 for scored and 8.44 for timed. Seat win rates over all games are 25.0%,
20.5%, 30.5% and 24.0%; scored wins 25.2%, 20.0%, 31.0%, 25.8%, timed
24.8%, 21.0%, 30.0%, 22.2%. Mean decision time is 0.52 ms on both arms.

## Both bots after the change

The 15 October card-value spec
(`experiments/specs/ck-card-value-4p-builder-vs-mcts.json`, unchanged) rerun
with both bots on the new default: the same 120 random 4-player C&K boards
(seed 20261015), all four seat rotations, one dice seed per board, 480 games,
1920 seat-games. Paired turns, domestic trade on, default target (13 VP), cap
5000 decisions, Python backend, 8 workers. Lineup: two
`catan_engine.expansion_builder:ExpansionBuilder` and two
`catan_engine.expansion_mcts:SearchPolicy`. The Builder now defaults to
`card_policy='scored'`; the MCTS builds `_Context(obs, weights)` with two
arguments and so gets the same default.

- Integrity: completed 480, truncated 0, errored 0; box scores ok 480,
  unreproducible 0, unsupported 0, error 0; unattributed cards 0, waterfall
  mismatches 0, unreconciled 0; 120 distinct layouts.
- Status: **exploratory**, for the same reason as rungs 1 and 2 (the
  untracked `src/catan_engine/trade_acceptance_audit.py` is the only dirty
  path under `src/`); the code under test is committed (`9511f79`).
- Policy versions on bank `base4p-ck-v1-24a84c99`:
  `ExpansionBuilder@2a4a733c2731` (behaviour `b661566392bc`, the same
  behaviour hash as `scored_cards` in rungs 1 and 2) and
  `SearchPolicy@08d440467fc0` (behaviour `7719a88050b6`). On 15 October they
  were `ExpansionBuilder@7ad5dcce3a47` (behaviour `ee3f463d336e`, the same as
  `flat_cards` in rung 1) and `SearchPolicy@649fd4f1efb3` (behaviour
  `c0b856881f25`).

| policy | win rate 2026-10-15 | win rate 2026-10-16 | wins / seat-games 2026-10-16 | excess board-bootstrap 95% 2026-10-16 | mean VP 2026-10-15 | mean VP 2026-10-16 |
|---|---:|---:|---:|---|---:|---:|
| ExpansionBuilder | 24.0% | 24.2% | 232 / 960 | [-2.9 , +1.1] | 8.44 | 8.50 |
| SearchPolicy (MCTS) | 26.0% | 25.8% | 248 / 960 | [-1.1 , +2.9] | 8.60 | 8.69 |

Head-to-head Builder − MCTS: -1.7pp, 95% [-5.8 , +2.3], against -2.1pp,
95% [-5.6 , +1.7] on 15 October. Both bots received the same change, so
this run is not a strength test; the split between them barely moved.

Card metrics, both bots pooled (1920 seat-games each day), from
[ck-card-value-2026-10-15-ranking.md](ck-card-value-2026-10-15-ranking.md)
and [ck-card-play-2026-10-16-ranking.md](ck-card-play-2026-10-16-ranking.md):

| card | metric | 2026-10-15 | 2026-10-16 | target |
|---|---|---:|---:|---:|
| INVENTOR | pip_delta per play | -0.05 | 1.71 | ≥ +1.0 |
| ALCHEMIST | produced per play | 1.04 | 3.25 | ≥ 2.5 |
| MERCHANT_FLEET | trades per play | 0.19 | 0.58 | ≥ 0.5 |
| DIPLOMAT | opponent routes removed per play | 0.77 | 1.00 | ≥ 0.95 |
| RESOURCE_MONOPOLY | benefit per play | 2.33 | 2.35 | higher |
| TRADE_MONOPOLY | benefit per play | 0.94 | 1.04 | higher |
| BISHOP | benefit per play | 1.03 | 1.93 | higher |
| MASTER_MERCHANT | benefit per play | 1.95 | 1.98 | higher |

The same metrics per bot (`scripts/rank_ck_cards.py RUN_DIR --policy NAME`
on both run directories, 960 seat-games per bot and day):

| card | metric | Builder 2026-10-15 | Builder 2026-10-16 | MCTS 2026-10-15 | MCTS 2026-10-16 |
|---|---|---:|---:|---:|---:|
| INVENTOR | pip_delta per play | 0.01 | 1.75 | -0.13 | 1.67 |
| ALCHEMIST | produced per play | 1.07 | 3.31 | 1.00 | 3.18 |
| MERCHANT_FLEET | trades per play | 0.24 | 0.66 | 0.12 | 0.49 |
| DIPLOMAT | opponent routes removed per play | 0.76 | 0.99 | 0.78 | 1.00 |
| BISHOP | benefit per play | 1.03 | 1.92 | 1.03 | 1.93 |
| TRADE_MONOPOLY | benefit per play | 0.90 | 1.04 | 1.00 | 1.05 |

**What moved.** Inventor, Alchemist, Diplomat and Bishop moved for both bots
by about as much as in rung 1, and the pooled values meet all four targets.
Merchant Fleet rose for both bots (0.24 to 0.66 trades per play for the
Builder, 0.12 to 0.49 for MCTS), but MCTS stays just under the 0.5 target.
Merchant benefit per play went from 1.86 to 3.00 (trades per play 0.85 to
1.41), and Medicine plays from 363 to 586. Per seat, 2:1 Merchant bank
trades went from 1.36 to 2.04, 2:1 Merchant Fleet trades from 0.10 to 0.26,
and 4:1 trades fell from 5.19 to 4.57.

**What did not move.** The win-rate split, as above. Resource Monopoly
(2.33 to 2.35), Master Merchant (1.95 to 1.98), Warlord (1.21 to 1.20) and
Road Building (3.82 to 3.90) per play; Spy, Crane, Printer and Constitution
stay at exactly 1.00. Improvement tracks end at mean level 2.15 to 2.19 on
both days. Knights are still never moved and the robber is never chased
(0.00 in all 1920 seat-games on both days).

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
- Holding cards for a use did not win more. Timed minus scored is -1.0
  points, 95% [-3.1, +1.1]: under the pre-registered rule that is "worse", so
  the default `ExpansionBuilder` goes back to `card_policy='scored'` (commit
  `693d8c1`; `_Context`, which `expansion_mcts.py` builds with two
  arguments, gets the same default). The run cannot tell a small loss from no
  effect, and gains above about 1.1 points lie outside this run's 95%
  interval.
- The hold rules raise value per play where they bite: Merchant Fleet trades
  per play almost double (0.67 to 1.28), Warlord benefit per play goes from
  1.24 to 1.53 and Road Building from 3.81 to 3.96. Alchemist (3.29 to 3.32)
  and Resource Monopoly (2.43 to 2.44) barely move.
- The cost is plays. Warlord is played 343 times instead of 558, so its total
  benefit falls from 691 to 524 cards; Road Building's total falls from 3434
  to 3298. Of the five held cards, 584 are still in hand at game end (402 for
  scored) and 87 are lost to forced discards (61). Merchant Fleet is the one
  clear gain in total (1104 to 1772 cards saved); Alchemist (2761 to 2847
  produced) and Resource Monopoly (3987 to 3993 taken) move little. The
  gains and losses net out to nothing visible in win rate.
- The card gains reach the expansion MCTS without any change to its code:
  its Inventor swaps go from -0.13 to +1.67 pips, its Alchemist rolls from
  1.00 to 3.18 cards and its Merchant Fleet from 0.12 to 0.49 trades per
  play, because its search ranks candidate moves with the Builder's
  `_Context` and that takes the default card policy. Merchant Fleet still
  averages under one trade per play for both bots (0.66 and 0.49).
- With both bots changed, the Builder-vs-MCTS split stays where it was
  (24.2% against 25.8%, head-to-head interval spanning zero). The evidence
  that scored card play wins games is rung 1's +15.0 points against an
  otherwise identical bot; this rerun shows the card behaviour carries over
  to both bots, not a strength change between them.
- Knight play is untouched by this work: no knight moves and no robber
  chases on either day, so knights are still only built, promoted, activated
  and used against the barbarians.

## Follow-ups (not started)

- Timing: Merchant Fleet is the one held card whose total value rose
  clearly under the hold rule (1104 to 1772 cards saved), while holding
  Warlord and Road Building cost total value. A timed variant that holds only
  Merchant Fleet is the obvious next test; it is not in the plan.
- Teach the ExpansionBuilder to move knights and chase the robber, then rerun
  the card-value spec and compare `knight_moves`, `knight_chases` and
  `cities_lost` (carried over from ck-card-value-2026-10-15.md; still 0.00
  moves and chases).
- A counterfactual card value (hand without the card) would need a replay
  branch; carried over from ck-card-value-2026-10-15.md, still out of scope.
