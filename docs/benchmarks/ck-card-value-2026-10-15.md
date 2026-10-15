# Cities & Knights card and improvement value — 15 October 2026

Status: **completed 15 October 2026**. First use of the box score's C&K value
blocks (`cards.progress_value`, `cards.improvement_value`, `cards.knights`
usage; docs/GAME_STATS.md section 10, merged as `cd93419`). Spec
`experiments/specs/ck-card-value-4p-builder-vs-mcts.json`, run directory
`work/experiments/ck-card-value-20261015` (not committed). Tables:
[ck-card-value-2026-10-15-ranking.md](ck-card-value-2026-10-15-ranking.md),
produced by `scripts/rank_ck_cards.py RUN_DIR [--policy NAME]`.

## Question

Which progress cards and city-improvement tracks deliver the most realised
benefit for the current expansion bots, and how does that differ between
winners and non-winners?

## Setup

- 120 fresh random 4-player C&K boards, all four seat rotations, 480 games,
  1920 seat-games. Paired turns, domestic trade on, default target score.
- Lineup: two `catan_engine.expansion_builder:ExpansionBuilder` and two
  `catan_engine.expansion_mcts:SearchPolicy`. The base `builder` cannot play
  C&K (it errors before the first turn).
- Integrity: 480 completed, 0 truncated, 0 errored; 480 box scores ok; 0
  unattributed cards; 0 waterfall mismatches.
- Strength: ExpansionBuilder 24.0% (230/960), MCTS 26.0% (250/960); the
  board-clustered bootstrap on the excess spans zero for both.

Benefit is the box score's realised value per play: cards gained, taken or
saved plus VP. Cards whose value is an effect (Alchemist, Deserter, Saboteur,
Commercial Harbor, Inventor, Diplomat, Intrigue) carry their own unit instead.
"Win% with / without" compares seats that played the card at least once with
seats that never did. It is an association, not a causal estimate: a seat
that lives longer draws more cards, and cards that target the leader can only
be played by seats that are behind.

## Results

**Progress cards by benefit per play** (cards or VP): Road Building 3.8,
Irrigation 3.2, Wedding 3.1, Mining 2.7, Resource Monopoly 2.3, Smith 2.2,
Engineer 2.0, Medicine 2.0, Master Merchant 2.0, Merchant 1.9 (of which 0.16
VP), Warlord 1.2, Bishop 1.0, Spy 1.0, Constitution 1.0, Crane 1.0, Printer
1.0, Trade Monopoly 0.9, Merchant Fleet 0.4.

**Weakly used cards.** Merchant Fleet gives only 0.19 trades per play, so
most Fleets expire unused. Inventor swaps average a pip change of -0.05 for
the player who swapped: the bots gain nothing from it. Alchemist's chosen roll
produces 1.0 cards per play for its player, far below what a chosen number
could yield. Diplomat removes an opponent route on 77% of plays.

**Selection effects.** Master Merchant (20% with vs 27% without), Wedding
(25 vs 25) and Saboteur (25 vs 25) are the only cards whose players win no
more often than non-players. All three can only target players who are ahead,
so playing them marks a trailing seat. Every other card shows 30–38% with
versus 15–22% without, which mostly reflects that seats drawing more cards
are seats with more improvements and longer survival.

**Improvement tracks.** Mean final level is 2.15 on every track. Reaching
level 3 or more is associated with a 47% win rate on Science, 42% on
Politics and 37% on Trade; no seat won while stuck at level 0 on any track,
and level 1 gives 5–10%. Metropolis rate is 11–13% per track. Level-3
payoffs: Aqueduct 4.0 cards per seat, Trading House 3.3 cards of discount
saved per seat, Mighty promotions 0.22 per seat. MCTS reaches more
metropolises than the ExpansionBuilder (16.7% vs 10.1% on Science) and the
ExpansionBuilder uses the Trading House more (4.6 vs 2.0 saved).

**Knights, winners vs non-winners.** Winners activate 9.1 knights per game
to 5.5, promote 2.0 to 1.0, contribute 12.3 barbarian strength to 6.5, lose
0.50 cities to 0.95, earn 1.64 Defender awards to 0.45 and hold 0.99
metropolises to 0.18. Neither bot ever moves a knight or chases the robber
(0.00 in all 1920 seat-games); displacements happen 0.1–0.15 times per
seat and only through Intrigue or an adjacent build.

**Bank trades by how they were made**, per seat: 4:1 5.2, 3:1 2.2, Trading
House 1.7, Merchant 1.4, port 1.1, Merchant Fleet 0.1. Half of all bank
trades still go at 4:1.

## What this says

- The highest-value cards are the plain resource cards (Road Building,
  Irrigation, Mining, Resource Monopoly); the trade-shaping cards are
  under-used by both bots, and Merchant Fleet in particular is nearly dead.
- Knight play is one-dimensional: build, activate, defend. No bot uses
  knights as pieces (moving, displacing, chasing the robber), which is the
  same kind of blind spot the Seafarers bots had with sailing.
- Science is the track most associated with winning, but all three tracks
  show the same shape: level 3 or a metropolis is what separates winners.

## Follow-ups (not started)

- Teach the ExpansionBuilder to move knights and chase the robber, then rerun
  this spec and compare `knight_moves`, `knight_chases` and `cities_lost`.
- Make Merchant Fleet and Inventor choices deliberate (Fleet on the resource
  about to be traded; Inventor swap that raises own pips) and check the
  `effect/play` columns move.
- A counterfactual value (hand without the card) would need a replay
  branch; out of scope here.
