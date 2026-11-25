# Seafarers pace: why exploring adds no VP, and a new-land value arm (2026-11-25)

**Question.** The fog exploration arm (`seafarers_explore`, now the Seafarers room bot) raised the share of
seats settling off home on Fog Islands / Oceania from about 3% to 45% and won +7.0pp in 2v2, but VP after
round 19 barely moved (+0.23 / +0.10). Humans score 9–14 VP by round 19, bots about 6. Step 1 measures
where the VP comes from and what exploring costs; step 2 tests ONE arm. Nothing is promoted.

## Step 1: pace metrics

Added to `scripts/seafarers_newland_diagnosis.py` (unit tests: `tests/test_seafarers_newland_diagnosis.py`):

- `vp_r19_sources` / `vp_end_sources`: VP by source (settlements, cities, longest_route, vp_cards,
  island_bonus, largest_army, other), taken at the box score's round-19 snapshot point and at game end.
  They add up to the engine score (checked against the box score's `vp_r19` / final VP on every seat).
- `first_offhome_round`: complete rounds (rolls / players) when the first off-home settlement was built.
- `pips_r19` / `pips_end`: production pips of the seat's buildings (city ×2, gold counts, robber ignored),
  home islands vs off home.
- `wasted_ships`: ships never on the ship path to one of the seat's later settlements (fewest own ship
  edges from the new settlement back to an earlier own building). `wasted_paid_ships × 2` = lumber+wool spent.
- `--no-snapshots` skips the per-turn `_Context` snapshots (the new metrics need only the replay).

Run read-only on the 2026-11-24 pace runs (100 games per map, all four seats the same bot, same board
seeds; L0 = `seafarers-newland-*`, explore = `seafarers-explore-pace-*`). Per seat-game means.

| metric | Fog L0 | Fog explore | Oceania L0 | Oceania explore |
|---|---|---|---|---|
| VP after round 19 | 5.92 | 6.15 | 5.89 | 5.98 |
| … settlements / cities (VP) | 3.16 / 1.21 | 3.21 / 1.46 | 3.18 / 1.43 | 3.04 / 1.63 |
| … Longest Route / VP cards / Largest Army | 0.44 / 0.69 / 0.42 | 0.47 / 0.66 / 0.35 | 0.48 / 0.52 / 0.29 | 0.49 / 0.53 / 0.29 |
| … island bonus | 0 | 0 | 0 | 0 |
| settled off home (share of seats) | 3.3% | 43.2% | 1.5% | 49.5% |
| … of which before round 19 (share of all seats) | 0.3% | 28.7% | 0.3% | 26.8% |
| first off-home round (quartiles) | 26 / 30 / 34 | 10 / 15 / 20 | 24 / 32 / 34 | 13 / 18 / 22 |
| pips at round 19: home / off home | 33.2 / 0.0 | 33.7 / 2.5 | 34.0 / 0.0 | 32.8 / 2.8 |
| pips per off-home settlement (end; home ≈ 7–8 per building VP) | 5.9 | 5.5 | 5.9 | 6.9 |
| paid ships per seat | 4.00 | 5.24 | 3.89 | 5.24 |
| … that led to no settlement ("wasted") | 2.27 | 2.66 | 2.25 | 2.58 |
| explore seats that settled off home: VP@r19 / paid ships / win share | – | 6.71 / 7.5 / 32% | – | 6.54 / 7.4 / 35% |
| explore seats that stayed home: VP@r19 / paid ships / win share | – | 5.72 / 3.5 / 19% | – | 5.44 / 3.1 / 15% |

**Why exploring adds no VP (by round 19).**
1. It comes too late and pays little: the median first off-home settlement is round 15 (Fog) / 18 (Oceania),
   only 27–29% of seats have one before round 19, and by round 19 off-home sites add 2.5–2.8 pips to ~33
   home pips (about 7%).
2. New land is poorer land: 5.5–6.9 pips per off-home settlement against about 7–8 per building VP at home,
   and these maps pay no island bonus (island_bonus = 0 VP throughout), so a new-land settlement is worth
   exactly one VP, the same as a home one, but costs ships.
3. Ships cost about as much as they return: explore seats that settle off home pay ~7.5 ships (15 cards)
   against ~3.3 for seats that stay home; that ~8-card difference is two settlements' worth of cards for
   ~1.7 off-home settlements. About half of all paid ships (2.3 under L0, 2.6 under explore) never lead to a
   settlement.
4. The pace gap to humans is not mainly about new land: at round 19 bots hold ~3.2 settlement VP and only
   ~0.6–0.8 cities on ~33 pips. The VP sources barely change between L0 and explore; exploring mostly moves
   *where* the 3rd–5th settlement goes, and the 2v2 win edge is largely taking land before the other bot does.

**Arm choice.** Step 1 does not point to a single bigger leak that one arm could fix: wasted ships are a
general Builder cost (L0 wastes as many), and the city pace is a whole-economy issue. So the default arm
stays. Its mechanism is the second point above: with bonus 0, `score()` values a new-island settlement like a
home one while `route_value`/`site_value` still pull ships toward it.

## Step 2: the arm `newland_weight` (`seafarers_newland`)

`ExpansionBuilder(newland_weight=...)`, default 0. Active only when `newland_weight > 0` **and** the scenario
pays no island bonus (`bonus_points == 0`, not base). Then, in `_Context`:

- `score()`: `build_settlement` on an island with no own building adds `w['island'] × newland_weight`
  (as if the map paid `newland_weight` bonus points; with weight 2 this equals New Shores' bonus term).
- `site_value` and `fog_value` (the route/site values): the new-island term `w['island'] / 3`, which L0
  already counts at bonus 0, is multiplied by `newland_weight`, so route values and the settlement score move
  together. With weight 1 the route values are L0's and only the settlement score changes.

Maps with an island bonus (New Shores, Four Islands) and weight 0 keep `seafarers_explore`'s values exactly
(unit tests: `test_newland_*` in `tests/test_expansion_builder.py`). Behaviour hashes, `seafarers_newland_0`
vs `seafarers_explore`: identical on all four maps (ad hoc banks, 100 positions each): Fog Islands `a0a9c08c1d28`, Oceania `1246b23fae3e`, New Shores `cca9bae10ad6`, Four Islands `fd07753de631`. Caveat: the ad hoc position banks are weak here; `seafarers_newland_2`
also hashes the same on the Fog bank, because the bank's positions (from `weighted` reference games) contain
almost no new-island settlement choices. The unit tests check score equality on real Fog games instead.

Left unchanged: the robber/pirate threat term (`_threat_setup`, still bonus-gated), trade planning targets,
moving ships.

## Pilot (weight choice; not the result)

Fog Islands, 4 players, 2 arm seats vs 2 control (`seafarers_explore`) seats, every rotation, 20 boards × 4 =
80 games per weight, seed 2026112510 (`seafarers-pace-pilot-n{1,2,3}`). All 240 games completed, box scores ok,
status official (committed specs, clean `src/` at b127360). Rule fixed beforehand: highest arm − control per-seat
win rate, ties to the smaller weight. CIs are the framework's board bootstrap (20 boards).

| newland_weight | arm win rate | control win rate | arm − control | 95% CI |
|---|---|---|---|---|
| 1 | 25.6% | 24.4% | +1.3pp | [0.0, +3.8] |
| 2 | 23.1% | 26.9% | −3.8pp | [−10.0, +1.2] |
| 3 | 24.4% | 25.6% | −1.3pp | [−5.0, +2.5] |

**Default: `NEWLAND_WEIGHT = 1`** (route/site values unchanged from the control; only the settlement score gains
`w['island']` ≈ 3.1 for a new island). The pilot is not evidence for the arm: the differences are 1–3 wins in 160
seat-games, and the narrow CIs mostly reflect how rarely the arm decides differently from the control (all four
seats share the same dice and board; the arm only diverges at a new-island settlement decision or, for weights
above 1, at a ship choice). Larger weights look worse, which hints that pulling more ships to new land costs more
than it returns, in line with step 1.

## Pre-registered evaluation (written before the official runs)

All official runs: `python -m catan_engine.experiments run`, committed specs, clean `src/`, fresh seeds not
used in the pilot, 3 workers. Arm = `seafarers_newland` at the pilot-chosen default (`NEWLAND_WEIGHT`),
control = `seafarers_explore`.

- **Primary.** Per-seat win-rate difference, arm − control, 2 arm vs 2 control seats, every rotation,
  400 games each on Fog Islands (`seafarers-pace-fog4p`, seed 2026112530) and Oceania
  (`seafarers-pace-oc4p`, seed 2026112531). Pooled over both maps with `scripts/seafarers_explore_pooled.py`
  (board-clustered bootstrap, 10000 draws, seed 20261006). **PASS if the pooled 95% CI is above 0.**
  Per-map differences are reported but are not the test.
- **Secondary (reported regardless).** Pace: all four seats arm vs all four seats control on the same
  100 board seeds per map (`seafarers-pace-pace-{fog,oc}4p-{arm,ctl}`, seeds 2026112540 / 2026112541).
  Measured with `scripts/seafarers_newland_diagnosis.py --no-snapshots`: VP after round 19, the VP sources,
  share of seats settling off home, first off-home round (plus pips and wasted ships).
- **Guards.** New Shores (`seafarers-pace-ns4p`, seed 2026112532) and Four Islands (`seafarers-pace-fi4p`,
  seed 2026112533), random boards, 400 games 2v2 each. Flag any difference worse than −3pp. Both maps pay an
  island bonus, so the arm should play exactly as the control there.
- Nothing is promoted; that is the user's decision.

## Results

All eight evaluation runs are **official** (committed specs, clean `src/` at a59a12d). Every game completed:
none truncated or errored, every box score ok.

### Primary: FAIL

Per-seat win rate, 2 arm seats vs 2 control seats, every rotation, 400 games per map:

| run | arm | control | arm − control | 95% CI (board bootstrap) |
|---|---|---|---|---|
| Fog Islands (`seafarers-pace-fog4p`) | 25.0% | 25.0% | 0.0pp | [−2.5, +2.5] |
| Oceania (`seafarers-pace-oc4p`) | 25.0% | 25.0% | 0.0pp | [−2.0, +1.8] |
| **Pooled, 200 boards** | 25.0% | 25.0% | **0.0pp** | **[−1.6, +1.6]** |

The pooled CI includes 0, so the pre-registered test **fails**. The arm does change play (on 50 of 100 Fog boards
and 41 of 100 Oceania boards the four rotations differ in game length; in the pace runs 55 of 100 Fog games
differ from the control), but the changed games split evenly. The exact 0.0 on both maps is partly structural:
on boards where both bots play identically, every-rotation seating gives each side exactly half the wins.

### Secondary: pace (all-arm vs all-control, same 100 board seeds per map)

Descriptive means per seat-game; the VP@r19 interval is a paired board bootstrap of per-game mean VP (10000 draws).

| metric | Fog control | Fog arm | Oceania control | Oceania arm |
|---|---|---|---|---|
| VP after round 19 | 6.14 | 6.27 | 6.13 | 6.17 |
| … paired difference [95% CI] | | +0.13 [+0.02, +0.24] | | +0.04 [−0.05, +0.13] |
| … settlements / cities | 3.27 / 1.37 | 3.26 / 1.45 | 3.08 / 1.70 | 3.09 / 1.75 |
| … Longest Route / VP cards / Largest Army | 0.49 / 0.61 / 0.41 | 0.50 / 0.63 / 0.42 | 0.48 / 0.56 / 0.32 | 0.47 / 0.55 / 0.31 |
| … island bonus | 0 | 0 | 0 | 0 |
| final VP | 8.26 | 8.29 | 8.15 | 8.24 |
| settled off home (share of seats) | 45.3% | 47.0% | 52.0% | 54.5% |
| off-home settlements per seat | 0.81 | 0.81 | 0.91 | 0.93 |
| first off-home round (quartiles) | 11 / 16 / 22 | 9.75 / 14.5 / 21 | 12 / 18 / 23 | 12 / 18 / 23 |
| pips at round 19: home / off home | 33.1 / 2.5 | 33.7 / 2.4 | 33.1 / 3.1 | 33.4 / 3.3 |
| paid ships per seat (wasted / useful) | 5.75 (2.92 / 2.83) | 5.64 (2.83 / 2.81) | 5.30 (2.43 / 2.88) | 5.40 (2.40 / 3.00) |
| rounds per game (median) | 27.3 | 26.1 | 26.0 | 26.8 |

The arm moves almost nothing: the off-home share rises 2pp, the first off-home settlement comes about one round
earlier on Fog and not at all on Oceania, and VP after round 19 rises by 0.13 (Fog, CI above 0) and 0.04
(Oceania, CI includes 0), mostly through cities, not new land. At weight 1 the route values are unchanged, so the
arm only acts once a new-island site is already on the network; by then `seafarers_explore` usually settles it
anyway.

### Guards

| run | arm | control | arm − control | 95% CI |
|---|---|---|---|---|
| New Shores (`seafarers-pace-ns4p`, random boards) | 25.0% | 25.0% | 0.0pp | [0, 0] |
| Four Islands (`seafarers-pace-fi4p`, random boards) | 25.0% | 25.0% | 0.0pp | [0, 0] |

No regression. Both maps pay an island bonus, so the arm plays exactly as the control (behaviour hashes
`cca9bae10ad6` and `fd07753de631` for both), and every-rotation seating splits the wins exactly.

## Conclusion

A new-land settlement value does not fix pace on the fog maps; the bottleneck is not how much the bot values new
land once it can reach it. Step 1 points elsewhere: new land arrives late (median round 15–18), is poorer than home
land, earns no bonus on these maps, and costs ~4 extra ships, about half of which lead to no settlement; meanwhile
bots reach only ~0.7–0.9 cities by round 19. The more promising levers are city tempo on the home island and ship
efficiency (wasted ships are as common under L0), not more pull toward new land. `seafarers_newland` stays an
option; nothing is promoted.

## Not measured / caveats

- Weights above 3 and below 1 were not tried; the pilot (80 games per weight) is noisy.
- The pace VP@r19 interval treats per-game mean VP as the unit; the other pace figures have no intervals.
- Both fog maps use one shipped layout; the seed changes only the fog contents and dice.
- 3-player and 5–6-player fog maps, C&K combined with fog, and human per-turn comparison were not run.
- "Wasted ships" counts ships not on the shortest own-ship path to a later settlement; ships that only served
  Longest Route or blocked a rival count as wasted.
- The ad hoc position banks barely contain new-island decisions, so the behaviour-hash check for weight 0 is
  backed by the unit tests on real Fog game positions.
