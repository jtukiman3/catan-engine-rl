# Seafarers fog exploration arm (2026-11-24)

**Question.** The new-land diagnosis (`seafarers-newland-diagnosis-2026-11-24.md`) found that on
Fog Islands and Oceania, L0 (room Seafarers Builder, `seafarers_marginal`) has no ship-reachable
new-land target on 95–97% of turn-starts, because all fresh land is under fog and L0 cannot value
fog. This arm adds one behaviour, valuing fog exploration, and measures it. Nothing is promoted.

## The arm: `explore_weight` (`seafarers_explore`)

`ExpansionBuilder(explore_weight=...)`, default `0`. At 0 every code path is L0's, so behaviour hashes
are unchanged (checked: fog-islands4p `6f9986e76c4d`, oceania4p `6cbea546a753`, new-shores4p
`cca9bae10ad6`, identical to the diagnosis note). With a weight above 0 and undiscovered fog on the
board, `_Context` changes in four places:

1. **Fog is water.** The engine treats an undiscovered hex as sea until a ship reveals it. L0's context
   counted `'hidden'` as land for roads and islands and as neither for ships, so ships could not
   path along or through fog. With exploration on, `'hidden'` joins `'sea'`/`'fog'` as water.
2. **Fog odds from public information only** (`fog_odds`). The fog stack of each scenario is printed
   in its rules (`FOG_POOLS`: Fog Islands and Oceania 3–4p use 2 sea, 2 gold, 2 fields, 2 hills,
   2 mountains, 1 pasture, 1 forest and 10 number tokens). Hexes already discovered are public
   (`fog: False` in the layout), so the remaining stack is the printed stack minus them.
   `p_land` = remaining productive land (not sea or desert) / remaining tiles, and `fog_pips` = mean
   pips of the remaining tokens. The hidden placement (`fog_truth`) is never read.
3. **Fog vertices are route targets** (`fog_value`, inside `route_value`'s search). An open vertex on
   `k` undiscovered hexes, reached by a ship step, is worth
   `explore_weight × fog_value(x) / (d + 1)`, the same distance discount and 5-edge cap as a visible
   site. `fog_value` is on `site_value`'s scale: `base + (production + k·p_land·fog_pips)/10`, where
   base is `1 + island` when the vertex already has visible production and
   `(1 − (1 − p_land)^k)·(1 + island)` otherwise (island = `w['island']/3` unless the vertex is on an
   island with an own building). Under `route_policy='marginal'` the result is still compared with
   `reach` (the best waiting site), as for visible targets. Only ship arrivals count, because only
   ships reveal fog in the engine (`_discover_from_ship`; roads never do).
4. **Discovery cards.** A ship (paid, free or setup) adds
   `explore_weight × 0.5 × p_land × (undiscovered hexes its endpoints touch)` to its score. The engine
   gives one card per productive land hex revealed (a gold hex gives a free choice). 0.5 is one card
   in score units, since a paid ship (2 cards) is charged 1. This is added after the marginal
   comparison, because the cards are immediate, not a site.

Left out to keep it simple: port value at fog sites, the gold multiplier on fog pips, bank stock for
the discovery card, moving ships (still −1), and maritime trades toward ships (unchanged).

## Pilot (weight choice; not the result)

Fog Islands, 4 players, 2 arm seats vs 2 L0 seats, every rotation, 20 boards × 4 = 80 games per weight,
seed 2026112410 (`seafarers-explore-pilot-{w05,w1,w2}`). All 240 games completed with ok box scores. The runs are
**exploratory**: the report header says the spec file was not committed when the runs started. Rule
fixed beforehand: pick the highest arm − L0 per-seat win rate, with ties going to the smaller weight.

| explore_weight | arm win rate | L0 win rate | difference | 95% CI (board bootstrap, 20 boards) |
|---|---|---|---|---|
| 0.5 | 27.5% | 22.5% | +5.0pp | [−3.8, +12.5] |
| 1 | 25.6% | 24.4% | +1.3pp | [−7.5, +10.0] |
| 2 | 28.1% | 21.9% | +6.3pp | [−5.0, +17.5] |

**Default: `EXPLORE_WEIGHT = 2`.** With 80 games per arm the three weights are not distinguishable
(all CIs overlap and include 0). The pilot only picks a weight. It is not evidence for the arm. Weight 2
is also the scale at which a fog vertex next to the network beats a typical waiting home site under
the marginal policy: a fog route value is about 1.25 per unit weight, and `reach` is about 1.4–1.5 in the
unit-test game.

## Pre-registered evaluation (written before the runs)

All official runs (`python -m catan_engine.experiments run`, committed specs, clean `src/`), fresh seeds
not used in the pilot, arm = `seafarers_explore` at the pilot-chosen default, control = L0.

- **Primary.** Per-seat win-rate difference, arm − L0, 2 arm seats vs 2 L0 seats with every rotation,
  400 games each on Fog Islands (`seafarers-explore-fog4p`, seed 2026112430) and Oceania
  (`seafarers-explore-oc4p`, seed 2026112431), 4 players. Pooled over both maps with
  `scripts/seafarers_explore_pooled.py` (board-clustered bootstrap, 10000 draws, seed 20261006).
  **PASS if the pooled 95% CI is above 0.** Per-map differences are reported but are not the test.
- **Secondary (all reported regardless).**
  - Pace: all four seats arm (`seafarers-explore-pace-{fog,oc}4p`) on the same 100 board seeds as the
    diagnosis's all-L0 runs (`seafarers-newland-{fog,oc}4p`, which are the paired L0 side; L0 is
    unchanged, as the identical hash shows). Measured with `scripts/seafarers_newland_diagnosis.py`:
    VP after round 19, share of seats settling off home, fog hexes revealed per seat, discovery cards
    per seat (land hexes revealed by ships), rounds per game.
  - New Shores guard: `seafarers-explore-ns4p`, 400 games 2v2, random boards, seed 2026112432. Report
    the difference and call out a regression worse than −3pp. New Shores has no fog, so the arm should
    play exactly as L0 there; any difference is seat and dice noise.
- Nothing is promoted to room defaults; that is the user's decision.

RESULTS_PLACEHOLDER
