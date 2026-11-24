# Seafarers new-land diagnosis (2026-11-24)

**Question.** Why do room Seafarers bots (L0 = expansion Builder with `route_policy='marginal'`,
the same as `builder_models.playable_builder` for Seafarers-only rooms) almost never settle
off their home island on Fog Islands and Oceania, when they do on New Shores? This is a
diagnosis only. No bot behaviour was changed.

**Basis.** Branch `seafarers-newland` = `seafarers-maps` with `main` merged in (merge ef3796d;
`expansion_builder` keeps both `gold_multiplier` and `port_routes`). L0's behaviour hash is
the same before and after the merge on all three maps: Fog `6f9986e76c4d`, Oceania
`6cbea546a753`, New Shores `cca9bae10ad6` (ad hoc banks, 100 positions each). `port_routes`
therefore does not change Seafarers L0, because the Seafarers checkpoint has no `port` weight,
and these runs are comparable with the 2026-10-18 baselines.

## Method

- Fresh runs: `experiments/specs/seafarers-newland-{fog,oc,ns}4p.json`.
  - 4 players, all four seats L0, 100 games per map.
  - Fog Islands and Oceania use the shipped layout; the seed shuffles the fog contents.
  - New Shores uses random boards, as the room does.
  - All 300 games completed. None truncated or errored, and every box score verified.
- Replay analysis: `scripts/seafarers_newland_diagnosis.py`.
  - At the start of each seat's turn (about 11k turn-starts per map), it rebuilds L0's own
    `_Context` from that seat's view and measures:
    - open home-island sites, and those reachable within L0's 5-edge route horizon;
    - visible open sites off the home island, whether ship-reachable (within 5 edges or at
      any distance), and whether they lie on a rival's start island or on fresh land;
    - L0's `reach`, its best `route_value` for a legal ship, and the score it would give that ship;
    - land still hidden under fog within 3 or 5 ship edges (from the fog truth the bot cannot see);
    - hand size and the lumber+wool share of production.
  - From the decisions it records:
    - every ship: paid, free or setup; whether it touched fog; what it revealed;
    - the first settlement off home;
    - purchases before and after the home island has no reachable open site;
    - maritime trades by resource, and discards;
    - at every action decision with a legal paid ship, the action chosen instead.
  - Output per run: `work/experiments/seafarers-newland-*/diagnosis.json` and `diagnosis-seats.jsonl.gz`.

## Per-map table (per seat-game unless noted; NS = New Shores)

| metric | NS | Fog | Oceania |
|---|---|---|---|
| VP after round 19 / final VP | 6.92 / 9.56 | 5.92 / 8.12 | 5.89 / 7.92 |
| rounds per game (median) | 26.3 | 28.3 | 26.9 |
| settled off home (share of seats) | **43.2%** | **3.3%** | **1.5%** |
| winners that settled off home | 78% | 7% | 2% |
| paid ships per seat | 3.72 | 4.00 | 3.89 |
| never paid for a ship | 23% | 12.5% | 18% |
| visible open sites off home (mean per turn-start) | 38.7 | 9.5 | 9.3 |
| … of which on a rival's start island | 0 | 8.8 | 8.6 |
| … ship-reachable within 5 edges | 4.52 | 0.17 | 0.16 |
| turn-starts with no ship-reachable new-land target | 57.6% | **95.5%** | **96.7%** |
| … same, in the seat's first 10 turns (mean count) | 2.25 | 0.001 | 0.000 |
| nearest visible off-home site, ship edges (mean) | 2.8 | 12.4 | 15.6 |
| seats that ever had a ship-reachable target | 72.5% | 22.3% | 13.8% |
| hidden land within 5 ship edges (mean hexes) | – | 3.97 | 2.94 |
| turn-starts with no visible target but hidden land within 5 | – | **59.5%** | **49.3%** |
| paid ships touching a fog hex | – | 8.9% | 6.1% |
| fog hexes revealed per seat | – | 0.37 | 0.24 |
| seats that revealed any fog | – | 15.5% | 11.0% |
| settled off home, among seats that revealed land | – | 19.6% | 16.2% |
| settled off home, among seats that had a ship-reachable target | 59% | 14.6% | 10.9% |
| L0 score of its best legal ship (decisions with a legal ship) | 1.83 | 0.50 | 0.68 |
| L0 score of the action it chose there | 4.26 | 2.85 | 2.91 |
| turn-starts with no reachable open home site | 0.7% | 1.1% | 1.0% |
| reachable open home sites (mean per turn-start) | 12.2 | 11.6 | 10.5 |
| lumber+wool share of own production pips | 0.44 | 0.52 | 0.47 |
| lumber+wool given in maritime trades | 15.4 | 17.9 | 13.7 |
| discards | 9.6 | 7.3 | 8.2 |
| winners' VP: cities / settlements / Longest Road / VP cards / islands | 6.5 / 3.1 / 0.9 / 1.3 / 1.8 | 6.0 / 2.8 / 1.2 / 1.3 / 0 | 5.7 / 3.1 / 1.1 / 1.3 / 0 |

## Which causes the data supports

1. **No visible target: the main cause.**
   - On both fog maps, all fresh land starts under fog. The only visible off-home sites are on
     a rival's start island, 12–16 ship edges away, which is beyond L0's 5-edge search
     (`route_value`, `nd > 5`).
   - In the first 10 turns, a seat sees essentially no ship-reachable new-land site
     (0.001 / 0.000, against 2.25 on NS). Over the whole game, 95–97% of turn-starts have none.
   - L0 cannot value exploration:
     - Hidden vertices have no production, so they are never sites.
     - `route_kinds` (line ~195) counts only `'sea'`/`'fog'` as water. An edge between two
       `'hidden'` hexes therefore has no route kind, and the search cannot cross fog.
       Only `ship_edges` treats hidden hexes as water.
     - A ship into fog scores `w_route * -0.5 - 1` ≈ −2.7.
   - Meanwhile real land is close. On 59% (Fog) and 49% (Oceania) of turn-starts there is
     hidden land within 5 ship edges and no visible target.
   - Only 6–9% of paid ships touch fog, and those touches are incidental.
   - Revealing land helps. Seats that revealed land settle off home 16–20% of the time,
     against 1.5–3.3% overall.
2. **Targets valued too low: supported, second.**
   - When a ship-reachable new-land target exists, fog-map seats settle off home 11–15% of
     the time, against 59% on NS.
   - L0's best legal ship scores 0.50 / 0.68 (NS 1.83), and it picks actions scoring about 2.9.
   - The settlement score adds `w['island'] * bonus_points`, which is about +6.2 on NS and 0 on
     the fog maps. A new-land settlement is therefore worth no more than a home one, while
     still costing ships.
   - Caveat: on the fog maps the reachable targets are mostly a rival's start island, which is
     contested. Target quality and missing bonus are mixed here and were not separated.
3. **Ships built but stall: not supported as a main cause.**
   - Fog seats pay for as many ships as NS seats (4.0 vs 3.7), but not toward new land.
   - Inferred, not traced per ship: the best legal ship's `route_value` is positive on about
     75% of fog turn-starts, while almost no ship-reachable new-land site exists. So the value
     must come from home-island coastal sites (and Longest Road).
   - Only 3–5% of shipping seats reach 15+ ships, so piece limits are not the block.
   - Pirate lane-blocking was not measured. Ship moves are still 0, because `move_ship`
     always scores −1.
4. **Home island never saturates: supported, as the reason nothing forces the issue.**
   - About 11 open home sites remain reachable at a typical turn-start.
   - Only 1% of turn-starts, and 5–6% of seats ever, have no reachable home site.
   - Winners almost never leave home (7% / 2%). They win on cities, settlements and cards,
     but slowly: VP after round 19 is 5.9, against 6.9 on NS.
5. **Resource mix: ruled out.**
   - Fog seats have more lumber+wool (0.52 / 0.47 of production pips, against 0.44 on NS).
   - They trade away more of it (17.9 / 13.7 cards, against 15.4).
   - Ship materials are not scarce.

## Recommended bot changes (ranked)

1. **Exploration value for ships (`_Context.route_value` / `score`).**
   - Change: treat `'hidden'` as water in `route_kinds`, as `ship_edges` already does. Give an
     undiscovered fog hex an expected-site value as a ship target:
     `w['explore'] * P(land) * (1 + mean_pips/10 + w['island']/3) / (d+1)`, with
     P(land) = undiscovered land / undiscovered fog (10/12 at the start), plus the discovery
     card (about 0.8 cards).
   - Expected mechanism: ships head into the 3–4 hidden land hexes that are within 5 edges
     and reveal them. That turns the 60% of no-target turns into real targets; seats that
     revealed land settle off home at 16–20%.
   - Measure:
     - L0+explore vs L0, 2+2 with all rotations, 400 games on each of Fog and Oceania:
       win-rate excess.
     - Pace: VP after round 19, share of seats settling off home, fog revealed per seat.
     - NS as a no-regression check.
2. **New-land settlement value independent of `bonus_points` (`score`, `build_settlement`).**
   - Change: add `w['new_land']` (for example `w['island']/3`, the same as `site_value` already
     uses) for a settlement off the home islands, so that score and route value agree when
     bonus = 0. Optionally exempt new-island targets from the marginal suppression (`reach`)
     when the waiting site is on home.
   - Expected mechanism: converts the existing ship-reachable targets (11–15% conversion now,
     59% on NS) and supports change 1.
   - Measure: the same protocol, and conversion given a target, from this script.
3. **Longer ship horizon toward visible off-home sites (`route_value` `nd > 5`).**
   - Change: allow up to about 10 edges with the same `1/(d+1)` discount, for SHIP only.
   - Expected mechanism: makes the rival start island (12–16 edges away) a target at all.
   - Lower confidence: those sites are contested and the payoff is low with bonus = 0. Test
     only after changes 1 and 2.
   - Measure: as above.

## Not measured

- Pirate blocking of ship lanes.
- Counterfactual values (what L0 would do if the fog were visible).
- Splitting ship-reachable targets on the fog maps into rival-start-island vs fresh land.
- Ship-move opportunities.
- Through the Desert and Four Islands.
- Board variety on the fog maps: each uses one fixed layout, and the seed shuffles only the fog contents.
- Human per-turn behaviour, for comparison.
