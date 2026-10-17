# Seafarers map robustness, milestone 1 (2026-10-18)

Question: does the room's Seafarers bot (`seafarers_marginal`) hold up beyond
New Shores, and how do pace, ships, fog and gold differ by map? This is rung
L0 of the per-map ladder (L0 current Builder → L1 shared tuned weights → L2
per-map weights → L3 per-map terms → L4 search).

Setup: 4 players, 2× `seafarers_marginal` + 2× `seafarers_greedy`, all 4
rotations, 100 seeds → 400 games per map. Specs are
`experiments/specs/seafarers-maps-{ns,fi,td,fog,oc}4p.json`. New Shores and
Four Islands use random boards. Through the Desert, Fog Islands and Oceania
use the shipped layout; on the two fog maps the game seed shuffles the fog.

All five runs are **official** (src/ clean, specs committed). For each map,
all 400 games completed (0 truncated, 0 errored), `verify` passed 400/400,
and the box scores were ok.

## Primary: win rate (marginal − greedy)

`win_rate_excess` is the gap from the 25% seat baseline; the arm gap is twice
that. The CI is a board bootstrap.

| map | marginal | greedy | excess (95%) |
|---|---|---|---|
| New Shores (random) | 33.6% | 16.4% | +8.6 [+6.8, +10.5] |
| Four Islands (random) | 35.6% | 14.4% | +10.6 [+8.8, +12.5] |
| Through the Desert | 31.6% | 18.4% | +6.6 [+4.5, +8.8] |
| Fog Islands | 32.0% | 18.0% | +7.0 [+4.9, +9.0] |
| Oceania | 31.1% | 18.9% | +6.1 [+4.2, +8.0] |

The marginal route policy is robust: it wins on every map, including the two
maps with no island bonus. The gain is smallest on Oceania and Through the
Desert.

## Pace and mechanics (marginal / greedy, per seat-game)

| metric | NS | FI | TD | Fog | Oceania |
|---|---|---|---|---|---|
| game length, median rounds | 28.8 | 29.0 | 27.0 | 31.4 | 30.8 |
| VP after round 19 | 6.64 / 5.55 | 6.51 / 5.27 | 7.38 / 6.04 | 5.63 / 5.03 | 5.73 / 4.96 |
| paid ships | 4.5 / 4.8 | 4.5 / 6.0 | 4.8 / 5.4 | 5.0 / 6.3 | 5.1 / 6.2 |
| ship moves | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| never built a ship | 20% / 35% | 12% / 19% | 19% / 28% | 12% / 24% | 12% / 21% |
| never settled a new island | 52% / 68% | 52% / 70% | 28% / 44% | **92% / 92%** | **95% / 95%** |
| first new-island turn (median) | 79 / 86 | 67 / 79 | 65 / 74 | 115 / 123 | 126 / 127 |
| paid routes per settlement | 3.1 / 6.1 | 2.9 / 8.0 | 3.3 / 6.5 | 3.2 / 7.0 | 3.2 / 6.4 |
| fog hexes revealed | – | – | – | 0.80 / 1.00 | 0.50 / 0.57 |
| cards from discovery | – | – | – | 0.54 / 0.67 | 0.33 / 0.35 |
| gold cards received (production + discovery) | 0.98 / 0.48 | 0 / 0 | 0.87 / 0.68 | 0.16 / 0.35 | 0.11 / 0.14 |
| discards | 11.8 / 7.6 | 11.2 / 6.9 | 9.6 / 6.2 | 8.0 / 5.5 | 10.5 / 6.0 |

Findings:
- **Fog Islands and Oceania are a different game for the bots.** Both
  policies build about 5 ships, yet more than 90% of seats never settle off
  their home island, and VP after round 19 is the lowest of the five maps. The
  Builder's island term is multiplied by `bonus_points`, which is 0 on these
  maps. Nothing else in its value function rewards reaching new land or
  exploring fog, so the ships go to Longest Route and coastline, not to new
  production.
- **Exploration is nearly absent.** There are 0.5–1.0 fog reveals per
  seat-game, and each reveal pays about 0.8 cards.
- **The bots never move ships**, on any map, under either policy.
- **Gold is almost irrelevant to current bot play.** Seats receive under 1
  gold card per game, and gold is at most 1% of production. No legal setup
  vertex touches gold on any of the five maps. Four Islands has no gold, and
  on Fog Islands and Oceania gold exists only inside the fog. The
  observational "gold pip ≈ k normal pips" model is therefore not estimable on
  any map. Gold value has to be measured as a mid-game decision instead:
  sweep the Builder's gold multiplier (today 1.4×,
  `expansion_builder.py:128`), or force settlement choices.
- **Marginal discards more (+3 to +5 a game).** This matches the 2026-10-17
  routes study. It holds cards instead of spending them on routes.

## Next

L1 (shared lightly tuned weights, including the gold multiplier) will show how
much re-weighting alone can recover. On Fog Islands and Oceania the likely
limit is a missing term (new-land and exploration value without the island
bonus), which is L3. Ship moves are a separate capability gap.

Scripts: `scripts/seafarers_pace.py`, `scripts/seafarers_gold_value.py`. Raw
outputs: `work/seafarers-maps-20261018/results/`.
