# Seafarers rollout search arm (2026-11-30)

Branch `overnight-seafarers-search` (from main 6a9ac97). Nothing is promoted.

**Question.** The engine got ~9x faster for Seafarers on 2026-11-25 (`engine-speed-2026-11-25.md`). Is search
over the room Builder now affordable in a web room (< 1-2 s per decision), and does it beat the room Builder
(`seafarers_explore`) on New Shores (primary) and Fog Islands (secondary)?

## What existed

`expansion_mcts.SearchPolicy` (the room "MCTS") is a same-turn planner over SAFE construction and bank trades
from public data only: no dice, no opponent replies, a fixed cutoff evaluator. It covers Base and New Shores and
raises `UnsupportedPosition` on fog, so it cannot play Fog Islands or Oceania. It never simulates past the end
of its own turn, so it cannot see what an action leads to.

## The arm: `seafarers_search` (`src/catan_engine/seafarers_search.py`)

`SearchBuilder` is the room Builder (`builder-seafarers.json`, `route_policy='marginal'`,
`explore_weight=2`) plus a rollout search (a one-step policy-improvement over the Builder):

1. **When.** Only in its own action phase (after the roll), at the first decision of each turn where the
   Builder would do something other than end the turn or build a settlement or city (`once_per_turn=True`,
   `search_end_turn=False`, `search_vp_builds=False`): in practice a maritime trade, a road/ship or a
   development card. Setup, robber/pirate, discards, gold, the roll phase and the rest of the turn are the
   Builder's. Positions that are an immediate win play the win.
2. **Candidates.** The Builder's own choice plus its next-best scored actions, 4 in all (ship moves and card
   plays excluded), plus `end_turn` if it is not among them.
3. **Determinization, public information only** (`determinize(obs, rng)`): a native game is rebuilt from the
   acting seat's observation and nothing else. Hidden state is sampled:
   - opponents' hands: the per-resource total all opponents hold is exact (supply - bank - own hand), dealt at
     random in their public hand counts;
   - development cards: the deck minus this seat's cards minus publicly played knights, dealt to opponents by
     their public card counts and to the deck by its public count (played progress cards are not tracked in the
     view, so the pool is slightly too wide);
   - undiscovered fog: terrains and numbers drawn from the printed fog stack (`expansion_builder.FOG_POOLS`)
     minus the discovered tiles; discovered tiles are replayed onto the board;
   - dice: a fresh stream per determinization.
   The rebuilt game's view of the acting seat is checked against the real observation (phase, board, bank,
   buildings, routes, every public player field, own hand and cards, legal actions except ship moves, whose
   legality depends on which ships were built this turn, which the view does not carry); a mismatch raises
   `Unsupported` and the Builder's choice is played.
4. **Rollouts.** For each of 4 determinizations, every candidate is applied to a copy of the same native game
   (same native RNG state and rollout-policy seed: common random numbers; the dice stay aligned only until
   candidates consume chance differently, e.g. a steal), then the room Builder plays every seat for
   2 full rounds (8 turns at 4 players) or to the end of the game.
5. **Leaf value** (VP units): own VP (VP cards included) + 0.03 per pip of own production (cities twice)
   + 0.05 per card in hand (at most 7); a finished game is its final own VP +5 (won) or -5 (lost). Rival VP is left out: in a
   first diagnostic with own VP - best rival VP, rivals' 2-round VP swings dominated and the search overturned
   71% of the Builder's choices, including settlements for `end_turn`.
6. **Decision.** The candidate with the best mean value replaces the Builder's choice only if it beats it by
   more than 0.3 VP per determinization; otherwise the Builder's choice stands.

Off switch: `SearchBuilder(seed, top_k=1)` never searches and plays exactly as the room Builder (trace test).
The room bots are unchanged; `seafarers_search` is an experiment factory only.

### No information leak

`tests/test_seafarers_search.py`:
- `test_no_hidden_information_leak`: at 6 Fog Islands positions (turn >= 24), a copy of the real game with every
  hidden item re-drawn (undiscovered fog permuted, opponents' hands re-dealt with the same counts and totals,
  opponents' development cards and the deck reshuffled together, new dice stream) gives an identical
  observation, an identical search decision and statistics, and byte-identical determinized native states.
- `test_fog_is_drawn_from_the_public_stack`: the undiscovered fog in 10 determinizations is exactly the printed
  stack minus discoveries, and differs from the hidden truth.
- `test_opponent_hands_keep_public_totals`, `test_determinize_reproduces_the_public_view` (every own
  action-phase position of a New Shores and a Fog Islands game rebuilds with a matching public view).

## Pilots (exploratory, not evidence)

- v1 (search every action decision, value own - best rival VP, margin 0): 23 New Shores games, search 6/18
  wins in the first 18; the diagnostic above showed noise-driven overturns, and a bug (the horizon started
  after an `end_turn` candidate had already advanced the turn) was fixed. Stopped.
- v2 (own-VP value, margin 0.3, every decision): ~1.2 s per searched decision under load, too slow for the
  budget. Stopped after 6 games.
- v3 (once per turn, no search when the Builder ends the turn): stopped at 9 New Shores games (search 2/9
  game wins) and 5 Fog Islands games (3/5), 30-50 s per game. A diagnostic of which choices it overturned
  (2 Builder games, 27 searched decisions, 5 overturned) included a settlement for a development card: within
  a 2-round horizon "settle now" and "the Builder settles next turn" score alike, so that overturn is noise.
  The official arm therefore never searches when the Builder would build a settlement or city.
- Across the pilots search seats won 10 of 33 New Shores games (fair share 16.5). Too few games to conclude,
  but a warning that the arm may be worse.

**All pilots above ran with a terminal-value bug** found by the Codex review before the official run: a
rollout that ended in a win was valued at +5 instead of final VP + 5, i.e. below an unfinished rollout at 8 VP,
so late in the game the search steered away from winning lines. Fixed (and tested) before the official runs;
the pilot win counts say nothing about the fixed arm. A first official New Shores launch (14 games) was
aborted and discarded for the same reason.

## Pre-registered official runs and rule

Specs (committed before running): `experiments/specs/seafarers-search-ns4p.json` (New Shores, random boards,
100 boards x 4 rotations = 400 games, PRIMARY) and `experiments/specs/seafarers-search-fog4p.json` (Fog
Islands, printed layout, 25 x 4 = 100 games, SECONDARY/GUARD; cut from 200 before it started because New Shores ran at ~1.6 games/min under machine load). 4 players, 2 `seafarers_search` seats vs 2
`seafarers_explore` seats, every rotation, domestic trade on, paired turns.

- **Primary:** arm-minus-control per-seat win rate on New Shores, with the experiment report's board-clustered
  bootstrap 95% CI. **PASS** if the CI lower bound is above 0 **and** the guard holds.
- **Guard:** Fog Islands arm-minus-control per-seat win rate: fails if the point estimate is below -5 pp or
  the CI upper bound is below 0.
- **Timing (reported, not part of the rule):** median and p95 wall seconds per searched decision, from
  `scripts/seafarers_search_timing.py` on 1 core, plus per-seat decision timing from the runs. Target for a
  web room: < 1-2 s.
- Sample size is set by the budget (~5 h at 2 workers on a shared machine), not by power: 400 games give a
  CI half-width of about 4-5 pp, so only an effect of roughly +5 pp or more can pass.

## Result

RESULTS

## Verdict

VERDICT
