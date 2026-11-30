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

Both runs are **official** (clean `src/`, committed specs): `work/ss/runs/official-ns4p` (git e24731a, spec identity
`daf1b568d6c31a2d`) and `work/ss/runs/official-fog4p` (git 28dcf49, same `src/`; spec identity `73cbd56dcab1b079`), copied to `work/overnight-seafarers-search/runs/` in the main checkout (timing JSON too). `experiments verify`: 400/400 and 100/100 ok.
Integrity: 400/400 and 100/100 completed, 0 truncated or errored, every box score `ok`.
Arm `seafarers_search@c0eca1f410d8`, control `seafarers_explore@d9e99bf21328` (behaviour `cca9bae10ad6` on New
Shores and `a0a9c08c1d28` on Fog Islands, identical to the room Builder's recorded hashes).

| Map | games | search seat win rate | room Builder seat win rate | search - Builder (board bootstrap 95%) |
|---|---|---|---|---|
| New Shores (PRIMARY, 100 random boards) | 400 | 30.4% (243/800) | 19.6% (157/800) | **+10.8 pp [+7.0, +14.8]** |
| Fog Islands (GUARD, printed layout) | 100 | 27.5% (55/200) | 22.5% (45/200) | +5.0 pp [-3.0, +13.0] |

Fair share is 25%. Fog Islands is a single fixed layout (fog varies by seed) and only 25 seeds, so its CI is wide.

How it plays differently (New Shores box score, per seat-game, search vs Builder): more cities (1.8 vs 1.4),
fewer development cards (4.0 vs 4.8), slightly more settlements (3.2 vs 2.9) and island bonus (0.58 vs 0.48),
higher expected income (1.23 vs 1.15 cards per roll at round 20), VP after round 20 7.55 vs 7.09, more bank
trades followed by a build in the same turn (68% vs 62%). Games last as long as before (104 turns). Fog Islands
shows the same direction, smaller (cities 1.5 vs 1.3, dev cards 4.1 vs 5.1).

**Time per decision.** `scripts/seafarers_search_timing.py` (4 games per map, 2 search seats vs 2 room
Builders, one process each, run while other agents kept the 8-core machine at load ~8):

| Map | searched decisions | share of the search seat's decisions | median | p95 | max | overturned the Builder |
|---|---|---|---|---|---|---|
| New Shores | 110 | 15% | 0.74 s | 1.35 s | 1.85 s | 31% |
| Fog Islands | 128 | 15% | 0.80 s | 1.77 s | 2.32 s | 34% |

Each searched decision runs ~16-18 rollouts of ~33 Builder decisions each. All other decisions take the
Builder's ~1 ms. In the official runs (2 workers, machine load 8-14) the per-decision mean over all of a search
seat's decisions was 258 ms (New Shores) and 149 ms (Fog Islands), p95 in the median game 1.67 s / 0.99 s,
and the single slowest decision 11.3 s (New Shores, at peak load). No position fell outside the determinizer's
scope (`unsupported` = 0).

## Verdict

**PASS.** New Shores: the CI lower bound (+7.0 pp) is above 0; Fog Islands guard holds (point +5.0 pp, CI
upper bound +13.0 pp). The rollout search beats the room Builder by about 11 pp of per-seat win rate on New
Shores, on par with the largest recorded Seafarers gain (marginal routes +10.6 pp vs the greedy Builder;
fog exploration +7.0 pp pooled).

Caveats:
- Measured only against the room Builder, which is also the rollout policy and the model of every opponent
  in the rollouts, so the search's opponent model is exact here. Against humans (who trade and play
  differently) the gain may be smaller.
- Fog Islands: 100 games on one layout; the direction agrees but it is not significant on its own.
- Oceania, Four Islands and the other maps were not run (`determinize` supports Four Islands and Oceania,
  untested in games); 3 players untested; Seafarers + C&K is out of scope (`Unsupported`, Builder plays).
- Decision time: median ~0.75 s and p95 ~1.4-1.8 s per searched decision on a loaded machine, within the
  1-2 s web-room target, but tails reach several seconds under heavy load. It needs the native backend
  (`python scripts/build_native.py`).

Recommendation: offer it as an opt-in room bot (a "strong"/"search" Seafarers bot kind) rather than replacing
the room default yet; promote to the Seafarers room default after (1) an Oceania and Four Islands check and
(2) a decision on the latency tail (e.g. a 3-determinization setting or a time cap with a deterministic
fallback). Not promoted, not merged.

## What to try next

1. Room integration as an opt-in bot kind (`playable_bot`), with a per-decision rollout cap for latency.
2. Oceania + Four Islands + 3-player guard runs (same specs, other maps).
3. Cheaper/better rollouts: the native view (layout + log JSON per step) is over half of rollout time; a compact
   rollout view in the native module would roughly double the budget. Then try 3 rounds of horizon or more
   determinizations.
4. Value tuning: production and hand weights were set by hand (0.03/pip, 0.05/card); a sweep may add more.
5. Search more decision types (VP builds were excluded as noise at a 2-round horizon; the robber/pirate and
   ship moves are never searched).

## Confirmation runs with a 2.0 s decision cap (pre-registered before running)

**Cap.** `SearchBuilder(time_budget_s=...)` (default None = the measured arm above, unchanged) caps one searched
decision's wall time, counted from the start of the search. Determinizations are evaluated one at a time, every
candidate on the same one; the clock is checked before each determinization, each rollout and each rollout step.
When the budget runs out the unfinished determinization is dropped and the decision uses only the completed ones
(same rule, margin 0.3 VP per completed determinization); with none completed the Builder's choice is played.
Overshoot is at most one Builder decision (~1 ms) plus one determinization rebuild. Capped play depends on
machine speed, so it is not reproducible from seeds alone (`experiments verify` replays the recorded actions,
so it still checks box scores). Factory: `catan_engine.seafarers_search:seafarers_search_capped`
(= `seafarers_search` with `time_budget_s=2.0`). Tests: a budget that never runs out decides exactly as no budget;
budget 0 plays the Builder; a fake clock that stops inside the 2nd determinization gives the 1-determinization
decision.

**Pilot (timing only, not evidence):** `scripts/seafarers_search_timing.py`, 2 games per map, cap 2.0 s,
3 processes at machine load ~5: searched-decision median / p95 / max = Oceania 0.68 / 1.46 / 1.48 s,
Four Islands 0.52 / 0.98 / 1.27 s, New Shores 3p 0.42 / 0.83 / 0.84 s; no timeouts; 22 / 15 / 8 s per game.

**Runs** (specs committed with this section; 1 worker each, 3 in parallel, fresh seeds):

| spec | map | players | lineup | boards | games |
|---|---|---|---|---|---|
| `seafarers-search-cap-oc4p` | Oceania (printed layout; no random-board mode, fog shuffles by seed) | 4 | 2 capped search vs 2 room Builder, every rotation | 100 | 400 |
| `seafarers-search-cap-fi4p` | Four Islands, random boards | 4 | same | 120 | 480 |
| `seafarers-search-cap-ns3p` | New Shores, random boards | 3 | 1 capped search vs 2 room Builder, every rotation | 200 | 600 |

**Rule.**
- **Primary (PASS/FAIL):** arm-minus-control per-seat win rate pooled over Oceania 4p and Four Islands 4p
  (`scripts/seafarers_explore_pooled.py`, board-clustered bootstrap, clusters = (run, board), 10000 draws,
  seed 20261006). PASS if the 95% CI lower bound is above 0.
- **Guard:** New Shores 3p arm-minus-control per-seat win rate (experiment report's board-clustered 95% CI);
  holds if the CI lower bound is above -3 pp. Overall PASS needs both.
- Per-map 4p results are reported but are not the test.
- **Time stop (fixed in advance, independent of results):** everything must be committed by 08:30. Any run not
  finished at 08:05 is stopped, and only boards whose every rotation completed are analysed; the doc then states
  the actual sample.
- **Timing (reported):** searched-decision p50 / p95 / max and timeout counts with the cap on, from the runs'
  decision timing and a `seafarers_search_timing.py` check.

### Confirmation result (2.0 s cap)

All three runs finished in full before the time stop (no board dropped): `work/ss/runs/cap-{oc4p,fi4p,ns3p}`
(git a0f17c4, clean `src/`, committed specs, status **official**; spec identities `47ede1d99e2c5746`,
`80f0e42d7a7be74d`, `8adca99e50c2773e`), copied to `work/overnight-seafarers-search/runs/` in the main checkout.
Integrity: 400/400, 480/480, 600/600 completed, 0 truncated or errored, every box score `ok`; `experiments verify` ok for all 1,480 games.
Arm `seafarers_search_capped@af9f530cb0c1`, control `seafarers_explore@d9e99bf21328`.

| Map | games | search seat win rate | room Builder seat win rate | search - Builder (board bootstrap 95%) |
|---|---|---|---|---|
| **Pooled 4p (PRIMARY, 220 boards)** | 880 | 28.2% (497/1760) | 21.8% (383/1760) | **+6.5 pp [+4.1, +8.9]** |
| Oceania 4p (printed layout, 100 seeds) | 400 | 28.6% | 21.4% | +7.2 pp [+4.0, +10.5] |
| Four Islands 4p (120 random boards) | 480 | 27.9% | 22.1% | +5.8 pp [+2.3, +9.2] |
| New Shores 3p (GUARD, 200 random boards; 1 search seat) | 600 | 40.2% (241/600) | 29.9% (359/1200) | +10.2 pp [+6.2, +14.5] |

Fair share 25% at 4p, 33.3% at 3p. Pooled CI from `scripts/seafarers_explore_pooled.py`; per-map CIs from
the experiment reports (Oceania is one layout, so its "boards" are fog/dice seeds).

**Verdict: PASS.** Pooled 4p lower bound +4.1 pp > 0; New Shores 3p lower bound +6.2 pp > -3 pp. Each map is
positive on its own. With the first runs, the search seat beats the room Builder on all four maps tested
(New Shores 4p and 3p, Four Islands, Oceania; Fog Islands +5.0 pp, not significant).

**Decision time with the 2.0 s cap.**

`scripts/seafarers_search_timing.py`, searched decisions only, cap 2.0 s, while the 4p runs used 2 cores (load ~3):

| Map | games | searched decisions | median | p95 | max | overturned the Builder | timeouts |
|---|---|---|---|---|---|---|---|
| Oceania 4p | 4 | 106 | 0.61 s | 1.46 s | 1.71 s | 21% | 0 |
| Four Islands 4p | 4 | 114 | 0.57 s | 1.18 s | 1.43 s | 22% | 0 |
| New Shores 3p | 6 | 94 | 0.39 s | 0.85 s | 1.29 s | 26% | 0 |

From the official runs (load 3-8; all of the search seat's decisions; p95 is that of the median game):

| Map | decisions | mean | p95 | max over the run | seat-games with a decision > 2.0 s |
|---|---|---|---|---|---|
| Oceania 4p | 75,766 | 99 ms | 0.68 s | 2.08 s | 57 / 800 |
| Four Islands 4p | 94,068 | 77 ms | 0.55 s | 2.09 s | 9 / 960 |
| New Shores 3p | 78,496 | 65 ms | 0.46 s | 2.01 s | 3 / 600 |

The cap holds: the slowest decision across 2,360 search seat-games is 2.09 s (overshoot under 0.1 s, against an
11.3 s max uncapped). The cap fired in at least 69 seat-games (a decision above 2.0 s means it ran out); the
runs do not record per-decision timeouts, so this is a lower bound, and the result above already includes any
decisions the cap cut short. Oceania, the slowest map, hits it most.

Caveats: as above, the opponents are the rollout policy itself; Oceania is one printed layout; the cap makes
play depend on machine speed (a slower machine cuts more decisions to 1-3 determinizations).

Recommendation: `seafarers_search_capped` is ready to offer as an opt-in Seafarers room bot ("strong"), and
it is a candidate for the Seafarers-only room default, which the user decides. Needs the native backend.
