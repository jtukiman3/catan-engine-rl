# When does the Seafarers look-ahead matter? Overturn analysis (2026-11-30)

Branch `overnight-seafarers-search`. Follow-up to `seafarers-search-2026-11-30.md`. Analysis only; no bot changed.

**Question.** The rollout search (`seafarers_search`) beats the room Builder by +6.5 to +10.8 pp while only
searching about 15% of its decisions (trades, routes, development cards) and overturning the Builder on a
third of those. Which overturns produce the gain, and when?

## Method

Script: `scripts/seafarers_search_overturns.py` (subcommands `log`, `identity`, `check`, `sample`, `cf`, `report`).
Raw output in `work/ss-overturns/` (not committed: logs, branch snapshots, counterfactual results).

- **Games.** 4 players, 2 search seats vs 2 room Builders (`seafarers_explore`), every rotation, domestic trade on,
  paired turns, native (rust) backend. New Shores: 15 random boards x 4 rotations = 60 games (board/dice seeds
  2026113060-74). Fog Islands: printed layout, 10 seeds x 4 rotations = 40 games (seeds 2026113080-89).
  Policy seeds follow the headless convention (game seed x 1009 + seat).
- **Arm used.** The uncapped `seafarers_search`, not `seafarers_search_capped`. The two decide identically
  unless the 2 s cap fires (rare: see the cap section of the earlier doc), and only the uncapped arm is
  reproducible from seeds, which the counterfactual needs.
- **Logging hook.** `LoggedSearch` subclasses `SearchBuilder` and only records `_candidates` and every
  `_rollout` value. At each searched decision the script stores the position, hand, affordability, both
  choices, every candidate's mean value over 4 determinizations, the margin, a branch snapshot (native state
  plus pickled policies taken after the decision and before it is applied), and the seat's actions in the rest
  of that turn and its next 2 turns. For overturns, the Builder's line over the same 3 turns comes from a short
  continuation on a copy (same RNG state, same policies). Checks: 2 games replayed without the hook
  (`new-shores-2026113061-r1`, `fog-islands-2026113080-r2`) have identical final fingerprints and step counts;
  4 snapshots restored without reseeding and played on with the logged search choice reproduce the logged
  game's final fingerprint exactly, which shows that state and policies are restored without mismatch.
- **Counterfactual.** For each sampled decision, line A = the search's choice and line B = the Builder's choice.
  For an agreement (control), A = the kept choice and B = the search's best rejected candidate. Each line plays from
  the exact true state with the same four policies to the end of the game. Replicate k reseeds the dice/steal RNG,
  reshuffles the undrawn development deck and reseeds the policies' tie-break RNGs, using the same seeds in both
  lines (common random numbers). Undiscovered fog keeps its true layout. Policies still see only their own
  observations; the true state is used only to branch. Measured: seat win (A - B), the seat's VP 3 rounds after
  the decision, and cities built in those 3 rounds.
- **Sample.** 150 overturns stratified by (Builder type -> search type), floor of 6 per stratum, the rest
  proportional; 50 random agreements. Population estimates reweight by stratum size.

- The K = 20 target was cut to **K = 12** paired replicates per instance by a time stop set before the run
  (6 h of 3 workers, tasks ordered replicate-major so every instance has the same K; 2,400 paired games of
  continuations = 4,800 continuations). The 10 largest swings then got **20 fresh replicates** each (new seeds),
  because ranking by a noisy estimate overstates the top.

## Summary

- **What the search changes.** 30% of searched decisions are overturns (563 of 1,873 on New Shores, 404 of 1,372 on
  Fog Islands, about 5 per search seat-game). Half are about *trades*: re-targeting a bank trade (28%, mostly the
  same cards given but ore/grain/wool taken instead of the lumber/brick the Builder wanted) or refusing it and ending
  the turn (22%). Another 19% are "end the turn instead" of a development card (9%), road (5%) or ship (5%).
  Only 7% turn a development card into a trade that builds a settlement or city in the same turn.
- **Style.** After an overturn the search line, over the next 3 own turns, builds more cities (0.25 vs 0.18 per
  overturn) and fewer development cards (0.53 vs 0.64), ships (0.67 vs 0.78), roads (0.61 vs 0.70) and bank
  trades (1.56 vs 1.79). In the same turn, a third of overturns build nothing where the Builder's line builds
  a development card, road or ship (another 18% build nothing in either line): the search saves. Saving has a cost: after "trade -> end" the seat discards
  to a 7 within its next 2 turns in 86 of 211 cases vs 23 under the Builder's line.
- **Did each overturn matter? Not individually.** Over 150 sampled overturns the search's choice gives
  **+0.20 VP at +3 rounds [+0.11, +0.29]** and +0.05 cities [0.00, +0.10], but the win-rate difference is
  **-0.5 pp [-2.9, +1.9]** (population-weighted +0.2 pp). The win gain of the arm (+10.8 pp per seat on New Shores
  over ~4.7 overturns per seat-game) implies about +2 pp per overturn on average, which this sample cannot resolve.
  The per-instance swings look like noise: their spread matches a sign-flip null almost exactly
  (39% within 5 pp, 5% above 30 pp, vs 41% and 4% under the null), which leaves a true per-overturn spread of about
  5 pp. Of the top 10 swings (+-25 to 50 pp at K = 12), 20 fresh replicates shrank 7 toward 0; the largest
  re-measured effect is a *harmful* overturn (-25 pp +- 19).
- **The value margin does not predict the real effect** (Spearman +0.04 with the win difference, +0.02 with VP at
  +3 rounds). The highest third of margins (> 1.1 VP) gives +2.3 pp and +0.28 VP, the lowest third -0.8 pp and +0.22 VP.
- **Where the look-ahead wins.** Not in a few decisive moments but in many small tempo gains: about +0.2 VP three
  rounds later per overturn, mostly by steering bank trades toward city/development resources and building a
  settlement or city this turn instead of a development card. The strata that point positive are trade -> trade
  (+3.1 pp, +0.30 VP, 28% of overturns), dev -> trade (+13.9 pp, +0.43 VP, +0.42 cities, n = 6) and road/ship ->
  road (+5.6/+6.9 pp, n = 6 each). Saving (anything -> end, 41% of overturns) gains a little VP but no wins
  (trade -> end -4.3 pp [-9.0, +0.8]). With 20 strata of 6 instances and no correction for multiple comparisons,
  no single stratum result is firm; treat them as directions.

## Taxonomy

### Searched decisions

| map | games | searched decisions | overturns | overturn share | searched per search seat-game |
|---|---|---|---|---|---|
| fog-islands | 40 | 1372 | 404 | 29% | 17.1 |
| new-shores | 60 | 1873 | 563 | 30% | 15.6 |

Builder choice at searched decisions (all): trade 1510, dev 621, road 581, ship 533

### Overturn taxonomy (Builder action -> search action)

| Builder -> search | count | share of overturns | NS / FI | median round (IQR) | median margin (VP) | same-turn build after search choice | same-turn build after Builder choice |
|---|---|---|---|---|---|---|---|
| trade -> trade | 269 | 28% | 155 / 114 | 20 (14-26) | 0.66 | sett. 10%, city 7% | sett. 13%, city 5% |
| trade -> end | 211 | 22% | 128 / 83 | 17 (10-22) | 0.59 | - | city 1%, sett. 3% |
| dev -> end | 91 | 9% | 61 / 30 | 12 (7-19) | 0.51 | - | - |
| dev -> trade | 66 | 7% | 36 / 30 | 18 (15-23) | 0.81 | sett. 38%, city 32% | sett. 2% |
| road -> end | 52 | 5% | 30 / 22 | 15 (5-25) | 0.52 | - | - |
| ship -> end | 49 | 5% | 30 / 19 | 22 (16-26) | 0.59 | - | - |
| road -> road | 46 | 5% | 27 / 19 | 20 (14-25) | 0.57 | sett. 2% | sett. 2% |
| ship -> ship | 35 | 4% | 12 / 23 | 24 (13-28) | 1.16 | city 6% | sett. 3%, city 3% |
| ship -> trade | 25 | 3% | 16 / 9 | 20 (14-26) | 1.23 | city 20%, sett. 12% | city 8%, sett. 12% |
| ship -> road | 20 | 2% | 13 / 7 | 21 (16-25) | 0.89 | sett. 15% | sett. 15% |
| ship -> dev | 17 | 2% | 7 / 10 | 18 (12-25) | 0.78 | - | - |
| trade -> road | 17 | 2% | 15 / 2 | 18 (10-22) | 0.87 | sett. 18% | sett. 47% |
| road -> ship | 16 | 2% | 10 / 6 | 20 (17-22) | 0.82 | city 6% | sett. 6% |
| ship -> settlement | 15 | 2% | 0 / 15 | 8 (6-18) | 0.81 | sett. 100% | sett. 7% |
| dev -> ship | 14 | 1% | 6 / 8 | 16 (12-24) | 0.71 | - | - |
| road -> trade | 11 | 1% | 9 / 2 | 19 (17-26) | 0.75 | city 18%, sett. 9% | sett. 9% |
| trade -> ship | 8 | 1% | 5 / 3 | 18 (6-24) | 0.71 | sett. 12% | city 25%, sett. 25% |
| road -> dev | 3 | 0% | 1 / 2 | 21 (11-25) | 0.79 | - | sett. 33% |
| trade -> dev | 1 | 0% | 1 / 0 | 24 (24-24) | 2.12 | - | city 100% |
| dev -> road | 1 | 0% | 1 / 0 | 9 (9-9) | 0.51 | sett. 100% | - |

Same-turn outcome of overturns (what the seat built in the rest of the turn):

| Builder line built | search line built | count | share |
|---|---|---|---|
| nothing | nothing | 170 | 18% |
| dev card | nothing | 119 | 12% |
| road | nothing | 95 | 10% |
| ship | nothing | 86 | 9% |
| road | road | 47 | 5% |
| nothing | dev card | 33 | 3% |
| ship | dev card | 32 | 3% |
| ship | ship | 30 | 3% |
| dev card | settlement | 23 | 2% |
| road | dev card | 19 | 2% |
| road | ship | 17 | 2% |
| dev card | city | 15 | 2% |
| dev card+road | nothing | 15 | 2% |
| dev card | ship | 14 | 1% |

### Counterfactual (K = 12 paired replicates per instance; 200 instances)

Line A = the search's choice, line B = the Builder's choice (for agreements: A = the kept choice, B = the search's best rejected candidate). Differences are A - B; CIs are game-clustered bootstraps over instances.

| stratum | n | win A | win B | win diff (95% CI) | VP at +3 rounds diff | cities in 3 rounds diff | clear + / clear - / ~0 | median margin |
|---|---|---|---|---|---|---|---|---|
| **ALL overturns** | 150 | 35.0% | 35.5% | -0.5% [-2.9%, +1.9%] | +0.20 [+0.11, +0.29] | +0.05 [+0.00, +0.10] | 3 / 5 / 58 | 0.71 |
| **ALL overturns, new-shores** | 90 | 36.7% | 35.8% | +0.8% [-2.4%, +4.2%] | +0.20 [+0.05, +0.33] | +0.06 [-0.01, +0.13] | 1 / 3 / 38 | 0.70 |
| **ALL overturns, fog-islands** | 60 | 32.5% | 35.0% | -2.5% [-6.3%, +1.3%] | +0.20 [+0.10, +0.30] | +0.04 [-0.03, +0.10] | 2 / 2 / 20 | 0.76 |
| **ALL agreements** | 50 | 22.7% | 23.3% | -0.7% [-3.4%, +2.2%] | +0.12 [+0.03, +0.23] | -0.02 [-0.05, +0.01] | 0 / 0 / 30 | 0.00 |
| trade->trade | 32 | 41.1% | 38.0% | +3.1% [-1.6%, +7.8%] | +0.30 [+0.07, +0.53] | +0.06 [-0.09, +0.19] | 2 / 1 / 10 | 0.70 |
| trade->end | 23 | 39.1% | 43.5% | -4.3% [-9.0%, +0.8%] | +0.24 [+0.05, +0.42] | +0.09 [+0.01, +0.17] | 0 / 2 / 9 | 0.52 |
| trade kept (alt trade) | 11 | 19.7% | 21.2% | -1.5% [-3.8%, +1.7%] | -0.00 [-0.12, +0.10] | -0.02 [-0.06, +0.02] | 0 / 0 / 7 | 0.04 |
| dev kept (alt end) | 9 | 22.2% | 20.4% | +1.9% [-6.5%, +9.3%] | +0.18 [-0.01, +0.38] | -0.16 [-0.29, -0.04] | 0 / 0 / 3 | 0.19 |
| dev->trade | 6 | 40.3% | 26.4% | +13.9% [+2.8%, +29.2%] | +0.43 [+0.28, +0.57] | +0.42 [-0.01, +0.92] | 1 / 0 / 2 | 1.02 |
| road->ship | 6 | 25.0% | 30.6% | -5.6% [-15.3%, +5.6%] | +0.31 [+0.06, +0.57] | -0.08 [-0.22, +0.03] | 0 / 0 / 2 | 0.58 |
| ship->ship | 6 | 19.4% | 23.6% | -4.2% [-15.0%, +3.3%] | +0.17 [-0.08, +0.50] | +0.00 [-0.05, +0.03] | 0 / 0 / 3 | 1.39 |
| trade kept (alt end) | 6 | 34.7% | 41.7% | -6.9% [-14.6%, +3.3%] | +0.44 [+0.08, +1.18] | +0.01 [-0.02, +0.07] | 0 / 0 / 2 | -0.22 |
| road kept (alt end) | 6 | 27.8% | 29.2% | -1.4% [-11.1%, +9.7%] | +0.03 [-0.18, +0.22] | +0.10 [+0.03, +0.17] | 0 / 0 / 3 | 0.05 |
| ship->end | 6 | 48.6% | 47.2% | +1.4% [-5.6%, +8.3%] | +0.18 [-0.08, +0.46] | +0.01 [-0.04, +0.08] | 0 / 0 / 2 | 0.67 |
| road->road | 6 | 26.4% | 20.8% | +5.6% [+2.8%, +8.3%] | +0.26 [+0.01, +0.56] | -0.03 [-0.06, +0.00] | 0 / 0 / 2 | 0.50 |
| ship->settlement | 6 | 29.2% | 23.6% | +5.6% [-4.2%, +13.9%] | +0.36 [-0.01, +0.62] | +0.03 [-0.03, +0.10] | 0 / 0 / 1 | 1.03 |
| dev->ship | 6 | 20.8% | 26.4% | -5.6% [-11.1%, +0.0%] | -0.50 [-1.14, +0.06] | +0.19 [+0.12, +0.26] | 0 / 0 / 4 | 0.71 |
| ship->trade | 6 | 9.7% | 23.6% | -13.9% [-30.0%, -3.3%] | -0.08 [-0.58, +0.26] | +0.07 [+0.03, +0.12] | 0 / 1 / 2 | 1.01 |
| trade->ship | 6 | 33.3% | 38.9% | -5.6% [-13.1%, +3.3%] | +0.79 [+0.27, +1.24] | -0.14 [-0.31, +0.03] | 0 / 1 / 3 | 0.71 |
| dev->end | 6 | 16.7% | 18.1% | -1.4% [-3.1%, +0.0%] | -0.07 [-0.13, -0.01] | +0.11 [+0.02, +0.18] | 0 / 0 / 4 | 0.68 |
| road->end | 6 | 29.2% | 34.7% | -5.6% [-11.1%, -1.4%] | -0.01 [-0.15, +0.11] | +0.08 [+0.01, +0.17] | 0 / 0 / 3 | 1.88 |
| ship->dev | 6 | 56.9% | 62.5% | -5.6% [-17.9%, +15.0%] | +0.12 [-0.14, +0.47] | +0.00 [-0.11, +0.27] | 0 / 0 / 0 | 0.66 |
| ship->road | 6 | 47.2% | 40.3% | +6.9% [+1.4%, +12.5%] | +0.18 [+0.01, +0.43] | +0.01 [-0.18, +0.15] | 0 / 0 / 3 | 0.95 |
| road->trade | 6 | 29.2% | 29.2% | +0.0% [-5.0%, +3.1%] | +0.36 [-0.05, +0.65] | +0.17 [+0.02, +0.29] | 0 / 0 / 4 | 1.43 |
| trade->road | 6 | 31.9% | 33.3% | -1.4% [-13.9%, +11.1%] | +0.12 [-0.11, +0.38] | +0.00 [-0.10, +0.15] | 0 / 0 / 2 | 0.72 |
| road kept (alt road) | 5 | 6.7% | 5.0% | +1.7% [+0.0%, +5.0%] | +0.02 [+0.00, +0.05] | +0.02 [+0.00, +0.05] | 0 / 0 / 4 | 0.00 |
| ship kept (alt end) | 4 | 16.7% | 16.7% | +0.0% [+0.0%, +0.0%] | +0.02 [-0.04, +0.08] | +0.02 [+0.00, +0.06] | 0 / 0 / 4 | 0.01 |
| ship kept (alt ship) | 4 | 33.3% | 31.2% | +2.1% [-6.2%, +12.5%] | +0.06 [-0.06, +0.25] | +0.02 [+0.00, +0.06] | 0 / 0 / 2 | 0.00 |
| road->dev | 3 | 55.6% | 47.2% | +8.3% [+0.0%, +25.0%] | +0.06 [-0.17, +0.33] | +0.08 [+0.00, +0.17] | 0 / 0 / 2 | 0.79 |
| dev kept (alt trade) | 2 | 4.2% | 4.2% | +0.0% [+0.0%, +0.0%] | -0.04 [-0.08, +0.00] | -0.04 [-0.08, +0.00] | 0 / 0 / 2 | 0.11 |
| trade kept (alt ship) | 1 | 100.0% | 100.0% | +0.0% [+0.0%, +0.0%] | +0.08 [+0.08, +0.08] | +0.00 [+0.00, +0.00] | 0 / 0 / 1 | 0.00 |
| trade kept (alt road) | 1 | 0.0% | 0.0% | +0.0% [+0.0%, +0.0%] | +0.83 [+0.83, +0.83] | +0.00 [+0.00, +0.00] | 0 / 0 / 1 | -0.55 |
| dev kept (alt ship) | 1 | 0.0% | 0.0% | +0.0% [+0.0%, +0.0%] | +0.25 [+0.25, +0.25] | +0.00 [+0.00, +0.00] | 0 / 0 / 1 | -0.69 |
| trade->dev | 1 | 16.7% | 33.3% | -16.7% [-16.7%, -16.7%] | -0.83 [-0.83, -0.83] | -1.17 [-1.17, -1.17] | 0 / 0 / 0 | 2.12 |
| dev->road | 1 | 66.7% | 58.3% | +8.3% [+8.3%, +8.3%] | -0.42 [-0.42, -0.42] | -0.17 [-0.17, -0.17] | 0 / 0 / 0 | 0.51 |


Stratum rows with n = 6 have very wide real uncertainty (the game-clustered bootstrap over 6 instances is
optimistic). "clear + / clear -" = per-instance |mean| > 1.96 SE over the K paired replicates; with K = 12 about 5%
of null instances pass, which is what is observed (8 of 150). The agreement control (A = the search's kept choice,
B = its best rejected candidate) shows the same pattern: +0.12 VP at +3 rounds, -0.7 pp wins.

### Noise vs effect

| | per-instance win swing within 5 pp | 5-15 pp | 15-30 pp | above 30 pp | variance of per-instance means |
|---|---|---|---|---|---|
| overturns (observed, K = 12) | 39% | 32% | 24% | 5% | 0.0191 |
| sign-flip null of the same data | 41% | 32% | 22% | 4% | 0.0165 |
| agreements (observed) | 60% | 22% | 18% | 0% | 0.0086 |

In 20% of paired replicates the seat's result (win or not) differs between the two lines, but in both directions about
equally. Only 2 of 150 overturns led to identical games in every replicate (an overturn nearly always changes the
game). By round: rounds 1-9 -6.1 pp (n = 26), 10-17 -3.7 pp (40), 18-24 +3.4 pp (47), 25+ +2.0 pp (37); VP at +3
rounds is +0.14 to +0.28 in every bucket. By VP position (own minus best rival): behind by 3+ -0.4 pp, behind by 1-2
-2.9 pp, level or ahead +1.1 pp. None of these differences is significant. VP-at-+3 gain and win gain are only weakly
related (Pearson +0.22 across instances, +0.14 across replicates).

### Does the search margin predict the effect?

- margin lowest third (0.30-0.53 VP): win diff -0.8%, VP(+3) diff +0.22, n=50
- margin middle third (0.53-1.10 VP): win diff -3.0%, VP(+3) diff +0.10, n=50
- margin highest third (1.11-4.62 VP): win diff +2.3%, VP(+3) diff +0.28, n=50


### Top 10 instances by win swing (K = 12), with a fresh 20-replicate re-measurement

**1. fog-islands-2026113080-r0 seat 0, round 23** (overturn, dev->trade). VP 7/4/8/8 (seat 0 has 7). Hand 2lu 2wo 1gr 2or; can afford ship, dev.
- Builder wanted: buy dev card; search played: maritime trade 2 ore->brick (search margin +1.73 VP).
- Win rate: line A (search) 100% vs line B (buy dev card) 50%, swing +50% (+-30%); VP at +3 rounds +0.67; cities in 3 rounds -0.17. Fresh confirmation with 20 new replicates: -15%.
- Replicate 0, A: maritime trade 2 ore->brick; settlement at v058; ship at e083 | maritime trade 2 wool->lumber; ship at e084 | maritime trade 2 brick->wool; ship at e093; choose_gold; settlement at v065; maritime trade 3 grain->lumber; B: buy dev card | play road_building; road at e083; road at e084; move_token; steal | nothing.
- Real game, next turns after the search's choice: maritime trade 2 ore->brick; settlement at v058; ship at e083 | nothing | maritime trade 2 brick->lumber; maritime trade 2 ore->wool; ship at e084.

**2. fog-islands-2026113082-r2 seat 3, round 17** (overturn, ship->trade). VP 7/6/7/5 (seat 3 has 5). Hand 4lu 4wo 1gr 2or; can afford ship, dev.
- Builder wanted: ship at e105; search played: maritime trade 4 lumber->grain (search margin +0.79 VP).
- Win rate: line A (search) 0% vs line B (ship at e105) 42%, swing -42% (+-29%); VP at +3 rounds -0.58; cities in 3 rounds +0.08. Fresh confirmation with 20 new replicates: -25%.
- Replicate 0, A: maritime trade 4 lumber->grain; buy dev card; buy dev card | play road_building; ship at e105; ship at e103 | maritime trade 4 ore->grain; settlement at v071; B: ship at e105; ship at e103; settlement at v071 | nothing | nothing.
- Real game, next turns after the search's choice: maritime trade 4 lumber->grain; buy dev card; buy dev card | play road_building; ship at e105; ship at e103 | discard.

**3. new-shores-2026113060-r3 seat 3, round 14** (overturn, trade->end). VP 5/5/9/6 (seat 3 has 6). Hand 1lu 1gr 4or; can afford nothing.
- Builder wanted: maritime trade 3 ore->brick; search played: end turn (search margin +0.33 VP).
- Win rate: line A (search) 50% vs line B (maritime trade 3 ore->brick) 92%, swing -42% (+-29%); VP at +3 rounds +0.83; cities in 3 rounds +0.42. Fresh confirmation with 20 new replicates: -5%.
- Replicate 0, A: nothing | discard; move_token; steal | maritime trade 3 brick->lumber; ship at e101; maritime trade 3 brick->ore; buy dev card; B: maritime trade 3 ore->brick; road at e079 | move_token; steal; maritime trade 3 brick->ore | buy dev card; maritime trade 3 brick->lumber; ship at e101.
- Real game, next turns after the search's choice: nothing | nothing | discard; ship at e101; settlement at v077; ship at e100.

**4. fog-islands-2026113083-r1 seat 2, round 34** (overturn, trade->trade). VP 9/10/10/7 (seat 2 has 10). Hand 3br 2lu 1wo 5or; can afford road, ship.
- Builder wanted: maritime trade 3 ore->grain; search played: maritime trade 3 brick->grain (search margin +3.33 VP).
- Win rate: line A (search) 33% vs line B (maritime trade 3 ore->grain) 0%, swing +33% (+-28%); VP at +3 rounds +1.17; cities in 3 rounds +1.00. Fresh confirmation with 20 new replicates: +5%.
- Replicate 0, A: maritime trade 3 brick->grain; maritime trade 2 lumber->grain; city at v021 | maritime trade 3 ore->lumber | nothing; B: maritime trade 3 ore->grain; buy dev card; maritime trade 3 brick->wool; ship at e064.
- Real game, next turns after the search's choice: maritime trade 3 brick->grain; maritime trade 2 lumber->grain; city at v021 | nothing.

**5. fog-islands-2026113086-r0 seat 0, round 16** (overturn, trade->end). VP 6/3/8/5 (seat 0 has 6). Hand 7lu 2gr; can afford nothing.
- Builder wanted: maritime trade 3 lumber->wool; search played: end turn (search margin +0.32 VP).
- Win rate: line A (search) 58% vs line B (maritime trade 3 lumber->wool) 92%, swing -33% (+-28%); VP at +3 rounds -0.08; cities in 3 rounds -0.17. Fresh confirmation with 20 new replicates: -15%.
- Replicate 0, A: nothing | discard; ship at e150; maritime trade 3 lumber->ore; buy dev card | nothing; B: maritime trade 3 lumber->wool; ship at e150; maritime trade 3 lumber->ore | buy dev card; maritime trade 3 lumber->ore; buy dev card | play knight; move_token; steal; maritime trade 3 grain->brick; settlement at v106.
- Real game, next turns after the search's choice: nothing | ship at e150; buy dev card; maritime trade 3 lumber->brick; settlement at v106; ship at e109 | play knight; move_token; steal; maritime trade 3 lumber->grain; city at v104.

**6. new-shores-2026113068-r2 seat 2, round 5** (overturn, trade->trade). VP 2/3/3/2 (seat 2 has 3). Hand 1lu 5or; can afford nothing.
- Builder wanted: maritime trade 3 ore->brick; search played: maritime trade 3 ore->grain (search margin +0.35 VP).
- Win rate: line A (search) 0% vs line B (maritime trade 3 ore->brick) 33%, swing -33% (+-28%); VP at +3 rounds +0.25; cities in 3 rounds +0.42. Fresh confirmation with 20 new replicates: +0%.
- Replicate 0, A: maritime trade 3 ore->grain | nothing | city at v022; B: maritime trade 3 ore->brick; road at e033 | maritime trade 3 grain->lumber | nothing.
- Real game, next turns after the search's choice: maritime trade 3 ore->grain | nothing | discard.

**7. new-shores-2026113069-r0 seat 1, round 14** (overturn, trade->ship). VP 5/4/4/2 (seat 1 has 4). Hand 4lu 3wo 3or; can afford ship.
- Builder wanted: maritime trade 2 lumber->grain; search played: ship at e001 (search margin +0.36 VP).
- Win rate: line A (search) 0% vs line B (maritime trade 2 lumber->grain) 33%, swing -33% (+-28%); VP at +3 rounds +1.50; cities in 3 rounds -0.83. Fresh confirmation with 20 new replicates: -15%.
- Replicate 0, A: ship at e001; maritime trade 2 lumber->grain; buy dev card | play year_of_plenty; ship at e000 | discard; move_token; steal; maritime trade 2 lumber->grain; buy dev card; B: maritime trade 2 lumber->grain; maritime trade 2 lumber->grain; city at v046 | nothing | discard; move_token; steal.
- Real game, next turns after the search's choice: ship at e001; maritime trade 2 lumber->grain; buy dev card | play monopoly; ship at e000; maritime trade 4 ore->wool | buy dev card.

**8. new-shores-2026113069-r1 seat 2, round 24** (overturn, trade->trade). VP 8/5/12/4 (seat 2 has 12). Hand 3br 4wo 3gr 1or; can afford dev.
- Builder wanted: maritime trade 2 brick->lumber; search played: maritime trade 2 brick->ore (search margin +2.35 VP).
- Win rate: line A (search) 100% vs line B (maritime trade 2 brick->lumber) 67%, swing +33% (+-28%); VP at +3 rounds +1.42; cities in 3 rounds +0.67. Fresh confirmation with 20 new replicates: +15%.
- Replicate 0, A: maritime trade 2 brick->ore; maritime trade 4 wool->ore; city at v031 | nothing | maritime trade 4 grain->brick; settlement at v073; B: maritime trade 2 brick->lumber; ship at e097 | discard; ship at e096 | ship at e098; maritime trade 4 grain->lumber; ship at e109.
- Real game, next turns after the search's choice: maritime trade 2 brick->ore; maritime trade 4 wool->ore; city at v031 | nothing | settlement at v081.

**9. fog-islands-2026113081-r0 seat 0, round 3** (overturn, ship->ship). VP 2/2/3/2 (seat 0 has 2). Hand 1br 2lu 3wo 2gr; can afford road, ship, settlement.
- Builder wanted: ship at e067; search played: ship at e055 (search margin +0.79 VP).
- Win rate: line A (search) 17% vs line B (ship at e067) 42%, swing -25% (+-35%); VP at +3 rounds -0.25; cities in 3 rounds +0.00. Fresh confirmation with 20 new replicates: -20%.
- Replicate 0, A: ship at e055; ship at e067; ship at e069 | nothing | discard; B: ship at e067; ship at e069; ship at e081 | nothing | discard.
- Real game, next turns after the search's choice: ship at e055; ship at e067; ship at e069 | buy dev card | play knight; move_token; steal.

**10. fog-islands-2026113087-r0 seat 1, round 16** (overturn, ship->trade). VP 8/6/5/3 (seat 1 has 6). Hand 2br 6lu 1wo 1gr 2or; can afford road, ship, settlement, dev.
- Builder wanted: ship at e057; search played: maritime trade 4 lumber->grain (search margin +0.80 VP).
- Win rate: line A (search) 33% vs line B (ship at e057) 58%, swing -25% (+-43%); VP at +3 rounds -0.83; cities in 3 rounds +0.08. Fresh confirmation with 20 new replicates: +0%.
- Replicate 0, A: maritime trade 4 lumber->grain; ship at e057 | discard | maritime trade 4 brick->grain; B: ship at e057; maritime trade 4 lumber->wool; settlement at v040 | nothing | maritime trade 4 brick->wool.
- Real game, next turns after the search's choice: maritime trade 4 lumber->grain; ship at e057 | discard | discard.

## Caveats

- Opponents and the rollout policy are the room Builder, as in the official runs.
- Counterfactuals keep the true undiscovered fog (resampling it would need the public fog stack in the native
  state); dice, steals, the undrawn development deck and policy tie-breaks are resampled.
- The uncapped arm was analysed; the capped arm differs only when its 2 s cap fires.
- 100 logged games (60 New Shores, 40 Fog Islands, one layout) and 150 + 50 sampled positions. A per-overturn
  effect of +2 pp, the size the arm's total gain implies, is inside every CI here; this design cannot detect it.
  Detecting it would need several thousand paired continuations per stratum.
- Codex review of the script (2026-11-30): no information-leak or state-mismatch finding. Its four robustness
  findings were fixed before the runs: results keyed by (game, step), a bound on the sample allocation, skipping
  unsupported searches, and writing the snapshot before the log marker.

## What this suggests next

1. The gain is a sum of small tempo gains, so cheap per-decision improvements (better trade targeting toward
   cities, settle-now over dev cards) could be distilled into the Builder's trade scoring without rollouts:
   a "trade toward the city/settlement you can finish this turn or next" rule is the first candidate.
2. Saving (end the turn instead of trading or buying) is the most common overturn and shows no win gain while
   doubling discards; a search variant that does not offer `end_turn` as a candidate when the hand is above 7
   is a cheap test.
3. The search margin is not a useful confidence signal, so a margin-based "search only when it matters" filter
   would not save time.
