# Bias decoupling and player-count physics (2026-12-04)

Branch `bias-decoupling-suite` (from `compressed-sample-reduction` @ b4e127a). Companion numbers:
`bias-decoupling-and-player-physics-2026-12-04.json` (same directory). Work directory (runs, caches, analysis
outputs, not committed): `work/bias-decoupling-20261204/{runs,results,cache}`.

## Summary

- **The "−11.5 pp position swing" was the seating design, not the setup.** In the Dec 3 Base 4p factorial with
  P = tuned, the raw `tuned − learned` setup gain went from −4.8 pp (pick 0) to +6.7 pp (pick 3). Every
  (cell, position) in `cyclic_windows` meets exactly one opponent set. The opponent-adjusted gain (conditional logit
  with every seat's cell + S × position) is −0.4 → +1.8 pp, all four CIs cover 0, and the S × position Wald test is
  p = 0.96. The same holds in Base 3p, C&K 4p and C&K 3p (Wald p 0.20–0.76). Setup gains do not depend on pick position.
- **Variance shares, after removing noise.** In the Dec 3 factorials the setup source carries 45% (Base 4p), 28%
  (Base 3p), 68% (C&K 4p) and 79% (C&K 3p) of the policy variance, and play carries the rest. S × P is 0.0–1.1%
  once sampling noise is subtracted (raw 0.2–2.8%). Pick position is 0–2.5%. New Shores (Study C1, balanced
  design) is play-dominated: P 81%, S 14%, S × P 5%. Its S × P is real: the learned NS setup is worth
  +107 Elo under the room Builder and +80 under MCTS, but −10 [−56, +32] Elo under greedy routes.
- **Draft beats tempo.** In the exact-fork experiment (Study B), the same end-of-setup state is replayed with each
  seat rolling first. In every cell the placement (draft) effect is larger than the post-setup turn-order (tempo)
  effect: Oceania draft last−first −14.6 pp [−20.8, −8.3] vs tempo −4.5 [−8.4, −1.0]; Base 3p −10.5 vs
  −2.1 (n.s.). Tempo is never more than about a third of the standard seat effect's structure. Base 4p (tuned)
  has a significant tempo U-shape (L2 +0.161 [+0.031, +0.295]), and the last roller gains +3.2 pp.
- **C&K: city pips do not carry the seat effect.** City pips (2nd placement) and settlement pips (1st) have the
  same win-model weight (4p: 0.108 vs 0.113 per SD; 3p: 0.139 vs 0.144). They mediate 18% of the C&K 4p U-shape
  and none of the C&K 3p last-picker edge; later pickers have fewer pips and still win more. Resource composition
  per placement mediates 57% of the 4p U-shape (direct β_quad drops from +0.141 to +0.059 [−0.040, +0.141]).
- **Player-count physics (Study C2, 9,600 + 9,600 games).** The classic 5–6p off-turn build phase costs every
  seat about one 3:1/4:1 bank trade (−0.7 to −1.1 per seat in all 8 contrasts). In Base it adds 0.9–2.0 discards.
  It also shrinks the strong-vs-weak Builder gap: Base 5p −40 Elo [−69, −14], Base 6p −53 [−98, −4], C&K 5p −57
  [−88, −29]. Better planning pays less when everyone can build off-turn. Seat inequality (L1, L2, I_n) does not
  change measurably with the roll window, player count or crowding at 400 boards per cell. The two significant
  L2 contrasts (Base classic 6p, C&K 5p paired vs 3p) are isolated among 24 seat-inequality tests.

## What was built (all committed before any official run)

| piece | where | tests |
|---|---|---|
| `measure decouple` (conditional logit θ + δ; log-odds / Elo / AME_sym / relative excess; factor decomposition with raw + noise-debiased shares; Shapley 5-fold board-grouped OOF log-likelihood; Legendre L1/L2 + debiased RMS I_n; opponent-adjusted per-position gains + bootstrap Wald; KHB with C&K city/settlement split; `--luck` pseudo-outcomes; board-paired cross-run contrasts via a shared Poisson bootstrap keyed by `board_seed`) | `src/catan_engine/measure/decouple.py`, CLI `python -m catan_engine.measure decouple` | `tests/test_measure_decouple.py` (11): clogit recovery, Legendre orthonormality, scales, factor projections, **null-interaction simulation: raw S × P variance > 0 in every replicate, debiased median 0**, Shapley efficiency, cyclic vs balanced confounding flag, KHB recovers a fully mediated effect, C&K split, end-to-end paired 3p/4p + `--luck`, CLI |
| `measure.turn_fork` (setup once → deepcopy env + agents → rotate first roller r; shared isolated dice stream) | `src/catan_engine/measure/turn_fork.py` | `tests/test_turn_fork.py` (8): **fork r = 0 replays the normal game exactly (same winner, turns, final scores)**, turn order cycles r, r+1, … in Base / C&K / New Shores, refuses mid-game, decomposition identities, logit recovers simulated draft/tempo, resumable runner + analysis |
| `seating: balanced_subsets` | `experiments.py` (`balanced_table`) | `tests/test_balanced_subsets.py` (7): every (cell, seat) meets every opponent subset equally often (and every cyclic arrangement once per C(M,n)·(n−1)! boards), run + verify |
| dynamics hook + CLI (`analysis.dynamics`, `experiments dynamics`) | from main, `experiments.py` | `tests/test_dynamics.py` |
| `seat_order*.py`, `setup_play_factorial*.py` (merge of `setup-play-factorial`) | | their test files |
| factorial report: opponent-adjusted per-position gains + confounded-design flag | `setup_play_factorial_analysis.py` | `tests/test_setup_play_factorial.py` |
| `nsfast` factorial mode (P ∈ {greedy, room, mcts}; `ns_*` unchanged) | `setup_play_factorial.py` | |
| **Builder 5–6p `classic` fix**: a bank-to-build plan is committed only when its first step is legal (the special building phase has no maritime trades) | `builder.py` | `tests/test_builder_special_build.py` (9): Builder/BuildPolicy 5p and 6p × classic/paired play to completion; **96 Base 3p/4p games (paired + classic, two policies) bit-identical before/after** |
| `expansion_builder.py` local `held` shadowing `expansion_cards.held` (UnboundLocalError on the timed card path) | renamed local | the 8 C&K-card tests that failed at b4e127a pass |

Full suite (`pytest tests`, venv with scipy / scikit-learn / pandas, native module built): all pass except 6,
and those 6 fail identically on an export of b4e127a (`test_engine_speed_identity` ×3, `test_island_regions` ×2,
`test_seafarers_testing` step). The 14 failures noted at b4e127a are now 6.

Deviations from the brief:

- **C1 design:** 360 boards × 4 games (one 4-subset per board in all 4 rotations) = 1,440 games, instead of
  240 × 6. A board then holds a full seat rotation of one table. 360 = 4 passes over the 15 subsets × 6 cyclic
  orders, so the design is exactly balanced.
- **C1 `greedy`:** `greedy` is the Seafarers Builder with greedy routes and no fog options. The brief's
  `playable_builder(…, learned_setup=False)` is the marginal-route room Builder, i.e. `room`.
- **Study B, Base 4p:** run with both `builder_factory` (BuildPolicy) and `port_route_tuned` (200 boards each,
  same seed).

## Study A: re-analysis of the Dec 3 games (26,880 games, no new games)

### A1: setup × play factorials (11,880 games: Base 4p 3,240, Base 3p 4,320, C&K 4p 2,160, C&K 3p 2,160)

Variance shares of the policy and position effects (log-odds²), raw → noise-debiased. Shapley columns show the
out-of-fold log-likelihood gain on held-out boards, in millinats per game.

| cell | S | P | S × P | position | Shapley S / P / S×P / position |
|---|---|---|---|---|---|
| Base 4p | 43.8 → 44.8% | 51.0 → 53.2% | 1.2 → 0.0% | 4.0 → 2.0% | 8.9 / 14.0 / 0.5 / 0.2 (total 23.6) |
| Base 3p | 28.0 → 27.9% | 66.7 → 68.5% | 2.1 → 1.1% | 3.3 → 2.5% | 5.6 / 18.6 / −0.4 / 1.0 (24.8) |
| C&K 4p | 65.4 → 68.1% | 30.8 → 30.8% | 2.8 → 1.1% | 1.0 → 0.0% | 14.8 / 7.7 / −0.4 / −2.2 (19.9) |
| C&K 3p | 76.0 → 78.5% | 22.3 → 21.5% | 0.2 → 0.0% | 1.5 → 0.0% | 22.3 / 4.1 / −0.4 / −0.1 (25.9) |

Main effects on the four scales (board bootstrap, 2,000 draws). AME_sym is the win-share gain (pp) of one seat
at a table of otherwise equal seats; it is comparable across n and across opponent strength.

| cell | contrast | log-odds | Elo | AME_sym pp |
|---|---|---|---|---|
| Base 4p | S tuned − generic | +0.354 [+0.259, +0.450] | +61 [+45, +78] | +6.0 |
| Base 4p | S learned − generic | +0.305 [+0.214, +0.400] | +53 [+37, +69] | +5.3 |
| Base 4p | S learned − tuned | −0.049 [−0.138, +0.045] | −9 [−24, +8] | −0.9 |
| Base 4p | P tuned − mcts | +0.338 [+0.269, +0.409] | +59 [+47, +71] | +6.8 |
| Base 3p | S tuned − generic / learned − generic | +0.299 / +0.259 | +52 / +45 | +6.3 / +5.5 |
| Base 3p | P tuned − mcts | +0.409 [+0.351, +0.470] | +71 [+61, +82] | +9.6 |
| C&K 4p | S learned − generic | +0.394 [+0.298, +0.493] | +68 [+52, +86] | +6.7 |
| C&K 4p | P full − room / full − mcts | +0.157 / +0.331 | +27 / +58 | +2.8 / +6.7 |
| C&K 3p | S learned − generic | +0.455 [+0.354, +0.563] | +79 [+62, +98] | +9.3 |
| C&K 3p | P full − room / full − mcts | +0.229 / +0.285 | +40 / +50 | +4.9 / +6.6 |

No S × P interaction contrast excludes 0. The largest is C&K 4p (generic − learned)·(room vs full)
−32 [−68, +4] Elo.

**Per-position setup gains: raw vs opponent-adjusted.** Every Dec 3 factorial used `cyclic_windows`, so each
(cell, position) met exactly 1 opponent set (`mean_top_share` 1.00); the raw per-position tables are
opponent-confounded. Base 4p, P = tuned, `tuned − learned`:

| pick position | raw pp | opponent-adjusted AME_sym pp [95%] |
|---|---|---|
| 0 | −4.8 | −0.4 [−4.3, +4.0] |
| 1 | +0.2 | +1.4 [−2.7, +6.0] |
| 2 | +5.7 | +2.1 [−2.6, +7.5] |
| 3 | +6.7 | +1.8 [−3.3, +8.2] |

The spread over positions is 11.5 pp raw and 2.2 pp adjusted (pooled over P: 8.0 → 2.5 pp). The S × position
Wald test (board bootstrap) gives p = 0.957 (Base 4p), 0.195 (Base 3p), 0.265 (C&K 4p) and 0.758 (C&K 3p). In
C1's balanced design each (cell, position) met 10 opponent sets (top share 0.10), and the raw and adjusted
tables agree: spread 6.8 vs 6.1 pp.

**Dynamics archetypes** (`experiments dynamics`, the same games; win shares here are raw and
opponent-confounded, so read the mechanism columns):

- Base 4p, P = mcts vs tuned (S = learned): MCTS wins by road race (60% of its wins vs 38%) instead of
  army / dev control (17% vs 55%). It discards +1.48 cards/game [+1.14, +1.80] and makes 0.67 fewer 3:1/4:1
  bank trades. "Discard bleed" is its main loss mode (44% vs 31%), and it has more disaster losses
  (+5.7 pp). Base 3p is the same pattern.
- Base 4p, S = learned vs generic (P = tuned): +9.4 pp lead-at-round-12 conversion, −5.7 pp disaster losses and
  −1.46 discards, with the same archetype mix. A better setup gives a steadier economy, not a different strategy.
- C&K 4p: MCTS wins almost only by metropolis rush (92% vs 69% for the full Builder) and rarely by knight /
  defender control (6% vs 21%). "Early city wipe" (barbarians) is the main loss mode for every C&K policy
  (44–52%).

### A2: seat order in 15 homogeneous cells (15,000 games), with the C&K city/settlement split

δ is the pick-position effect in log-odds. L1/L2 are the projections on the orthonormal Legendre vectors (tilt,
U-shape). I_n is the noise-debiased RMS of δ. Board-bootstrap 95% intervals.

| cell | games | raw win % by pick | L1 (tilt) | L2 (U-shape) | I_n Elo | last − first AME_sym pp |
|---|---|---|---|---|---|---|
| Base 3p tuned | 3000 | 37.6 / 31.5 / 30.9 | −0.138 [−0.199, −0.078] | +0.063 [−0.000, +0.123] | 15 | −4.2 [−5.9, −2.4] |
| Base 4p tuned | 3000 | 26.9 / 25.1 / 24.0 / 24.0 | −0.085 [−0.158, −0.014] | +0.033 [−0.039, +0.102] | 6 | −2.1 [−3.9, −0.3] |
| Base 4p MCTS | 1000 | 26.7 / 27.5 / 23.7 / 22.1 | −0.160 [−0.284, −0.022] | −0.050 [−0.168, +0.073] | 12 | −3.4 [−6.2, −0.0] |
| C&K 3p full | 2000 | 31.1 / 33.9 / 35.1 | +0.087 [+0.009, +0.164] | −0.020 [−0.096, +0.057] | 7 | +2.8 [+0.3, +5.3] |
| C&K 4p full | 2000 | 26.5 / 22.6 / 23.9 / 27.1 | +0.028 [−0.056, +0.118] | **+0.141 [+0.051, +0.229]** | 11 | +0.4 [−1.7, +2.9] |
| New Shores 3p | 400 | 34.8 / 30.8 / 34.5 | −0.005 [−0.168, +0.160] | +0.097 [−0.073, +0.283] | 0 | −0.2 [−5.1, +5.2] |
| New Shores 4p | 400 | 25.5 / 26.2 / 25.8 / 22.5 | −0.088 [−0.307, +0.106] | −0.082 [−0.285, +0.118] | 0 | −2.3 [−7.2, +2.7] |
| Four Islands 3p | 400 | 40.5 / 30.8 / 28.7 | −0.242 [−0.410, −0.078] | +0.085 [−0.085, +0.256] | 23 | −7.1 [−11.5, −2.4] |
| Four Islands 4p | 400 | 30.5 / 24.5 / 24.0 / 21.0 | −0.255 [−0.454, −0.065] | +0.043 [−0.158, +0.238] | 18 | −6.3 [−10.4, −2.1] |
| Fog Islands 3p | 400 | 35.5 / 34.0 / 30.5 | −0.107 [−0.275, +0.070] | −0.027 [−0.194, +0.149] | 0 | −3.3 [−8.0, +2.2] |
| Fog Islands 4p | 400 | 31.0 / 25.0 / 22.0 / 22.0 | −0.259 [−0.463, −0.073] | +0.108 [−0.089, +0.312] | 19 | −5.9 [−9.9, −1.4] |
| Oceania 3p | 400 | 42.5 / 31.8 / 25.8 | −0.354 [−0.530, −0.186] | +0.034 [−0.132, +0.212] | 33 | −10.1 [−14.2, −5.6] |
| Oceania 4p | 400 | 31.5 / 26.5 / 22.5 / 19.5 | −0.358 [−0.569, −0.166] | +0.015 [−0.170, +0.218] | 27 | −7.9 [−11.7, −3.6] |
| Through the Desert 3p | 400 | 36.5 / 31.5 / 32.0 | −0.093 [−0.264, +0.076] | +0.067 [−0.096, +0.250] | 0 | −2.9 [−7.7, +2.4] |
| Through the Desert 4p | 400 | 33.5 / 23.2 / 21.8 / 21.5 | −0.312 [−0.517, −0.117] | +0.177 [−0.027, +0.384] | 27 | −7.4 [−11.1, −3.2] |

**3p vs 4p on the same boards** (board-paired; 3p and 4p cells of a mode share board seeds). L1, the scale-free
tilt, is the same at 3 and 4 players in every mode; all six ΔL1 intervals cover 0. The one significant
difference is C&K: ΔL2 (3p − 4p) = −0.161 [−0.275, −0.047], i.e. the U-shape exists only at 4 players. ΔI_n
(Elo) is also null everywhere (Base 3p − 4p +9 [−1, +17]; Through the Desert −27 [−44, +7]).

**KHB mediation with the C&K city/settlement split** (C&K: 2nd placement = city):

| cell | stat | total | mediated by pips (city + settlement) | by resource composition per placement | direct after composition | city vs settlement pips weight |
|---|---|---|---|---|---|---|
| C&K 4p | L2 (U-shape) | +0.141 [+0.036, +0.228] | 18% (+0.026 [+0.016, +0.036]) | 57% (+0.077 [+0.063, +0.092]) | +0.059 [−0.040, +0.141] | 0.108 vs 0.113 |
| C&K 3p | L1 (last-picker edge) | +0.087 [+0.018, +0.152] | −20% (−0.018 [−0.072, +0.030]) | −30% | +0.114 [−0.015, +0.238] | 0.139 vs 0.144 |

So `ck_room_builder_full`'s seat pattern is **not** mediated by city pips:

- City and settlement pips carry equal weight.
- The 4p U-shape is about half explained by *which resources* the first and last pickers get, which
  points at pick adjacency (the last picker places two settlements back to back).
- The 3p last-picker advantage holds despite fewer pips (the pip mediation is negative), so it is not an
  opening-quality effect at all. Study B's C&K 4p fork points to draft (placement) rather than roll order as the
  larger part of the U.

In Base and on the Seafarers maps, the first placement's pips carry the seat tilt: in Base 3p/4p the 1st-placement
weight is 0.145 vs 0.014–0.047 for the 2nd. The placement split absorbs 62% (3p) and the whole (4p) of the Base
tilt. In Four Islands, Fog and Oceania the resource-composition set absorbs 53–104% of L1 (Fog 3p's tilt is not significant).

## Study B: exact post-setup turn-rotation fork

On each board, setup is played once in standard snake order. The end-of-setup state x0 (environment, every
agent's internal state, all random streams) is deep-copied into n branches, and branch r makes seat r roll
first. The dice come from the isolated stream, so the k-th roll is identical in every branch. Each draft seat k
therefore meets every post-setup roll order m exactly once on the same opening. α is the draft effect averaged
over m; β is the tempo effect averaged over k; "standard" is the normal game (m = k). Win share is in pp vs
fair.

| cell (boards × forks) | draft α last−first | tempo β last−first | standard last−first | SS draft / tempo / standard (pp²) | draft Elo (logit, last−first) | tempo Elo | opening features absorb (draft, RMS) |
|---|---|---|---|---|---|---|---|
| Base 3p tuned (250 × 3) | −10.5 [−17.9, −3.3] | −2.1 [−7.3, +2.9] | −14.8 [−25.2, −5.2] | 65 / 4 / 126 | −53 [−93, −17] | −11 [−38, +15] | 61% (placement pips) |
| Base 4p BuildPolicy (200 × 4) | −6.2 [−13.0, +0.9] | −0.2 [−4.5, +4.0] | −5.0 [−15.0, +5.5] | 31 / 2 / 26 | −42 [−89, +6] | −2 [−31, +28] | 51% |
| Base 4p tuned (200 × 4) | −7.1 [−13.4, −0.8] | +2.5 [−2.0, +7.0] | −7.0 [−17.5, +3.0] | 43 / 19 / 58 | −53 [−100, −6] | +16 [−13, +47] | 36% (composition) |
| C&K 4p full (250 × 4) | +2.0 [−4.2, +8.3] | −1.5 [−5.6, +2.4] | +4.0 [−5.2, +13.2] | 16 / 6 / 66 | +13 [−28, +53] | −10 [−38, +17] | 21% |
| New Shores 4p (250 × 4) | −2.1 [−8.1, +4.0] | +2.4 [−1.5, +6.0] | +4.0 [−4.8, +13.2] | 21 / 10 / 38 | −13 [−53, +25] | +17 [−11, +44] | 29% |
| Oceania 4p (250 × 4) | **−14.6 [−20.8, −8.3]** | **−4.5 [−8.4, −1.0]** | −16.0 [−24.8, −7.2] | 121 / 12 / 133 | −101 [−148, −58] | −31 [−59, −7] | **80%** (composition) |

Per-position detail:

- **Base 4p tuned:** α = +2.4 / +3.6 / −1.3 / −4.7 and β = +0.8 / −2.1 / −1.9 / +3.2. The tempo profile is a
  significant U (L2 +0.161 [+0.031, +0.295]): rolling last in round 1 is worth +3.2 pp [+0.6, +5.9].
- **C&K 4p:** α = +0.6 / −0.2 / −3.0 / +2.6 (draft L2 +0.129 [−0.041, +0.297]) and β = +1.6 / −1.9 / +0.2 / +0.1
  (tempo L2 +0.069). The standard game's U (+1.8 / −3.8 / −3.8 / +5.8) is mostly draft (SS 16 vs 6). 250
  boards do not resolve it on their own (all CIs cover 0); Study A2's 2,000-game L2 is the powered estimate.
- **New Shores 4p:** neither component is significant. The point estimates put tempo at about a third of the
  identified seat structure (SS 10 of 31) and draft at two thirds. So the "unexplained 46–60% NS remainder" of
  `seat-order-compression` is not mainly post-setup tempo; a missing network/route representation of the opening
  remains the more likely part (opening features absorb only 29% of NS draft RMS).
- **Oceania 4p (the cliff):** ~90% placement by sum of squares. Draft is −101 Elo first-to-last, tempo −31 Elo
  (first roller +2.5 pp [+0.2, +5.0]). The opening composition features absorb 80% of the draft effect, so
  Oceania's cliff is "the first picker takes the best island start", well represented at x0.
- The interaction γ(k, m) is 0 after noise debiasing in every cell. The draft and tempo effects add up.

## Study C1: balanced-subsets New Shores 4p setup × play factorial (1,440 games)

New Shores 4p on random boards, S ∈ {generic, learned} × P ∈ {greedy, room, mcts}, `balanced_subsets` seating
(360 boards, seed 2026120431). Analysis: `measure decouple --luck` (2,000 draws) and dynamics.

- **Variance shares (raw → debiased):** P 79.3 → 80.6%, S 13.8 → 13.8%, S × P 5.4 → 4.9%, position
  1.5 → 0.8%. Shapley OOF: P 76.8, S 13.7, S × P 6.6, position −0.9 millinats/game (total 96.2).
- **P:** room − greedy +142 Elo [+119, +170] (+12.2 pp AME_sym); mcts − room +41 Elo [+21, +60] (+4.2 pp).
- **S:** learned − generic +66 Elo [+46, +87] (+6.4 pp) on average, but it depends on the play policy:
  - greedy: −10 Elo [−56, +32]
  - room: **+107 Elo [+77, +139]**
  - mcts: +80 Elo [+54, +108]

  The S × P contrast (generic − learned)·(greedy vs room) is +97 Elo [+44, +148]. The learned setup was fitted
  on the room Builder's games, and its value comes with the route policy.
- **Positions:** L1 −0.061 [−0.167, +0.040], L2 +0.076 [−0.027, +0.183], I_n 8 Elo. No S × position effect
  (Wald p 0.24).
- **Luck:** the variance-reduction factor is 1.18× on L1, 1.14× on L2, 1.15× on last−first and 1.13× (median)
  on θ. This matches `compressed-sample-reduction`'s 1.09–1.24×. Luck explains 10.7% of seat-level outcome
  variance.
- **Dynamics:**
  - learned − generic setup under room play: lead-at-round-12 conversion +19.6 pp, disaster losses −16.5 pp,
    new-island VP +0.53/game, longest-road VP −0.18.
  - mcts − room play (S = learned): +0.19 longest-road VP, +4.37 discards/game, −1.64 bank trades, more
    late-award snipes as the main loss mode (34% vs 13%).

## Study C2: 3/4/5/6-player physics grid (paired vs classic)

Random boards (Base board seed 2026120441 for 3p/4p, 19 hexes; 2026120442 for 5p/6p, 30 hexes). Each mode has
two kinds of cell:

- **Homogeneous seat-order cells:** 400 boards; Base `port_route_tuned`, C&K `ck_room_builder_full`.
- **Mixed algorithm-gap cells:** 200 boards, alternating seats, all distinct rotations; Base `port_route_tuned`
  vs BuildPolicy (`builder_factory`), C&K `ck_room_builder_full` vs `ck_room_builder`. 4p/6p lineups A,B,A,B
  have 2 distinct rotations per board (400 games), 3p/5p have n (600 / 1,000 games).

19,200 games, all completed (none errored: the 5–6p classic Builder fix holds over 4,800 classic games).
Contrasts are board-paired when the cells share boards. "Contest scaling" pairs differ in board and n, so those
are independent. Full tables: `work/bias-decoupling-20261204/results/physics-{base,ck}/PHYSICS.md`; numbers in
the JSON.

Algorithm gap (strong − weak, Elo [95%]):

| n | Base tuned − BuildPolicy | C&K full − room |
|---|---|---|
| 3p | +75 [+48, +106] | +27 [+1, +53] |
| 4p | +134 [+98, +173] | +54 [+28, +82] |
| 5p paired | +43 [+21, +66] | +41 [+22, +62] |
| 5p classic | +3 [−20, +26] | −16 [−37, +4] |
| 6p paired | +106 [+73, +140] | +14 [−15, +43] |
| 6p classic | +53 [+18, +90] | +21 [−8, +50] |

The three physical contrasts (A − B, 95% intervals; flow metrics are per seat per game):

| contrast | Base Δ algo gap Elo | C&K Δ algo gap Elo | Base Δ discards (homo) | C&K Δ discards (homo) | Base Δ bank 3:1/4:1 (homo) | C&K Δ bank (homo) | seat inequality (homo ΔL1 / ΔL2) |
|---|---|---|---|---|---|---|---|
| roll window 5pc − 5pp | **−40 [−69, −14]** | **−57 [−88, −29]** | +1.28 [+0.90, +1.67] | −0.08 [−0.32, +0.18] | −0.98 [−1.17, −0.80] | −0.72 [−0.92, −0.54] | all null |
| roll window 6pc − 6pp | **−53 [−98, −4]** | +7 [−32, +45] | +1.99 [+1.59, +2.39] | +0.13 [−0.12, +0.37] | −0.96 [−1.14, −0.79] | −1.00 [−1.21, −0.81] | Base ΔL2 +0.367 [+0.094, +0.666]; rest null |
| contest scaling 5pp − 3p | −32 [−69, +4] | +14 [−17, +47] | −0.60 [−0.98, −0.18] | −1.50 [−1.85, −1.16] | +0.47 [+0.21, +0.72] | +0.07 [−0.21, +0.33] | C&K ΔL2 +0.374 [+0.092, +0.646]; rest null |
| contest scaling 6pp − 4p | −29 [−81, +20] | −40 [−79, +0] | −2.39 [−2.88, −1.91] | −2.72 [−3.05, −2.36] | +0.31 [+0.07, +0.54] | +0.47 [+0.23, +0.70] | null |
| crowding 4p − 3p | +59 [+12, +105]* | +27 [−10, +63]* | +2.33 [+1.85, +2.81] | +1.21 [+0.83, +1.58] | −0.07 [−0.29, +0.17] | −0.24 [−0.47, −0.01] | null |
| crowding 6pp − 5pp | +62 [+23, +102]* | −27 [−63, +10]* | +0.54 [+0.20, +0.88] | −0.00 [−0.25, +0.25] | −0.23 [−0.45, −0.02] | +0.16 [−0.06, +0.38] | null |

\* Odd-vs-even contrast: the mixed tables are 2A+1B / 3A+2B at 3p/5p and 2A+2B / 3A+3B at 4p/6p, so the "crowding"
algorithm-gap change is confounded with table composition. The Base zigzag 75 → 134 → 43 → 106 tracks parity,
not n. Roll-window contrasts compare identical compositions and are clean.

Reading:

1. **Roll window / off-turn building (clean, board-paired):**
   - Classic special building replaces about one bank trade per seat with off-turn builds in both modes.
   - In Base it also raises 7-discards (+1.3 at 5p, +2.0 at 6p). Cards are held through 5–6 rolls instead of
     2.5–3. C&K (city walls, more spend paths) shows no discard change.
   - It removes 40–57 Elo of the planning Builder's edge (Base 5p and 6p, C&K 5p).
   - It does not change seat inequality detectably; Base 6p's L2 (U-shape) is the one exception, and it is a
     single test.
2. **Contest scaling at matched hex density:** games are 7–11 rounds shorter. Discards fall because each seat
   rolls fewer windows, and bank trades rise slightly. There is weak evidence that the algorithm gap shrinks
   with more contestants (Base −32 and −29, C&K −40 at 6p, all CIs touching 0).
3. **Crowding on a fixed board:** more discards (+2.3 Base 4p vs 3p) and shorter games. The gap change is not
   identified (composition, above).
4. **Seat inequality across n:** at 400 boards per cell the debiased I_n is 0–22 Elo with ±20–40 Elo intervals.
   No contrast of I_n excludes 0. Player count is not a large lever on seat bias in these bots; resolving
   ±10 Elo needs about 4× the boards.

## Caveats

- Study B forks share the opening and the dice, so they answer "same opening, who rolls first". The bots were not
  trained for a rotated first roller, but nothing in their observations marks the change: the state is a legal
  Catan state with a different first player.
- C&K, New Shores and Oceania forks have 250 boards, enough for Oceania's −15 pp draft effect but not for C&K's
  ±3 pp pattern. A2's 2,000-game estimates are the powered ones for C&K.
- KHB shares are unstable whenever the total effect's interval covers 0 (some printed shares exceed ±100%).
  Read them only where the total is clearly non-zero (the rows quoted above).
- Study C2's 400 / 200 boards per cell resolve flow metrics and algorithm gaps, not seat inequality: 24
  seat-inequality contrasts with 2 nominally significant is about what chance gives.
- AME_sym converts a log-odds effect at a reference table of otherwise equal seats. It is not the win-rate change
  against the specific opponents in a run.
