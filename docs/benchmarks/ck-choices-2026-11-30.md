# C&K mandatory choices: 7-discards, city loss, progress discard, discard-risk spending

Status: pre-registered 30 November 2026 (this section committed before any official run). Branch
`overnight-ck-choices`; **nothing is promoted**; the room bots are unchanged.
Reference: `ck-leaks-2026-11-25.md` (leak sizes; Aqueduct need-pick, now the room default).

## Question

The C&K leak diagnosis left four untried fixes on the room Builder (`ck_room_builder`: learned setup + checkpoint
Builder, `choice_policy='aqueduct'`). Does fixing them win more games?

1. **7-discards by need** (`choice_policy='need'` = Aqueduct pick + discard). Existed since 2026-11-25; piloted
   once at 80 games (−1.3pp for the discard half alone), never run officially.
2. **Which city to lose to the barbarians** (`city_loss_policy='production'`, new). Legacy scores every
   `choose_city_loss` template 0.1, so the pick is random. New: lose the city with the fewest pips; a walled
   city counts `WALL_PIPS` = 1.5 pips more (its wall is lost with it). Metropolises are never candidates.
3. **Which progress card to discard at the limit** (`progress_discard_policy='rank'`, new). Legacy: random.
   New: drop the card ranked lowest by measured benefit per play (`expansion_cards.CARD_RANK`, the Spy's ranking).
4. **Pre-emptive spending against 7-discards** (`hand_risk`, new, float). In the action phase each build that spends
   cards (settlement, city, paid route, knight build/promotion/activation, wall, improvement) also scores
   `hand_risk ×` the cards it saves from the expected 7-discard before this seat's next action phase. The model:
   one roll per seat, each a 7 with probability 1/6; before the first 7 the hand grows by the seat's expected income
   per roll; over the limit (7 + 2 per own wall) a 7 takes half the hand. Maritime trades get no credit.

All are `ExpansionBuilder` options, default off; `tests/test_ck_choices.py` checks a whole 4-player C&K game is
action-identical with the options explicitly off.

## Pilots (not evaluations)

Each arm ×2 vs `ck_room_builder` ×2, 100 random boards × 4 rotations = 400 games, seed 2026113010
(specs `experiments/specs/ck-choices-pilot-*-2026-11-30.json`). Leak metrics per seat-game, arm / control
(`scripts/ck_leaks.py`).

| Arm | Win diff [95% CI] | Resources discarded to 7 | Commodities discarded | Cities lost | Progress discarded | Defender VP | Turns ending over limit |
|---|---|---|---|---|---|---|---|
| discard by need | +2.25 [−1.5, +6.0] | 8.05 / 8.14 | 1.14 / 0.74 | 0.77 / 0.77 | 0.13 / 0.16 | 0.66 / 0.64 | 0.97 / 1.05 |
| city loss | −1.25 [−3.0, +0.25] | 8.29 / 8.31 | 0.60 / 0.62 | 0.73 / 0.73 | 0.24 / 0.22 | 0.68 / 0.65 | 1.01 / 1.04 |
| progress discard | 0.0 [−1.75, +1.75] | 8.38 / 8.35 | 0.64 / 0.63 | 0.72 / 0.72 | 0.21 / 0.24 | 0.68 / 0.67 | 1.02 / 1.01 |
| hand_risk 0.5 | −0.25 [−4.0, +3.75] | 6.99 / 7.99 | 0.59 / 0.60 | 0.62 / 0.62 | 0.20 / 0.20 | 0.77 / 0.60 | 0.62 / 0.94 |
| hand_risk 1.0 | −0.25 [−4.5, +4.0] | **5.69 / 8.27** | 0.58 / 0.66 | 0.58 / 0.56 | 0.23 / 0.20 | 0.93 / 0.51 | 0.40 / 0.99 |

Reading: the discard rule keeps resources and drops commodities instead (it does not reduce the count; the count is
set by hand size). City loss and progress discard are rare decisions (≈0.7 and ≈0.2 per seat-game, and a choice
only exists with two or more plain cities / distinct cards), so their counts cannot move; only the choice changes.
`hand_risk` 1.0 closes 31% of the 7-discard leak and nearly doubles Defender VP (spending goes into knights), but
the win rate does not move in the pilot.

## Pre-registered evaluation (written before the official runs)

Control everywhere: `ck_room_builder` (the current Base + C&K room Builder). Random boards, 13 VP, paired turns,
domestic trade on. Statistic: arm − control win share per seat-game, 95% board-clustered bootstrap (10,000 draws,
`scripts/ck_leaks_compare.py`). Fresh seeds, not the pilot's.

- **Primary.** `ck_room_builder_choices` = need-aware 7-discards (with the Aqueduct need-pick) + lowest-production
  city loss + lowest-ranked progress discard, ×2 vs control ×2, 1000 boards × 4 rotations = 4000 games, seed
  2026113030 (`ck-choices-primary-2026-11-30.json`). **PASS if the CI lower bound > 0.** `hand_risk` is not in
  the primary: its pilot moved the leak but not the win rate, and it changes spending, not a mandatory choice.
- **Guard.** 3 players: `ck_room_builder_choices` ×1 vs control ×2, 600 boards × 3 rotations = 1800 games, seed
  2026113060. **Holds if the CI lower bound > −3pp.** Promotion needs PASS and the guard holding.
- **Secondary (reported, no pass rule).** `ck_room_builder_hedge1` (hand_risk 1.0 alone) and
  `ck_room_builder_choices_hedge` (combined + hand_risk 1.0), each ×2 vs control ×2, 1000 boards × 4, seeds
  2026113040 / 2026113050. Leak metrics for every run: cards discarded to 7s, cities lost, progress cards discarded,
  Defender VP, turns ending over the limit.
- **Leave-one-out, only if the primary passes.** Combined-minus-one ×2 vs combined ×2, 600 boards × 4, seeds
  2026113070-72. A piece is credited if removing it loses (CI upper bound < 0).
- Nothing is promoted by this branch; promotion is the user's call.

## Results

Run directories `work/ck-choices/runs/official-{primary,guard3p,hedge,choices-hedge}` (not committed), spec
commit 316803c, clean tree. Every game completed (0 excluded); leak re-analysis had 0 failures.

| Run | Games (boards) | Arm | Control | Difference [95% CI] | Rule |
|---|---|---|---|---|---|
| **Primary** combined choices | 4000 (1000) | 25.6% | 24.4% | **+1.12pp [−0.05, +2.30]** | **FAIL** (lower bound ≤ 0) |
| Guard, 3 players (1 arm vs 2 control) | 1800 (600) | 32.8% | 33.6% | −0.75pp [−2.83, +1.25] | holds (> −3pp) |
| Secondary: hand_risk 1.0 alone | 4000 (1000) | 24.8% | 25.2% | −0.48pp [−1.65, +0.70] | no rule |
| Secondary: combined + hand_risk 1.0 | 4000 (1000) | 25.7% | 24.3% | +1.35pp [+0.08, +2.62] | no rule |

Leak metrics per seat-game, arm / control:

| | Primary (combined) | hand_risk 1.0 alone |
|---|---|---|
| Resources discarded to 7s | 8.05 / 8.60 | **5.83 / 8.65** |
| Commodities discarded to 7s | 1.14 / 0.71 | 0.64 / 0.80 |
| Cities lost | 0.76 / 0.75 | 0.57 / 0.56 |
| Progress cards discarded | 0.17 / 0.20 | 0.20 / 0.18 |
| Defender VP | 0.64 / 0.62 | **1.00 / 0.50** |
| Turns ending over the limit | 1.00 / 1.05 | 0.39 / 1.02 |
| Bank cards given | 31.7 / 31.6 | 29.7 / 32.3 |
| Mean final VP | 8.43 / 8.30 | 8.42 / 8.51 |

The city-loss and progress-discard counts cannot move (the decisions change *which* city or card, not how many).
The need-aware discard trades resource discards for commodity discards (total 9.19 vs 9.31).

## Verdict

- **Primary FAIL.** The three mandatory-choice fixes together are at most a small gain (+1.1pp, CI touching 0).
  Leave-one-out was conditional on a pass and was not run. The 3-player guard holds.
- **hand_risk** closes about a third of the 7-discard leak (8.65 → 5.83 cards) and doubles Defender VP, but wins
  nothing (−0.5pp [−1.7, +0.7]): the cards saved are spent on low-value knights, so the leak is mostly cosmetic.
- The combined + hand_risk secondary has a CI just above 0 (+1.35pp [+0.08, +2.62]), but it had no pre-registered
  rule and is one of several comparisons, so it is not evidence for promotion. At best it says hand_risk does no
  harm on top of the choices.
- **Not recommended for promotion.** The 7-discard and choice leaks are real in card counts but are not where the
  room Builder loses games.

Review: Codex (`--base 6a9ac97`) reported no findings. Tests: `tests/test_ck_choices.py`, `test_ck_leaks_arms.py`,
`test_ck_room_setup.py`, `test_expansion_builder.py`, `test_expansion_cards.py` pass.

Next, if any: a confirmatory run of combined + hand_risk with a fresh seed would settle whether the +1pp is real;
otherwise C&K Builder gains are more likely in build/plan choices than in these mandatory picks.

## Confirmatory run (pre-registered before running)

Spec `experiments/specs/ck-choices-confirm-2026-11-30.json`: `ck_room_builder_choices_hedge` (combined choices +
hand_risk 1.0) ×2 vs `ck_room_builder` ×2, 4 players, 1000 random boards × 4 rotations = 4000 games, fresh seed
2026113080 (unused by any earlier run). Same statistic. **PASS if the CI lower bound > 0.** The 3-player guard
above was run on the combined arm without hand_risk and is not repeated.

### Result

Run `work/ck-choices/runs/official-confirm` (status official: clean src/, committed spec 2f3ecd6). 4000 completed,
0 excluded. `ck_room_builder_choices_hedge` 25.96% (2077 / 8000 seat-games) vs `ck_room_builder` 24.04%
(1923 / 8000): **+1.92pp [+0.60, +3.20]**, 1000 boards. **PASS.**

Reading: two independent 4000-game samples now put combined choices + hand_risk 1.0 at +1.35pp and +1.92pp
(pooled ≈ +1.6pp). The gain is small but replicated. hand_risk alone was −0.5pp [−1.7, +0.7] and the choices
alone +1.1pp [−0.05, +2.3], so most of the effect appears to come from the choices, with hand_risk at least
not hurting; this split is not separately established.

Caveats before promotion: the 3-player guard was run on the combined arm *without* hand_risk (−0.75pp
[−2.83, +1.25]); combined + hand_risk has no 3-player guard. Combined (Seafarers + C&K) rooms and the room MCTS
are untouched and unmeasured.

**Recommendation:** promoting `ck_room_builder_choices_hedge` options (choice_policy='need',
city_loss_policy='production', progress_discard_policy='rank', hand_risk=1.0) to the Base + C&K room Builder is
reasonable; the user decides. A 3-player guard of exactly this arm first would close the remaining gap.

## 3-player guard of the confirmed arm (pre-registered before running)

Spec `experiments/specs/ck-choices-guard3p-hedge-2026-11-30.json`: `ck_room_builder_choices_hedge` ×1 vs
`ck_room_builder` ×2, 3 players, 600 random boards × 3 rotations = 1800 games, fresh seed 2026113090. Same
statistic. **Holds if the CI lower bound > −3pp.**

### Result

(Filled in on `overnight-ck-choices`, d33460b.) Arm 33.56% vs control 33.22%: **+0.33pp [−2.08, +2.75]**.
**Guard holds.**

## Stacking test: choices + hand_risk + knight chase (pre-registered before running; branch overnight-ck-stack)

Branch `overnight-ck-stack` = `overnight-ck-choices` merged with `overnight-ck-knights` (7de55b2, adds
`knight_policy`; conflicts resolved keeping both option sets). Factory `ck_room_builder_stack` =
`ck_room_builder_choices_hedge` + `knight_policy='chase'` (chase alone: +1.5pp PASS,
`ck-knights-2026-11-30.md`). Spec `experiments/specs/ck-stack-2026-11-30.json`: stack ×2 vs `ck_room_builder` ×2,
4 players, 1000 random boards × 4 rotations = 4000 games, fresh seed 2026113095. Same statistic. **PASS if the CI
lower bound > 0.** Also reported: whether the point estimate is ≥ +2pp (rough additivity check: choices_hedge
≈ +1.6pp pooled, chase +1.5pp).

### Result

Run `work/ck-stack/runs/official-stack` (official: clean src/, spec commit 3934a2b), 4000 completed, 0 excluded.
`ck_room_builder_stack` 26.81% (2145 / 8000) vs `ck_room_builder` 23.19% (1855 / 8000): **+3.63pp
[+2.35, +4.93]**, 1000 boards. **PASS**, and the estimate is **≥ +2pp** (roughly the sum of the two parts,
+1.6 and +1.5pp: they stack about additively).

(The 3-player guard of choices_hedge above was filled in on `overnight-ck-choices`, d33460b: +0.33pp
[−2.08, +2.75], holds. The stacked arm has no 3-player guard of its own; chase alone had +3.1pp at 3 players.)

Recommendation: the stacked options (choice_policy='need', city_loss_policy='production',
progress_discard_policy='rank', hand_risk=1.0, knight_policy='chase') are the strongest Base + C&K room Builder
candidate measured; promotion is the user's call, ideally after a 3-player guard of exactly this arm.

## 3-player guard of the stacked arm (pre-registered before running)

Spec `experiments/specs/ck-stack-guard3p-2026-11-30.json`: `ck_room_builder_stack` ×1 vs `ck_room_builder` ×2,
3 players, 600 random boards × 3 rotations = 1800 games, fresh seed 2026113097. Same statistic. **Holds if the CI
lower bound > −3pp.**

### Result

Run `work/ck-stack/runs/official-guard3p` (official: clean src/, spec commit 32fd286), 1800 completed, 0 excluded.
`ck_room_builder_stack` 37.89% (682 / 1800) vs `ck_room_builder` 31.06% (1118 / 3600): **+6.83pp
[+4.25, +9.42]**. **Guard holds** (and the arm wins at 3 players too).

## Review of the stack branch (Codex, `--base 6a9ac97`)

Two P2 findings, both in the knight-chase code from `overnight-ck-knights`; none in the choices/hand_risk code or
the merge.

1. **Chase destination ties (real, fixed after measurement in ae05951).** `chase_plan` values the chase at the
   first hex with the best normal-7 score, but when several hexes tie the RNG could execute another one, whose own
   gain differs. Fix: tied non-planned hexes rank 1e-9 lower, so the valued destination is the one executed. Size,
   60 stack-vs-room games replayed before/after: 16 of 173 chase-eligible decisions had a tie; 3 of 108 chases
   went to a non-planned hex before the fix, 0 after; 3 of 60 game traces differ (1 winner changes); the
   take-or-skip decision never changes. The official results above were measured *before* this fix.
2. **`chase_activate` + `defense_policy='threat'` (real, not fixed).** The threat branch returns before the
   chase-activation preference. No measured arm combines them (stack uses `chase` with `defense_policy='own'`);
   left for the knights branch.

Tests after the fix: `test_ck_knights`, `test_ck_choices`, `test_ck_room_setup`, `test_expansion_builder` pass.
