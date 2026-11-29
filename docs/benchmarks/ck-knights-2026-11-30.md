# C&K knights: chasing the robber (2026-11-30)

Status: **official runs complete**. Round 1 primary PASS (`chase` vs room); round 2 primary null
(`chase_safe2` vs `chase`). 30 November 2026. Branch `overnight-ck-knights` (from main
6a9ac97); the runs used commit 3003aed. Nothing is promoted.

## Question

The Base + C&K room Builder never moves a knight, never chases the robber
and never displaces by movement: `move_knight`, `displace_knight` and
`chase_token` all score a flat −0.5 (bot-action-coverage audit, 2026-10-19).
In C&K an active knight on a corner of the robber's hex can chase it away,
after the first barbarian attack; its owner then places the robber as on a
7 and steals, and the knight becomes inactive (one grain reactivates it, in
the same turn if wanted). Is a robber chase worth taking, and does it cost
barbarian defence?

## Availability (exploratory, `scripts/ck_knight_availability.py`)

50 games, 4 × `ck_room_builder`, seeded random boards, 200 seat-games.
Counts are a seat's own action-phase turns (a turn counts once).

| Per seat-game | Mean turns | Seat-games with any |
|---|---|---|
| Own turns | 21.96 | 100% |
| After the first attack | 18.91 | 100% |
| Robber on a numbered hex touching an own building | **7.87** | 97% |
| … and an own knight on that hex | 2.83 | 67% |
| … and a robber chase legal | **1.68** | 57% |
| Any chase legal | 2.08 | 61% |
| `move_knight` legal | 5.12 | 81% |
| `displace_knight` legal | 0.05 | 2% |
| Chases / moves / displacements taken | 0 / 0 / 0 | 0% |

The robber sits on the seat's own production on about a third of its turns,
and a chase is legal on about 1.7 turns per seat-game. Displacement by
movement is almost never legal (rival knights rarely sit on our knights'
road network next to a weaker one), so part (b) of the brief (moving knights
to block or displace) was not built; see "Next".

## Arm: `knight_policy` (ExpansionBuilder option, default `'none'`)

- `'none'`: the behaviour before this branch (every knight move and chase −0.5).
- `'chase'`: when the robber's hex blocks more of this seat's production than
  rivals' (`robber_block < 0`, own cards counted twice, after the first attack),
  a chase to the hex the bot's normal 7 (`move_token` scoring, `legacy` in the
  room) would pick scores its gain — the block released plus the new hex's
  block and steal, in `robber_block` units (about cards) — minus `CHASE_COST`
  = 1 (the grain to reactivate). When an attack is ≤ 2 steps away, the seat
  holds no grain and the chase leaves its active strength below its cities,
  `CHASE_DEFENSE_COST` = 3 more. A positive score beats `end_turn`; the chase
  uses no resources, so it is simply taken during the turn. The bot's normal
  activation rule reactivates the knight when its strength falls below its
  cities. The pirate is never chased.
- `'chase_safe'`: `'chase'`, but never a chase that leaves strength below
  cities with no grain when an attack is ≤ 4 steps away.
- `'chase_activate'`: `'chase'` plus activating an inactive knight on a
  blocking robber's hex (worth half the release, minus the grain).
- `'chase_any'`: `'chase'` wherever the robber stands, whenever gain > cost.

Factories `builder_models.ck_room_builder_chase{,_safe,_activate,_any}`: the
room Builder (learned setup, `choice_policy='aqueduct'`) plus the option.
`knight_policy='none'` keeps whole-game traces identical to the room Builder
(`tests/test_ck_knights.py`); the room `ck_room_builder` behaviour hash is
unchanged, `d9d362345d20` on `base4p-ck-v1-24a84c99` (the ad hoc bank has no
chase positions, so the arm hashes the same there too).

## Pilot (exploratory)

2v2 vs `ck_room_builder`, 100 random boards × 4 rotations = 400 games each,
the same boards (seed 2026113001). Arm − control per seat-game, board bootstrap.

| Arm | Win share | Chases | Rolls robber on own hex | Cards blocked | Cities lost | Inactive strength at attacks |
|---|---|---|---|---|---|---|
| `chase` | **+3.25pp [−0.5, +7.0]** | 0.98 | −5.3 | −1.5 | +0.034 [+0.004, +0.064] | +0.33 |
| `chase_activate` | +3.0pp [−1.0, +6.75] | 0.99 | −5.3 | −1.5 | +0.037 | +0.33 |
| `chase_safe` | +1.5pp [−1.75, +4.75] | 0.80 | −4.2 | −1.0 | +0.005 [−0.03, +0.04] | +0.14 |
| `chase_any` | +1.75pp [−2.25, +5.5] | 1.41 | −5.8 | −1.5 | +0.047 | +0.41 |

`chase_activate` almost never adds an activation (same as `chase`), and
`chase_any`'s extra chases do not help, so both are dropped. `chase` is the
primary arm; `chase_safe` runs as a secondary on the same boards to price the
defence trade-off (it closes the cities-lost gap but chases less).

## Pre-registered evaluation (written before the official runs)

- **Primary.** `experiments/specs/ck-knights-chase-4p-2026-11-30.json`:
  `ck_room_builder_chase` × 2 vs `ck_room_builder` × 2, 1000 random boards ×
  4 rotations = 4000 games, fresh seed 2026113010. Statistic: arm − control
  win share per seat-game, 95% board-clustered bootstrap (10,000 draws,
  `scripts/ck_knights_compare.py`). **PASS if the CI's lower bound is above 0
  and the defence guard holds.**
- **Defence guard** (primary run, point estimates per seat-game): cities lost
  arm − control ≤ +0.05, and Defender awards arm − control ≥ −0.05.
- **Mode guard.** `experiments/specs/ck-knights-chase-3p-2026-11-30.json`:
  3-player Base + C&K, `ck_room_builder_chase` × 1 vs `ck_room_builder` × 2,
  500 boards × 3 rotations = 1500 games, seed 2026113030. Holds if arm −
  control win share (point estimate) ≥ −2.0pp.
- **Secondary (no PASS claim).**
  `experiments/specs/ck-knights-chase-safe-4p-2026-11-30.json`: `chase_safe`
  on the primary's boards and seeds. Reported: chases per game, rolls with
  the robber on own production, cards blocked, steals, activations, cities
  lost, barbarian defence (strength contributed at attacks), inactive
  strength at attacks, Defender awards, final VP.
- Nothing is promoted; the user decides.

## Results

Run directories `work/overnight-ck-knights/runs/ck-knights-*-2026-11-30` (not committed), all three
**official** (clean `src/`, committed specs, commit 3003aed). Integrity: 4000 + 1500 + 4000 completed, 0
truncated, 0 errored, every box score ok, 0 unattributed cards. Comparisons: `scripts/ck_knights_compare.py`
(board bootstrap, 10,000 draws), JSON next to the runs (`cmp-*.json`).

**Primary: PASS.** `ck_room_builder_chase` 25.75% vs `ck_room_builder` 24.25% (4000 games, 1000 boards):
**+1.5pp [+0.35, +2.6]**. Defence guard holds: cities lost +0.041 (≤ +0.05), Defender awards −0.022
(≥ −0.05). **Mode guard holds:** 3 players, 35.4% vs 32.3%, +3.1pp [+0.5, +5.7] (1500 games).

Per seat-game, arm − control [95% board bootstrap]:

| | `chase` 4p | `chase` 3p | `chase_safe` 4p (secondary) |
|---|---|---|---|
| Win share | **+1.5pp [+0.35, +2.6]** | +3.1pp [+0.5, +5.7] | +2.0pp [+0.9, +3.1] |
| Final VP | +0.08 [+0.01, +0.14] | +0.31 [+0.17, +0.45] | +0.12 [+0.05, +0.18] |
| Chases per seat-game | 0.98 | 1.45 | 0.78 |
| Rolls with the robber on own production | 32.6 vs 37.4: −4.7 [−5.1, −4.4] | −9.2 [−9.9, −8.5] | −3.7 [−4.1, −3.4] |
| Cards blocked | −1.21 [−1.34, −1.08] | −2.22 | −0.96 |
| Robber steals made | +1.00 | +1.49 | +0.79 |
| Knight activations | +0.77 | +1.24 | +0.66 |
| Cities lost | 0.776 vs 0.735: +0.041 [+0.029, +0.052] | +0.028 [+0.006, +0.049] | +0.010 [−0.001, +0.020] |
| Strength contributed at attacks | −0.21 [−0.29, −0.13] | −0.10 [−0.25, +0.04] | −0.13 [−0.20, −0.05] |
| Inactive strength at attacks | +0.35 [+0.29, +0.40] | +0.45 | +0.17 |
| Defender awards | −0.022 [−0.044, +0.001] | +0.019 | −0.026 [−0.048, −0.004] |

Reading:
- Chasing is a real but small gain: about one chase per seat-game takes the robber off our production for
  ~4.7 fewer rolls, saves ~1.2 blocked cards and adds one steal. It is the first time the bots use knights
  for anything but barbarian defence.
- Defence pays a small, measurable price: chasing knights are sometimes not reactivated before the next
  attack (+0.35 inactive strength), so cities lost rise by 0.04 per seat-game (within the pre-registered
  margin). `chase_safe` cuts that to +0.01 (CI touches 0) and still chases 0.78 times; on the same boards
  and dice it scored +2.0pp [+0.9, +3.1]. It was a secondary arm with no PASS claim and the two arms were
  not compared head to head, so treat "`chase_safe` ≥ `chase`" as a lead, not a result.
- The ad hoc fingerprint bank has no chase positions, so the arms share the room Builder's behaviour hash
  `d9d362345d20`; their chases are visible in the box scores (`knights.chases`) and the replays.

## Review

Codex review (`--base 6a9ac97`, gpt-5.6-sol), run while the official games played: no finding on the
default or on `chase`; two P2s on the variants.
- `chase_activate`: when several knights are inactive and the normal activation score beats the chase
  value, every activation scored alike and the RNG could activate a knight away from the robber. Fixed after
  the official runs (the adjacent knight gets +1e-6 when its chase value is positive); the arm was only
  piloted, so no official number changes. `none` and `chase` are untouched by the fix.
- `chase_safe` (and `chase`): the chase is allowed when the seat holds a grain, but that grain is not
  reserved; a later purchase in the same turn can spend it and leave the knight inactive before an attack.
  Not changed, so the official numbers describe the code that ran; it is a known limitation and the obvious
  next refinement (reactivate right after the chase near an attack).

## Round 2: `chase_safe2` (pre-registered before its runs)

The coordinator asked for the Codex `chase_safe` P2 to be fixed in a new arm and tested head to head.
`knight_policy='chase_safe2'` (factory `ck_room_builder_chase_safe2`): `chase_safe`'s gate, plus the
Builder remembers the knight that chased this turn and, when an attack is at most `SAFE_DISTANCE` (4) steps
away, activating that knight scores `REACTIVATE_SCORE` = 100, above every purchase. So the grain is spent on
it first, in the same turn, before a later purchase can take it. The other arms are unchanged: whole-game
traces of `ck_room_builder`, `chase`, `chase_safe` and `chase_any` on 3 seeds hash the same at 81d5d68 and
after the change. Test: `test_chase_safe2_reactivates_the_chasing_knight_before_an_attack`. Smoke check:
30 games, 1.0 chases per seat-game. No pilot vs `chase` was run.

- **Primary.** `experiments/specs/ck-knights-safe2-vs-chase-4p-2026-11-30.json`: `chase_safe2` × 2 vs
  `chase` × 2, 1000 random boards × 4 rotations = 4000 games, fresh seed 2026113050. Statistic: arm −
  control win share per seat-game, board bootstrap (`scripts/ck_knights_compare.py`). **PASS if the CI
  lower bound is above 0; otherwise `chase` stays the promotion candidate.**
- **Secondary.** `experiments/specs/ck-knights-safe2-vs-room-4p-2026-11-30.json`: `chase_safe2` × 2 vs
  `ck_room_builder` × 2, 750 boards × 4 = 3000 games, seed 2026113060. Reported: win share with CI and
  the defence guards (cities lost ≤ +0.05, Defender awards ≥ −0.05 per seat-game, point estimates).
- Nothing is promoted.

### Round 2 results

Both runs **official** (commit 1625313). Integrity: 4000 + 3000 completed, 0 truncated, 0 errored, every box
score ok. Comparisons in `runs/cmp-safe2-vs-{chase,room}.json`.

**Primary: FAIL (null).** `chase_safe2` 24.86% vs `chase` 25.14% (4000 games, 1000 boards):
**−0.3pp [−1.3, +0.7]**. The CI's lower bound is below 0, so by the pre-registered rule `chase` stays the
candidate.

**Secondary, `chase_safe2` vs the room Builder** (3000 games, 750 boards): 25.28% vs 24.72%, **+0.6pp
[−0.7, +1.9]**. The defence guards hold: cities lost −0.001 [−0.013, +0.010] (≤ +0.05) and Defender awards
−0.017 [−0.042, +0.007] (≥ −0.05).

Per seat-game, arm − control [95% board bootstrap]:

| | `chase_safe2` vs `chase` | `chase_safe2` vs room |
|---|---|---|
| Win share | −0.3pp [−1.3, +0.7] | +0.6pp [−0.7, +1.9] |
| Final VP | +0.02 [−0.04, +0.07] | +0.07 [−0.00, +0.14] |
| Chases | 0.84 vs 1.04 | 0.73 |
| Rolls with the robber on own production | +0.9 [+0.7, +1.2] | −3.6 [−3.9, −3.2] |
| Cards blocked | +0.22 | −0.93 |
| Steals made | −0.23 | +0.74 |
| Cities lost | −0.031 [−0.040, −0.022] | −0.001 [−0.013, +0.010] |
| Strength contributed at attacks | +0.15 [+0.09, +0.21] | −0.08 [−0.16, −0.00] |
| Inactive strength at attacks | −0.29 [−0.34, −0.24] | +0.10 [+0.05, +0.15] |
| Defender awards | +0.014 [−0.004, +0.032] | −0.017 [−0.042, +0.007] |

Reading:
- The fix works on defence. Against `chase`, `chase_safe2` loses 0.031 fewer cities per seat-game, and its
  knights stand inactive at attacks 0.29 strength less often. Against the room Builder, the cities-lost
  difference is ~0.
- It buys that by chasing about 20% less, so the robber blocks it more often. In win share the two effects
  cancel: there is no difference from `chase`.
- Against the room Builder, `chase_safe2` (+0.6pp, CI includes 0) looks weaker than `chase` did in round 1
  (+1.5pp [+0.35, +2.6]) and than `chase_safe` (+2.0pp [+0.9, +3.1]). These are different board sets,
  though, and the head-to-head result says `chase` and `chase_safe2` are equal within ±1pp. The round-1
  `chase_safe` estimate looks optimistic.

**Recommendation.** Promote `chase`, if anything: it is the only arm that passed a pre-registered test
against the room bot (+1.5pp [+0.35, +2.6]). Its cities-lost cost of +0.04 per seat-game is inside the
guard. Choose `chase_safe2` instead if losing cities matters more in the room than a small win-share
difference that is not measurable here. The user decides.

Codex review, round 2 (`--commit 1625313`): one P2. Under `defense_policy='threat'` the threat-scoring
return came before the reactivation override, so with several inactive knights a different knight could
take the reserved grain. No factory combines the two (the evaluated arm uses `'own'`). Fixed after the
runs: the override now comes first. Whole-game traces of `ck_room_builder`, `chase`, `chase_safe`,
`chase_any` and `chase_safe2` on 3 seeds are identical before and after the fix, so the official results
stand.

## Next

- Head to head `chase_safe` vs `chase`, or straight to a promotion run of `chase_safe` vs the room Builder,
  with the grain reserved after a chase near an attack (the Codex P2).
- Transfer to the room MCTS (its Builder base gets the option, as `ck_room_mcts_aqueduct` did) and to combined
  Seafarers + C&K rooms (pirate chases are not scored yet).
- Knight movement (brief part b) was not built: displacement is legal on 0.05 turns per seat-game, and a move
  makes the knight inactive (a grain plus a turn) before it can chase, so a move-then-chase plan is unlikely
  to pay; blocking rival expansion with knights would need a contested-site model.
