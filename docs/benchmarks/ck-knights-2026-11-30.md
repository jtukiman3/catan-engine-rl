# C&K knights: chasing the robber (2026-11-30)

Status: pre-registered; official runs pending. Branch `overnight-ck-knights` (from main 6a9ac97).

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

Pending.
