# C&K full stack: do the ck-stack options and the Monopoly rule add up? (2 December 2026)

Branch `ck-full-stack` = `ck-progress-rule` (3a6d3cb) merged with `overnight-ck-stack` (51122c0). Nothing is
promoted; `ck_room_builder` (the Base + C&K room default) is unchanged.

## Question

Two C&K Builder improvements passed separately, both against the same control, `ck_room_builder` (learned setup
+ checkpoint Builder + `choice_policy='aqueduct'`, the room default):

- `ck_room_builder_monopoly` (`monopoly_policy='holdings'`): +3.3pp [+2.2, +4.4] at 4 players, +3.9pp at 3
  (`ck-progress-rule-2026-12-02.md`).
- `ck_room_builder_stack` (need-aware 7-discards, lowest-production city loss, lowest-ranked progress discard,
  `hand_risk` 1.0, `knight_policy='chase'`): +3.63pp at 4 players, +6.83pp at 3 (`ck-choices-2026-11-30.md`).
  Its arm was built on the same room Builder (`_ck_room_builder_options`, learned setup, Aqueduct need-pick via
  `choice_policy='need'`), so both gains are measured against the same base.

The two touch different decisions (Monopoly targets vs discards, city loss, spending and knights), so they could
add up to about +7pp. Do they?

## Merge

The conflicts were only side-by-side additions in `ExpansionBuilder.__init__` / `load` / `choose_action` and in
`builder_models.py`; they were resolved by keeping both sets. `monopoly_policy` is now the last constructor
keyword (all callers pass it by name). Defaults are unchanged (`monopoly_policy='legacy'`, `knight_policy='none'`,
`hand_risk=0.0`, `city_loss_policy`/`progress_discard_policy='legacy'`). Tests: the explicit-off trace test now
also passes `knight_policy='none'` and `monopoly_policy='legacy'`; `test_full_stack_factory_sets_every_option`
checks the full arm has every option and that the monopoly and stack arms keep theirs separate.

New factory `builder_models.ck_room_builder_full` = `ck_room_builder_stack`'s options + `monopoly_policy='holdings'`.

## Pre-registered evaluation (written before any official run)

All: Base board + C&K, random boards, 13 VP, paired turns, domestic trade on, rust backend, 2 workers, all seat
rotations. Statistic: arm − control win share per seat-game, 95% board-clustered bootstrap (10,000 draws,
`scripts/ck_full_stack_compare.py RUN ARM CONTROL`). Specs written by `scripts/ck_full_stack_specs.py`.

- **Primary (4p).** `experiments/specs/ck-full-stack-4p-2026-12-02.json`: `ck_room_builder_full` × 2 vs
  `ck_room_builder` × 2, 1000 fresh random boards × 4 rotations = 4000 games, seed 2026120571. **PASS if the CI
  lower bound is above 0.** Key question: is the point estimate larger than +3.3pp (monopoly alone)? Stacking
  reads as "additive" if it is near +7pp, "partial" if clearly above +3.6pp but below that, "no stacking" if not
  above the larger single gain (+3.6pp).
- **Increment (4p).** `experiments/specs/ck-full-stack-vs-monopoly-4p-2026-12-02.json`: `ck_room_builder_full` × 2
  vs `ck_room_builder_monopoly` × 2, 600 fresh boards × 4 = 2400 games, seed 2026120581. What the ck-stack options
  add on top of the Monopoly rule; reported with its CI (no pass rule; a lower bound above 0 means they add).
- **Guard (3p).** `experiments/specs/ck-full-stack-guard3p-2026-12-02.json`: `ck_room_builder_full` × 1 vs
  `ck_room_builder` × 2, 600 fresh boards × 3 = 1800 games, seed 2026120591. Holds if the CI lower bound is above
  −3pp.
- **Secondary (per seat-game, arm / control, from the verified box scores):** mean final VP, knight activations,
  knight moves, robber chases, cities lost to barbarians, metropolises, Resource + Trade Monopoly plays (and cards
  they took), progress cards discarded; game length (turns) per game, also split by which side won.

## Results

Official runs 2 December 2026, 18:45–19:39, 2 workers, launched only at load < 6. Primary from commit 1b31e05;
increment and guard from b3655fa (that commit changed only `ck_headroom.py`; the policy hashes are identical,
`ck_room_builder_full@dd6f17e041c5`). Run directories `work/ck-full-stack/runs/<spec name>/` (not committed),
comparisons `work/ck-full-stack/runs/{primary,increment,guard3p}-compare.json`. Integrity: 4000 + 2400 + 1800
games, all completed, 0 truncated, 0 errored, all box scores ok.

| Run | Games (boards) | Arm | Control | Difference [95% CI] | Rule |
|---|---|---|---|---|---|
| Primary 4p, full vs room | 4000 (1000) | 27.6% (2207/8000) | 22.4% (1793/8000) | **+5.2pp [+3.9, +6.5]** | PASS |
| Increment 4p, full vs monopoly | 2400 (600) | 26.3% (1263/4800) | 23.7% (1137/4800) | **+2.6pp [+1.1, +4.2]** | stack adds |
| Guard 3p, full vs room | 1800 (600) | 39.0% (702/1800) | 30.5% (1098/3600) | **+8.5pp [+6.0, +10.9]** | holds |

**Key question: yes, larger than monopoly alone.** +5.2pp vs +3.3pp (monopoly) and +3.6pp (stack); the direct
increment over `ck_room_builder_monopoly` is +2.6pp [+1.1, +4.2]. By the pre-registered reading this is
**partial stacking**: clearly above either single gain, below the ~+7pp of a fully additive sum (CI upper +6.5).
At 3 players the full arm (+8.5pp) is above both single arms' 3p results (+3.9 monopoly, +6.8 stack).

Secondary, per seat-game (arm / control; diff with board-bootstrap 95% CI):

| Metric | Primary 4p | Increment 4p (vs monopoly) | Guard 3p |
|---|---|---|---|
| Mean final VP | 8.62 / 8.25, +0.37 [+0.29, +0.46] | 8.57 / 8.38, +0.18 [+0.07, +0.29] | 9.47 / 8.82, +0.65 [+0.51, +0.80] |
| Knight activations | 8.31 / 6.59, +1.72 | 8.34 / 6.64, +1.70 | 8.40 / 6.57, +1.83 |
| Knight moves (non-chase) | 0 / 0 | 0 / 0 | 0 / 0 |
| Robber chases | 0.99 / 0 | 1.00 / 0 | 1.39 / 0 |
| Barbarian defence (strength) | 10.3 / 8.4, +1.9 | 10.5 / 8.5, +1.9 | 9.7 / 8.2, +1.5 |
| Cities lost to barbarians | 0.62 / 0.58, +0.04 [+0.03, +0.06] | 0.62 / 0.60, +0.02 [+0.01, +0.04] | 0.59 / 0.53, +0.05 [+0.03, +0.08] |
| Metropolises | 0.318 / 0.319, −0.00 [−0.02, +0.01] | 0.319 / 0.339, −0.02 [−0.04, −0.00] | 0.357 / 0.333, +0.02 [−0.00, +0.05] |
| Monopoly plays (Resource + Trade) | 1.55 / 1.57, −0.02 [−0.06, +0.01] | 1.62 / 1.61, +0.01 | 1.56 / 1.59, −0.03 |
| Cards taken by Monopolies | 4.32 / 3.09, +1.23 [+1.12, +1.33] | 4.47 / 4.42, +0.06 [−0.08, +0.19] | 3.16 / 2.08, +1.08 [+0.95, +1.22] |
| Progress cards discarded | 0.18 / 0.16, +0.03 | 0.19 / 0.19, +0.01 | 0.18 / 0.15, +0.03 |
| Blocked rolls (robber on own production) | 3.44 / 3.94, −0.50 | 3.37 / 3.90, −0.53 | 2.82 / 3.82, −0.99 |
| Robber placed on you | 7.66 / 8.14, −0.47 | 7.74 / 8.26, −0.52 | 6.70 / 7.73, −1.02 |

Game length (turns, all games / arm-won / control-won): primary 85.4 / 84.9 / 86.1; increment 86.9 / 86.7 / 87.1;
guard 78.2 / 76.7 / 79.2. Game length barely moves; the arm's wins are about one turn faster than the control's.

**Reading.** The two option sets act on separate channels and both show up intact in the combined arm: Monopolies
take ~1.2 more cards per seat-game (identical to the monopoly arm, as the increment run shows), and knights chase
the robber about once per seat-game, with ~0.5 fewer blocked rolls and ~1.7 more activations. Activations
also add barbarian defence, yet cities lost rise slightly (+0.04): spending on knights/chasing does not protect
cities better, it only chooses which city goes. Metropolises do not change. Knights still never move except to
chase. Nothing is promoted; `ck_room_builder_full` is the candidate for the C&K room Builder if the user wants it.

## Codex review (`--base main`, focus on the merge)

One finding, none in the merge: [P1] `ck_headroom.determinized_state` could redeal away the card a pending
Commercial Harbor offer had publicly put on the table (when the hybrid seat is the target), producing an
impossible state in forced-choice rollouts. Fixed in b3655fa (the actor keeps the offered card; test added). It
affects only the `ck-headroom` diagnosis tool from `ck-progress-rule`, not any arm measured here.
