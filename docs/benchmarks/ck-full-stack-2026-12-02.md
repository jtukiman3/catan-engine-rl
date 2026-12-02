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

(Filled in after the runs.)
