# Combined room Builder + the C&K full stack (2 December 2026)

Branch `combined-ck-stack` (from `integration-20261202` @96d01f7). Nothing is promoted; the user decides.

## Question

On `integration-20261202` the combined (Seafarers + C&K) room Builder is `combined_all_fixes`: marginal routes,
fog exploration, the Aqueduct need-pick and the `combined-builder-random` learned setup (+17.8pp pooled vs the
old room bot, `combined-room-2026-12-02.md`). The C&K full stack (`ck_room_builder_full`) gave +5.2pp [+3.9,
+6.5] in Base + C&K (`ck-full-stack-2026-12-02.md`), but it was never measured in combined games. Does it add
on top of `combined_all_fixes`?

## Arm

`builder_models.combined_all_fixes_ckstack` = `combined_all_fixes` (same checkpoint `builder-combined.json`, same
learned setup) with `ck_room_builder_full`'s C&K options (`COMBINED_CK_STACK_OPTIONS`):
`choice_policy='need'` (need-aware 7-discards plus the Aqueduct need-pick), `city_loss_policy='production'`,
`progress_discard_policy='rank'`, `hand_risk=1.0`, `knight_policy='chase'`, `monopoly_policy='holdings'`.
Control = `combined_all_fixes` (the current combined room Builder). Test:
`tests/test_combined_room_arms.py::test_combined_ckstack_arm_is_all_fixes_plus_ck_full_stack_options`.

### Functional check (before the runs)

Smoke games with 2 arm seats vs 2 `combined_all_fixes` seats, C&K on, on New Shores, Four Islands and Fog
Islands: batch 1 = 2 games per map (seeds 11-12), batch 2 = 3 per map (seeds 111-113); script not committed. Every game terminated, none
failed or truncated. Each arm decision after setup was replayed through two copies of the arm with the same
random-number state, one with a single option set back to its `combined_all_fixes` value:

| option switched off | decisions that changed (batch 1, 6 games, unless noted) |
|---|---|
| `choice_policy` need -> aqueduct | 7-discards on every map (18) |
| `hand_risk` 1.0 -> 0 | knight builds/activations/promotions, walls, city improvements, routes (32) |
| `knight_policy` chase -> none | `chase_token` on the robber on every map (19) |
| `monopoly_policy` holdings -> legacy | Monopoly plays (10) and a few moves around them (5), every map |
| `progress_discard_policy` rank -> legacy | `discard_progress` (5; batch 2: 2 more) |
| `city_loss_policy` production -> legacy | none in batch 1; batch 2: 1 `choose_city_loss` on Fog (11 city-loss decisions by arm seats) |

All six options act in the combined engine; none is dropped. A 1-board pilot (Fog, 4 games) produced box scores
with every secondary metric below.

## Pre-registered evaluation (written before any official run)

- **Design.** `combined_all_fixes_ckstack` × 2 vs `combined_all_fixes` × 2, 4 players, every rotation
  (`all_rotations`, 4 games per board), C&K on, domestic trade on, paired turns, scenario target, 5000-step cap,
  python backend, 2 workers, same seeding style as the combined-room specs. **150 boards per map**, fresh seeds:
  - New Shores, random boards, seed 2026120621 (`experiments/specs/combined-ck-stack-ns4p.json`)
  - Four Islands, random boards, seed 2026120622 (`combined-ck-stack-fi4p`)
  - Fog Islands, printed layout (seed varies fog contents and dice), seed 2026120623 (`combined-ck-stack-fog4p`)

  600 games per map, 1800 in total. Specs written by `scripts/combined_ck_stack_specs.py`. None of these seeds
  was used before (combined-room used 2026120201-03; `combined-builder-random` was fitted with 2026101808).
- **Primary.** Arm − control per-seat win share pooled over the three maps, `scripts/seafarers_explore_pooled.py`
  (completed games, board-clustered percentile bootstrap, cluster = (run, board), 10,000 draws, seed 20261006).
  **PASS if the pooled 95% CI lower bound is above 0.**
- **Secondary (reported regardless, no decision).** Per-map win difference with CI. Per seat-game, arm / control,
  pooled and per map with `scripts/ck_full_stack_compare.py` (now takes several run directories, clusters =
  (run, board), 10,000 draws): mean final VP, knight activations, robber chases, cities lost to barbarians,
  cards taken by Resource + Trade Monopolies; game length in turns (all games, arm-won, control-won).
- Each run is launched only when `uptime` load < 6. Nothing is promoted.

## Results

(pending)
