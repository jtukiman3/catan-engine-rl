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

Official runs 2 December 2026, 20:07-20:25, from commit 4a0b0bd (clean `src/` and specs), 2 workers, each launched
at load < 6 (4.8, 5.3, 5.9). Integrity (run `report.md`): 1800 of 1800 games completed, 0 truncated, 0 errored,
1800 box scores ok. Run directories `work/combined-ck-stack/runs/combined-ck-stack-{ns,fi,fog}4p/` (not committed);
pooled primary `work/combined-ck-stack/runs/a-pooled.json`, secondaries `a-secondary-{pooled,ns,fi,fog}.json`.

### Primary: PASS

| | boards | arm win | control win | arm − control [95% CI] | verdict |
|---|---|---|---|---|---|
| pooled NS + FI + Fog | 450 (3600 seat-games per side) | 27.6% | 22.4% | **+5.3pp [+3.3, +7.2]** | **PASS** |
| New Shores (random) | 150 | 28.4% (341/1200) | 21.6% (259/1200) | +6.8pp [+3.5, +10.0] | |
| Four Islands (random) | 150 | 28.0% (336/1200) | 22.0% (264/1200) | +6.0pp [+2.7, +9.2] | |
| Fog Islands (printed) | 150 | 26.5% (318/1200) | 23.5% (282/1200) | +3.0pp [−0.3, +6.3] | |

Per-map rows are secondary (not tests). The gain is about the Base + C&K result (+5.2pp [+3.9, +6.5]).

### Secondary (per seat-game, arm / control, diff [board-bootstrap 95% CI], `scripts/ck_full_stack_compare.py`)

| metric | pooled | New Shores | Four Islands | Fog Islands |
|---|---|---|---|---|
| final VP | 10.01 / 9.49, +0.52 [+0.37, +0.66] | 10.84 / 10.28, +0.56 | 10.20 / 9.57, +0.63 | 8.98 / 8.62, +0.37 |
| knight activations | 8.51 / 6.74, +1.77 [+1.64, +1.91] | +2.04 | +1.85 | +1.43 |
| robber chases | 1.25 / 0 | 1.40 / 0 | 1.21 / 0 | 1.14 / 0 |
| cities lost to barbarians | 0.768 / 0.743, +0.025 [+0.002, +0.049] | +0.044 | +0.031 | +0.001 |
| cards taken by Monopolies | 4.91 / 3.34, +1.57 [+1.41, +1.72] | +1.56 | +1.46 | +1.68 |
| Monopoly plays | 1.78 / 1.77, +0.02 [−0.04, +0.07] | | | |
| blocked rolls | 3.57 / 4.13, −0.56 [−0.66, −0.46] | | | |
| barbarian defence | 10.3 / 9.0, +1.3 [+1.1, +1.5] | | | |

Game length (turns, mean; all games / arm-won / control-won): pooled 95.4 / 94.2 / 97.0 (median 94); NS 94.5 /
94.0 / 95.0; FI 93.5 / 92.7 / 94.5; Fog 98.4 / 95.9 / 101.2. Knights never move except to chase (0 / 0).

### Reading

- The C&K full stack carries over to combined games intact: the same channels move as in Base + C&K (Monopolies
  take ~1.6 more cards with the same number of plays, knights chase the robber ~1.25 times per seat-game with
  ~0.56 fewer blocked rolls, ~1.8 more activations) and the win gain is the same size (+5.3 vs +5.2pp).
- Cities lost rise slightly (+0.025), as in Base + C&K: chasing knights add defence but do not save cities.
- Fog Islands gains least (+3.0pp, CI touches 0); not a test, and no sign of harm.
- Arm wins are 1-5 turns faster than control wins.
- Not measured: 3 players, 5-6 players, Oceania / TD with C&K. **Not promoted**; the combined room Builder stays
  `combined_all_fixes`. Promoting it would mean `playable_builder` returning `combined_all_fixes_ckstack` for
  combined rooms (user's call).
