# Combined room Builder: Seafarers and C&K fixes (2026-12-02)

**Question.** The room Builder for combined games (a Seafarers map with Cities & Knights) is the
`builder-combined.json` checkpoint with no options and no learned setup
(`builder_models.playable_builder`, mode `combined`). It has none of the fixes that passed in the
single-expansion modes:

- Seafarers-only rooms: `route_policy='marginal'` (`seafarers-routes-2026-10-17.md`) and
  `explore_weight=EXPLORE_WEIGHT` (2.0; `seafarers-explore-2026-11-24.md`).
- Base + C&K rooms: `choice_policy='aqueduct'` (`ck-leaks-2026-11-25.md`) and the learned setup
  (`initial-placement-learned-setup-2026-10-18.md`). Combined learned-setup weights
  (`combined-builder-random`, fitted on random New Shores combined boards) already exist; their earlier
  head-to-head was about +7.9pp, and they were not promoted.

Do these fixes carry over to combined games? Nothing is promoted by this note; that is the user's call.

## Arms (`catan_engine.builder_models`)

| factory | what it is |
|---|---|
| `combined_room_control` | the current combined room Builder (`playable_builder('new-shores', ['seafarers', 'cities_knights'])`) |
| `combined_seafarers_fixes` | same checkpoint + `route_policy='marginal'` + `explore_weight=EXPLORE_WEIGHT` |
| `combined_all_fixes` | `combined_seafarers_fixes` + `choice_policy='aqueduct'`, wrapped in `LearnedSetup(..., 'combined-builder-random', mode='combined')` |

### Functional check (before the runs)

Smoke games of all three factories on New Shores, Four Islands and Fog Islands with C&K: no errors and
no truncations, and all box scores were ok. Each `all_fixes` decision was also replayed through a copy
of its builder with the same random-number state and one option switched off
(`work/combined-room/smoke/functional.py`, not committed):

- Turning off `aqueduct` changes `choose_aqueduct` picks: 10 of 25 on Fog Islands and 7 of 10 on New Shores.
  The Aqueduct exists in the combined engine, so the option is live.
- Turning off `explore` changes `build_route` decisions: 5 of 13 on Fog Islands and none on New Shores.
  As expected, the option only acts on maps with fog.
- Turning off `marginal` changes a few `build_settlement`, `end_turn` and `play_progress` decisions on both maps.
- `LearnedSetup` runs in mode `combined` and logs its two setup settlements.

No option was dropped.

## Pre-registered evaluation (written before the runs)

- **Design.** Each arm plays 2 seats against 2 `combined_room_control` seats, with every rotation
  (`all_rotations`, 4 games per board), 4 players, C&K on, domestic trade on, and the scenario's
  standard target. There are three maps with 100 boards each, so each arm plays 400 games per map and
  1200 games in total. Both arms use the same board seeds on each map:
  - New Shores, random boards, seed 2026120201 (`combined-room-ns4p-{seafixes,allfixes}`)
  - Four Islands, random boards, seed 2026120202 (`combined-room-fi4p-...`)
  - Fog Islands, shipped layout (the seed varies the fog contents and the dice), seed 2026120203
    (`combined-room-fog4p-...`)

  None of these seeds was used to fit `combined-builder-random`, which was fitted with seed 2026101808.
  The brief asked for about 1000 games per arm. A timing pilot ran at about 1 s per game, so the full
  plan was kept rather than scaled down. Runs use 2 workers.
- **Primary (one test per arm).** The arm's per-seat win rate minus the control's, pooled over the three maps,
  computed with `scripts/seafarers_explore_pooled.py`: completed games only, a board-clustered
  percentile bootstrap where a cluster is one (run, board), 10000 draws, seed 20261006.
  **PASS if the lower bound of the pooled 95% CI is above 0.**
- **Secondary (reported regardless of outcome).** The per-map difference with its CI. A difference
  with a CI on one map is not a test. Truncated and errored games are counted. The two arms are
  compared descriptively, without a test.
- Nothing is promoted to room defaults.

## Results

All six runs are **official**: committed specs and a clean `src/` (af6bfcf for `ns4p-seafixes`; fb4a49d,
which changed only a test, for the other five). Every game completed (2400 of 2400): none was truncated
or errored, and every box score was ok. The six runs took 25 minutes in total with 2 workers. Run
directories (not committed): `work/combined-room/runs/<map>4p-<arm>`.

### Primary: both arms PASS

The table gives per-seat win rates, pooled over New Shores, Four Islands and Fog Islands: 300 boards and
1200 games per arm. Each arm has 2400 seat-games and the control has 2400.

| arm | arm win rate | control win rate | arm − control | 95% CI (board bootstrap) | verdict |
|---|---|---|---|---|---|
| `combined_seafarers_fixes` | 26.3% | 23.7% | **+2.7pp** | **[+0.4, +4.9]** | PASS (barely) |
| `combined_all_fixes` | 33.9% | 16.1% | **+17.8pp** | **[+14.6, +20.8]** | PASS |

### Secondary: per map (400 games each; not tests)

| arm | map | arm | control | arm − control | 95% CI |
|---|---|---|---|---|---|
| seafarers fixes | New Shores | 26.6% | 23.4% | +3.3pp | [−0.8, +7.3] |
| seafarers fixes | Four Islands | 24.3% | 25.8% | −1.5pp | [−5.0, +2.3] |
| seafarers fixes | Fog Islands | 28.1% | 21.9% | +6.3pp | [+2.3, +10.0] |
| all fixes | New Shores | 31.4% | 18.6% | +12.8pp | [+7.3, +18.0] |
| all fixes | Four Islands | 32.6% | 17.4% | +15.3pp | [+9.5, +20.8] |
| all fixes | Fog Islands | 37.6% | 12.4% | +25.3pp | [+20.3, +30.0] |

The table below gives mean final VP per seat (true VP) and the median game length. Length is the
engine's turn counter, which counts player turns.

| arm | map | arm VP | control VP | median turns |
|---|---|---|---|---|
| seafarers fixes | New Shores | 10.86 | 10.45 | 104 |
| seafarers fixes | Four Islands | 9.85 | 9.59 | 101 |
| seafarers fixes | Fog Islands | 9.30 | 8.64 | 103 |
| all fixes | New Shores | 11.29 | 9.64 | 95 |
| all fixes | Four Islands | 10.46 | 8.82 | 98 |
| all fixes | Fog Islands | 9.91 | 7.57 | 98 |

### Reading

- The Seafarers fixes alone are a small gain, and the pooled CI only just clears 0. Most of the gain is
  on Fog Islands (+6.3pp). That matches Seafarers-only, where exploration was the larger lever on fog
  maps. On Four Islands the difference is flat to slightly negative (CI includes 0).
- Adding the Aqueduct need-pick and the combined learned setup brings a much larger gain (+17.8pp
  pooled), with every per-map CI above 0. This was not ablated, so the extra ~15pp cannot be split between
  the Aqueduct pick and the learned setup. The setup is the likely main source: in Base + C&K the learned
  setup gave +8.7pp and the Aqueduct pick +4.0pp.
- The setup weights were fitted only on random New Shores boards, yet the bundle's gain is largest on Fog
  Islands (+25.3pp) and also holds on Four Islands. So the bundle as a whole transfers to the other
  combined maps. This does not show that the setup weights transfer by themselves: without the ablation,
  the off-map gain could come from the Aqueduct pick or from an interaction between the two.
- Games with `all_fixes` seats are shorter (about 95–98 turns against 101–104), so all-fixes seats speed up the game.

## Not measured / caveats

- There is no ablation of the Aqueduct pick against the learned setup inside `all_fixes`.
- Only 4 players were tested. The 3-player and 5–6-player tables, and Oceania and the other combined
  maps, were not run.
- The comparison is 2v2 against the current room bot only, with no MCTS or human opponents.
- **Not promoted.** The combined room Builder is unchanged; that is the user's decision.

## Appendix: ablation of `combined_all_fixes` (pre-registered 2026-12-02, before the runs)

Which part of the +17.8pp comes from the learned setup and which from the post-setup options? Two new
arms are run with the same design as above: 2 arm seats against 2 `combined_room_control` seats, every
rotation, New Shores, Four Islands and Fog Islands, the same three board seeds with 100 boards each,
400 games per map and 1200 per arm, 2 workers.

| factory | what it is | specs |
|---|---|---|
| `combined_setup_only` | control checkpoint, no options, + `LearnedSetup('combined-builder-random', mode='combined')` | `combined-room-{ns,fi,fog}4p-setuponly` |
| `combined_seafixes_aqueduct` | `route_policy='marginal'` + `explore_weight=EXPLORE_WEIGHT` + `choice_policy='aqueduct'`, no learned setup | `combined-room-{ns,fi,fog}4p-seaaqueduct` |

- **Primary (per arm).** The arm's win rate minus the control's, pooled over the three maps
  (`scripts/seafarers_explore_pooled.py`, board-clustered bootstrap, 10000 draws, seed 20261006).
  **PASS if the lower bound of the 95% CI is above 0.**
- **Secondary.** The per-map differences with CIs. Attribution is read descriptively: the gain of
  `setup_only` against that of `seafixes_aqueduct`, set beside `all_fixes` (+17.8pp) and
  `seafarers_fixes` (+2.7pp). Every arm is measured against the same control, so the gains are not
  strictly additive, and no interaction test is made.

### Appendix results

All six runs are **official**: committed specs and a clean `src/` at 15a24fe. Every one of the 2400 games
completed: none was truncated or errored, and every box score was ok.

| arm | pooled | 95% CI | verdict | New Shores | Four Islands | Fog Islands |
|---|---|---|---|---|---|---|
| `combined_setup_only` | **+9.3pp** (29.7% vs 20.3%) | [+6.3, +12.3] | PASS | +5.0 [−0.5, +10.2] | +8.5 [+3.7, +13.2] | +14.5 [+9.8, +19.2] |
| `combined_seafixes_aqueduct` | **+6.2pp** (28.1% vs 21.9%) | [+4.0, +8.3] | PASS | +7.8 [+4.0, +11.5] | +2.7 [−0.5, +6.0] | +8.0 [+4.0, +12.0] |
| for reference: `combined_seafarers_fixes` | +2.7pp | [+0.4, +4.9] | | +3.3 | −1.5 | +6.3 |
| for reference: `combined_all_fixes` | +17.8pp | [+14.6, +20.8] | | +12.8 | +15.3 | +25.3 |

**Attribution (descriptive).** The learned setup is the largest single part: +9.3pp. The post-setup
options give +6.2pp together. Of that, the Aqueduct pick adds about +3.5pp on top of the Seafarers fixes
(+6.2 against +2.7). That is close to its +4.0pp in Base + C&K. The two parts sum to +15.5pp, against
+17.8pp for the bundle, so they roughly add up. A small positive interaction is possible, but it was not
tested.

**Transfer.** The setup weights alone do transfer: setup-only gains +8.5pp on Four Islands and +14.5pp
on Fog Islands, with both CIs above 0. Its smallest gain is on New Shores (+5.0pp, CI includes 0), the
map the weights were fitted on. This answers the open point in the Reading above.
