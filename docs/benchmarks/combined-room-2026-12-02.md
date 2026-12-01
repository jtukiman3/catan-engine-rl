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

_Pending._
