# Learned setup for the Seafarers room Builder (2026-12-02)

Branch `seafarers-room-setup` (from main 6a9ac97). Nothing is promoted; the user decides.

**Question.** The Seafarers-only room Builder (`builder_models.playable_builder`: checkpoint
`builder-seafarers.json`, `route_policy='marginal'`, fog exploration `explore_weight=EXPLORE_WEIGHT`) picks its
setup settlements itself; Base and C&K rooms already wrap their Builder in the learned setup model
(`initial_placement_learned.LearnedSetup`). The Seafarers weights `seafarers-builder-random` (conditional-logit
win model fitted on random New Shores boards, Builder post-setup play) gave +14.5 pp NS / +15.8 pp FI around a
plain Builder (`initial-placement-learned-setup-2026-10-18.md`) and +15.0 pp pooled around the look-ahead (null
on Fog Islands, +28.6 pp on Oceania; `lookahead-setup-2026-12-02.md` on branch `lookahead-setup`). Does it help
the exact current room Builder, which now explores fog?

## What changed

- **Factories** in `builder_models`: `seafarers_room_control(seed)` = `playable_builder('new-shores',
  ['seafarers'], seed)`, the exact room Builder (the scenario name does not change the Seafarers-only build);
  `seafarers_room_learned_setup(seed)` = `LearnedSetup(seafarers_room_control(seed), seed,
  'seafarers-builder-random', mode='seafarers')`. The wrapper takes only `setup_settlement` decisions; setup
  routes and every later decision are the room Builder's.
- **Test** `tests/test_seafarers_room_setup.py`: both factories build the room Builder (marginal + explore);
  a Four Islands game with four wrapped Builders plays 400 steps, each seat logs two learned setup choices, and
  every non-setup-settlement decision equals the unwrapped room Builder's on the same observation.
- **Analysis** `scripts/seafarers_room_setup_report.py`: secondary metrics from the box score (below).
- Known limitation (as in the look-ahead note): the weights have no gold term and were fitted on one map shape.

## Pre-registered runs and decision rule (written before any official game)

Specs, committed before running: `experiments/specs/seafarers-room-setup-{ns,fi,td,oc,fog}4p.json`.

- Arm = `builder_models:seafarers_room_learned_setup`; control = `builder_models:seafarers_room_control`.
  2 arm seats vs 2 control seats, every seat rotation (`all_rotations`, 4 games per board), 4 players,
  domestic trade on, paired turns, 5000-step cap.
- Maps: New Shores and Four Islands on random boards; Through the Desert, Oceania and Fog Islands on the
  printed map (game seed varies ports, dice and fog). **75 boards per map** = 300 games per map, 1,500 games.
- **Primary:** pooled over the five maps, arm-minus-control seat win share over completed games, with
  `scripts/seafarers_explore_pooled.py` (board-clustered percentile bootstrap, clusters = (run, board), 10,000
  draws, seed 20261006). **PASS** if the 95% CI lower bound is > 0, else **FAIL**.
- **Per map (secondary, no decision):** the same difference per map with its own CI. Fog Islands is expected
  null (as with the look-ahead); a Fog CI that includes 0 is not a failure. A Fog CI entirely below 0 would be
  reported as a reason to keep Fog on the plain setup if the arm is ever promoted.
- **Secondary pace metrics (reported, no decision),** `scripts/seafarers_room_setup_report.py`, per map and
  pooled, arm vs control seat means with a board-clustered CI on the difference: mean final VP per seat;
  share of seat-games that settle a new island (box score `building.new_islands > 0`) and that earn island
  bonus VP (`vp_sources.new_islands > 0`; only New Shores / Four Islands / Through the Desert can pay it);
  mean setup pips (`placements.pips`, both setup settlements); median game length in rounds (all games, and
  of games won by each policy).
- **Sizing.** Timing smoke (1 board x 4 rotations per map, 2 workers, machine load 3-7 from other sessions):
  NS 27 s, FI 57, TD 34, OC 56, Fog 42 per board, about 43 s per board including start-up. 375 boards x 43 s
  is about 4.5 h. Maps run one after another (NS, FI, TD, OC, Fog), 2 workers, each launched only when
  `uptime` load < 6. If time runs out, an unfinished map is analysed on complete boards only and that is stated: then the
  primary is the `win` difference of `scripts/seafarers_room_setup_report.py --complete-boards --draws 10000`
  over all five directories (same clustering and seed; `seafarers_explore_pooled.py` has no complete-board
  filter). Completed games whose box score failed are skipped by the pace script and counted.

## Amendment: replication batch (written 19:05, after the New Shores run, before any other map's result)

The smoke timing was dominated by process start-up: the real New Shores run took about 2 minutes for 300
games, not 54. The brief asked for about 200 boards per map when speed allows, so a **replication batch** is
added: `experiments/specs/seafarers-room-setup-rep-{ns,fi,td,oc,fog}4p.json`, 125 new boards per map (board
seed + 100), same arm, control, rules and seating, 2 workers, same load gate. The pre-registered primary
decision above stays on the 75-board runs. The replication is reported with its own pooled CI, and the
combined 200 boards per map give the per-map and pace tables. The New Shores result had been seen (from the
run report's win table) when this was written; no other map had.

## Results

(Filled in after the runs.)
