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

All 4,000 games completed (none truncated or errored; every box score analysed). Primary: 1,500 games, 18:58-19:16;
replication: 2,500 games, 19:17-19:42; 2 workers, load gate passed for every map. Board seeds of the
replication do not overlap the primary's. Raw rows: `work/experiments/seafarers-room-setup-{,rep-}{ns,fi,td,oc,fog}4p/`
(not committed); pace JSON: `work/experiments/seafarers-room-setup-pace-{ns,fi,td,oc,fog,all}.json`.

**Primary (pre-registered, 75 boards per map): PASS.** `scripts/seafarers_explore_pooled.py` over the five
primary directories (375 boards, 3,000 seat-games per arm): arm 32.6%, control 17.4%,
**arm - control = +15.2 pp [+12.5, +17.9]**. Lower bound > 0.

**Replication (125 new boards per map):** +16.5 pp [+14.4, +18.6] (625 boards). All 1,000 boards: +16.0 pp
[+14.4, +17.6].

Per map (primary only, then primary + replication = 200 boards / 800 games per map; `seafarers_explore_pooled.py`):

| map | primary 75 boards [95% CI] | arm win (200) | control win (200) | arm - control, 200 boards [95% CI] |
|---|---|---|---|---|
| New Shores (random) | +18.7 [+13.0, +24.3] | 33.4% | 16.6% | +16.9 pp [+13.0, +20.6] |
| Four Islands (random) | +19.3 [+13.7, +25.0] | 34.9% | 15.1% | +19.9 pp [+16.2, +23.4] |
| Through the Desert (printed) | +8.7 [+3.0, +14.3] | 30.3% | 19.7% | +10.6 pp [+7.4, +13.9] |
| Oceania (printed) | +26.3 [+21.3, +31.3] | 39.0% | 11.0% | +28.0 pp [+24.8, +31.1] |
| Fog Islands (printed) | +3.0 [-3.3, +9.3] | 27.4% | 22.6% | +4.7 pp [+0.9, +8.5] |

**Secondary pace metrics** (`scripts/seafarers_room_setup_report.py`, 200 boards per map, arm / control per
seat-game, difference with board-clustered 95% CI, 2,000 draws). New island = at least one settlement off the
home islands; island bonus = any island-bonus VP (Oceania and Fog Islands pay none).

| map | final VP | settled new island | earned island bonus | setup pips (2 settlements) | median rounds (all / arm wins / control wins) |
|---|---|---|---|---|---|
| New Shores | 10.43 / 8.75 (+1.68 [+1.38, +1.99]) | 54.5% / 35.1% (+19.4) | 54.5% / 35.1% (+19.4) | 18.3 / 21.4 (-3.1) | 26.25 / 26.5 / 26.0 |
| Four Islands | 9.79 / 8.21 (+1.58 [+1.30, +1.83]) | 53.8% / 39.1% (+14.6) | 53.8% / 39.1% (+14.6) | 17.5 / 20.5 (-3.0) | 25.0 / 25.25 / 24.75 |
| Through the Desert | 10.42 / 9.72 (+0.70 [+0.46, +0.94]) | 69.8% / 75.5% (-5.8) | 69.8% / 75.5% (-5.8) | 19.4 / 22.2 (-2.9) | 25.25 / 25.25 / 25.0 |
| Oceania | 9.38 / 7.26 (+2.12 [+1.92, +2.33]) | 58.4% / 45.6% (+12.8) | - | 16.7 / 18.8 (-2.1) | 27.5 / 27.25 / 28.75 |
| Fog Islands | 8.43 / 8.04 (+0.39 [+0.18, +0.62]) | 37.5% / 57.5% (-20.0) | - | 16.9 / 20.4 (-3.5) | 27.5 / 28.25 / 26.5 |
| all five | 9.69 / 8.40 (+1.29 [+1.18, +1.41]) | 54.8% / 50.5% (+4.2) | 35.6% / 29.9% (+5.7) | 17.8 / 20.7 (-2.9) | 26.25 / 26.5 / 26.25 |

CIs of the new-island differences (pp): NS [+15.1, +24.0], FI [+10.4, +18.8], TD [-8.7, -2.9], OC [+9.4, +16.6],
Fog [-23.8, -16.1]; setup-pip CIs are all within +-0.2 of the point estimate.

Reading (no decision beyond the primary):

- The learned setup helps the current room Builder about as much as it helped the plain Builder and the
  look-ahead: +15-16 pp pooled, on every map with a CI above 0 at 200 boards. Fog exploration in the room bot
  does not absorb the gain.
- It wins with **fewer** setup pips (about 3 fewer over the two settlements on every map): it trades raw
  production for resource spread, ports and island access, as the look-ahead note found.
- Final VP per seat rises on every map (+0.4 to +2.1). Game length barely moves (median 25-27.5 rounds); these
  are mixed tables, so a faster-for-everyone effect cannot be read from them (no all-arm table was run).
- On the bonus maps (NS, FI) the arm settles a new island far more often (+15-19 pp). On Oceania it also
  settles new land more (+12.8 pp, no bonus). On Fog Islands and Through the Desert it settles new land *less*
  (-20 / -6 pp) yet still wins more, so its edge there is the home economy, not new land.
- **Fog Islands**: the pre-registered guard expected a null; at 75 boards it was null (+3.0 [-3.3, +9.3]), at
  200 boards it is small but positive (+4.7 [+0.9, +8.5]). No sign it hurts Fog.

Not tested: 3-player games; humans at the table; an all-arm table (game pace for everyone); whether
Fog-specific weights would do better. Promotion to the Seafarers room default is the user's decision.

## Addendum: 3-player guard (pre-registered 2026-12-02 20:10, before any 3-player game)

The runs above are all 4-player. Seafarers rooms also seat 3, so a guard checks that the learned setup does not
hurt there. Branch `combined-ck-stack` (from `integration-20261202`); the factories are unchanged.

- **Design.** `seafarers_room_learned_setup` × 1 vs `seafarers_room_control` × 2, 3 players, every rotation
  (`all_rotations`, 3 games per board), domestic trade on, paired turns, 5000-step cap, python backend,
  2 workers. **150 boards per map**, fresh seeds: New Shores random (seed 2026120631,
  `experiments/specs/seafarers-room-setup-ns3p.json`), Four Islands random (2026120632, `-fi3p`), Oceania printed
  (2026120633, `-oc3p`). 450 games per map, 1,350 in total; specs written by `scripts/combined_ck_stack_specs.py`.
- **Primary.** Arm − control seat win share pooled over the three maps, `scripts/seafarers_explore_pooled.py`
  (same clustering, 10,000 draws, seed 20261006). Note that at 3 players with one arm seat, an equal bot wins
  33.3% in both columns. **Guard holds if the pooled 95% CI lower bound is above −3pp**; otherwise it fails and
  the learned setup should not be used in 3-player Seafarers rooms without further work.
- **Secondary (no decision).** Per-map differences with CIs; `scripts/seafarers_room_setup_report.py` pace
  metrics (final VP, new island, island bonus, setup pips, median rounds).
- Each map is launched only when `uptime` load < 6.

### 3-player results

Official runs 2 December 2026, 20:25-20:33, from commit 4a0b0bd (clean `src/` and specs), 2 workers, launched at
load 3.6 / 4.2 / 4.0. Integrity (run `report.md`): 1,350 of 1,350 games completed, 0 truncated, 0 errored, all box
scores ok. Run directories `work/combined-ck-stack/runs/seafarers-room-setup-{ns,fi,oc}3p/` on branch
`combined-ck-stack` (not committed); pooled `work/combined-ck-stack/runs/b-pooled.json`, pace `b-pace.json`.

**Guard: holds (clearly).** Pooled over 450 boards (1,350 arm and 2,700 control seat-games): arm 42.2%, control
28.9%, **arm − control = +13.3pp [+9.2, +17.4]**; lower bound far above −3pp (and above 0).

| map (150 boards, 450 games) | arm win | control win | arm − control [95% CI] | final VP (arm / control) | settled new island | setup pips | mean rounds of wins (arm / control) |
|---|---|---|---|---|---|---|---|
| New Shores (random) | 40.7% (183/450) | 29.7% | +11.0 [+4.0, +18.3] | 11.05 / 10.03, +1.01 | 62.4% / 53.7% (+8.8) | 19.0 / 21.8 | 35.3 / 34.3 |
| Four Islands (random) | 46.2% (208/450) | 26.9% | +19.3 [+11.7, +26.7] | 10.42 / 9.12, +1.30 | 37.6% / 30.8% (+6.8) | 19.1 / 21.6 | 31.7 / 31.7 |
| Oceania (printed) | 39.8% (179/450) | 30.1% | +9.7 [+3.0, +16.7] | 8.75 / 8.15, +0.60 | 74.9% / 48.4% (+26.4) | 16.5 / 20.6 | 31.3 / 30.0 |
| pooled | 42.2% | 28.9% | **+13.3 [+9.2, +17.4]** | 10.07 / 9.10, +0.97 [+0.73, +1.23] | 58.3% / 44.3% (+14.0) | 18.2 / 21.4 | 32.7 / 32.0 |

Pace metrics from `scripts/seafarers_room_setup_report.py` (2,000 draws). Same pattern as at 4 players: fewer setup
pips (about −3), more new-island settlement, higher final VP. At 3 players the per-seat gain is not smaller than at
4 (+13.3pp vs +15.2pp, with a fair share of 33.3% instead of 25%). Not measured at 3 players: Through the Desert,
Fog Islands.
