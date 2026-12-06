# Policies: versions, baselines and the changelog

Status: conventions adopted 2026-10-06 with the experiment framework
(docs/EXPERIMENTS.md, branch `experiment-framework`). The tooling is
`python -m catan_engine.experiments` (`fingerprint`, `fingerprint-diff`,
`index`, `run`); freezing a baseline is a manual procedure (below).

A policy is anything `headless.resolve_policy` accepts: a short name
(`random`, `weighted`, `builder`, `jev`) or `module:factory` (for example
`catan_engine.trader:trader_factory`). Every command below runs from the
repository root with `PYTHONPATH=src`.

## How a version is identified

Two hashes, both 12 hex characters. Experiments record both; report labels are
`name@policy_hash`.

| | `policy_hash` | `behavior_hash` |
|---|---|---|
| What it covers | The code and data the policy runs on: every non-stdlib module loaded while a clean interpreter plays a short game with the policy (setup plus 40 main-game decisions: engine, `headless`, `game_stats`, the policy's own modules and anything they import, native extension modules; installed packages by distribution name and version), every other file it opened only for reading (checkpoints, tables; keyed by repo-relative path, temp dirs and `/proc`, `/sys` excluded), every `CATAN_*` environment variable (e.g. `CATAN_OPENING_MODEL`), its factory config, the spec's `artifacts` and the whole `src/catan_engine/models/` directory | What the policy does: its action at each of 100 fixed positions of a committed bank (`experiments/banks/<rules>.json`), built fresh with a fixed seed per position |
| Changes when | Any of those files changes, even a comment or an engine edit that never affects this policy | A choice changes at one of the bank positions |
| Use it for | "Is this exactly the code that produced that result?" Resume refuses a changed `policy_hash` | "Did this edit change how it plays?" Two policy hashes with one behaviour hash played the same on the bank |
| Depends on | Backend (a `rust` run also loads the native module) | The bank (rules: `base3p`, `base4p`, ...) |

Limits of the behaviour hash:
- It measures stateless choice from a fresh policy. A policy with in-game
  memory is approximated: it sees the observation's recent public events, not
  its own earlier decisions.
- 100 positions sample setup, early, mid and late game of weighted-policy
  reference games; a change that only matters elsewhere can keep the hash.
- External policies (`jev`) are skipped: a decision is a paid request.
- Rulesets without a committed bank (`base3p` and `base4p` are committed) get
  an ad hoc bank, generated once and cached in the experiments directory, and
  the result says `ad hoc`. Commit a bank with `experiments bank RULES` when a
  ruleset becomes routine.

Commands:

```
PYTHONPATH=src python -m catan_engine.experiments fingerprint builder --rules base3p --output /tmp/builder-old.json
# ... edit the policy ...
PYTHONPATH=src python -m catan_engine.experiments fingerprint builder --rules base3p --output /tmp/builder-new.json
PYTHONPATH=src python -m catan_engine.experiments fingerprint-diff /tmp/builder-old.json /tmp/builder-new.json
PYTHONPATH=src python -m catan_engine.experiments index --policy builder --rules base3p
```

`fingerprint` prints `name@policy_hash behaviour <hash> on bank <id>`;
results are cached by (policy_hash, bank id, evaluator) in
`work/experiments/.fingerprints/` (`$CATAN_EXPERIMENTS_DIR` moves it), so a
slow policy pays once per version. The evaluator is a hash of
`fingerprints.py`, so a changed evaluator never reuses old results. A bank's
id includes a digest of its content and is checked on load: a hand-edited
committed bank is refused (regenerate it with `experiments bank RULES`), and
a damaged ad hoc bank is regenerated.
`fingerprint-diff` prints % agreement overall and per phase plus the differing
positions. `index` lists finished experiment runs (from
`work/experiments/index.jsonl`) and marks a policy name that appears with
several `policy_hash` values (`*`).

## Official and exploratory runs

A run is **official** only if, when it ran, the tree was clean under `src/`
and the spec file was committed and unchanged, and its content is the spec
that ran (a spec changed in memory, e.g. through the Python API, is not). Anything else is
**exploratory**: shown in the report header and the index, never refused. A
directory resumed by several runs is official only if every invocation that
wrote games to it was (each game row names its invocation, so an interrupted
run counts); a rerun that finds every task finished does not count. Cite
official runs as evidence; use exploratory ones for development.

## Naming baselines: `name@label`

When a policy version becomes a reference (a baseline other results are
compared with), give it a human label, for example `builder@2026-10-a`:

1. Run an official experiment with it (clean `src/`, committed spec) and keep
   the output directory.
2. Freeze its data: copy any weights, tables or models it loads into
   `work/policies/<name>@<label>/` (`work/` is not committed; keep the copy).
3. Write `work/policies/<name>@<label>/CARD.md`: the policy name and how to
   build it (`module:factory`), `policy_hash`, `behavior_hash` and bank id,
   the git commit, the source experiment directory and its headline result.
4. Tag the commit: `git tag policy/<name>/<label> <commit>`.
5. Add a row to the changelog below.

Later results then say "vs `builder@2026-10-a`" and anyone can rebuild it from
the tag and the frozen data.

## Changelog

One row per labelled baseline or behaviour change worth remembering. Hashes
are from `experiments fingerprint NAME --rules base3p` (behaviour on bank
`base3p-v1-9e865e09`; `base4p-v1-001beb24` in brackets). `policy_hash`
values depend on every loaded file, so recompute them after a merge; the
behaviour hashes should not move unless a choice changed or the bank changed.

A behaviour hash belongs to its bank: each position's policy seed derives
from the bank id. Base's sea ring (5d12cd3) changed the banks' state checks
and so their ids (`base3p-v1-d9d13d93` -> `9e865e09`, `base4p-v1-e5603cbd` ->
`001beb24`) at the same 100 positions. Evaluated under the old ids, all four
policies reproduce their old behaviour hashes exactly, so the ring changed no
choice; the new hashes differ only through the seeds.

| Date | Policy | Label | policy_hash | behavior_hash base3p [base4p] | What changed | Evidence |
|---|---|---|---|---|---|---|
| 2026-10-06 | `builder` | - | `e19945ce65f2` | `f800da8b0329` [`02764900fa9e`] | First recorded state (after merging main's Base sea ring into `experiment-framework`); no history before this. Before the ring: `5bbf7563f44f` [`6276739b514c`] on the old banks | `experiments fingerprint` |
| 2026-10-06 | `weighted` | - | `e12d7d52e4fc` | `7d47372e383a` [`01a5c89e6a6d`] | First recorded state, as above. Before the ring: `f8763ad43d1a` [`255cbeeded26`] | `experiments fingerprint` |
| 2026-10-06 | `random` | - | `0a887de66157` | `1a0621c9fc62` [`140a17263185`] | First recorded state, as above. Before the ring: `6bc9707ce22f` [`7c1735c861af`] | `experiments fingerprint` |
| 2026-10-06 | `catan_engine.trader:trader_factory` | - | `539e2b776a51` | `0c8d20e92b9f` [`4d6822433036`] | First recorded state, as above. Before the ring: `26c06dfcad17` [`8ad3b255f330`] | `experiments fingerprint` |
| 2026-10-16 | `catan_engine.expansion_builder:ExpansionBuilder` | - | `2a4a733c2731` | `b661566392bc` on `base4p-ck-v1-24a84c99` | Progress-card templates scored (`card_policy='scored'`; the `timed` hold rules measured worse and stay optional); before: random choice among a card's templates, hash `7ad5dcce3a47` / `ee3f463d336e` | docs/benchmarks/ck-card-play-2026-10-16.md |
| 2026-10-16 | `catan_engine.expansion_mcts:SearchPolicy` | - | `08d440467fc0` | `7719a88050b6` on `base4p-ck-v1-24a84c99` | Inherits the Builder's card policy; before `649fd4f1efb3` / `c0b856881f25` | docs/benchmarks/ck-card-play-2026-10-16.md |
| 2026-10-17 | `catan_engine.expansion_builder:seafarers_marginal` (room Builder, Seafarers-only rooms) | - | `ed5698f8c7b6` | `cca9bae10ad6` on `new-shores4p-v1-5e423826` (ad hoc) | `route_policy='marginal'`: while a connected open site waits (and a settlement piece is left), paid routes score only their improvement over it and maritime trades skip ROAD/SHIP targets. Now the room default for Seafarers-only rooms (`builder_models.playable_builder`); C&K modes stay greedy. Before: `seafarers_greedy` `5c493d4f7f82` / `ad3a39e95b64`. +10.6 pp head to head on New Shores, +22.2 pp on Four Islands | docs/benchmarks/seafarers-routes-2026-10-17.md |
| 2026-10-18 | `catan_engine.builder_params:port_route_tuned` (room Builder, Base rooms) | - | `df605d399477` | `0520e6e92aed` [`83836251d527`] | `tuned_fixed` CMA-ES weights plus `port` = the tuned income weight, on `port_gain` and on expansion-site (route) targets. Now the room default for Base rooms with no expansions (`builder_models.playable_builder`); the previous default, plain `BuildPolicy`, stays selectable as room kind `builder-classic`; `builder-tuned` (`tuned_fixed`) unchanged. Headless `builder` is still plain `BuildPolicy`. +5.2 pp [+2.1, +8.4] at 4p and +7.5 pp [+3.8, +11.3] at 3p head to head vs `builder-tuned` | docs/benchmarks/port-value-2026-10-17.md |
| 2026-10-19 | `catan_engine.initial_placement_learned:learned_ck_builder` (room Builder, Base + C&K rooms) | - | `28e6d727dcf5` | `d9d362345d20` on `base4p-ck-v1-24a84c99` (ad hoc) | `LearnedSetup` picks setup settlements by the fitted `ck-builder` weights; every other decision is the C&K checkpoint Builder's. Now the room default for Base + C&K rooms (`builder_models.playable_builder`); `playable_builder(..., learned_setup=False)` / `checkpoint_ck` is the previous default, still the `initial_placement` control arm (`room_ck_builder`). Base, Seafarers and Seafarers + C&K rooms unchanged. +8.7 pp [+6.5, +11.0] over 2000 games; re-check +8.0 pp [+3.8, +12.2] over 600 fresh games | docs/benchmarks/initial-placement-learned-setup-2026-10-18.md |
| 2026-10-19 | `catan_engine.builder_models:ck_room_mcts` (room MCTS, Base + C&K rooms) | - | `e22eadad1efb` | `79c081b68fcd` on `base4p-ck-v1-24a84c99` (ad hoc) | `LearnedSetup` (fitted `ck-builder` weights) over `SearchPolicy`: room default MCTS for Base + C&K rooms (`builder_models.playable_mcts`); `learned_setup=False` is plain SearchPolicy, unchanged in all other rooms. +12.8 pp [+7.5, +17.8] over plain MCTS (400 games). New C&K baseline vs room Builder: MCTS 26.4% vs Builder 23.6% (800 games) | docs/benchmarks/ck-baseline-2026-10-19.md |
| 2026-11-24 | `catan_engine.expansion_builder:seafarers_explore` (room Builder, Seafarers-only rooms) | - | `5a3f72a7a4e9` | `a0a9c08c1d28` on `fog-islands4p-v1-077b58c6` (ad hoc) | `seafarers_marginal` plus `explore_weight=2`: ship routes also target open vertices on undiscovered fog at their expected site value (public fog-stack odds) and ships score expected discovery cards. Now the room default for Seafarers-only rooms; identical play on maps without fog (New Shores hash `cca9bae10ad6` unchanged). Before: `seafarers_marginal` `c24cb723069b` / `6f9986e76c4d`. +9.5 pp Fog Islands, +4.5 pp Oceania, pooled +7.0 pp [+4.6, +9.4]; seats settling off home 3%→43% (Fog), 1.5%→50% (Oceania) | docs/benchmarks/seafarers-explore-2026-11-24.md |
| 2026-11-25 | `catan_engine.builder_models:ck_room_builder` (room Builder, Base + C&K rooms) | - | `6056bd5d27c6` (as `ck_room_builder_aqueduct`) | `d9d362345d20` (bank has no Aqueduct positions; picks differ in replays) | `choice_policy='aqueduct'`: the Aqueduct resource is the one that best advances the purchase targets (was a random tie-break, 50% on target → 100%). Now the room default for Base + C&K rooms; combined rooms and the room MCTS unchanged (MCTS arm null, +0.2 pp). Before: `ck_room_builder` `3c2479b1eec8`. +4.0 pp [+1.2, +6.8] over 600 games | docs/benchmarks/ck-leaks-2026-11-25.md |
| 2026-12-06 | `catan_engine.bot_catalog:base_v2_snake` (`builder-v2` on Base) | `base-v2@2026-12-05` | `b1a1bdd3c6f0` | [`15bb4c7c8910`] on `base4p-v1-001beb24` | `base-builder-v2` weights (`sqrt` pips, expansion room, `brick_lumber`, `ore_grain`, number shape, matching `2:1` port pips) + 1-ply `SnakeSetup` lookahead over `port_route_tuned` play. +30 Elo [+3, +58] (4p, 960g) and +37 Elo [+11, +64] (3p, 720g) no-trade; flat with heavy Base trading (15.1 trades/game). Frozen v1 baseline `base_v1_tuned` keeps behaviour `83836251d527` | docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md |
| 2026-12-06 | `catan_engine.bot_catalog:ck_v2_snake` (`builder-v2` on Base + C&K) | `ck-v2@2026-12-05` | `f53243e5ae12` | `42cfdc1a4947` on `base4p-ck-v1-24a84c99` (ad hoc) | `ck-builder-v2` weights (Turn-0 starting hand + `has_knight_trio` + `min_wog_pips`) + 1-ply `SnakeSetup` + exact turn-around City/Settlement pair ordering (0% swap error) over `ck_room_builder_full` play. +36 Elo [+15, +59] (4p, 1,440g), +55 Elo [+22, +88] (3p, 960g), +61 Elo on MCTS (960g); cuts Attack #1 city loss 38.6%→25.6%. Frozen v1 baseline `ck_v1_room` keeps behaviour `349d10d07242` | docs/benchmarks/ck-setup-v2-and-anatomy-2026-12-05.md |
| 2026-12-06 | `catan_engine.bot_catalog:ck_v2_snake_trader` (`builder-v2-trader` on Base + C&K) | `ck-v2-trader@2026-12-05` | `b734f0bbf8f1` | `a0c42d69d47a` on `base4p-ck-v1-24a84c99` (ad hoc) | `ck_v2_snake` wrapped with `CKNegotiator` (`ck_trader.py`: C&K targets, commodities, pre-Attack-#1 barbarian urgency & safe-seat guard; 6.8 trades/game at 4p, 5.3 at 3p, 0 illegal actions). +62 Elo [+34, +91] vs no-trade v1 control (960g); +28 Elo (4p, 800g) / +44 Elo (3p, 600g) at all-trading tables; cuts speed-standardized A1 city loss 32.7%→26.7% (22.6% for v2) | docs/benchmarks/setup-v2-and-ck-trading-2026-12-05.md |
| 2026-12-06 | `catan_engine.bot_catalog:seafarers_v2_snake` (`builder-v2` on Seafarers) | `seafarers-v2@2026-12-05` | `e191bedd9f31` | `05cf27e1d843` on `new-shores4p-v1-5e423826` (ad hoc) | `seafarers-builder-v2` weights + `SeaSnakeSetup` over `seafarers_room_builder` play. +58 Elo over v1 room Builder; 58.1% foreign-island reach | docs/benchmarks/seafarers-base-sxp-2026-12-05.md |
