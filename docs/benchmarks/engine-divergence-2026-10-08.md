# Python-vs-Rust engine divergence (Builder, base game) — 8 October 2026

Status: diagnosed and fixed 9 October 2026 on branch `engine-divergence-20261008`
(cut from `main` at cc02b9b). Numbers:
[engine-divergence-2026-10-08.json](engine-divergence-2026-10-08.json); tools
`scripts/diff_backends.py` (lockstep bisect) and `scripts/sweep_backends.py`
(paired sweeps).

**Headline.** The two engines never disagreed on rules: fed the same actions,
engine state, chance stream and every observation *value* were identical at
every step of the reported game (seed 102, board seed 502, 4 Builders). The
games diverged because the native view serialised dicts with **sorted keys**
while the Python view keeps insertion order, and the Builder's robber
heuristic sums floating-point production in `layout.hexes` order. A 3-way
exact tie in Python became a 2-way tie in Rust (2 ulp apart), so the seeded
tie-break picked a different hex at decision 240. Before the fix **13 of 128
(10.2%)** 4-player and **1 of 128 (0.8%)** 3-player Builder games diverged;
after it **0 of 128** in each sweep, and observations are byte-identical for
the whole game. The fix is on the native side (view ordering); the Python
engine is unchanged.

## Reproduction

```
PYTHONPATH=src python3 -c "
from catan_engine.headless import play_game
for b in ('python','rust'):
    r = play_game(102, ['builder']*4, players=4, board_seed=502, backend=b, stats=False)
    print(b, r['winner'], r['turns'])"
```

| Backend (before fix) | Winner | Turns |
|---|---|---|
| python | 2 | 122 |
| rust | 0 | 120 |

## Divergence rate (Builder x4 / x3, base, seeds 100-131 x board seeds 500-503)

A game matches when both backends produce the same decision trace and the same
outcome, winner, turns, steps and true scores. Policy seeds are
`seed*1009+seat` on both sides.

| Sweep | Games | Divergent before | Divergent after | Errors |
|---|---|---|---|---|
| 4 players | 128 | 13 (10.2%) | 0 | 0 |
| 3 players | 128 | 1 (0.8%) | 0 | 0 |

Of the 13 divergent 4p games, 4 changed the winner (102/502, 123/501, 131/500
and one more; see JSON), the rest only the length or a late decision. The
first divergent decision was at step 97-381 (turn ~25-100), never in setup.

## Bisect

`scripts/diff_backends.py --seed 102 --board-seed 502 --players 4` drives a
`SeafarersEnv` and a `RustSeafarersEnv` in lockstep with the Python Builder's
actions and compares, after every step, the full native state against
`rust_backend._initial_state(python_game)`, the Mersenne Twister words, and the
observations.

1. Same actions in: **no state, RNG or value difference through the whole game**
   (122 turns). Dice, development deck order, robber, discards, longest road,
   ports and setup all agree. Fingerprints are not comparable across engines by
   design (`engine` tag, indexed state), so the comparison is on the state JSON.
2. Independent Builders per backend: first differing action at **step 240,
   turn 65, phase `move_token`, seat 1**: Python `h_q4_r2`, Rust `h_q2_r4`.
   The two Builders' `random.Random` states were identical up to that step, and
   the sorted observations were equal, so the difference is inside the policy's
   arithmetic.
3. `BuildPolicy.choose_action` picks `max(actions, key=(blocking_value, rng))`
   with `blocking_value = 3*own - rivals` from `Position.production()`, which
   accumulates `rate * pieces` over `self.board.hexes.values()`, that is in
   `view["layout"]["hexes"]` key order.

| Robber target | Python blocking value | Rust blocking value |
|---|---|---|
| h_q2_r4 | 1.0277777777777777 | 1.0277777777777777 |
| h_q2_r8 | 1.0277777777777777 | 1.0277777777777777 |
| h_q4_r2 | 1.0277777777777777 | 1.027777777777777**5** |

Seat 2's income with the robber on h_q4_r2 summed to 0.611111111111111 in
Python's hex order (`h_q2_r0, h_q1_r1, h_q3_r1, ...`, the engine's layout
insertion order) and to 0.6111111111111112 in sorted order (`h_q-1_r1,
h_q-1_r3, ...`). Python then had a three-way tie broken by the Builder's seeded
`rng.random()` in favour of h_q4_r2; in Rust h_q4_r2 lost the tie outright.
From there the games are different games.

## Which side is wrong

Neither engine breaks a rule, so the official rules do not arbitrate this. The
contract is that `RustSeafarersEnv` reproduces `SeafarersEnv` for policies, and
the Python engine is the reference: the native *view* was wrong to reorder
dict keys. `rust_backend.RustGame.view` already re-imposed Python's order on
`bank`/`resources`/`commodities` ("Python policies sample these insertion
orders; serde emits sorted keys"); `layout.hexes`, `layout.edges`, `buildings`,
`routes`, `roll_stats`, `improvements`, event fields and `turn_flags` were not
covered. The existing parity tests compared dict *key sets*, so they passed.

The Builder's sensitivity to summation order is a separate fragility (an
order-independent sum, e.g. in 36ths, would remove it), but changing it alters
the Python reference's decisions in exactly these tie cases and so every
Builder result and behaviour hash; not changed here.

## Fix (native side)

- `native/Cargo.toml`: `serde_json` with `preserve_order`, so the initial
  Python view's layout/player/scenario key order survives into every native view.
- `native/src/game.rs`: `building_order`/`route_order` (placement order, like
  the existing `knight_order`), emitted for `buildings`/`routes`; `roll_stats`
  counts in 2..12 order; `special_build` key order. Older snapshots without the
  order fields fall back to index order; inconsistent orders are rejected.
- `native/src/cards.rs`, `ck.rs`, `events.rs`: `ordered()` helper replaces
  `BTreeMap` for improvements, commodities, decks, knights (knight order),
  material/card change key order and track counts (first-appearance order).
- `src/catan_engine/rust_backend.py`: exports the placement orders, rebuilds
  them in `to_python`, Python `turn_flags` key order.
- `tests/test_rust_backend.py`: `differences()` now compares key order; new
  `test_builder_games_match_across_backends_seed_102_board_502` plays the game
  on both backends with independent Builders and requires identical decisions,
  winner (2), turns (122) and scores.

The native `state()` JSON gained two fields, so native fingerprints computed
before this change differ from new ones. One pinned native golden exists,
`tests/test_experiments.py` (`base`, 3p, weighted, seed 11, 400 decisions):
its 400 decisions are unchanged and equal the Python case's, so only the
fingerprint and record sha were re-pinned (`331e754e...` -> `d70ac8d2...`).
No native replay record is stored under `docs/` (checked with
`grep rust-catan-v1`, including the gzipped game archives); Python golden
fingerprints and replays are untouched.

## Verified

- Lockstep (`scripts/diff_backends.py`), after the fix, including dict key
  order: base Builder 102/502 4p and 131/500 4p identical for the full game;
  base 5p classic random identical. Residual outside the base game: in
  Seafarers (`new-shores` 3p random, step 21) and C&K (`base` C&K 3p random,
  step 1208, after `DIPLOMAT`) only the key order of `view.routes` differs,
  because Python's `_can_move_ship`/`_open_route_edges` legality probes pop and
  re-insert routes in its own dict; values agree. Not imitated; documented in
  `docs/RUST_BACKEND.md`, together with `metropolis_tracks` (C&K), which the
  native view emits in vertex order (Codex review spot check).
- Codex review (GPT-5.6, `codex-run.sh review --uncommitted`): one finding,
  accepted and fixed: the C&K `DIPLOMAT` route removal in `cards.rs` did not
  drop the edge from `route_order`, so a later `state()` snapshot would have
  failed `Game::load`'s consistency check and a rebuilt road would have kept
  its old position. The progress-card parity test now reloads the native
  state after every card effect. The expansion parity tests compare `routes` as a set
  for that reason and everything else in order.
- Sweeps above (256 paired games before, 256 after).
- Tests: `cargo test`, `cargo fmt --check`, `cargo clippy` clean.
  `tests/test_rust_backend.py`, `tests/test_native_extended.py`,
  `tests/test_native_recording.py`: 137 passed (run on the build before the
  Diplomat `route_order` fix; the Diplomat parity test and the seed-102
  regression were rerun on the final build and pass). Full suite
  (`python -m pytest -q -x`): 1312 passed, 0 failed, on the final build (commits 0687d03..b433e22), after re-pinning the one native golden in `tests/test_experiments.py`.

## Affected results

Results produced with `backend=rust` and an order-sensitive policy are legal
games but not the games the Python engine would have played for the same
seeds; with the Builder, roughly one 4p game in ten (one 3p game in 100)
differs, with no systematic direction known. Checked:

| Result | Backend | Exposure |
|---|---|---|
| `builder-tuning-2026-10-06` (branch `builder-tuning`) | python only | none; it only reported this divergence |
| `opening-placement-2026-10-03.json` (complete runs, `catan_engine.opening:trained`/`weighted`) | rust | the only frozen result in `docs/benchmarks/` recorded with `backend: rust`; its policies were not audited for key-order sensitivity, so its exact game outcomes may not reproduce on the Python engine. Not re-run here |
| `rust-backend-2026-10-02.json`, `rust-late-game-profile-2026-10-02.json` | rust | speed/memory measurements; unaffected as such |
| `experiments/specs/*.json` | python | none |
| Builder behaviour hashes, Python golden fingerprints, Python replays | python | unchanged; the Python engine and the Builder are untouched |

Any future native run of an order-sensitive policy should be preceded by a
`scripts/diff_backends.py` spot check; `scripts/sweep_backends.py` gives the
paired-game rate.
