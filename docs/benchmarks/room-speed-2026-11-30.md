# Room speed: per-bot-action overhead (2026-11-30)

Branch `overnight-room-speed` (base main 6a9ac97). Follows the room bot QA run
(`room-bot-qa-2026-11-30.md`, branch `overnight-bot-qa`), which found web-room bot turns take ~0.3–1 s on
large maps while the bots decide in < 1 ms: about half the time was the per-move autosave and ~30% a
`deepcopy` of the game made to validate each Builder/MCTS move.

**Question.** Can the room's per-action overhead be cut without changing game results or save semantics?

**Answer.** Yes. A bot action now costs **3–6.6x less** room time (Python backend all-bot games:
Fog Islands 33.6 → 7.1 ms, Greater Catan 45.6 → 11.2 ms per bot action). The same seeds give
byte-identical final games in all 24 before/after pairs, and every saved file restores the exact final
position.

## Profile before (cProfile, Python backend, 4 Builder bots, all-bot room games)

Fog Islands seed 1 (449 bot moves, 33 s under the profiler): `MatchStore.append` 62% (of which the
save codec `encode` 33%, `fsync` 13%, `zlib` 7%, `json.dumps` 6%), validation `deepcopy` 28%,
`game.view` 7%, bot decisions < 2%. Greater Catan looked the same.

## Changes (`src/catan_engine/seafarers_server.py`, `src/catan_engine/seafarers_saves.py`)

1. **No validation copy for listed legal moves.** A Builder/MCTS action that is exactly (JSON-equal, so
   `True != 1`) one of the engine's listed legal actions for that seat is applied to the live game, as a
   human's action already is. Anything else (e.g. a filled-in discard or gold choice, ~3% of moves) still
   goes through `deepcopy` + `act` on the copy. Checked offline over 5,780 moves on five maps (with and
   without C&K): a view taken before a move never changes when the move is applied (no aliasing of the
   `before` view), and all 13,075 listed templates that the engine rejected left the game unchanged
   (`work/room-speed/view_alias.py`, not committed).
2. **One autosave per bot turn instead of per bot move.** Bot moves inside one turn are kept in
   `Room._unsaved_moves` and written in the next record as `prior_moves` (the record's `move` stays the
   last action). A record is written when a turn ends, when any human action (including an automatic
   trade decline) is saved, after at most 40 coalesced moves (well under the 160-event room log, so the
   journal still holds every event for the report), and at the end of every `_pump_bots` call — the
   `durable` wrapper writes before the room lock is released, so no human can see or act on an unsaved
   position. A failed write keeps its moves for the retry.
3. **Cheaper writes.** `encode` dispatches on the exact type with cached record field names (same output
   as the old isinstance chain — tested against a copy of the old codec on played games); zlib level 1
   (any level decompresses the same); a move-less checkpoint identical to the last one this process
   wrote is skipped (e.g. the second write after `act` → `_pump_bots` → `act`).

**Save semantics.** Format (`catan-room-journal-v1`) and restore are unchanged; old journals load.
What changes is granularity: the journal now has a restorable checkpoint per bot turn (and per human
action), not per bot move; every move is still recorded (`prior_moves` + `move`, read by the offline
inspector `python -m catan_engine.seafarers_saves --room CODE`). **Durability:** a human action is
written before any bot replies; a crash in the middle of a bot burst restores the last turn boundary
(or the human's action), with game and bot policy state from the same instant, and bots paused as before.

## Result: ms of room time per bot action

Measured with `scripts/room_speed_bench.py` (wall time inside `start` / `_pump_bots` / `act`, divided by
bot actions; scripted human decision time excluded; autosave on btrfs under `work/`, with fsync). 4
players, Builder bots, seeds 1–3; before = main 6a9ac97, after = this branch, run alternately one game at
a time on a shared, loaded 8-core machine (load ~8), so absolute numbers are noisy; ratios are stable.

| mode | bot actions | before ms (CPU) | after ms (CPU) | speed-up | records per bot action | same final games | restore exact |
|---|---|---|---|---|---|---|---|
| Fog Islands | 1504 | 33.6 (28.0) | 7.1 (6.5) | 4.7x | 1.02 → 0.28 | 3/3 | 6/6 |
| Greater Catan | 2272 | 45.6 (39.7) | 11.2 (9.9) | 4.1x | 1.02 → 0.28 | 3/3 | 6/6 |
| Base | 904 | 21.8 (19.4) | 6.7 (6.0) | 3.3x | 1.03 → 0.28 | 3/3 | 6/6 |
| Base + C&K | 1467 | 30.9 (21.6) | 4.7 (4.0) | 6.6x | 1.02 → 0.20 | 3/3 | 6/6 |
| New Shores + C&K | 1636 | 33.3 (28.3) | 6.0 (5.5) | 5.6x | 1.02 → 0.20 | 3/3 | 6/6 |
| Fog Islands, human seat 0 | 1077 | 51.5 (45.6) | 17.2 (15.7) | 3.0x | 2.01 → 0.61 | 3/3 | 6/6 |
| Greater Catan, human seat 0 | 1620 | 65.9 (58.4) | 21.9 (20.1) | 3.0x | 1.84 → 0.54 | 3/3 | 6/6 |
| Fog Islands, Rust backend | 1504 | 20.1 (15.9) | 8.7 (7.8) | 2.3x | 1.02 → 0.28 | 3/3 | 6/6 |

Human-seat rows include the room time of the human's own actions (each still saved at once), spread over
the bot actions. A ~10-move bot turn on a big map drops from roughly 0.3–0.5 s to ~0.1 s.

**Where the time goes now** (Greater Catan seed 1 profile): `game.view` ~48% (4 views per bot move:
`_acting_players` builds a full `view(0)`, `bot_observation`, before and after), autosave ~42% (of which
`fsync` ~12%), bot decisions ~3%.

## Tests

- New `tests/test_room_speed.py`: fast codec equals the old codec on played games and edge types; exact
  `_listed` matching; same seeds give the same final game, revision and event log with the fast paths on
  and off (validation copy forced, coalescing off); after every bot burst the journal ends with the live
  position, and the final file restores an identical game and views; every applied move is in the
  journal exactly once and in order; a restart mid-game then play-on matches an uninterrupted game; a
  failed coalesced write keeps its moves for the retry; identical positions are not written twice.
- `tests/test_seafarers_saves.py`: the history test now counts moves across `prior_moves` + `move`
  (records with a move are fewer by design).
- Passing: `test_room_speed.py`, `test_seafarers_saves.py`, `test_seafarers_server.py` (Python and Rust
  backends), `test_seafarers_room_stats.py`, `test_ck_room_setup.py`, `test_expansion_builder.py`.
- Codex adversarial review of the diff: no actionable defects found.

## Next, if more speed is wanted

- `_acting_players` could read the engine's acting players instead of building a full `view(0)` per bot
  step, and the `before` view could be reused from the observation (care: policies mutate observations).
- `fsync` per turn could be relaxed to per burst for all-bot stretches only, at the cost of losing more
  bot moves on power loss (never a human's).
