# Native rules backend and agent API

The playable Python engine is `SeafarersGame`; the browser server uses Python's
standard-library `ThreadingHTTPServer`. The project includes a Rust rules engine
through PyO3. Python remains the HTTP host, seeded map/deck initializer, and
DS/RL/policy layer. Every normal transition after initialization—including
legality, dice, hidden card draws, ships, fog, progress cards, awards and
victory—runs in Rust. Host position editing and snapshot import/export use the
established Python tools and convert back to native state before play resumes.
The smaller deterministic `Engine` kernel remains separate.

## Run from a source checkout

Requires Python 3.12+ and a Rust toolchain; the first Cargo build downloads the
locked dependencies. Build against the same Python interpreter you will run:

```bash
python scripts/build_native.py
PYTHONPATH=src python -m catan_engine.seafarers_server --backend rust --port 8877
```

Open <http://127.0.0.1:8877>. Base, Seafarers, Cities & Knights and combined
rooms use the existing UI. Python remains the default backend; omit
`--backend rust` to use it. The native binary is local and ignored by Git;
rebuild when changing interpreter, platform or native sources.

Headless experiments use the same policy interface and worker runner:

```bash
PYTHONPATH=src python -m catan_engine.headless run --backend rust --scenario fog-islands --cities-knights --players 3 --seeds 12 --policies weighted --workers 1 --output work/native-run
```

Durable Python research journals, replay recovery and player/omniscient dataset
export also support native episodes:

```bash
PYTHONPATH=src python -m catan_engine.benchmark --backend rust --scenario fog-islands --cities-knights --players 3 --seeds 12 --max-steps 80 --output work/native-journals
PYTHONPATH=src python -m catan_engine.dataset work/native-journals/seed-12-seat-0 --visibility player --output work/native-transitions.jsonl
```

Use `max-steps 5000` for a full experiment; 80 is a short integration check.
Journals are private and include full research state. Player exports filter
private information, and engine tags select the correct recovery/replay path.
Resource benchmarks below exclude journal disk writes and fsync.

## Agent interaction is a shared core contract

Use `SeafarersEnv` for Python or `RustSeafarersEnv` for native rules. Both expose
`reset(seed=...)`, `observe(player)`, `step(player, action)`, episode flags and
replays. Observations retain schema version 2 and contain:

- `view`: public board, scores, banks and status; the viewer's private hand and
  rule-authorized revelations; filtered recent events and turn flags.
- `action_templates`: canonical legal templates for the scheduled actor.
- `parameters`: count/list/bundle constraints for discards, gold, bank trades,
  domestic trades and progress choices. Fill the described field before stepping.
- `actor`, `scheduled_actor`, `step`, `terminated` and `truncated`: explicit
  scheduling and bootstrap state. Stop stepping when `actor` is `None`.

```python
from catan_engine.rust_backend import RustSeafarersEnv
from catan_engine.rl import RandomPolicy

env = RustSeafarersEnv("fog-islands", 3, cities_knights=True)
observation = env.reset(seed=12)
policies = [RandomPolicy(12 * 1009 + seat, favor_building=True) for seat in range(3)]
while env.actor is not None:
    actor = env.actor
    action = policies[actor].choose_action(observation)
    observation = env.step(actor, action)["observation"]
record = env.replay_record()
assert RustSeafarersEnv.replay(record).fingerprint() == env.fingerprint()
```

Non-Python agents can start the JSON-lines process:

```bash
PYTHONPATH=src python -m catan_engine.agent --backend rust --scenario base --players 3
# Use --backend python for the original rules, or add --cities-knights.
```

Send one JSON request per line on stdin; receive one JSON response per line on
stdout. Start with `{"op":"describe"}` to discover protocol/observation versions,
the backend, public game options, rollback guarantees and supported commands. Responses have `ok` and either `result` or a structured `error`.

```json
{"op":"describe"}
{"op":"reset","seed":17}
{"op":"observe"}
{"op":"state","player":1}
{"op":"step","player":0,"action":{"type":"setup_settlement","vertex":"<legal vertex ID>"}}
```

Copy a currently offered template and supply its parameters. The example vertex
is a placeholder, not a valid command. `state` aliases the player observation;
it never returns omniscient research data. Bad requests produce errors and the
process accepts subsequent requests. The Python JSON process uses safe
transitions; native transitions always roll back invalid actions, including RNG.

This is a trusted local API: the caller chooses a seat. Web rooms retain their
existing seat-token authorization. Opponent private hands, future decks, hidden
fog truth, seeds and RNG are excluded from ordinary observations. Explicit
`research_state()` and replay exports are private experiment artifacts.

Ordinary observation schemas are shared. Omniscient native research states use
the indexed Rust representation and an engine tag; they are not the historical
Python research-state format.

Native views reproduce the Python view's dict key order, not a sorted one:
serde_json runs with `preserve_order`, the initial Python view supplies the
static layout order, and `building_order`/`route_order` in the native state
record placement order for `buildings`/`routes`. Policies iterate these dicts
(the Builder sums hex production in `layout.hexes` order), so a sorted view
changed floating-point ties and decisions in about 10% of 4-player Builder games
before 2026-10-08 while the engine states agreed
([engine-divergence-2026-10-08](benchmarks/engine-divergence-2026-10-08.md)).
Known residual: in Seafarers and Cities & Knights the Python engine's own
`routes` order is perturbed by ship-move and Diplomat legality probes, which
the native view does not imitate, and `metropolis_tracks` is emitted in vertex
order; values match, only those key orders differ.

Native records carry `rust-catan-v1`; replay them with the native environment.
Historical Python records retain their original replay path. Seeded DS policies
match Python outcomes; native room-local bots use `RandomPolicy` with a separate
random stream, so legacy browser bot traces are not interchangeable.

## Verification and resource measurements

Verification: the final full regression run passed 852 tests, including native
journal recovery/dataset exports, rebuilding with a live
agent, deferred snapshot validation and Crane metropolis upgrades. Complete
Base and C&K/combined parity matches compare observations, legal templates,
parameters, rewards and private event history after every action, with all-seat
checks throughout. Expansion map tests cover all supported scenarios; all 23
playable progress cards exercise every offered choice in prepared positions.
Native records replay to identical fingerprints. Cargo tests, formatting and
Clippy pass; Node checks and bundled web assets pass.
The validated tree was fast-forwarded into `main`; a fresh release build in the
main checkout passed 53 focused agent, journal, headless, external-bot and host
control integration checks. The latest light Chromium pass covered all four
game modes with real board clicks, rolling/turn handoffs, desktop/mobile 2D/3D,
reload and independent guest visibility. No page errors or horizontal overflow
were found. Local evidence is under `work/rust-rewrite/tree/work/ui-light-20261002/`
relative to the original checkout.

Five/six-player native coverage additionally crosses all five supported extended
maps with both seat counts, paired/Classic turns and C&K on/off (40 configurations).
Eight complete expansion matches use each scenario's default victory target,
comparing the next actor's observation and full private event/audience facts on
every action, with periodic all-seat observations, conservation checks and exact
replay fingerprints. Run `python -m pytest tests/test_native_extended.py` after
building the native extension. Oceania retains its existing 3–4-player limit.

**Greater Catan is Python-only.** The native engine has no number-token
depletion, home-token choice or 8-city limit. `RustSeafarersEnv`,
`RustPlayableGame` and native rooms therefore raise a `ValueError` for
`greater-catan`, and a native server omits it from `/api/scenarios`. This avoids
silently running the wrong rules (`seafarers_maps.NATIVE_UNSUPPORTED_SCENARIOS`).

Chromium acceptance passed against the opt-in native server: real setup/turns,
trades, discard and gold choices, host position tools, fog snapshot roundtrips,
all six map catalogs, desktop/mobile sizes, 2D/3D switching and checkpoint/reload
recovery. Twelve additional five/six-player native browser profiles passed real
setup, special-turn handoffs, independent guests, 2D/3D and mobile layout checks;
they span Base/C&K and all four extended Seafarers maps, including combined play.
Their local evidence is under `work/native-five-six/`. HTTP remains Python;
transport/server-load performance, training-model
performance and power consumption are not measured. Native parity follows the
existing playable engine, including its documented rule limitations.

Claude reviewed the Base patch and the expanded source using the local
`claude-review` skill. The initial benchmark-methodology feedback was addressed
by explicitly comparing in-place and transactional Python baselines. The expanded
review's Crane suggestion matches pre-existing Python behavior; that behavior is
retained and now has a dedicated parity fixture. A narrower follow-up review of the
Python DS bridge and agent discovery completed with no findings, after the
first follow-up exceeded its time limit. Local review artifacts are in
`work/base-claude-review.txt`, `work/expanded-claude-review.txt` and
`work/python-bridge-claude-review.txt`.
Claude also reviewed the five/six-player tests. Private-event and inactive-seat
checks were strengthened; suggestions to override scenario victory targets or
forbid building during paired turns were rejected after checking the reference
rules. The response and dispositions are in `work/native-five-six/`.

Benchmarks compare identical prerecorded
Python matches and verify every final view and winner. They distinguish the
in-place Python baseline from Python's full-copy transactional mode. CPU time
per action measures work saved; a saturated simulator can still use a full core.
Fresh-game RSS growth and whole-process peak RSS are separate measurements.

### Measured results, 2 October 2026

Intel Core i7-9700K, Python 3.14, locked release Rust build with thin LTO.
Three fresh-process samples per mode; medians. Eleven completed matches,
17,983 identical actions per sample, all final views/winners verified.
Source commit: `bfe28cc027d37acf9dacc8ad97a50e077344a33f`.

The table compares the complete Python-facing RL path against optimized,
in-place Python (`fast=True`). Rust remains transactional. Memory is
incremental RSS for 500 retained fresh **4-player rules-game objects** per
sample; Seafarers/combined memory uses Fog Islands. It excludes room wrappers,
policy objects, histories, journals, HTTP and training models.

| Mode | RL throughput | CPU time per action saved | Rules-game RSS saved |
| --- | ---: | ---: | ---: |
| Base | 1.84× | 45.8% | 49.6% |
| Seafarers | 7.08× | 85.9% | 55.2% |
| Cities & Knights | 1.58× | 36.9% | 50.5% |
| Combined | 8.52× | 88.3% | 55.7% |

Fresh-game RSS growth (Python → Rust):

| Rules-game object | Python | Rust |
| --- | ---: | ---: |
| Base | 132.4 KiB | 66.7 KiB |
| Seafarers | 262.8 KiB | 117.6 KiB |
| Cities & Knights | 132.2 KiB | 65.5 KiB |
| Combined | 262.6 KiB | 116.3 KiB |

Across the whole corpus, the RL path is **5.58× faster** and uses **82.1% less CPU time** than optimized Python. Rules-only replay is 5.64× faster (82.3% less CPU). Against Python's full-copy safe RL mode, native is 8.63× faster (88.4% less CPU).

Whole-process RL peak RSS is **46.0 MiB vs 50.0 MiB** for optimized Python (7.8% lower). This smaller process-level saving includes the retained Python interpreter, both imported backends, corpus, observations and replay histories. Fresh-game savings are not a promise of the same percentage reduction in HTTP-server or training-process memory.

Reproduce (writes a new output directory and prepares its own corpus):

```bash
python scripts/build_native.py
python scripts/benchmark_native.py --output work/native-bench/reproduce --expansions --samples 3 --memory-games 500
```

Run without concurrent builds/tests/simulations. See the [raw report](benchmarks/rust-backend-2026-10-02.json) for per-process samples, per-family CPU/throughput metrics, memory batches, source/binary/corpus hashes and methodology. The measurements establish gains on this fixed corpus, not every policy/position or production server workload.

### Why the gains differ by mode

A separate hotspot profile replayed the last 300 actions of four representative
matches, doing one rule transition and one acting-seat view per action. Python's
Seafarers sample made 49,150 `_can_move_ship` calls and spent about 54% of profiled
CPU time generating legal actions. The combined sample made 1,824,281 recursive
route-walk calls and spent about 71% of profiled Python CPU time in Longest Route
search. The Base sample made 194,480 such recursive calls.

The native representation precomputes incident-edge lists and indexes board
pieces. Longest Route uses integer edge masks and memoizes `(vertex, used edges,
previous route kind)` states instead of repeating the same recursive search.
Ship legality uses those indexed connections. The gains include these algorithm
and data-structure improvements as well as compiled execution. They are not a
claim that the same algorithm automatically becomes 8× faster by changing
languages. The Python baseline is its existing `fast=True` path, not a newly
optimized version of its graph algorithms.

Base and standalone C&K spend more of their time in shared observation/history
projection and JSON conversion; retaining Python limits the gain there. The
standalone C&K benchmark is one 3-player match, while the combined benchmark uses
4- and 6-player matches. These exact factors depend on topology, game length,
players and policies; expansion names alone do not determine speed.

The [hotspot profile](benchmarks/rust-late-game-profile-2026-10-02.json) includes
call counts and cumulative times. Profiling adds substantial overhead to Python
recursive calls, and cumulative times overlap; do not use the profiled Python vs
native timings as new speed measurements. The unprofiled, three-sample benchmark
above remains the resource comparison.
