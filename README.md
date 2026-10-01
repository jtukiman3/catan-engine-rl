# Catan Combined Engine

This repository contains two rules surfaces: a headless, deterministic combined
Seafarers + Cities & Knights kernel for conformance testing, and a full-match
browser controller for base CATAN, Seafarers, Cities & Knights, or both
expansions together. The API and milestone notes immediately below describe the
narrower deterministic kernel; the playable table is described separately.

## Quick start: playable game

From the repository root, start the browser game with Python 3.12 or newer:

```bash
PYTHONPATH=src python -m catan_engine.seafarers_server
```

Then open <http://127.0.0.1:8766>. Press `Ctrl+C` in the terminal to stop the
server. For the smaller deterministic rules sandbox instead, run
`PYTHONPATH=src python -m catan_engine.sandbox` and open
<http://127.0.0.1:8765>.

The public API is deliberately small:

```python
from catan_engine import Engine, EventDie, RollDice, TurnPhase

engine = Engine()
if state.phase is TurnPhase.BEFORE_ROLL:
    # The caller records the chance outcome; RollDice() alone is a template.
    next_state = engine.step(state, RollDice(2, 6, EventDie.TRADE))
else:
    actions = engine.legal_actions(state)
    if actions:  # GAME_OVER has no actions.
        next_state = engine.step(state, actions[0])
```

`step` returns a deep-copied state and never mutates its input. Random outcomes
are supplied as actions, which makes games reproducible and allows a trainer to
control or record chance events.

## Combined kernel milestone

- A generic graph board supporting land, coastal, and sea edges.
- Roads and ships in one network, including the building required to switch
  route type for construction.
- Movable open ships, the official circular-route exceptions, and pirate-blocked
  ship construction/relocation.
- Settlements, cities, and Cities & Knights production of commodities.
- Basic, strong, and mighty knight states; activation, promotion constraints,
  mixed-route movement, and chasing the robber or pirate. Mighty promotion is
  available when a supplied state has politics level 3; earning that level is
  part of the future city-improvement module.
- Standard road/ship/building placement caps and two knight pieces per strength.
- First-barbarian-attack tracking, preventing premature robber/pirate chasing.
- Gold-field resource choices for settlements and cities.
- Barbarian strength, defense, explicit player-selected city pillaging,
  defender points, tie rewards, knight deactivation, and fleet reset.
- Exhaustive parameterized legal actions for all implemented player choices.
- Pure state transitions suitable for action masking and replay.

## Combined kernel limitations

- Initial-placement sequencing and official board/scenario catalogs.
- Domestic and maritime trading, ports, and progress cards. The base game's
  development cards are replaced by progress cards in Cities & Knights.
- City improvements, aqueduct, merchant, walls, and metropolises.
- Robber/pirate movement caused by rolling seven, stealing, discarding, bank
  inventory, hidden information, longest route, and scenario victory bonuses.
- Knight displacement, total victory-point calculation, and victory detection
  (`winner` and `GAME_OVER` are placeholders for supplied states).
- Five/six-player special-build phases.

These omissions are explicit so the engine cannot accidentally present itself
as a complete rules oracle. The next milestone should add setup and the
standard combined board before adding progress cards.

## Interactive testing

### Playable CATAN table

The browser game uses `SeafarersGame`, a full-match controller separate from the
combined kernel and rules sandbox. It supports initial placement, dice-seven
discards and theft, private hands, ports and trading, awards, scenario bonuses,
and victory. Base/Seafarers games use development cards. Cities & Knights games
replace them with commodities, the three progress decks and city improvements,
metropolises, walls, knights and displacement, the event die, and the barbarian
fleet. Start it
from the repository root:

```bash
PYTHONPATH=src python -m catan_engine.seafarers_server
```

Open <http://127.0.0.1:8766>, choose standard **CATAN** or one of five Seafarers
boards, and optionally enable **Cities & Knights**. This supports standalone
C&K on the standard island and combined C&K + Seafarers on every scenario.
**Oceania** follows the user-provided 3/4-player CATAN Universe screenshots for
its diagonal islands, sea channels, fog, and face-up tiles; its harbors remain
seeded coastal placements. The other four Seafarers maps transcribe their printed layouts.
Scroll over the board to zoom around the cursor, drag to pan, or select **Fit map** to reset.
Double right-click also fits and recenters the map in either view, resetting zoom
and the 3D angle. Right-drag still rotates the 3D board.
Use **2D / 3D** above the board to switch views; the browser remembers your choice.
Both views include a deep blue ocean frame with fine sand-colored trim and subtle
interlocking joins, fitted to the map's outline. Land tiles share narrow seams;
sea boundaries are faint, with connected beach edges along the coast. Legal
placements still highlight clearly. The frame moves with the tiles when panning.
In 3D, **Rotate**, Shift-drag, or right-drag changes the angle. Arrow keys pan the
focused 3D canvas, Shift-arrow keys rotate it, and +/- changes zoom. Both views
support the same placements and keep your current selection when switching.
The board returns to 2D if WebGL becomes unavailable.
Open **Graphics quality** in the right panel to choose Balanced, Sharper while
moving, or Low power for 3D. The choice is saved in your browser. Panning reuses
the current image; only rotation adjusts detail in Balanced and Low power.
Other players sit across the top of the table. Your private hand, score, and
actions stay at the bottom; swipe or scroll the card row to see a larger hand.
The right panel holds the log, roll statistics, and host controls. On smaller
screens, open it with **Log & stats** and use **Back to table** to close it.
Share the room link
using the same browser-accessible address. A seat token is saved in each
player's browser so refreshing reconnects to the same private hand. The host can
fill empty seats with legal random bots or keep every seat human.

For play across your local network, explicitly bind the game to all interfaces:

```bash
PYTHONPATH=src python -m catan_engine.seafarers_server --host 0.0.0.0 --port 8766
```

Then open the machine's LAN address (for example,
`http://192.168.1.20:8766`) before copying the join link. This server has no
accounts and is intended for a trusted local network. The original deterministic
scenario sandbox remains available on port 8765 with
`python -m catan_engine.sandbox`. Rooms and games are held in memory; restarting
the Seafarers server ends active rooms.

### Graphics Studio

Open `/graphics` on the Seafarers server (for example,
<http://127.0.0.1:8766/graphics>) or click **Graphics Studio** in the game header.
The collection includes eight terrain tiles, six playing pieces, and six 2D
harbors. Filter by category, select an asset, switch between vector and 3D
previews, and change player colors. Drag the 3D viewer to orbit, scroll to zoom,
or use its arrow keys and +/- controls. SVG downloads contain standalone vector
art; OBJ downloads contain geometry without materials. Harbors are 2D SVG assets
and can be opened directly at `/graphics#ports`.

The playable Seafarers board uses the same artwork in `seafarers_web/art.js`.
The Studio's 3D viewer uses local polygon models with Canvas rendering; it needs no CDN,
external assets, or graphics dependencies. The combined-kernel sandbox retains
its separate renderer. The playable table's 3D mode uses cached WebGL meshes and
compositor panning; see the [board views and performance notes](docs/interface-board-views-2026-09-11.md).

### Playable-table test mode

After starting a game, the host can select **Enable test mode** in the right
panel. This pauses bots and lets the host view and play as any seat, including
bots. All players see that test mode is active.

- **Edit position:** select a player and board tool, then click a corner, edge,
  or hex to place/remove pieces or move the robber/pirate. C&K tables also expose
  knight and wall tools. Set resources and commodities from their banks, give
  or return development/progress cards, and edit city improvements. Edits bypass
  costs and connection order; terrain and settlement spacing still apply. Piece
  and card supplies are checked on application.
  Rejected edits show a persistent explanation on the board and in the editor.
  Invalid hand/history/card entries and failed application keep the dialog open
  for correction; the draft and previous checkpoint are preserved.
- **Set history:** edit played knights, earned island points, home/previously
  settled island IDs, improvements, defender points, and progress-card victory
  points. Existing history and award incumbents are preserved; placing pieces
  does not automatically award island bonuses.
- **Validate & play:** apply the draft at a fresh before-roll or action boundary
  for the selected player. This clears pending choices/trades and turn flags,
  recalculates awards and victory, and saves a checkpoint. When skipping initial
  setup, installed buildings define home islands without awarding island points.
  Ordinary actions then enforce normal rules, including costs and card timing.
- **Choose dice:** supply both production dice and, for C&K, the event die during
  the selected current player's roll phase. The real event, barbarian,
  production, seven, discard, and theft flows resolve the result.
- **Save / restore checkpoint:** keep one exact position, including hands,
  pending choices and random-generator state. Apply automatically replaces this
  checkpoint. Cancel edits leaves the live position intact.

Bots stay paused after applying or restoring. Disabling test mode resumes them;
they can also be resumed or stepped explicitly. During editing all gameplay and bot controls are blocked;
only the host sees the draft. A persistent header indicator tells both humans
when test mode, paused bots, or host editing is active. Checkpoints live in room
memory and disappear on server restart.

For base CATAN and Seafarers, **Download test case** saves the exact game state,
including pending choices, deck order, unexplored terrain, and random state.
Start a room with the same map/player count, enable test mode, and choose
**Load test case** to restore it. Room seats stay connected and bots remain
paused. Files contain every player's private information; the download/import
dialog makes this explicit. Draft edits must be applied or cancelled first.
Invalid or stale imports preserve the live game and show a persistent error.
Cities & Knights snapshot import/export is not supported.

When waiting for another human to answer a trade, the sender can choose
**Cancel offer**. This also works if the recipient disconnects. An acceptance
submitted after cancellation is rejected without moving any cards.

Trade offers default to **Everyone**, with individual players still available
in the recipient selector. Each opponent can decline independently; the first
acceptance completes the trade once. Large **− / +** controls adjust quantities,
and the summary shows the exchange before sending. In **Log & stats**, each
human can enable **Auto-decline trades on other players’ turns** (off by default).
This preference belongs to their authenticated seat, survives page reloads in
that room, and leaves their own outgoing offers unaffected.

**Escape** closes the current dialog, then the overlay sidebar, then any selected
board action, one layer per press. Development cards have illustrated faces
with their name and readiness shown below the artwork.

Public VP changes appear in highlighted log entries with their cause and
before/after totals. Select **VP changes** in the log filter to isolate them;
Longest Road and Largest Army also appear as badges on their current owners.
VP gained from cards is excluded from these entries and totals.

Development cards (including Monopoly, Road Building and Year of Plenty) may
be played before rolling, as confirmed by the
[official base-game FAQ](https://www.catan.com/faq/basegame). Only one may be
played per turn, and newly purchased cards must wait until a later turn.
Victory Point cards are handled automatically when checking for a win.

Choose **VP to win** (5–30) when creating a room. It starts at the selected
map/expansion's standard target. The host can also change it with **Save target**
in the lobby; once the game starts, the target is fixed and appears in Log &
stats. Test-case files preserve custom targets when exported and restored.

When someone wins, **Game results** opens with the winner, final VP (including
VP cards), and standings. The winner is always first; other seats are ordered
by VP, sharing a place for ties. Close it with Escape or **Back to board**, and
reopen it with **View game results**. Reloading a finished room also shows it.

All player summaries now sit above the board, including your own seat; your
private hand and actions stay below. On narrow screens, swipe the scoreboard
sideways to see the other players.

In **Log & stats**, **Award & card popups** controls brief notifications for
Longest Road, Largest Army and publicly played development/progress cards.
The setting is saved in your browser. Private card draws are never announced.
The host can enable **Animate bot turns** for the room: bots act once every
1.8 seconds, with an action caption and a pulse at the affected board location
in either 2D or 3D. It defaults off for fast games; Pause and Step still work.
Motion effects respect the browser's reduced-motion preference.

For a repeatable gold-production check on a bot's turn, see the
[gold test recipe](docs/interface-choices-and-graphics-2026-09-11.md#gold-during-a-bots-roll).

### Combined-kernel scenario sandbox

Run the local scenario sandbox from the repository root:

```bash
PYTHONPATH=src python -m catan_engine.sandbox
```

Then open <http://127.0.0.1:8765>. The service binds to localhost by default
and has no runtime dependencies beyond Python 3.12. Use `--port` to choose a
different port; `--host` can explicitly expose it on another interface.

The browser presents fixed, visible-hand scenarios for route transitions,
open and circular shipping routes, knight movement and chasing, commodity and
gold production, and successful, tied, or failed barbarian defense. Board
clicks are derived from `Engine.legal_actions`; the server validates every
submitted action with `Engine.step`. Controlled dice results, undo/reset, and
versioned replay export/import make each observed sequence reproducible. A
total of seven remains visibly disabled because its discard/theft flow is not
implemented.

Use **Run verification** in the browser for a deterministic pass/fail report of
selected implemented rules. Each check shows literal expected and actual values,
an official source link, and Previous/Next board frames. Verification runs on
isolated states and never changes the manual sandbox session. The same suite is
available to scripts and CI:

```bash
PYTHONPATH=src python -m catan_engine.verification
PYTHONPATH=src python -m catan_engine.verification --json
```

This is evidence for a deliberately narrow set of transitions, not certification
of a complete engine. Setup, dice-seven resolution, trading, cards, full city
improvements, scoring, hidden information, and the other omissions above remain
unsupported. See [rule-verification methodology](docs/RULE_VERIFICATION.md) for
the distinction between sourced rule checks, engine guards, and coverage markers.

This is an engine testing surface rather than a complete game. See the
[engine review](docs/ENGINE_REVIEW.md) and
[testing interface proposal](docs/TEST_INTERFACE_PLAN.md) for the supported
scope and remaining modules.

## Development

After changing shared `seafarers_web/art.js` or `seafarers_web/board3d.js`, rebuild
their bundled copies in `app.js`. The bundle uses the existing asset route so
running Python servers can serve updated graphics without ending active rooms.

```bash
python scripts/bundle_seafarers_web.py
pytest
```

The engine contains no runtime dependencies.

## Seafarers RL and policy benchmarks

`catan_engine.rl.SeafarersEnv` wraps the **same `SeafarersGame` used by the
browser**. It supports the five Seafarers maps and `base`, optionally with
Cities & Knights. Each step takes one player's JSON action. Chance belongs to
the engine; policies receive only that seat's observation and use separate
random generators. Several pending actors resolve in ascending seat order.

```python
from catan_engine.rl import RandomPolicy, SeafarersEnv

env = SeafarersEnv("new-shores", players=3, max_steps=5000)
observation = env.reset(seed=17)
policies = [RandomPolicy(seed, favor_building=True) for seed in range(3)]
while env.actor is not None:
    actor = env.actor
    action = policies[actor].choose_action(observation)
    result = env.step(actor, action)
    observation = result["observation"]
record = env.replay_record()
replayed = SeafarersEnv.replay(record)  # verifies the final fingerprint
```

`action_templates` lists available choices in canonical order. Discard, gold,
and domestic-trade templates require fields described by `parameters`; other
templates are executable directly. Pass the complete template with your chosen
fields to `step`. These are variable structured actions, not a fixed discrete
action space. Policies can offer arbitrary valid trade bundles; the supplied
random baseline only offers one-for-one trades. Rejected actions leave match
state, engine randomness, and the replay unchanged.

Rewards are zero during play, then +1 for the winner and -1 for each other seat.
An action cap returns `truncated=True`, no winner, and no terminal reward.
Replay files contain private decisions and the seed: keep them offline for
research, separate from public room reports. Replay is checked against the
current engine; incompatible behavior changes produce a divergence error.

Run an offline, seat-rotated weighted-random versus uniform-random benchmark:

```bash
PYTHONPATH=src python -m catan_engine.benchmark \
  --scenario new-shores --players 3 --seeds 17 18 --max-steps 5000 \
  --output work/my-seafarers-benchmark
```

The output directory must be new. It contains a summary and one replay per
seed/seat. Reports separate wins, truncations, and policy/engine failures, and
include action/phase coverage and measured throughput. This is a starting
boundary for self-play and external decision policies, not a trained model or
a Gymnasium/PettingZoo adapter. `Policy.choose_action(observation)` is the
integration point; policies never need the mutable engine object.

Every benchmark episode now records a session automatically in
`<output>/seed-<seed>-seat-<seat>/`. Programmatic `run_episode(...)` calls record
under `work/policy-sessions/<unique-id>/` by default, or accept an explicit new
`session_dir`. Each session contains:

- `manifest.json`: scenario/seed, seats and policy settings, schema versions,
  and hashes of the source files used.
- `events.jsonl.gz` (plain `events.jsonl` while running): the full initial engine
  state and full state after each action, including every hand, deck order,
  RNG state, pending choice and fog truth. Timestamped observations and available actions before each
  decision, selected/applied actions, rewards, and errors. JEV events include
  the exact request state, instructions and options, raw response, probabilities,
  confidence, usage, latency, and validation warnings. Join calls to decisions
  using session ID, player, step, and per-policy request number. Forced local
  actions are recorded even when they make no API call. Full pre-state is reused
  from the previous transition, not copied a second time. Each transition also
  records the acting seat's next observation, next actor, and all seats' rewards.
- `summary.json`: completion/truncation/failure/interruption, winner and final
  scores, measured usage, estimated USD cost with dated pricing assumptions,
  and requests whose usage is unknown. Unknown usage is not counted as free.
  Detailed JEV decisions live only in the journal, keeping summaries small.
- `replay.json`: the successful action sequence and final state fingerprint.

The journal is flushed and synced on every event, including before each JEV
request. Ctrl-C finalizes the episode artifacts before propagating the interrupt.
Finished journals use standard gzip compression; the plain source is retained
until the compressed file is fully written. `recording.open_journal(path)` reads
either form; `gzip -cd path/events.jsonl.gz` also works. A measured 200-action
C&K recording took 3.6 MB compressed versus 25 MB plain (6.9× smaller); larger
boards, more JEV calls and longer games change storage requirements.
A hard kill can leave a partial final line; reconstruct the recorded action
prefix without contacting JEV using
`catan_engine.recording.recover_replay(session_directory)`, which returns a
normal replay record. Recovery needs compatible engine code. Existing session
directories are never overwritten. Aggregate benchmark summaries are still
written when the entire benchmark finishes; individual session artifacts survive
an interruption before that point.

The archive is deliberately omniscient and inspectable; visibility is a separate
layer. `visibility.py` has the small, explicit rules for event identities.
Production, spending, ordinary trades and monopolies retain public material
types. Random thefts, Wedding, Master Merchant, Spy and Commercial Harbor retain
identities for the involved seats, with counts for everyone else, following the
[official transfer FAQ](https://www.catan.com/faq/catan-boardgame). Progress-card
backs retain their public track colors. Discarded progress identities stay
private. Observations keep the latest 64 filtered events with a start-step marker;
the journal keeps the entire history. Exact bank counts remain visible as in
the existing game view, so bank changes may permit deductions about discards.

For RL, explicitly choose a projection when exporting:

```bash
PYTHONPATH=src python -m catan_engine.dataset work/my-run/seed-17-seat-0 \
  --visibility player --output work/player-transitions.jsonl.gz
```

Use `--visibility omniscient` to additionally include complete pre/post research
states and unfiltered events for debugging or privileged training. That mode
includes future deck/RNG information and must not be fed to a fair-playing actor.
The player export excludes research state and seeds. Rows are **one global engine
action**, with a same-seat next observation and explicit `next_actor`; they are
not transitions to that player's next turn. Termination and truncation remain
separate; time-limit observations retain the scheduled actor and available
actions for value bootstrapping. Policy metadata identifies the JEV transport
so simulated/custom transports can be distinguished from `HttpTransport`.
JEV probabilities are retained as provider metadata, never presented
as behavior-policy sampling probabilities for importance weighting. Invariant
failures are excluded from training export; failed choices are kept in the journal.

These local research artifacts are not public game logs or
training input available to opponents. Transport authorization headers and API
keys are not recorded. Ordinary browser rooms are not connected to this research
recorder yet. Direct `JevPolicy` use outside `run_episode` can pass
`event_sink=recorder.record` with a `SessionRecorder` to capture API events; the
caller owns game context and outcome recording in that case.

Cities & Knights works in the environment, replay, journals, random baseline,
and JEV adapter. Use `SeafarersEnv(..., cities_knights=True)` or add
`--cities-knights` to the benchmark command. It combines with any Seafarers map;
use `--scenario base` for C&K without Seafarers. Commodity trades/discards and
parameterized progress-card choices use the same constrained-action boundary.
This does not extend the separate browser test-case snapshot importer.

### Headless runs and position inspection

`python -m catan_engine.headless` runs experiments and inspects positions from
the terminal, without the browser or the benchmark's full-state journals:

```bash
# 200 base games, seat-rotated: weighted random vs two uniform random seats
PYTHONPATH=src python -m catan_engine.headless run --scenario base \
  --seed-range 1:201 --policies weighted,random,random --rotate --output work/my-run --save-replays
# Variants: --players 4, --cities-knights, --target-vp 8, --no-domestic-trade, --json
PYTHONPATH=src python -m catan_engine.headless show --seed 5 --steps 300 --policies weighted
PYTHONPATH=src python -m catan_engine.headless show --replay work/my-run/replays/seed-7-rot-1.json --step 120
PYTHONPATH=src python -m catan_engine.headless show --snapshot ~/Downloads/test-case.json --as-player 2
```

`run` uses all cores (one worker when `jev` plays). With local policies the
results are identical for any `--workers` (only timings differ); `jev` answers
come from an external service and are not seed-reproducible. Each policy is
seeded with `seed * 1009 + seat`, as in the benchmark.
The table and `summary.json` give per-policy win rates with Wilson 95% intervals
both counting truncations as non-wins and over completed games only, plus seat
wins, truncation and error counts. Errors become rows (exit status 1), never
silently replaced. Intervals treat seat-games as independent; rotations share a
board, so read them as approximate. `--output` must be new and receives
`summary.json`, `games.jsonl` and optional `replays/`. Policies are `random`,
`weighted`, opt-in paid `jev` (capped by `--jev-max-requests` per game and seat),
or any `module:factory` taking a seed; extend `headless.POLICIES` at import time.

`show` is omniscient by default; `--as-player P` renders only that seat's
knowledge (others' hands and cards as counts, no fog truth or seed). It lists
VP, hands, pieces left, route length, ports, land hexes with pips and buildings,
expected production per roll, recent events and the numbered legal actions in
observation order. `--json` prints the same data. Browser snapshots cover
base/Seafarers only, as in the browser. Python callers can use `make_env`,
`play_game`, `run_batch`, `describe` and `position_json`.

Both use `SeafarersEnv(..., fast=True)`, which acts in place instead of copying
the game each step: identical traces, observations and fingerprints, about
1.5–2.8× faster. An engine rejection after template validation then makes the
env unusable (`EnvFailed`); `--safe` restores transactional steps. The env
also accepts `target_score=` and `domestic_trade=False`; replay records store
them only when set, so older records replay unchanged.

### Typesafe AI JEV arm

`catan_engine.jev.JevPolicy` uses the official
[Typesafe API](https://docs.typesafe.ai/api), separately from the rules engine.
It pins `jev-1.13.0` and accepts either structured state or compact JSON text.
Set `TYPESAFE_API_KEY` in the environment using your existing configuration;
the library does not read credential files or send requests unless selected.

```bash
PYTHONPATH=src python -m catan_engine.benchmark \
  --candidate jev --jev-state-format compact_json --jev-max-requests 64 \
  --scenario new-shores --players 3 --seeds 17 --max-steps 60 \
  --output work/my-jev-seafarers-check
```

This runs three seat rotations, with a separate 64-request cap per episode.
One game decision may require several requests to choose constrained discard,
gold, or trade quantities. Forced choices are local. Timeout, invalid responses,
and request exhaustion are recorded as failures with the acting seat and phase;
there is no automatic retry or fallback policy. Journals retain
provider usage, latency, confidence, probabilities, and diagnostic failures;
summaries retain aggregate counts and cost estimates.

Every action template remains reachable. More than 255 choices use hierarchical
groups, which changes the decision procedure and should be reported in policy
comparisons. Trade requests are limited to the physical supply of 19 cards per
resource and 12 per commodity. Recent own actions help the model avoid repeating rejected offers;
opponent hands and unrevealed terrain are never included.

Live testing found that JEV can name a choice whose reported probability is
slightly below another option, despite the documented argmax contract. The
adapter preserves the named legal choice and records
`provider_choice_not_argmax`; it does not replace it with a different action.
Treat confidence as provider metadata, not a calibrated win probability.
The arm is ready for controlled experiments; short integration runs do not
establish playing strength or an effective hybrid policy.

Current verified progress and human checks are in
[Seafarers project status](docs/SEAFARERS_STATUS.md).
