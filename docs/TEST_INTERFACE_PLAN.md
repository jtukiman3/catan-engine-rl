# Testing interface proposal

Implemented on 2026-09-08 as a dependency-free local sandbox. Run
`PYTHONPATH=src python -m catan_engine.sandbox` from the repository root and open
`http://127.0.0.1:8765`. Nine presets cover the scenarios below. The running API
uses the `/api` prefix (for example, `POST /api/sessions`).

The initial release imports replays of its built-in scenarios, verifying the
recorded initial snapshot and rules/schema version before replaying the actions.
It does not import arbitrary edited board states. Session data lives in memory;
export a replay before stopping the service if you want to keep a sequence.

Browser validation covered board construction and movement, robber chasing,
gold choices for multiple players, multiple city losses, undo/reset, and replay
download/import. HTTP checks verified stale action/undo/reset requests return
409 and illegal actions return 400 without changing state.

The current engine can support an interactive rules sandbox. A complete match
still requires the missing setup, seven/discard/theft, trading, progress-card,
city-improvement, scoring, and victory flows. The first interface should make
its supported scenario scope visible.

## First usable version

Run a local Python service around `Engine` and serve a browser page with a
clickable SVG board. Keep rule decisions in Python: the browser displays
`legal_actions(state)` and submits a selected action to `step(state, action)`.
There is no need for accounts, a database, or online matchmaking for a local
hotseat test session.

The screen should include:

- A board with terrain, number tokens, roads, ships, buildings, knight strength
  and activation, the robber, and the pirate. Clicking a piece highlights legal
  destinations; clicking a free edge or vertex shows the available builds.
- Player panels with resource and commodity counts, defender points, and
  pending choices; a turn/phase label and barbarian track.
- Controls for selecting a scenario, setting the two dice and event result,
  ending the turn, undoing an action, and resetting the scenario.
- An action log and before/after state changes, plus export/import of a replay
  so an observed problem can become a regression test.

Use visible hands for the initial sandbox. Add private player views when
testing full matches with hidden information.

## Data and service boundary

1. **Board layout:** add display coordinates keyed by existing vertex, edge,
   and hex IDs. Keep these outside the rules state. The current generic graph
   and tiny test fixtures do not supply enough geometry to draw a real map.
   A small multi-hex land/sea fixture is enough for the first interface.
2. **Serialization:** encode enums by name and actions as tagged objects, such
   as `{"type":"BuildRoute","edge":"coast","kind":"SHIP"}`. Decode through
   an explicit action registry and validate types and referenced IDs. Define
   and check the existing assumption that player IDs match list indices.
3. **Session wrapper:** keep the initial state, current state, accepted action
   history, and monotonically increasing revision in memory. An action request
   includes its expected revision; reject stale clicks before applying it.
4. **Choices:** return the acting player explicitly. During gold selection or
   pillaging this is the player at the front of the pending-choice queue,
   which may differ from `current_player`.
5. **Chance:** `RollDice()` is a template, not an executable action. A separate
   chance control supplies a fully specified result. Record the event die in
   the action log; `last_roll` stores only the numbered dice. A future random
   roller must assign barbarian probability 1/2 and each other event 1/6.
   Until seven is implemented, show it as unsupported in the scenario sandbox;
   silently rerolling it would change the game being tested.
6. **Undo/replay:** retain prior snapshots or rebuild from the initial snapshot
   and complete actions. Include a schema/rules version in exports. A seed alone
   is insufficient without a defined random generator and sampling sequence.

A small proposed HTTP API:

| Request | Result |
| --- | --- |
| `POST /sessions` with a scenario ID | Initial state, layout, revision, legal actions, acting player |
| `GET /sessions/{id}` | Current view and available actions |
| `POST /sessions/{id}/actions` | Apply a validated action and return the next view |
| `POST /sessions/{id}/undo` | Restore the previous state and increment revision |
| `GET /sessions/{id}/replay` | Export initial state and recorded actions |

Bind the initial service to localhost. Additional clients and player-specific
views can be added after the engine supports complete matches.

## Scenarios and acceptance checks

Start with fixed scenarios for road/ship transitions, shipping endpoints and
loops, knight movement and blocking, pirate chasing, city commodity production,
gold choices, and successful/tied/failed barbarian defense. Include a failed
defense on a production number so city pillaging must finish before production.

For each supported scenario, a person should be able to perform the action on
the board, see the correct cost and state changes, undo it, and export/replay
the same result. The service must reject an illegal or stale submission even
if a client bypasses the highlighted targets. Show pending rewards that do not
yet have a resolution module as pending, rather than inventing card effects.

After this works, choose one official combined scenario and implement enough
rules to play it from setup to victory. Expand scenario coverage afterward.

## Existing projects worth evaluating

These are source/documentation checks, not claims that the projects were built
or passed our conformance tests.

| Project | Evidence and likely use |
| --- | --- |
| [Cities3D](https://github.com/saladyears/Cities3D) | Advertises Seafarers and Cities & Knights with a plugin architecture. Its [source tree](https://github.com/saladyears/Cities3D/tree/master/trunk) includes old Boost and wxWidgets dependencies. Strong candidate for further combined-rule reference work; buildability and a callable headless API remain unverified. |
| [SeattlersOfCatan](https://github.com/gazcn007/SeattlersOfCatan) | Unity project advertising both expansions, but its README explicitly labels implementation as in progress in February 2017. Coverage must be checked before relying on it. |
| [Sakura](https://github.com/Dimi20cen/sakura) | Browser client and Go backend; its README lists Basic, Cities and Knights, and Seafarers as separate modes, with Seafarers described as an MVP. This does not establish simultaneous expansion support. README specifies AGPLv3 code and separately restricted artwork. |
| [Catanatron](https://github.com/bcollazo/catanatron) | Python simulator, Gymnasium integration, and a web UI for inspecting/playing games. Useful interface and bot-tooling reference; reviewed documentation does not establish combined-expansion support. Repository identifies GPL-3.0. |
| [Catan Randomizer](https://github.com/thisisrandy/catan-randomizer) | Documents Seafarers scenario generation and fairness constraints. Useful board-generation candidate, not a gameplay engine. Repository identifies GPL-3.0. |

Recommendation: preserve the small Python transition API while evaluating
Cities3D for combined-rule reference and Catan Randomizer for board generation.
Do not switch engines solely on an expansion claim in a README. Before importing
external code, verify its coverage and license against the intended project;
none was imported in this review.

The event-die probabilities and combined-expansion overview above are documented
on the [official Cities & Knights page](https://www.catan.com/cities-knights).
