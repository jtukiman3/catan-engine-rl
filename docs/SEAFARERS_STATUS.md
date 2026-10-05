# Seafarers project status

## Purpose and current milestone

Make Seafarers comfortable for two humans to test with remaining seats filled
by bots; use independent AI testing to find rule gaps; establish a reusable
headless RL boundary and a separate Typesafe AI JEV benchmark arm. Base CATAN
reuse is supported by the same controller. The initial milestone excluded
Cities & Knights; the research/RL/JEV boundary now supports it as a follow-up.

The requested initial testing, RL foundation, and JEV integration milestone is
complete. The human checks below are explicit limitations to verify during use.

## Outer sea ring for the pirate, 5 October 2026

- New Shores, Four/Six Islands, Through the Desert and Fog Islands (3–6
  players) now have a one-hex ring of ordinary sea outside the printed map,
  listed in `frame_hex_ids`. Before, 21–40 coast edges per map sat on the bare
  edge, so the pirate could never block them. The user chose a fully sailable
  ring, so ships may also sail around the outside. Base CATAN (no ships) and
  Oceania (already printed with a water border) are unchanged.
- Verified: tests for the ring and for blocking a former edge coast, which fail
  on the old maps; the full Python suite passes per file (three optional
  external-benchmark files skip) and the JS checks pass. In isolated Chromium,
  every ring hex is a legal pirate target and a 2D click moved the pirate
  there; 2D and HD-2D render it. Codex's adversarial review found no rules,
  bot or native-parity regressions.
  Evidence: `work/sea-ring-20261005/`.
- Limitation: vertex/edge IDs on these four maps were renumbered. Test cases
  and replay records saved earlier on them no longer load, and older
  benchmarks on them used the smaller boards. No such saved files were found.
  Next: a human playtest of the larger boards.

## Native rules and agent API, 2 October 2026

- Merged into `main` from the isolated `rust-base-engine` worktree at
  `work/rust-rewrite/tree` relative to the original checkout. Base, every
  Seafarers map, Cities & Knights and combined gameplay now have opt-in Rust
  rules. Python retains HTTP hosting, initialization and DS/RL tooling.
- The existing observation schema, legal templates, parameter constraints and
  private visibility are shared. Both engines have a JSON-lines agent process
  with discovery, observe/state, reset and step. Native rejected actions roll
  back the whole transition and RNG. Python journals, recovery, replays and
  dataset exports support native episodes.
- Final full regression run: 852 passed. Coverage includes the DS bridge,
  discovery, live extension rebuild, external-bot setup and Crane/metropolis
  parity. Forty native five/six-player configurations cross all supported
  extended maps, both turn rules and C&K on/off; eight complete expansion
  matches also verify every private event/audience and exact replays.
  Chromium passed real play controls, six maps, 2D/3D, mobile sizes, checkpoints
  and fog snapshot roundtrips, plus 12 native five/six-player profiles.
  Cargo/Clippy, Node and bundle checks pass. Claude reviewed the engine,
  Python bridge and new extended tests; dispositions are in the backend docs.
  A fresh native release build in the merged main checkout passed 53 focused
  integration tests. A light Playwright pass also verified all four modes with
  real map clicks, roll/turn handoffs, desktop/mobile 2D/3D, reload and guest
  visibility; no page errors or horizontal overflow were found.
- Three-sample CPU/RSS measurements use 11 completed matches and verify all
  outcomes. Gains vary by mode; fresh rules-game memory and whole-process peak
  RSS are reported separately. See [native backend and agent API](RUST_BACKEND.md)
  and [raw measurements](benchmarks/rust-backend-2026-10-02.json).
- This milestone covers native rules behind the existing browser/Python agent
  surfaces. HTTP concurrency/load, model training performance, power draw and
  human full-match acceptance remain unmeasured. Next action: play a combined
  match on the isolated native table before choosing another migration milestone.

## Solo JEV opponents and player trade option, 2 October 2026

- **Game options → Disable player trades** blocks normal offers in both legal
  actions and API validation. Bank/harbor trades and progress-card effects stay
  available. Room reports, checkpoints and Base/Seafarers snapshots retain the
  option; old snapshots allow trading. RL observations expose the same option.
- Choose **Bot opponents → JEV (Typesafe AI)** before filling open seats. One
  shared transport caps requests across the room (default 1,000). Server-only
  credentials come from the environment or explicit `--jev-key-file`. Each bot
  sees its own private hand and only rule-authorized opponent revelations.
- Network decisions run outside the room lock. Pauses/edits/restores invalidate
  late replies; step applies one move. External actions validate on a copy.
  Failure/exhaustion pauses without substitution; the host can resume or
  explicitly switch to local bots. Playable rooms retain normal logs; saved
  research journals remain part of the benchmark/RL workflow.
- Full regression suite passed; 83 final focused tests also passed, including
  shared-budget and malformed-action checks. Node checks, bundle consistency and
  whitespace checks pass. Chromium completed solo setup/turns/reloads in all four
  modes, 320/390px layouts, bank trades, error recovery and missing-key UI.
  A live check applied two legal JEV placements using exactly two API requests
  and paused at its cap. Full-match strategy/strength remains untested.
  Evidence: `work/solo-jev-trade-20261002/`.
- Updated game: `http://127.0.0.1:8766`, using the existing Typesafe key file.
  Next action: create a solo room, disable player trades, select JEV, fill seats,
  mark yourself ready and start.

## Phone friend playtest, 2 October 2026

- Enlarged phone toolbar/action targets to at least 44px and increased hand,
  player and status text. Short/landscape screens scroll vertically while
  retaining a usable board height; the toolbar scrolls horizontally when needed.
  This fixes the measured 20×26px zoom buttons and 55px landscape map viewport.
- Isolated Chromium passed 320/360/390/430px portrait and 844×390 landscape
  layout checks, minimum map/control sizes, unclipped standings, two-human
  join/readiness, actual touch setup placements and zoom/reset, sidebar dismissal,
  human trade exchange and same-seat reload. A separate CDP touch gesture verified
  panning. No browser errors. Evidence: `work/mobile-playtest-20261002/`.
- Follow-up adds `scripts/check_seafarers_mobile.py`, with desktop Chromium host
  and either WebKit 26/iPhone 13 profile or Chromium 152/Pixel 7 profile. Both
  pass delayed requests, offline/reload seat and hand recovery, short modal/input
  layouts, real dice-seven discard via touch steppers, and target measurements.
  Chromium also passes native touch pan then build-edge selection and Fit map.
  Traces, videos, screenshots and summaries: `work/mobile-realism-20261002/`.
- Claude reviewed the scoped CSS and original audit. Addressed target coverage
  and post-pan tap gaps, corrected a bank selector, enlarged discard stepper
  widths and score labels, and bounded intrinsic board height in landscape.
  Whole-page scrolling on compact phones remains an intentional tradeoff.
  Review/dispositions: `work/mobile-playtest-20261002/claude-review.txt` and
  `work/mobile-realism-20261002/review-dispositions.json`.
- Actual iPhone legibility, native keyboard/browser bars, sustained performance,
  background/resume and internet reachability remain human checks. Linux WebKit
  is engine coverage, not an iPhone. The README defines a five-minute Safari
  check in portrait/2D. A separate LAN test server was reachable at
  `http://192.168.50.175:8768` from this PC and stopped after the user reported no
  phone available; phone-to-PC reachability is unverified. Existing servers/rooms
  were not restarted. The internet launcher's prerequisites pass; no public
  tunnel was opened.
- Next step: run that check on the friend's iPhone before a full match.

## Board readability, 2 October 2026

- Knights share shield artwork in 2D and 3D: ivory/check for active,
  slate/dash for inactive, a player-colored rim and a large strength number.
  Inactive pieces remain opaque; yellow indicates legal selection. The legend
  explains the states, and player cards show defense and active/total knights.
- Larger, higher-contrast number tokens and pips; player-colored building roofs
  and roads with contrasting borders; matching wall models in both views.
  Action costs use the hand's resource illustrations and quantities are clearer.
- Verified in isolated Chromium rooms: real 2D activation and 3D promotion,
  all strengths/states, all four game modes, both themes, 320/390px screens,
  six-player colors and rotated populated positions. Existing browser acceptance
  passed all six maps, setup/build/ship movement, pan/orbit, view switching,
  reload/checkpoint and WebGL-loss fallback. All 42 targeted Python regressions,
  Node session/projection checks, bundle consistency and whitespace checks passed.
- Visual evidence and reproducible checks: `work/visual-readability-20261001/`.
  Client changes load on refresh; no Python restart is needed for this work.
  Next human check: assess the shields and ownership cues in a populated C&K game
  at your usual zoom and screen size.

## Five/six-player development, 2 October 2026

The 5–6 player milestone now covers Base CATAN, Cities & Knights, and the
2025 extension layouts for New Shores, Six Islands, Fog Islands and Through
the Desert, including combined C&K games. The separately adapted Oceania map
remains 3–4 players because the project has no verified larger reference.

- Paired-player turns are the default. The normal-turn owner remains separate
  from the special-turn actor; dice, card readiness, ship/knight timing, pending
  choices, victory, and the next normal player use the appropriate boundary.
- **Classic special building (Beta)** is selectable in room options.
  Opponents build clockwise after each normal turn. Trades, card play, ship
  movement, other knight actions and special-phase victories are blocked in
  both action lists and server validation. C&K construction, activation and
  promotion remain legal. Ship discoveries resolve their gold choice before
  continuing the building phase.
- The Base/C&K island transcribes the 2025 extension's 30 terrain/number tiles,
  with normal snake placement, two fixed deserts and eleven seeded coastal
  harbors (including the additional wool harbor). Supplies are 24 of each
  resource, 18 of each commodity and 34 base development cards. Progress decks
  and individual piece caps are unchanged.
- Seafarers maps use the printed 56-tile layouts (63 for Through the Desert),
  plus frame sea cells for the board edge/pirate. New Shores shuffles its main
  island and places the 28 extension discs in an inward counterclockwise
  spiral, skipping deserts. Six Islands permits setup on all six islands.
  Fog has eighteen hidden tiles with fourteen discs, including a numberless
  desert. Through the Desert separates two foreign regions across five
  deserts, in addition to its outlying islands. Each map has eleven harbors.
- Six seat colors, room capabilities, rule explanations, turn banners,
  host editing, checkpoints, Base/Seafarers snapshot import/export and benchmark
  supply checks support the extended table. Snapshot import validates the
  New Shores terrain inventory/number spiral and its fixed satellite islands.
  Old 3–4 player snapshots remain readable. C&K files remain unsupported.
- 82 focused engine/API/replay tests pass: printed tile/token/harbor inventories,
  all 32 Seafarers setup profiles (four maps × two counts × C&K × turn rules),
  special-turn rotation/restrictions, card and ship timing, knight/progress
  choices, victories, hidden desert discovery, persistence and six-seat auth.
- Full regression suite: **660 passed**. Bundle consistency and whitespace
  checks also pass. Browser evidence: `work/five-six-players/`; four Base/C&K
  profiles and eight extended Seafarers profiles passed with an independent
  guest, complete setup, handoffs, reloads, 2D/3D views and a 390px viewport,
  with no browser errors. Base/Seafarers profiles also roundtrip saved games.
- Sixteen complete bot matches reached the normal victory target with resource
  and commodity conservation intact: eight Base/C&K matches (12,691 decisions)
  and eight Seafarers/combined matches (20,304 decisions). The latter cover each
  larger map with six-player paired turns and five-player C&K Classic turns.
- Changes are integrated in the shared `main` working tree; no separate
  worktree or merge was needed. Other agents' changes are preserved. A fresh
  current-source preview runs at `http://127.0.0.1:8771`; the earlier server was
  left running to preserve its rooms.

Rules used: [current paired turns](https://www.catan.com/sites/default/files/2021-09/CATAN_New5-6Player_ruleEN.pdf),
[2025 base extension](https://www.catan.com/sites/default/files/2025-03/CN3082%20CATAN%20%E2%80%93%205-6%20Rulebook%202025%20reduced.pdf),
[2025 Seafarers extension, pp.4–7](https://www.catan.com/sites/default/files/2025-03/CN3084%20CATAN%20%E2%80%93%20Seafarers_%205-6%20Player_%20Rulebook.pdf),
[2025 C&K extension](https://www.catan.com/sites/default/files/2025-03/CN3088%20CATAN%E2%80%93Cities%20%26%20Knights%205-6_%20Rulebook.pdf),
[classic base rules, pp.6–7](https://www.catan.com/sites/default/files/2021-07/catan-25th-rules_eng-200313.pdf),
and [classic C&K rules, pp.2–3](https://www.catan.com/sites/default/files/2021-08/catan_c_k_5-6_2020_rules.pdf).

Recommended next action: a real 5–6 person playtest of a paired Seafarers game;
that human usability check remains unverified.


## Five/six-player RL follow-up, 2 October 2026

Purpose: expose the playable extension through the same policy, experiment,
replay and training-data interfaces without conflating normal owners, special
actors or pending responders.

- `SeafarersEnv(..., turn_rule="paired" | "classic")` retains the rule on reset
  and replay. `headless run/show` accepts 3–6 players and `--turn-rule`; the
  journaled benchmark exposes the same flag/API argument. Classic remains Beta.
  Both CLIs reject unsupported map/count/rule combinations before running.
- Player observations already carry `options`, `paired_turn`, `special_build`,
  `turn_order` and `supply`; the external-policy projection now retains those
  fields and pending actors too. Terminal inspection identifies the normal
  owner and special flag. Available action templates remain the legality mask,
  with parameter bounds for choices such as gold resources. README documents
  the distinction between decision actor and action-turn owner, and between
  global-action transitions and next-own-turn transitions.
- Five/six-player replay records, manifests and summaries identify the rule;
  journal recovery restores it. Older records without the field use paired
  turns. Source fingerprints now include `seafarers_extended_maps.py`.
- Regression coverage exercises all five supported larger boards under both
  rules and both player counts; compares fast/transactional observations,
  histories and fingerprints; checks restrictions, private information,
  responder scheduling, parameterized special-turn gold discovery, reset,
  replay, dataset handoffs, truncation and both CLI recording paths.
- Four additional RL-driven games finished and replayed exactly (3,064 decisions,
  reduced 5-VP target): six-player Base paired, five-player C&K Classic,
  six-player Fog Classic, and five-player New Shores + C&K paired. Normal-target
  engine/bot playtests are recorded in the preceding section.
- Reproducible evidence: `work/five-six-players/rl-acceptance/`. It contains four
  verified replays, a filtered special-turn position and two 100-step Fog
  sessions, each exported as player and omniscient JSONL/gzip. Journal recovery
  succeeds for both rules; filtered exports omit hidden fog and RNG state.
  These are integration examples, not a trained model or a benchmark of strength.
- **All 34 new RL regressions pass.** The full suite finished with **685 passes
  and 9 environment failures**: two existing headless/multiprocess tests and
  seven launcher tests cannot create/bind sockets in the current sandbox
  (`PermissionError: Operation not permitted`). The same six-player Classic
  batch runs successfully with `--workers 1`. The parallel implementation is
  unchanged; it still needs rerunning outside this socket restriction.
  Full output is saved as `rl-acceptance/full-suite.log`; bundle consistency
  and whitespace checks also pass.

Next action: consume a filtered sample export or run a local six-player batch
with `--turn-rule paired` (or `classic`) when comparing candidate policies.

## Bulk bank trades and Smith legality, 1 October 2026

- Bank trades use illustrated give/receive selectors, − / + / Max controls and
  one confirmation for a quantity of the same pair. Optional `maritime_trade`
  `count` defaults to 1; limits and actual rates are checked atomically. RL
  templates stay unchanged and expose optional count limits. Public logs show
  full quantities. Refreshed clients cap old servers at one card until restart.
- Smith no longer consumes a card while silently skipping promotions when the
  two-piece-per-rank supply is full. Complete selections are checked before
  consuming the card; paired promotions can free a strong piece by first
  upgrading a strong knight to mighty. Client inspection explains Politics 3
  and supply blockers, including filtering bad choices from older servers.
- Verified: 60 focused bank/C&K tests, the broader 105-test bank/log/RL run,
  Node session regressions and bundle consistency. Isolated browser verified
  actual 6 grain → 3 ore, commodity discounts, bank shortages, invalid counts,
  old-server fallback, stale handlers, blocked Smith and dark/light phone/desktop
  layouts. Claude's scoped adversarial review: no findings. Evidence:
  `work/bulk-bank-20261001/`. Existing rooms were not restarted.
- Current batch complete. Keep new playtest reports in bounded batches, prioritize
  rule/card-loss bugs, and distinguish implementation from browser verification.

## Internet playtest launcher, 1 October 2026

- `./scripts/playtest-online` starts the current game on loopback port 8767
  with a temporary Tailscale Funnel. Ctrl+C stops both; `--local`, `--check`,
  `--port`, and `--sudo` support preview, diagnostics, port changes, and local
  Tailscale permissions. The README includes the friend join/report workflow.
- Seven launcher checks passed: local startup and SIGINT/SIGTERM/SIGHUP cleanup,
  occupied-port protection, existing Serve/Funnel protection, and simulated
  tunnel failure/shutdown. Two independent Chromium contexts completed the
  actual lobby, bot fill, readiness, setup and reload-seat recovery without JS
  errors. Evidence: `work/internet-playtest-20261001/`.
- On 2 October the user enabled Funnel. A fresh launcher attempt passed account
  setup but Tailscale rejected the local configuration with `serve config denied`.
  `sudo` requires the user's local password; next step is to run
  `./scripts/playtest-online --sudo` in their terminal, then check the printed
  HTTPS link from mobile data before inviting a friend. The failed attempt
  closed port 8767 and left no Funnel configured. Public reachability remains
  unverified; the launcher does not isolate the game or add an entrance password.

## Headless experiments and faster RL steps, 1 October 2026

- `python -m catan_engine.headless run` plays seeded, optionally seat-rotated
  matchups on all cores without the browser or full-state journals. It reports
  per-policy win rates with Wilson 95% intervals (truncation as a non-win, and
  completed games only), seat wins, truncations and error rows. Results are
  identical for any worker count. `show` prints a compact omniscient or
  `--as-player` position from a seed, replay prefix or browser test case.
- `SeafarersEnv(fast=True)` acts in place and copies only the fields visibility
  facts read. Traces, observations, history and fingerprints matched
  transactional mode on base, three Seafarers maps and C&K; 200 base games gave
  identical rows. A post-validation engine failure poisons the env instead of
  continuing. New `target_score`/`domestic_trade` options replay; old records too.
- Single core, weighted policies, seeds 1-3, best of three: base 296 -> 838
  steps/s, New Shores 89 -> 133, base C&K 278 -> 753. 200 base games
  (weighted vs two random seats) took 153 s on 8 cores: 2,266 steps/s while
  another project loaded the machine. Engine legal-action generation is now
  the main cost (New Shores ship moves, ~3 ms, computed twice per step).
- Validation: 520 tests passed. Evidence and Codex review dispositions:
  `work/headless-20261001/`.

## Game options and human action controls, 1 October 2026

- Creation offers Base, Seafarers, C&K and combined modes with compatible maps,
  random first player (browser default), optional movable desert, friendly
  robber/pirate and host-only reproducible seed. Random start preserves cyclic
  turns and reverse setup. Existing API defaults and old snapshots remain valid.
- Progress cards have illustrations, inspect/play controls and draw animations.
  Inventor selects two map tiles with numbered highlights and a swap preview;
  metropolis upgrades choose track then city, including Crane. Resource choices
  use material sprites; map confirmations show action names, locations and costs.
  Mixed knight choices distinguish activation from promotion. Human controls
  submit the same legal action dictionaries used by agents.
- Level-three Aqueduct/Trading House/Fortress unlocks are public event details
  with popups and persistent inspectable badges. Barbarian status shows distance,
  active defense versus city strength and current outcome. Merchant has an
  owner-colored, clickable map marker following both cameras. Log scrolling,
  sidebar dividers and clipped button hover feedback are clearer.
- Isolated Chromium checks exercise actual Medicine/Engineer plays, Aqueduct
  purchase/log/popup, explicit normal/Crane metropolis placement, Inventor swap
  and cancellation, merchant control/details and 2D/3D clicks. Also checked all
  four modes, option capability gating, responsive layouts, and reduced motion.
  Evidence: `work/game-options-20261001/`. Claude reviews caught guest seed
  exposure and cancelled track selections; both fixed and regression checked.
  Final verification: 544 Python tests passed, plus Node session regressions,
  JavaScript syntax, generated-bundle consistency and whitespace checks.
- Existing user games were not restarted. Refresh picks up client changes;
  restart after the current game for new creation options and unlock events.
  Existing C&K exact-snapshot limitation remains unchanged.

## Follow-up from human playtesting, 1 October 2026

- Dark/light theme toggle in the header persists per browser; first visit follows
  system preference. Landing, lobby, hand, trades, log, popups and results share
  the palette; terrain and seat colors stay unchanged. Fixed narrow-phone landing
  overflow. Active map name now appears above standings: the reported screenshot
  matches Fog Islands; Oceania's existing 3/4-player water-buffer tests pass.
- Log entries now preview compact public map deltas on hover/keyboard focus;
  click/tap pins, Escape/× closes. A player filter narrows the existing action log.
  Numbered overlays show additions, removals and changes with before/after text,
  including C&K pieces, token movement and discoveries. They follow 2D/3D cameras
  and do not mutate game state. Deltas reuse existing before/after views and room
  events/reports; no full snapshots or private hands are copied into public logs.
  Old events fall back to action locations. Pre-checkpoint previews are disabled
  because imported/restored positions can reuse location IDs. Only the retained
  event window is previewable. Restart the server to record new deltas; refreshed
  clients can preview existing action locations immediately.
- Verification: 476 Python tests passed, Node session/3D regressions and bundle
  consistency passed. Isolated Chromium checks cover persistence, blocked storage,
  320/390/1440px layouts, trades/results/popups, hover/focus/pin/filter/Escape,
  legacy previews, 2D/3D/mobile projection and unchanged live state. Screenshots
  and checks: `work/dark-theme-20261001/`. Claude review found no defects;
  browser checks subsequently caught and fixed SVG visibility and focus-event
  binding. No running user server or room was restarted.

- RL/JEV recording follow-up: benchmark and `run_episode` sessions automatically
  retain full initial/post-action engine state (all hands, decks, RNG and fog),
  legal actions, rewards/outcomes, exact JEV requests/responses and usage/cost.
  Player observations are a separate filtered layer. Public resource production,
  spending, trades and monopolies retain material identities; private transfers
  retain identities for participants and counts for others. Progress-card colors
  stay public. The explicit rules are in `visibility.py`; no belief engine added.
  `dataset --visibility player|omniscient` exports global-action RL transitions,
  including same-seat next observations, legal actions, terminal/truncated flags,
  and policy/transport provenance. JEV probabilities are not behavior propensities.
  C&K works across RL, baseline/JEV choices, commodity conservation, replay and
  export; tests cover all 23 playable progress cards and private follow-up choices.
  Step-limit states retain scheduled actors/action masks for bootstrapping.
  Journals are synced while running and compressed once when finished. Full state
  is stored once per step; summaries avoid duplicate detailed decisions. Measured
  200-action C&K example: 25 MB plain -> 3.6 MB gzip; filtered export about 1.1 MB.
  Claude's two adversarial reviews and dispositions are under
  `work/rl-visibility-ck-review-20261001/`. Fixed output-root permissions, preserved
  invariant diagnostics, and separated raw research events from normal step
  results. Replay recovery checks recorded state fingerprints.
  Final validation: **473 tests passed**. Offline C&K/combined sessions and compressed exports replayed successfully;
  model transport was simulated, with no paid JEV calls. Browser rooms and their
  separate snapshot importer remain unchanged. Next useful step: a bounded live
  JEV C&K experiment, then connect the recorder when adding playable JEV bots.
- Presentation follow-up: all seats, including the human's own summary, now
  appear above the board; hands/actions remain below with more horizontal room.
  Narrow screens use a horizontally scrollable scoreboard. Own private VP and
  opponents' public VP remain separate.
- Added dismissible Longest Road/Largest Army and publicly played card popups,
  with a browser-local toggle. Initial joins do not replay history; checkpoint
  changes clear queued notices. No private draws or hidden action parameters
  are included in the public animation cues.
- Added host-controlled **Animate bot turns** in Log & stats, off by default.
  It schedules one decision every 1.8 seconds, with captions and location pulses
  in both board views. Pause, Step, speed changes and checkpoint controls
  invalidate pending callbacks; no duplicate timer is scheduled. Reduced-motion
  preferences disable motion while preserving the readable feedback.
- Latest validation: **432 tests passed**, including deterministic timer races,
  public cue privacy, notification lifecycle, board-focus coordinates and top
  scoreboard privacy. JavaScript syntax and bundle consistency checks pass.
  The sandbox still prevents a fresh visual browser check. Restart the server
  for pacing/public-cue support; refresh to load the new layout. Existing rooms
  end on restart, so export any position worth keeping first.
- Added a post-game results dialog with final VP and places, putting the declared
  winner first and ranking others by VP with shared places for ties. It opens
  on a win/reload, stays dismissed during polling, can be reopened from the
  action tray, and closes when a live checkpoint is restored.
- Creation and the host lobby now support a custom **VP to win** target (5–30),
  defaulting to the map/expansion's standard value. Guests see the target;
  changes are host-only and forbidden after starting. Win detection, game views,
  final summaries and imported test cases all use the selected target.
- Latest validation for results/custom targets: **425 tests passed**, including
  ranking/ties, summary lifecycle, target defaults/bounds/authorization, win
  thresholds and snapshot restoration. JavaScript syntax and bundle checks pass.
  New visual layouts remain unverified in a real browser under the sandbox.
- Latest follow-up: public VP gains/losses now appear with source and before/after
  totals in the log, with a VP-only filter and current Longest Road/Largest Army
  badges. Card points are excluded, including hidden cards revealed at game end.
  Logging covers new actions after server restart; historical events are not
  reconstructed.
- Robber/pirate markers are drawn after ships/buildings in 2D, with contrasting
  bases and captions. In 3D the captions are camera-facing overlays, so depth
  occlusion cannot hide the blocker identity. Browser visual confirmation is
  still needed under the managed sandbox limitation described below.
- Checked development-card timing against the official base-game FAQ:
  https://www.catan.com/faq/basegame . Monopoly, Road Building, Year of Plenty and
  Knight may all be played before rolling; the existing engine behavior is
  correct. New regression cases verify return to the roll phase, one card per
  turn, and the restriction on newly bought cards. No rule restriction added.
- Latest validation: **397 tests passed**, including VP privacy/award transfers,
  pre-roll card play and VP log rendering/filtering. 3D geometry/picking,
  JavaScript syntax and browser bundle consistency checks also passed.
- Corrected resource-card intrinsic widths to prevent unnecessary clipping.
- Trade offers default to Everyone; independent declines leave other recipients
  eligible, while the first acceptance completes the exchange exactly once.
  Individual offers, cancellation, snapshots, bots and the RL boundary remain
  supported. The dialog has 44px quantity buttons, an exchange summary, and
  stacked columns on narrow screens.
- Human seats can opt into auto-declining incoming trades on other players'
  turns in Log & stats. This is off by default, bound to the authenticated seat,
  and handled by the server even while that browser is disconnected. It does
  not suppress the human's own outgoing offers.
- Escape dismisses a dialog, sidebar overlay or selected board action, in that
  order, one layer at a time. Development cards now have five distinct SVG
  illustrations, preserving card names and readiness labels.
- Validation: 387 tests passed after the trade/preferences changes; after the
  final stepped-bot edge-case fix, all 22 server/browser-logic checks passed.
  JavaScript syntax and bundle consistency checks pass. A fresh visual check
  could not run because the managed sandbox blocked Chromium startup; these
  follow-up styles still need inspection in the user's browser.
- The user's live server was left running untouched. Python changes require
  restarting it, which ends in-memory rooms; download a test case first if the
  current position should be retained. Then refresh the browser and recreate
  a room with the same map/player count to load that test case.

## Verified progress on 1 October 2026

- The browser suite and an independent two-browser probe passed
  lobby join/readiness, setup with a third-seat bot, private hands, reload seat
  recovery, host editing, and human-to-human trade acceptance. No JS errors.
  Persistent test-mode status fits 1280px desktop and 320px mobile screens.
  Trade senders can now cancel an unanswered offer, including when the recipient
  is offline; stale accept/cancel races preserve both hands.
- Portable host-only test cases preserve private hands, deck order, RNG, fog,
  pending choices, and edited positions across server restarts. Imports require
  the same scenario/player count and preserve destination seats. Bounded,
  allowlisted JSON validation rejects invalid files without changing the game.
  Independent browser export/play/import checks and periodic full-state
  roundtrips over 100 decisions on all six maps passed.
- Independent engine probes executed 12,931 decisions over all five Seafarers
  maps with both 3 and 4 players. All resource totals and piece caps held.
  Five games finished; five reached the 1,500-decision limit. The built-in bots
  inspect hidden hands for trade selection and share engine randomness, so
  these probes are stress evidence, not fair policy comparisons.
- Regression fixes remove gold-choice deadlocks when the entire bank has fewer
  cards than a player's entitlement, including depletion by another chooser
  and discovery during setup. Setup ships now predate normal turns, allowing
  the first player the same first-turn relocation opportunity as other seats.
- `rl.py` supplies private observations, independent baseline policy randomness,
  atomic rejected steps, deterministic action ordering, sparse victory rewards,
  truncation, and seed/action replays. Tests cover all five maps plus base CATAN.
- Offline benchmark evidence is under `work/rl-baseline-20261001/`. Three
  Four Islands episodes reached their 1,500-decision cap without errors. Three
  New Shores episodes finished in 2,230, 1,913, and 2,116 decisions; the weighted
  baseline won one of three seat rotations. One seed is insufficient for a
  strength claim. These runs measured roughly 105–147 decisions/second on this
  machine, including JSON observations and copying state for atomicity.

- The separate JEV arm completed one New Shores game as seat 0 against uniform
  random policies: 1,171 decisions, 192 turns, JEV victory, 300 API requests,
  no failures, and an exact offline replay. Usage was 2,085,926 input and
  31,005 output tokens; elapsed time was 109.4 seconds. This is integration
  evidence, not a strength estimate. Structured and compact JSON inputs were
  both exercised; one 60-decision compact run included builds, trades and token
  movement. Evidence: `work/jev-smoke-20261001/`.
- Live tests exposed bare numeric criteria rejected by the JEV API; quantities
  now use criterion objects. A returned choice/probability disagreement is
  recorded as `provider_choice_not_argmax` while preserving the named choice.
  The complete match had one such warning. Invalid shapes, missing options,
  out-of-range values and invalid probability sums still stop the episode.
- Claude's first adversarial review found missing failure context when a policy
  raises before returning an action. The benchmark now records actor, phase,
  step, and failure stage, with a regression test. Review artifact:
  `work/claude-review-20261001/review.txt`.
- Claude's import review exposed coherently modified scenario content passing
  structural checks. Fixed public tiles and port positions are now pinned to
  the scenario; fog/port inventories and discovered island components are
  checked while preserving legitimate seeded permutations. 68 snapshot tests
  cover malformed files, coherent tampering, multiple seeds, and discovery
  orders. Review: `work/claude-review-20261001/snapshot-review.txt`.
- Compact file downloads fix a size mismatch: a valid 889,990-byte snapshot
  can be downloaded and reimported; the prior pretty formatting inflated it
  beyond the upload limit. The real browser/backend regression passed.
- Final current-source validation: 370 tests passed, JavaScript syntax checked,
  and the complete browser suite passed against port 8766. This includes
  independent host/guest contexts, mobile layouts, offline trade cancellation,
  and exact test-case restore while the friend remains connected. The table is
  running at `http://192.168.50.175:8766` on this machine's LAN address.
- Actual 3D interaction checks passed, including ship moves, rotation, zoom,
  view switching and context-loss recovery. Final headless Chromium profiling
  at 2560×1440 measured 16.7 ms median and p95 frame intervals for 2D pan,
  3D pan and 3D rotation, with no intervals over 25 ms in each 100-frame sample.
  WebGL used SwiftShader software rendering. These are local measurements,
  not a promise for every screen; evidence is
  `work/ui-review-20261001/final-frame-profile.jsonl`.

## Human verification and unresolved behavior

1. **Gold scarcity priority:** normal resource production currently resolves
   before gold; gold claimants consume the remaining bank in submission order.
   RL resolves actors by seat number. The liveness fix does not establish an
   official priority rule when several gold claimants want the last cards.
   Reproduce with two gold cities and only 1–3 cards remaining in the bank;
   compare the intended tabletop/Universe rule before treating scarcity
   outcomes as rule-certified training data.
   Ready-made case: load
   [gold shortage](../work/human-checks-20261001/gold-shortage-before-roll.json)
   in a 3-player New Shores room, then choose dice **1 + 4**. Both gold cities
   can request the one remaining ore. Switch the host's test seat to choose
   which claimant goes first; restore the checkpoint and reverse that order.
2. **First-turn starting ships:** the new regression places ships during setup,
   resolves player one's first roll, and successfully relocates an open ship.
   This interprets setup as preceding normal turns, consistent with the
   [official ship movement rules](https://www.catan.com/sites/default/files/2021-06/catan-seafarers_2021_rule_book_201201.pdf)
   on page 4. Confirm against the intended reference game.
   Ready-made case: load
   [starting ships](../work/human-checks-20261001/starting-ships-before-first-roll.json)
   in a 3-player Four Islands room and choose dice **4 + 4**. Player one has
   six legal ship relocations; after one relocation no second move is offered.
3. **Two-person use:** verify a friend can join over the actual LAN and assess
   legibility, click targets, and perceived 2D/3D smoothness on both real screens.
   Automated localhost browser tests do not establish LAN reachability or
   subjective comfort.
4. **JEV calibration:** the provider sometimes names a valid choice whose
   reported probability is slightly below another option, contrary to its
   [documented argmax contract](https://docs.typesafe.ai/primitives/choice).
   Do not treat its confidence as a calibrated probability of winning. The
   benchmark retains raw probabilities and warnings for inspection.

## Next work

The implementation and import review are complete. The recommended human check
is one two-person Seafarers session, saving a test-case
file for any suspicious position. The initial RL boundary and JEV integration
are usable; broader seat-rotated strength comparisons, a numerical framework
wrapper, training, and a calibrated hybrid are later experiments. No trained
policy or full rule certification is claimed.
