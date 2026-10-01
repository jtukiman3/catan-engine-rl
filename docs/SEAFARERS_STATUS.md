# Seafarers project status

## Purpose and current milestone

Make Seafarers comfortable for two humans to test with remaining seats filled
by bots; use independent AI testing to find rule gaps; establish a reusable
headless RL boundary and a separate Typesafe AI JEV benchmark arm. Base CATAN
reuse is supported by the same controller. The initial milestone excluded
Cities & Knights; the research/RL/JEV boundary now supports it as a follow-up.

The requested initial testing, RL foundation, and JEV integration milestone is
complete. The human checks below are explicit limitations to verify during use.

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
- Validation: 515 tests passed. Evidence and Codex review dispositions:
  `work/headless-20261001/`.

## Follow-up from human playtesting, 1 October 2026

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
