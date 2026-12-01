# Seafarers project status

## Purpose and current milestone

Make Seafarers comfortable for two humans to test with remaining seats filled
by bots; use independent AI testing to find rule gaps; establish a reusable
headless RL boundary and a separate Typesafe AI JEV benchmark arm. Base CATAN
reuse is supported by the same controller. The initial milestone excluded
Cities & Knights; the research/RL/JEV boundary now supports it as a follow-up.

The requested initial testing, RL foundation, and JEV integration milestone is
complete. The human checks below are explicit limitations to verify during use.

## The Treasure Islands, 1 December 2026

- New map `treasure-islands` (TD&A scenario 1), 3–4 players, Seafarers only
  (C&K refused), Python rules only. Layout transcribed from the p. 3 diagram;
  rules, decisions and uncertain spots in `docs/SEAFARERS_MAPS.md`. Roads and
  ships discover face-down spaces and take chest treasures when built (not when
  moved); treasures queue and resume the interrupted phase; 1 VP chit per
  treasure island per player; 15/14 VP.
- Browser: listed on Python servers (not in the combined mode); the target
  follows the player count. Face-down spaces are fog, chests are drawn in 2D and
  HD-2D, the status line names the resolving treasure, the grain/wool/brick pick
  uses the resource choice dialog. Verified headless (Chromium): lobby, start,
  mid-game render and a treasure pick.
- Bots: room Builder, local and RandomPolicy finish games (smoke: 50 games each
  at 3 and 4 players, 0 errors). Room journals save the treasure state;
  test-case snapshots refuse the map. Not yet checked by a human playtest.

## Greater Catan, 19 October 2026

- New map `greater-catan` (TD&A scenario 3), 3–4 players, Seafarers with
  optional C&K. Its inventories, home tokens, token supply, depletion rule
  (three-rule relaxation), 8-city limit, 18/20 target and home-only setup follow
  the rulebook text. Seeded, face-up outer terrain; no island bonus. Roads, ships
  (built, free, moved, setup) and the Diplomat replacement all number new land.
  The interrupted phase resumes after the home-token choice.
- Browser: listed on Python servers. The choice highlights home-token sources and
  targets; the dialog names the relaxed rules. In 2D, unnumbered new land shows
  “?” and depleted home tiles show an empty ring. Bots (local, Builder,
  RandomPolicy), snapshots (token conservation), room saves and RL replay
  support it.
- Layout correction (same day, after review): the board now follows the p. 8–9
  diagrams: printed frame rows, home contours (3 players: low in the frame),
  gray areas, all 14 printed 3-player home numbers, the pirate's “x” left of the
  middle row, and printed harbor edges. `tests/test_greater_catan.py` checks these
  against an independent transcription; it passes (50), as do the map, snapshot,
  save and server tests (174). The six other maps' boards are unchanged from the
  last commit (88 board/layout/port comparisons).
- Independent Codex review fixed imports of the token-choice phase on other
  maps, ambiguous identical destination tiles (now choose source then destination
  on the board), and a winning route leaving an unfinished choice in its saved
  final position. All 168 focused final checks passed; the HTTP catalog check
  required localhost access. Pre-change Base/New Shores saves and snapshots load.
  Isolated Chromium verified room creation, token transfers for 3/4 players with
  and without C&K, identical-target selection in both 2D and HD-2D, and mobile
  width. No browser errors. Evidence: `work/greater-catan-20261019/`.
  Playable preview: <http://127.0.0.1:8796>; start with
  `python work/greater-catan-20261019/serve.py` (matches persist in that folder).
- Limitations: harbor types are seeded (icons illegible in the diagrams); the
  ninth 4-player harbor is printed beside a gray space and moves to a home coast
  when that space is sea. Interpretations are listed in
  `docs/SEAFARERS_MAPS.md#greater-catan`. The native backend refuses the map and
  native servers omit it. There are no 5–6 player rules. Next: a human playtest
  of the verified preview. Recommended next map: New World
  (its harbor placement is a new setup step; see that doc's candidate table).

## Outer sea ring, 5–6 October 2026

- New Shores, Four/Six Islands, Through the Desert and Fog Islands (3–6
  players) have a one-hex ring of ordinary sea outside the printed map,
  listed in `frame_hex_ids`. Before, 21–40 coast edges per map sat on the bare
  edge, so the pirate could never block them. The user chose a fully sailable
  ring, so ships may also sail around the outside. Oceania (already printed
  with a water border) is unchanged.
- Base CATAN and C&K (3–6 players) have the same ring so harbors sit on water
  instead of hanging over the frame. It allows no ships and has no pirate:
  pirate moves are gated on `allow_ships` in Python, Rust, the test-position
  editor and snapshot import, and editor knights must touch land. Harbors,
  tiles and the robber are unchanged.
- Printed hexes, vertices and edges keep their pre-ring IDs and order; ring
  parts are numbered after them. Research layout shufflers
  (`experiment_trader`, `experiment_jev_brief`, `fit_brief_importance`,
  `experiment_opening`) shuffle land only; their board fingerprints match the
  pre-ring values.
- Verified: the full Python suite per file (three optional external-benchmark
  files skip; `test_seafarers_saves` has one failure that predates this work)
  and the JS checks. New tests fail on the old code. Isolated Chromium: every
  Seafarers ring hex is a legal pirate target and a click moved the pirate
  there; Base robber targets exclude sea; 2D and HD-2D render both. Two Codex
  adversarial reviews; their findings are fixed.
  Evidence: `work/sea-ring-20261005/`.
- Limitation: test cases and replay records saved before the ring are rejected
  (the board gained hexes). No such files were found; saved rooms keep their
  stored board. Next: a human playtest of the larger boards.
## Playable 2D / HD-2D and compact trading, 5 October 2026

- The playable game now offers **2D** and **HD-2D**. The former 3D choice and
  saved preference migrate to HD-2D. Pixel terrain props, buildings, ships,
  blockers and active/inactive knights come from the original HD-2D study,
  promoted into self-contained `hd-art.js` and the bundled live renderer.
  Both views use the actual public game state and existing legal click targets.
  HD-2D now includes pixel ground textures and warm terrain palettes, with
  coherent water, dock signs, wooden roads, medallions, walls and crowns.
  The old cardboard frame and flat colored tile tops have been replaced.
  Readability follow-up separates terrain hues (dark forest, pale pasture, gold
  fields, red clay and blue-gray rock), reduces texture noise/scenery density,
  and adds owner-colored numbered pennants to buildings, ships and knights.
  Matching seat numbers appear in player avatars.
  HD-2D shadows now fade softly from the sprite foot anchor. Opaque sprite
  bounds determine the foot inset, and shadows are generated from visible
  sprites, removing detached ovals and shadows left by cleared scenery.
  Anchor/fade regressions and the populated browser placement check pass.
  Ground textures are cached outside camera movement, and scenery clears
  occupied building/knight junctions. The live renderer keeps its existing
  camera and crisp labels; the standalone demo remains the lighting reference.
- Normal 2D roads now have an 8.5-unit owner stripe inside an 11.5-unit pale
  rim and 14-unit dark outer edge, with increased clearance around crowded
  buildings/knights. The playable game loads one bundled art version. These shared roads
  also appear in the Graphics review. The review-page controls were left alone.
- Bank/player trading shares a compact partner switch with both Give and
  Receive rows visible and independently editable in the same panel. Tap cards
  directly in either row; quantities remain visible beside the cards. Bank trades retain harbor/commodity rates, bulk quantity,
  stock limits and explicit confirmation. Both dialogs reject stale actions.
- Verified in isolated Chromium games: HD-2D and 2D setup clicks through the
  roll phase, Seafarers + C&K rendering, saved-view migration, actual bank
  exchanges, bank limits, two-human offer/acceptance and exact hand changes,
  plus 320/390px layouts and light/dark trade dialogs. No page errors.
  Node checks cover projection/picking, all road approach directions, browser
  session behavior and six-player pixel-atlas bounds. Bundle/syntax checks pass.
- Evidence: `work/road-contrast-20261005/live.py` and screenshots in that folder.
  Refresh the game to load the client changes; no room reset is required.
  Follow-up evidence: `work/hd2d-integration-20261005/` contains a populated
  HD-2D island, the corresponding 2D board and a road-junction crop. Real setup
  clicks placed both roads and ships; computed road widths and mobile rendering
  were checked. Next: a human readability check on the current live board.

## Original asset review showcase, 3 October 2026

- Purpose: review and improve the normal assets with the polish of the HD-2D
  reference. The user chose the asset-review map first for the view switch.
- Usable at `/graphics/study`; the current separate preview runs at
  <http://127.0.0.1:8795/graphics/study>. Its map options are **2D** and **HD-2D**;
  the old duplicate normal 3D map is consolidated into 2D. Asset close-ups still
  support inspecting the original models. The Graphics Studio links to it.
- Normal 2D now has smaller building bases, compact walls/crowns/knights,
  roads trimmed against piece silhouettes, and whole scenery props cleared
  around pieces, roads, and smaller number tokens. Crowded adjacent knights
  retain visible roads with a small sideways inset when necessary. These shared
  layout changes also apply to the actual normal 2D game; rules and original
  placement hit targets remain intact.
- Includes 25 landscape/piece/harbor assets, three normal backdrops, click
  inspection, owner colors, knight states, pan/zoom, terrain-only views,
  optional numbers/harbors/C&K, and PNG exports. Numbers start hidden to show
  terrain detail. The earlier gallery and color verification is preserved in
  `work/original-assets-20261003/`.
- HD-2D reuses the existing local study through a limited read-only server mount
  and iframe. No HD-2D source/art files were edited for this work. It has its own
  island and controls for light, camera, tilt, depth, labels, C&K, bloom, motion,
  and export. Hidden animation stops; settings survive switching back. The
  local `work/hd2d-exploration-20261002/` files are required. Playable HD-2D
  integration and changes to the actual game's view selector remain outside
  this review-map milestone.
- Chromium/SwiftShader verified both map modes, controls, exports, correct
  city/settlement/road ownership picking, all 25 close-ups, and 852/390/320px
  layouts without overflow or JavaScript/WebGL errors. The review sends no
  game API requests. An isolated C&K room completed four normal 2D setup
  placements through the original click targets and reached the roll phase.
  50 server/session/layout tests passed; shared bundle is synchronized. Road
  clearance tests cover six directions, walled cities/metropolises, and
  adjacent knights. Evidence: `work/normal-spacing-20261003/`.
- This milestone is implemented and browser-verified; a real-device playtest
  remains untested. Next: review the city/road junctions in 2D and choose the
  next normal asset to revise.

## HD-2D visual exploration, 2–4 October 2026

- Standalone Three.js playground: `work/hd2d-exploration-20261002/` (ignored local
  experiment). Serve with `python -m http.server 8793 --bind 127.0.0.1 --directory work/hd2d-exploration-20261002`
  and open <http://127.0.0.1:8793/>. The original procedural artwork and sample
  board (19 main-island hexes plus a two-hex offshore island) have no game-rule
  or live-room connection.
- Compare lit pixel sprites over 3D ground, sculpted terrain miniatures, and a
  smaller scene buffer enlarged into screen pixels. Shared controls include
  three light presets, two camera presets, a continuous 25–80° tilt slider, depth
  blur, bloom, terrain/piece inspection, optional water/kiln motion, and PNG export.
  Sprite silhouettes, foot anchors, lighting and shadows stay consistent when
  switching Table/Diorama. Left mouse/pen dragging pans the map on the ground
  plane; right dragging adjusts tilt and suppresses the map context menu. Ordinary
  clicks still select pieces. North remains at the top. Frame islands or keyboard
  0 resets pan/zoom; touch scrolling and the tilt slider are retained. Framing fits
  both islands and the separate outer-edge barbarian track.
- Numbers are lit medallions on the ground, with probability pips; their ink
  renders at output resolution after depth blur, bloom and Pixel Lens. Harbor
  ratios and flat barbarian countdown numbers use the same sharp lettering pass,
  retaining world attachment and scene-depth occlusion. Added six knights covering all strengths
  and activity states, a barbarian approach token, two cities, a hooded robber and a
  merchant whose vest/base change with the four owner swatches. Cities use a
  compact hall/tower silhouette. The merchant wears a neutral coat, clear hat
  and pack; the robber is larger. Decorative villagers are removed to avoid
  confusion with the merchant. A paired comparison shows all three knight
  strengths with the same owner: standing with a thick raised sword for active;
  resting on one knee with the other boot planted, hands on the raised knee and
  a sheathed sword for inactive. Kneeling replaces the stool in artwork,
  miniature geometry and sprite shadow volumes. Miniature boots clear the owner
  disc, and strength badges follow the figure's height.
  Basic wears an open light helmet and light armor; Strong wears a closed heavy
  helmet with plate armor; Mighty adds a larger gold-rimmed shield. Only Mighty carries
  a shield. Basic faces use warmer skin, open cheek guards and two softer eyes;
  tiny nose/mouth marks are removed in artwork and geometry. A wider light-mail
  chest separates armor from owner-colored trim.
  Equipment stays the same when activity changes. Number badges repeat
  strength, use high-resolution smooth lettering and are included in PNG export.
  Paired knight previews retain pixel artwork with smooth badge lettering. Selecting a board knight
  enables state toggling; selection preserves its activity rim. Terrain clears
  or fades around pieces. Pastures have six sheep with wool/faces; roofs show ownership; roads
  and ordinary ships leave more room at junctions. Roads have narrow dark
  outlines and brighter saffron centers instead of wide pale plates. The sample
  no longer assigns two owners to one edge. Sprite cards clear the
  ground/bases without moving their screen anchors. Occupied road segments
  reserve a small ground buffer; projected
  overlap checks use the sprite artwork, so empty image corners do not fade
  whole trees. Scenery yields around roads and number tokens; faded/cleared
  scenery also stops casting opaque shadows. Sprite buildings, terrain,
  animals and figures now cast from fixed low polygon volumes instead of flat
  cutouts. Billboard artwork never casts or receives a changing shadow; this
  removes accidental duplicate scenery shadows and shadows crawling across
  building faces. The rock volume remains narrow and behind its pictured base.
  Volume anchors follow moving pieces, and knight volumes switch with their pose.
  Trees/rocks are about a quarter smaller in
  both artwork and geometry. Grain uses fuller golden wheat clusters and short
  cultivated rows, plus three twine-bound hay bales and a leaning three-tined
  pitchfork on each field. The harvest vignette has matching sprite art,
  miniature geometry and fixed shadow volumes. It sits left of the number and
  yields around occupied roads and pieces. Desert is flat warm sand with broad pale sweeps,
  fine wind ripples and granular texture; the round hills are removed. Its
  extra texture uses local hashes so other seeded scenery stays fixed. Brick terrain has staggered
  brick stacks, small arched kilns and glowing embers. Optional smoke follows
  the pictured chimneys at both tilts and hides when scenery yields.
- Combined Seafarers + C&K fixture adds subtle sea hexes, an offshore gold/hills
  island with a branching river through the gold field, two connected shipping
  routes (six short skiffs aligned to their edges), coastal settlements, an island
  outpost, a separate black-sailed pirate and two harbor docks. Wooden piers
  branch from both coastal nodes to a shared landing, matching the original
  harbor access at either corner. The edge midpoint has no pier connection.
  Water-contact piles, rope rails and ratio signs complete each dock.
  Sidebar previews crop the actual rendered map and re-typeset sign ink at
  preview resolution. They
  update with its mode, light and tilt; clicking one focuses that dock. Skiffs use submerged
  open hulls, recessed plank floors, narrow raised gunwales, benches and compact
  outlined owner-colored pennants in all three modes. Shorter masts and smaller
  flags expose more of each hull; owner bands also mark the sides/deck. Flags use
  curved cloth with subtle folds, the full mast-side edge attached and
  partial camera facing independently of hull direction. Their shape foreshortens
  and sags slightly with tilt, while preserving owner hue and broad deck/hull bands.
  The mast-side edge counters camera pitch, so its lower attachment stays on
  the physical mast; deformation is retained at the free end. The mast foot
  reaches the recessed deck rather than floating above it.
  Flags, dock signs and the sprite city crown cast from separate fixed shapes, so
  their readable artwork does not move the shadows with the camera. Water foam
  no longer casts solid shadows. Coastal boats sit
  just offshore. The shared waterline now reaches the
  hulls and shoreline; world-space shallow water, broken wave crests, coastal
  wash and small boat wakes improve the ocean. Beneath the
  board: five resource types, paper/cloth/coin commodities, and Science/Trade/Politics
  progress cards that open inspection dialogs. Event previews and an eight-position
  approach track move the physical barbarian fleet and its shadows, with defense
  strength and arrival feedback. A separate timber counter strip follows the
  outer right edge beyond the sea hexes, with eight numbered slots, one moving
  barbarian ship token and an attack fort. Flat numbered slots count remaining
  steps from seven to zero; clicking a slot previews that position. The upright
  countdown header is removed in revision 10, leaving
  the numbered track and moving ship. A red Power pennant now follows the
  barbarian ship; a separate Defense shield stays beside the fort. Their faces
  follow the camera, preserving shape and upright, larger output-resolution
  lettering through tilt. These remain world markers that pan, zoom and export
  with the board. Barbarian power counts cities, while defense sums
  active knight levels. They update with knight state changes and turn the
  defense number red when insufficient; a tie is sufficient. The metropolis
  preview still counts its underlying city once. Clicking either marker inspects
  current power/defense without advancing the fleet. The strip pans, tilts, casts shadows, hides
  with C&K and exports as world geometry. The floating map HUD is removed.
  Picking ignores transparent sprite corners and hidden deck
  cards, so the counter and nearby pieces remain accessible at steep tilts.
  Three city-improvement tracks and wall/metropolis
  toggles complete the visual sample; C&K-only controls hide together. These are
  visual fixtures, not game actions or a complete rules implementation.
- The original game also uses stronger player colors, pale building walls and
  roof trim, shorter roads/ships, and clearer harbor icons, piers and signs in
  both 2D and 3D. Compare the previous and updated art at
  <http://127.0.0.1:8793/revision-02/contrast.html>. Shared browser code is bundled.
- Chromium/SwiftShader verified all controls, both camera presets, sprite
  dimensions/anchors, merchant colors, robber/merchant/knight picking in both
  fixed angles, disabled drag/keyboard rotation, C&K visibility, stopped idle
  rendering, animation, export, and
  390/320px layouts without overflow or shader/JavaScript errors. Four actual
  original-game setup placements passed across 2D/3D; populated original views
  were checked in light/dark and on phone. Existing Node/browser-session
  regressions passed. Evidence is in `verification.json`, `revision-02/`, and
  `revision-03/`, `revision-04/`, `revision-05/`, `revision-06/`, `revision-07/`, `revision-08/`, `revision-09/`, `revision-10/`, `revision-11/`, `revision-12/`, `revision-13/`, `revision-14/`, and `revision-15/`. The combined checks
  exercise all eleven card dialogs, connected shipping routes, knight state/defense
  changes, fleet movement in all three modes, city previews, kiln motion and phone
  controls. Perspective checks cover all three modes at 25/45/80°, actual skiff/edge
  projection alignment and hull/water intersection, vertical dragging, every knight
  and skiff plus robber/merchant/
  pirate picking at extreme sprite tilts, knight pose/badge toggles, the on-map fleet
  physical countdown/arrival, river artwork, export and phone use. Deliberately
  placing trees/mountains on roads verifies that
  scenery and shadows yield in both sprite and miniature modes. Actual touch
  gestures verify page scrolling, slider navigation and flat track taps. Review
  the harvest/strength before-and-after views at <http://127.0.0.1:8793/revision-15/>;
  flag/knight comparisons remain at <http://127.0.0.1:8793/revision-14/>;
  strength examples remain at <http://127.0.0.1:8793/revision-13/>. Revision 14
  perspective checks cover all six kneeling/standing toggles, equipment,
  picking and export. Every hoist vertex stays on the physical mast through
  25/58/80° in all modes and lights; actual shadow-depth maps remain byte-identical.
  Revision 15 checks cover harvest/road clearance in all three modes, shadow
  suppression when scenery yields, and field 17's visible hay stack and clickable
  number at 25/58/80°. The Power pennant follows all eight fleet positions while
  Defense stays fixed. Both retain their projected aspect ratio and upright ink,
  remain selectable in every mode at 25/58/80°, hide with C&K and export. Both fit
  390/320px framing at the fleet endpoints and extreme tilts. Actual light-depth
  maps remain byte-identical in all nine mode/light comparisons.
  Repeated strength checks cover zero,
  insufficient, tied and sufficient defense, actual plaque image changes,
  immediate API/button updates, metropolis counting, selection at 25/58/80°
  in all modes, C&K visibility, PNG export and 390/320px framing. Browser checks
  also exercise 27 actual rendered occlusion cases: harbor,
  medallion and countdown ink in every mode at 25/58/80°. Opaque objects in front
  hide the ink, background objects leave it visible, and Pixel Lens retains fine
  glyph edges. Label/C&K visibility, retina PNG export, camera/piece controls,
  knight state changes, gallery comparisons and 390/320px layouts pass without
  JavaScript, shader or WebGL errors. Shadow
  checks compare actual light-depth maps at 25/58/80° with pan/zoom changes in
  all three modes and lights, with metropolis enabled and scenery visibility
  held fixed: all nine comparisons are byte-identical. Cloth foreshortens while
  staying attached to the mast, and volumes follow object displacement. Browser
  checks also pass road clearance, picking, knight poses, city/fleet previews,
  idle/motion, export and 390/320px layouts. Controls checks
  verify exact pointer-to-map panning at 25/58/80° in all modes, right-drag tilt
  without pan/selection, reset/focus behavior, and both branches meeting each
  harbor's two coastal nodes in all modes. Perspective/selection, knight toggles,
  export and 390/320px checks pass with the revised faces and larger shields.
- This is a usable visual comparison, with no live-game connection for HD-2D.
  Full-match readability and hardware performance remain unverified; separate
  meshes need batching before production use. Next human check: try the mouse gestures, dock focus and knight equipment in
  Sprite/Table/Diorama, then compare with the original art before choosing a direction.
  The latest human review is the harvest scene in all three modes, then advancing
  the fleet and changing knight activity to compare the two strength markers.
  Art-direction reference:
  [Acquire's HD-2D interview](https://www.unrealengine.com/developer-interviews/octopath-traveler-ii-builds-a-bigger-bolder-world-in-its-stunning-hd-2d-style).

## Online JEV startup and dedicated CATAN key, 2 October 2026

- Both the normal server and `scripts/playtest-online` accept
  `--jev-key-file PATH` with either a plain-text key or a `TYPESAFE_API_KEY`
  env entry. The dedicated CATAN file is
  `~/.local/share/catan/credentials/typesafe-api-key`; it differs from the AoE2
  key. Explicit files override an inherited key, and invalid files fail startup.
- The online launcher prints whether JEV is enabled. Wait for friends to join,
  then select JEV and fill only the remaining seats. README commands now use
  the CATAN credential. Existing environment-based startup still works.
- Verified: 111 focused tests passed, including actual launcher HTTP sessions
  with two humans and one JEV seat, both key formats/environment startup,
  simulated Funnel cleanup, and simulated JEV setup in all four game modes.
  The real `--check` passed with the dedicated key, port 8767 and Tailscale.
  No paid calls or public tunnel were opened. Next action: launch with the
  README's online JEV command and check the HTTPS room link with the friend.

## Illustrated route choices, 2 October 2026

- Road/ship choices at one coastal edge show the location once, above two
  illustrated cards. Each card uses the board's piece model in your player
  color, names its land/sea use, and shows resource costs for paid builds.
  Setup and Road Building show one shared free-placement note. Route
  confirmations and ship-movement confirmations also include piece artwork.
- Verified in isolated Chromium/HTTP rooms: six actual road/ship placements
  across setup, paid builds and Road Building; keyboard selection, cancellation,
  single-option confirmations and the shared 3D chooser path. Eighteen
  light/dark layouts at 1440/390/320px fit without horizontal overflow; no
  browser errors. Existing Node regressions, syntax, bundle consistency and
  whitespace checks passed. Evidence: `work/route-choice-20261002/`.
- Ready to use after refreshing the browser. Next human check: choose a coastal
  starting route and assess the illustrations and shared location on your device.

## Base development-card help, 2 October 2026

- All five base development cards are clickable in the hand. Inspection shows
  artwork, effect, timing and availability; Play uses the existing legal actions
  and confirmation. The action tray opens the same help, including when only
  one card is playable. Newly bought copies remain blocked even beside an older
  playable copy; VP cards explain their immediate private score contribution.
- Descriptions live in `developmentCards` and `progressCards` in
  `src/catan_engine/seafarers_web/app.js`. Rule effects and agent action schemas
  are unchanged. Refresh the browser to load this UI change.
- Verified: 81 focused engine/UI tests passed, including permanent Node
  regressions run through pytest. An isolated Chromium/HTTP check exercised
  actual Monopoly, Knight, Road Building and Year of Plenty plays (including
  the last bank card), cancellation, stale callbacks, off-turn/one-card limits,
  fresh duplicate and VP inspection, and existing C&K inspection. Light/dark
  layouts at 1440/390/320px passed with the Play button visible. Syntax, bundle
  and whitespace checks passed. Claude's independent review found no actionable
  defects. Browser and review evidence: `work/development-card-help-20261002/`.
- Next human check: click a card in an existing Base/Seafarers game, read its
  effect, then cancel or confirm its play. The automated checks do not establish
  subjective readability on every device.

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

## Opening placement learning experiment, 3 October 2026

- Purpose: verify policy gradients on one real CATAN decision before expanding
  the learned policy. Only the first settlement is learned; every later choice
  and both opponents use fixed weighted-random bots. Base, three players, 10 VP,
  no domestic trade.
- Completed 3,456 terminal-training and 4,320 held-out evaluation games, with no
  errors or truncations. Production-trained placement won 66.25% versus 34.31%
  for uniform placement; greedy production won 65.83%. Win/loss learning from
  zero reached 41.81%; fine-tuning the production start added no demonstrated
  benefit. Each evaluation arm covers 240 fresh seeds in all three seats.
- Gradient finite differences agree to 5.13e-12. The scalar production control
  preserved performance on rearranged resource layouts, whereas richer features
  picked up starter-map associations. Full-game results cover the fixed starter
  terrain/number layout and these bots only.
- Verified 865 tests in an isolated source snapshot, 15 current opening tests,
  12 full replays, worker-count reproducibility, and checkpoint use through the
  existing headless CLI. Independent Claude review found no actionable defects.
- Usable: [report, learning checkpoint and reproduction commands](OPENING_EXPERIMENT.md),
  plus the preserved model in `docs/benchmarks/`. Raw evidence is in
  `work/opening-20261003/`. Next: hand-check one feature's gradient, then treat
  the two opening settlements as the next bounded learning experiment.

## Next work

The implementation and import review are complete. The recommended human check
is one two-person Seafarers session, saving a test-case
file for any suspicious position. The initial RL boundary and JEV integration
are usable; the experiment above adds a trained first-settlement policy.
Full-game learning, stronger-opponent comparisons, a numerical framework
wrapper, and a calibrated hybrid remain later experiments. Full rule
certification is not claimed.
