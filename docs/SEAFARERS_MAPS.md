# Seafarers map data

`catan_engine.seafarers_maps` contains fixed 3-player and 4-player boards for
**Heading for New Shores**, **The Four Islands**, **The Fog Islands**, and
**Through the Desert**, plus the standard **CATAN** island and an
**Oceania** board based on user-provided CATAN Universe screenshots. The terrain, production tokens, island contours,
harbor token mix, setup restrictions, special victory points, and target scores
for the four printed Seafarers maps are transcribed from scenarios 1–4 in the official
[Catan: Seafarers rules (2021 PDF)](https://www.catan.com/sites/default/files/2021-06/catan-seafarers_2021_rule_book_201201.pdf).

The accepted IDs are `base`, `new-shores`, `four-islands`,
`through-the-desert`, `fog-islands`, `oceania`, `greater-catan` (see
[Greater Catan](#greater-catan) below) and `treasure-islands` (see
[The Treasure Islands](#the-treasure-islands)). The optional seed controls
the shuffle of harbor token types. On discovery maps it also controls the two
face-down stacks; it never changes printed face-up terrain or numbers (a
`board_seed` does, see below). A `Port`
has two coastal vertex IDs, a ratio, and either a resource or `None` for a
generic 3:1 harbor.

**Random boards.** `SeafarersGame(..., board_seed=n)` builds a seeded random
layout on `base` and on every Seafarers map at every player count it supports
(not Greater Catan, which deals its own seeded tiles). Seafarers maps use
`randomize_seafarers_board`, salt `seafarers-island-groups-v1`; base uses
`randomize_base_board` (salt `terrain-and-numbers-v1`), one pool over all land.
Everywhere, sea, island shapes, hex IDs, harbors and the pirate stay printed;
only face-up land terrain and numbers move, within pools. Each pool keeps its
own terrain and number multisets, 6 and 8 never touch, and the robber starts
by the scenario rule (the desert, else the 12). The layout depends only on the
map and the board seed, never on the game seed. Without `board_seed` every map
keeps its printed layout exactly (tests pin the layout hashes).

| Map | Pools | Kept printed |
| --- | --- | --- |
| New Shores 3-4p (since Oct 2026) | main island; all outer islands together | gold stays outside, the desert stays on (but moves within) the main island |
| Four Islands 3-4p (since Oct 2026) | all land, one pool | |
| New Shores 5-6p | main island; all outer islands together | as 3-4p; both deserts stay on the main island. Replaces the game-seeded deal of the main island |
| Six Islands 5-6p | all land, one pool (every island is a home island, as Four Islands) | |
| Through the Desert | each printed region on its own: main, the strip beyond the desert, and each foreign island group (5-6p: also each small island) | every desert hex (the strip that divides main from the land beyond), so gold and each bonus region's tiles stay where printed. One-hex regions do not change |
| Fog Islands | each home island group (3-4p upper / lower; 5-6p west / east) | fog hexes stay fog; what lies under them is still dealt from the scenario's face-down pool by the game seed, as on the printed board |
| Oceania | each island group (west / east) | as Fog Islands |

The pool rules for the later maps (all but New Shores / Four Islands at 3-4p)
are `seafarers_maps.region_pools`; they shuffle a sorted inventory, so a board
seed never depends on how the scenario dealt its printed tiles. Conservative
choices: deserts on Through the Desert stay put, each foreign region keeps its
own tiles (rather than pooling all outer islands as New Shores does), and fog
contents are not tied to the board seed. On every random board a red token (6/8)
never lands on a face-up gold field (the rulebook's Through the Desert variable
set-up rule, applied to all maps since 2026-12-08). Red tokens are kept apart only among
face-up tiles; a revealed fog tile can still land a 6/8 next to one, as on the
printed board.

Web rooms on all of these maps (base with or without C&K, every Seafarers map
and player count) start every game on a random board, with the room seed as the
board seed, which supersedes the random desert option. There is no lobby
switch back to the printed layout; experiments and headless runs choose with
`boards.mode` / `board_seed`.

## Layout provenance

| Scenario | 3-player loose tiles | 4-player loose tiles | Harbors | Target | Layout status |
| --- | ---: | ---: | ---: | ---: | --- |
| CATAN | 19 land | 19 land | 9 | 10 | Standard fixed island; ships and pirate disabled |
| Heading for New Shores | 35 | 42 | 8 / 9 | 14 | 2021 diagrams, pages 9–10 |
| The Four Islands | 35 | 35 | 9 | 13 | 2021 diagrams, pages 12–13 |
| The Fog Islands | 42 | 42 | 8 / 9 | 12 | Face-up terrain, fog contours, numbers, and harbor coasts from pages 15–16 |
| Through the Desert | 35 | 42 | 8 / 9 | 14 | Terrain, numbers, contours, and harbor coasts from pages 18–19 |
| Oceania | 70 including perimeter sea | 70 including perimeter sea | 8 / 9 | 12 | Face-up tiles, numbers, and fog contours transcribed from user-provided 3/4-player CATAN Universe screenshots |
| Greater Catan | 49 | 63 | 8 / 9 | 18 (20 with C&K) | TD&A rulebook pp. 8–10: inventories, rules, home and gray-area contours, 3-player tokens, pirate and harbor edges from the diagrams (harbor types seeded, see below) |

The Oceania rules and 12-point target come from “Scenario 10 + 11: Oceania”
on page 28 of the official *Catan – Cities & Knights User's Guide*. Its board
now follows the user's two CATAN Universe screenshots: diagonal starting islands,
visible sea channels, and a winding 12-hex unknown region. Each screenshot's
face-up terrain and production numbers are preserved. Harbor placement remains
seeded coastal placement, not a transcription of the screenshots' harbor tokens;
hidden terrain uses the existing 12-tile discovery stack. These references replace
the earlier adapted west/east layout, rather than claiming a printed-map source.

The Fog Islands discovery stack contains 2 sea, 2 gold, 2 fields, 2 hills,
2 mountains, 1 pasture, and 1 forest. Ten independently shuffled number tokens
are assigned only to discovered land. Until discovery, public JSON contains
`terrain: "hidden"`, `number: null`, and `fog: true`; neither the terrain,
number, nor a derived island identity appears in the view or legal actions.
A ship built or moved so that either endpoint reaches the fog space reveals it
to everyone. Land changes adjacent road/ship topology immediately and awards
the explorer one matching resource (gold enters the normal resource-choice
phase). This match-local state survives exact deep-copy checkpoint/restore.

The layout uses flat-top hexagons in staggered columns. Hex, vertex, and edge IDs
are derived from sorted integer cells and rounded corner coordinates, so they are
stable across runs. Every graph edge is an actual side of a represented hex.
Land-only sides allow roads, sea-only sides allow ships, and coasts allow both.
Boundary land sides also allow ships because the surrounding frame is sea.
The two visible sea areas printed into the physical frame are represented so the
pirate occupies, and blocks ships around, its exact starting space. Their IDs are
listed in `layout.frame_hex_ids`; exclude these IDs when comparing the loose sea
tile inventory to the component table.

`island_by_vertex` names the land component touching each coastal or inland
intersection. New Shores permits setup only on `main`; Four Islands permits all
four islands, after which the game records each player's chosen one or two home
islands. Both scenarios award 2 points for a player's first settlement on each
qualifying foreign island. Their target scores are respectively 14 and 13.

Through the Desert permits setup only on `main` and awards 2 points for a
player's first settlement in each of four foreign scoring regions. The
`foreign-strip` beyond the three-hex desert belt is intentionally a different
logical scoring region even though it is physically connected through ordinary
land vertices. Desert edges still permit roads. The four-region definition
caps the printed bonus at 8 points for either player count.

Audit 2026-12-08 against the 2021 rulebook (pp. 11–13, 17–19): Four Islands
3p/4p and Through the Desert 3p match hex for hex. Four Islands really does use
the same 35-hex frame at both counts. Through the Desert 4p had the gold 5 and
the fields 4 on the two southern foreign islands swapped (gold sat on the
south-east island); fixed, so results measured on 4p TD before then used the
swapped board. Known deviation, not yet changed: the open sea ring outside the
printed frame is sailable (about 45% of ship edges), whereas the physical frame
cannot be sailed around.

The rules text for 3-player New Shores says the “pirate” starts on the hills 12,
but the setup diagram shows the robber there and the pirate at sea. This module
follows the diagram; the sentence is an evident robber/pirate wording error.

## Greater Catan

Scenario 3 of the official
[Treasures, Dragons & Adventurers rulebook](https://www.catan.com/sites/default/files/2021-08/Treasure%20Dragons%20and%20Adventurers%20Rulebook_210107-sm.pdf)
(pp. 8–10), for 3 and 4 players, with Seafarers and optionally Cities & Knights.
`build_scenario` refuses 5–6 players: the rulebook gives no rules for them.
Python rules only: the native backend refuses it (see Limitations).

**Transcribed from the rulebook** (pp. 8–9 tables and diagrams, pp. 9–10 rules):

| | 3 players | 4 players |
| --- | --- | --- |
| Frame rows (top to bottom) | 6-7-8-7-8-7-6 | 8-9-10-9-10-9-8 |
| Home island | forest 3, hills 2, mountains 3, fields 3, pasture 3 | base game: 4/3/3/4/4 + desert |
| Home sea | 15; the island's two-hex bottom row touches the frame | 18 (a full ring) |
| Home tokens | 2, 3, 4×2, 5, 6×2, 8×2, 9×2, 10×2, 11 on fixed spaces | base A–R discs, alphabetical spiral |
| New-island area | forest 3, hills 3, mountains 3, fields 3, pasture 2, sea 6 | 4/3/4/3/4 + desert, sea 7 |
| Token supply | 3, 5, 9, 11 | 3, 4, 5, 9, 10 |
| Harbors | 5 special + 3 generic | 5 special + 4 generic |

Cells use pointy (row, half-column) coordinates, as in `greater_catan_cells`.
At 3 players the 14-hex home island sits low in the frame (rows 2–6, two hexes
in the top and bottom rows) with the gray area in three groups: a 14-space
band over the top three rows, and 3 spaces down each lower side. At 4 players the
19-hex home hexagon is centered and the gray area is two 13-space crescents.
The pirate's “x” is the frame sea immediately left of the middle row, `(3, -1)`
at both counts; it lies in the ordinary outer sea ring (`frame_hex_ids`).
Harbors sit on the printed coast edges. At 4 players the ninth harbor is printed
beside a gray space `(1, 17)`; when that space shuffles to sea, the harbor moves
to a home-coast edge chosen from the face-up terrain, so it never faces open sea.

Home terrain and the new-island area (land and sea) are shuffled from the seed
(salt `greater-catan-tiles-v1`) and placed face up. Outer terrain is visible,
never fog, and starts without numbers. Setup is restricted to the home island.
Robber and pirate both play. The target is 18, or 20 with C&K. Each player may
build 8 cities (the TD&A cities). There is no island bonus.

**Depletion rule.** When a road or ship (built, free, Diplomat replacement,
moved, or placed in setup) reaches a corner of an unnumbered new-island hex, that
hex takes the next face-down supply token. When the supply is empty, the player
moves a home-island token there (phase `choose_number_token`, action
`move_number_token` with `hex`, `destination_hex`, `number`), then the
interrupted phase resumes: setup, roll, action, Road Building or a resource
choice. A route reaching several hexes numbers them in hex-ID order; once the
supply runs out, the player picks the source and destination for each remaining
hex. The view's `greater_catan.rules_relaxed` reports the tier.
Rules: (1) no adjacent 6/8 on the new islands, (2) the source touches your
settlement or city, (3) every settlement or city on the source keeps another
numbered neighbor. Without a fully legal move, rule 1 is dropped, then rules
1–2, then all three. Only new-island hexes can be numbered, so a depleted home
hex never takes a token again. With no home token left, the hex stays
unnumbered.

**Interpretations and adaptations** (not claimed as printed fact):

- *Harbor types.* The harbor icons are not legible at the diagrams' resolution,
  so the 2:1/3:1 tokens are shuffled from the seed over the printed edges. The
  ninth 4-player harbor's fallback edge (above) is this project's choice.
- *Outer sea ring.* As on the other maps, an ordinary sea ring surrounds the
  printed frame so edge coasts touch sea; the pirate's “x” is one of its cells.
- *Token-table columns* are assumed to be 2–12 left to right (without 7). That
  reading reproduces exactly the 18 base discs for the 4-player home island.
- *4-player spiral* starts at the upper-left corner, counterclockwise.
- *Robber at 3 players.* The inventory has no desert, so “the robber starts on
  the desert” cannot apply; the robber stays off the board until first moved.
- *Rule 3* applies to every settlement or city on the source hex, any owner,
  as the sentence reads literally. Relaxation is cumulative: rule 1, then
  rules 1–2, then all three.
- *Deserts* never take a token. There is no gold in either inventory.
- The test-position editor never draws tokens for routes it places. The next
  route reaching such land does.

**Limitations.** The native backend (`RustSeafarersEnv`, `RustPlayableGame`,
native servers) raises a clear `ValueError`. Native servers omit the map from
`/api/scenarios`; Python servers list it as “Greater Catan”.
HD-2D shows numbers but not the “?” and depleted markers drawn in 2D.

## The Treasure Islands

Scenario 1 of the same TD&A rulebook (pp. 3–4), for 3 and 4 players, Seafarers
only (id `treasure-islands`). `build_scenario` refuses 5–6 players;
`SeafarersGame` and rooms refuse Cities & Knights (the C&K combination, 16/17 VP
and progress-card treasures, is not implemented yet). Python rules only: the
native backend refuses it, and test-case snapshots (`export_snapshot`) refuse
the map. Room journals (saves) keep its treasure state.

**Transcribed from the rulebook** (p. 3 table and diagram, p. 4 rules):

- Same layout at 3 and 4 players. Pointy (row, half-column) cells in rows of
  7-8-9-8-9-8-7 (`treasure_islands_cells`): 19 home hexes, 15 gray treasure
  spaces, 22 sea. The pirate's “x” is the frame sea left of row 3, `(3, -1)`,
  in the outer sea ring. Robber on the home desert; both play.
- Home island: forest 4, hills 3, mountains 3, fields 4, pasture 4, desert 1,
  “built according to the base game rules”: seeded terrain and the 18 base
  tokens shuffled until no 6/8 touch (salt `treasure-islands-home-v1`).
- Treasure islands, face down (fog): forest 1, hills 2, mountains 2, fields 2,
  pasture 1, desert 2, gold 2, sea 3. Number supply 2, 3, 4, 4, 5, 6, 9, 10,
  10, 11, exactly one per terrain tile, so drawing on discovery is the same as
  pairing a shuffled token with each face-down tile up front (`fog_truth`).
- 9 harbors on the printed home-coast edges, 15 treasure-chest intersections
  (`layout["treasure_chests"]`), 20 treasure tokens: 15 on the chests, 5 in a
  face-down stack. Setup: 2 settlements on the home island, each with a road or,
  on the coast, a ship. Target 15 VP (3 players) or 14 (4 players), on your turn.
- **Discovery.** Building a road or ship with an endpoint on a corner of a
  face-down space turns it up. Terrain gets its token and pays the builder one
  card (gold: any one, via `choose_gold`). Desert or sea: the builder draws the
  top stack treasure and resolves it (empty stack: nothing).
- **Treasures.** Building a road or ship with an endpoint on a chest takes and
  resolves it at once: one grain, wool or brick (phase `choose_treasure`, action
  `choose_treasure` with `resource`); any 1 or any 2 resources (`choose_gold`
  with `count`); 2 free roads/ships (`road_building`); 1 development card
  (deck empty: nothing). A short bank gives what it has.
- **Special VP.** A 1 VP chit for a player's first settlement on each treasure
  island (`bonus_points` 1; shown as “New island bonus”).

**Interpretations and adaptations** (not claimed as printed fact):

- *Treasure mix.* The rulebook names the five kinds but not their counts; four of
  each, in one table (`TREASURE_TOKEN_MIX`) so it can change.
- *Islands* are the connected discovered land outside the home island (the usual
  fog regions); 20 chits in the box allow several per player.
- *Moving a ship* never discovers or takes a treasure: the rule says “build”.
  Setup routes, paid routes and free routes (Road Building card or treasure) do.
- *Order.* One build can discover several spaces and reach a chest. Its gold
  choices, stack draws and chest treasures queue in hex-ID order, chest last, and
  resolve one at a time (`treasure_queue`); free routes can take further
  treasures, which join the end of the queue. Afterwards the interrupted phase
  resumes: setup, action, or a Road Building card's remaining route.
- *Free routes* follow Road Building: each must be legal, the player may stop
  early, and with no legal placement the rest is forfeited. They may be built
  during setup if a setup route takes the treasure.
- *Harbor types* are not legible in the diagram: the 5 special and 4 generic
  tokens are seeded over the printed edges, as on Greater Catan.
- *Development-card treasure* goes to the new cards (playable from next turn), as
  a bought card does; one found in setup is playable on the first turn, and
  free routes from a setup treasure count as setup pieces (movable on turn one).

**Uncertain transcription spots** (checked by overlaying the grid on the
220 dpi page render, `work/treasure-islands-20261201/compare.png`): harbor
icons sit between coast edges, so each was assigned to the nearest coast edge
midpoint (23–38 px away at 220 dpi); a neighboring edge on the same hex is the
plausible alternative for any of them. The bottom-center chest is drawn 14 px
off the bottom corner of gray `(6, 8)`; every other chest is within 6 px of its
corner.

**Bots.** The room Builder plays it: gold and any-N picks by its gold rule, the
grain/wool/brick pick by need (as the Aqueduct choice), free routes by its route
scoring; its fog odds use this map's face-down stack. No tuning was done.

## Next map candidates (assessed 19 October 2026)

Sources: the TD&A rulebook text above (scenarios 1, 2 and 4) and the 2021
Seafarers rulebook text (scenarios 5–9, pp. 20–31). Scenario diagrams other than
Greater Catan's have not been transcribed.

| Candidate | Rules already here | New rules needed | Verdict |
| --- | --- | --- | --- |
| **New World** (Seafarers 9) | ships, robber and pirate, harbors, per-island bonus, seeded boards, setup on any island (Four Islands) | random 42-hex map (19 sea, 23 land, no desert or gold) with 23 tokens and no adjacent 6/8 (redraw, else swap); 1 VP once per foreign island, 16 chits, target 12; robber and pirate start on the frame and enter play when first moved; frame shape from the p. 31 diagram. **Harbors are a setup step**: players in turn place 9 face-down-shuffled harbors on land/sea or land/frame edges, which needs a UI step or a deliberate automated adaptation | **Recommended next**; no new in-game mechanic, but harbor placement is new setup |
| ~~The Treasure Islands (TD&A 1)~~ | — | — | **Done** (Seafarers only, 1 December 2026; see [above](#the-treasure-islands)); the C&K combination remains |
| Into the Unknown (TD&A 2) | discovery, token supply | keep-or-reveal treasures with hand-limit, harbor and VP effects; third setup settlement; no pirate | Larger |
| The Forgotten Tribe (Seafarers 5) | ships, harbors, robber and pirate | 8 VP chits, 4 dev cards and 6 harbors on marked coast edges, claimed by building or moving a ship onto that edge; claimed harbors are placed by the player at a coastal settlement (no adjacent harbors) or held; no settling or robber on the small islands; robber never returns to its starting desert; target 13 | New mechanic |
| Cloth for Catan (Seafarers 6) | ships, robber and pirate | third setup settlement; 8 numbered villages with 5 cloth each pay cloth when rolled to connected players (2 cloth = 1 VP); connected routes are closed to moving; pirate locked until connected and may steal cloth; no Longest Trade Route VP | New mechanic |
| The Pirate Islands (Seafarers 7) | ships | pirate fortresses, warships, moving pirate fleet attacks, fixed unbranched routes; win by capturing own fortress and 10 VP | Large; skip for now |
| The Wonders of Catan (Seafarers 8) | robber, island VP | wonder cards with requirements and four paid levels; blocked setup intersections; no pirate; win by a finished wonder, or 10 VP and the highest wonder level | Large; skip for now |
| Desert Dragons (TD&A 4) | — | dragons; cannot combine with C&K | Large |

None should enter the pool as a partial variant just to grow it.
