# Seafarers map data

`catan_engine.seafarers_maps` contains fixed 3-player and 4-player boards for
**Heading for New Shores**, **The Four Islands**, **The Fog Islands**, and
**Through the Desert**, plus the standard **CATAN** island and an
**Oceania** board based on user-provided CATAN Universe screenshots. The terrain, production tokens, island contours,
harbor token mix, setup restrictions, special victory points, and target scores
for the four printed Seafarers maps are transcribed from scenarios 1–4 in the official
[Catan: Seafarers rules (2021 PDF)](https://www.catan.com/sites/default/files/2021-06/catan-seafarers_2021_rule_book_201201.pdf).

The accepted IDs are `base`, `new-shores`, `four-islands`,
`through-the-desert`, `fog-islands`, and `oceania`. The optional seed controls
the shuffle of harbor token types. On discovery maps it also controls the two
face-down stacks; it never changes printed face-up terrain or numbers. A `Port`
has two coastal vertex IDs, a ratio, and either a resource or `None` for a
generic 3:1 harbor.

**Random boards.** `SeafarersGame(..., board_seed=n)` builds a seeded random
layout on `base` and, at 3-4 players, on `new-shores` and `four-islands`
(`randomize_seafarers_board`, salt `seafarers-island-groups-v1`). Sea, island
shapes, hex IDs, harbors and the pirate stay printed; land terrain and numbers
shuffle within groups: New Shores keeps its main island and its outer islands
as separate pools (gold stays outside, the desert stays on the main island),
Four Islands shuffles all land as one pool. Each group keeps its own number
tokens, 6 and 8 never touch, and the robber starts by the scenario rule (the
desert, else the 12). Web rooms on these maps (base at every player count,
with or without C&K) start every game this way, with the room seed as the
board seed, which supersedes the random desert option. Base uses
`randomize_base_board` (salt `terrain-and-numbers-v1`), one pool over all land.

## Layout provenance

| Scenario | 3-player loose tiles | 4-player loose tiles | Harbors | Target | Layout status |
| --- | ---: | ---: | ---: | ---: | --- |
| CATAN | 19 land | 19 land | 9 | 10 | Standard fixed island; ships and pirate disabled |
| Heading for New Shores | 35 | 42 | 8 / 9 | 14 | 2021 diagrams, pages 9–10 |
| The Four Islands | 35 | 35 | 9 | 13 | 2021 diagrams, pages 12–13 |
| The Fog Islands | 42 | 42 | 8 / 9 | 12 | Face-up terrain, fog contours, numbers, and harbor coasts from pages 15–16 |
| Through the Desert | 35 | 42 | 8 / 9 | 14 | Terrain, numbers, contours, and harbor coasts from pages 18–19 |
| Oceania | 70 including perimeter sea | 70 including perimeter sea | 8 / 9 | 12 | Face-up tiles, numbers, and fog contours transcribed from user-provided 3/4-player CATAN Universe screenshots |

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

The rules text for 3-player New Shores says the “pirate” starts on the hills 12,
but the setup diagram shows the robber there and the pirate at sea. This module
follows the diagram; the sentence is an evident robber/pirate wording error.
