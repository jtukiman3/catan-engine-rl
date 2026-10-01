# Seated table layout — 11 September 2026

The playable table places opponents above the board and the viewed player's
private score, hand, turn information, and available actions below it. Opponents
follow turn order from the viewed seat. Host test-mode seat switching updates
both groups and the private hand together; opponents show only public scores and
card counts.

Resources and commodities are compact illustrated cards with numeric counts.
Development and progress cards are beside them, with newly bought development
cards marked for next turn and victory cards marked as already counted. The
hand total includes resource, commodity, development, and progress cards held by
that seat. Crowded hands scroll; card scrolling does not affect the map camera.

The sidebar contains roll statistics, a separately scrollable game log, room
activity, and host controls. At 1100 pixels and below it opens through **Log &
stats**. **Back to table** or Escape closes it and returns focus to the opener.
Hidden sidebar controls are excluded from keyboard navigation. The action row
reserves space while waiting so an empty action list does not resize the map.

The existing SVG and WebGL compositor cameras remain in use. Both use a small
shared fit margin so port artwork beyond the outer hexes remains visible when
screen width limits the scale. No animated card effects or new dependencies were
added.

Validation:

- 258 automated tests passed, including camera math, gesture handling, session
  recovery, bundled JavaScript consistency, and syntax.
- Existing 2D and 3D browser suites passed: actual placements, ship movement,
  repeated grips, anchored zoom, reload/checkpoints, trade offers, roll stats,
  and all six maps.
- `scripts/check_seafarers_table.py` checks both renderers and base/combined
  hands at 1600, 1280, 1100, 800, 390, and 320 pixels. It checks seat privacy,
  card timing and totals, hand placement, waiting-layout stability, unclipped
  port labels, header/control clearance, reload, and sidebar keyboard handling.
- Desktop and phone screenshots were visually inspected, including a full
  four-player game and Cities & Knights cards.

Local headless Chromium benchmark, 2560×1440, zoom 1.6, 100 measured frames after
warm-up; WebGL used ANGLE SwiftShader software rendering:

| Movement | Median | p95 | Frames over 25 ms |
| --- | ---: | ---: | ---: |
| Previous layout, 2D pan | 16.7 ms | 16.7 ms | 0 |
| New layout, 2D pan | 16.7 ms | 16.8 ms | 0 |
| New layout, 3D pan | 16.7 ms | 16.7 ms | 0 |
| New layout, 3D rotation | 16.7 ms | 16.8 ms | 0 |

3D panning performed no additional draw calls or geometry uploads. These local
measurements do not guarantee the same frame rate on every device. Reproduce
with `scripts/profile_seafarers_views.py`; its optional `--baseline` argument
accepts a directory of saved earlier frontend assets.

All changes use existing frontend asset routes and are available after refresh.
The live Python process and existing user rooms were left running.
