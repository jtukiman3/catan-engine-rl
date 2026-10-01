# Board views and dragging — 11 September 2026

Later rotation-quality and power changes are recorded in
[card choices and graphics](interface-choices-and-graphics-2026-09-11.md).

The playable table now has a persistent 2D / 3D toggle. The 3D board uses actual
polygon geometry with an orthographic camera: tiles have depth, buildings rise
above the surface, and the board can be rotated. Both views use shared artwork,
including more distinct city silhouettes, pointed ship hulls with colored sail
panels, player-colored building bases, and shallow-water and beach accents.

Drag to pan in either view. In 3D, use the Rotate button, Shift-drag, or right-drag
to orbit. Wheel zoom stays anchored at the cursor. Fit map resets pan, zoom, and
angle. The focused 3D canvas also accepts arrow keys to pan, Shift-arrow keys to
rotate, and +/- to zoom. View changes retain zoom, pan, and pending ship-source
selection; the preferred mode is saved locally in the browser.

## Rendering and interaction

The original 2D SVG compositor camera remains in place. The optional renderer in
`src/catan_engine/seafarers_web/board3d.js` uses WebGL without additional packages
or external assets. Terrain geometry is cached by public layout; pieces and
legal highlights are refreshed when game state or selection changes. Number,
port, knight, and metropolis labels share a texture atlas and remain upright.
Fog stays undisclosed, including shorelines beside unexplored tiles.

Ordinary 3D panning translates a cached canvas through the browser compositor.
The canvas includes the projected board beyond the viewport, allowing repeated
grabbing and panning at high zoom without exposing unpainted edges. No geometry
uploads or WebGL draw calls occur while panning an unchanged position. Camera
events are coalesced into animation frames; there is no idle render loop.

Rotation redraws cached geometry. During a rotation gesture, the backing canvas
uses a fixed extent and a 650,000-pixel budget to limit raster work and avoid
resizing it on each frame. Releasing the pointer restores settled resolution,
capped at six million pixels, device pixel ratio 1.5, and the device's maximum
renderbuffer dimensions. This temporarily reduces sharpness while rotating.

Both renderers share legal action targets. 3D picking projects them with the
same camera used to draw the board. A completed click can choose a target; a
drag, pointer cancellation, or intervening state revision cannot submit the
stale target. Context loss returns the same room to a playable 2D board.

## Local frame measurement

`scripts/profile_seafarers_views.py` compares an identical seeded four-player
position at 2560×1440, zoom 1.6, after 15 warm-up frames. Each row measures 100
animation-frame intervals in headless Chromium. WebGL used ANGLE's SwiftShader
software renderer on this machine.

| View and movement | Median interval | p95 interval | Intervals over 25 ms | p95 camera update |
| --- | ---: | ---: | ---: | ---: |
| Previous 2D, pan | 16.7 ms | 16.7 ms | 0 / 100 | 0.2 ms |
| Updated 2D, pan | 16.7 ms | 16.7 ms | 0 / 100 | 0.1 ms |
| 3D, pan | 16.7 ms | 16.7 ms | 0 / 100 | 0.1 ms |
| 3D, rotate | 16.7 ms | 16.7 ms | 1 / 100 | 0.2 ms |

The initial 3D implementation redrew every pan frame and measured about 50 ms
per frame under software rendering. The cached canvas and adaptive rotation
resolution removed that regression in this run. During final 3D panning, draw
count stayed at two and terrain/piece upload counts stayed at one each. These
are local measurements; initial rendering, state updates, zooming, and the
full-resolution frame after rotation still have a cost. Hardware, display
refresh rate, and browser load can change the result.

Reproduce current-view measurements with:

```bash
python scripts/profile_seafarers_views.py --url http://127.0.0.1:8879
```

The optional `--baseline DIRECTORY` compares against a saved earlier set of
`index.html`, `app.js`, `art.js`, `fixes.css`, and `refresh.css` assets.

## Validation and live compatibility

- 258 automated tests passed. The new test checks bundle consistency, JavaScript
  syntax, projection/inverse projection, anchored zoom, fog coastline privacy,
  and rotated legal-target picking.
- `scripts/check_seafarers_3d.py` passed against the existing server on port 8766.
  It creates its own rooms and exercises actual setup, coastal ship construction
  and movement, source selection across view changes, repeated exact-distance
  dragging, burst wheel zoom, rotation, saved mode after reload, checkpoint
  restore, and context-loss fallback. Widths: 1600, 800, and 390 pixels.
- Rendering smoke checks passed for all six advertised maps. Public C&K payload
  fixtures cover cities, walls, metropolises, all three knight levels, and the
  merchant. These fixtures verify rendering, not additional C&K rules behavior.
- The existing full 2D browser suite passed against the isolated current server
  on port 8879, including trade offers, roll statistics, organized bot logs,
  reconnect, expired rooms, and repeated pan/zoom interactions.
- Settled 2D, settled and rotated 3D, mobile, and C&K screenshots were inspected.

Shared art and renderer code are bundled into the established `/assets/app.js`
route by `scripts/bundle_seafarers_web.py`. This allows the existing Python
process to serve the new frontend on refresh. The live server was not restarted,
and no pre-existing user room was joined or changed. This visual pass does not
require backend changes.
