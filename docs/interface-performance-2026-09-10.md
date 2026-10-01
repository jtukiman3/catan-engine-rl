# Interface performance — 10 September 2026

The main reproduced bottleneck was rebuilding the SVG board on every pointer move. Each move regenerated terrain models, projected polygon faces, replaced the board DOM, and reattached click handlers. Zoom also rendered the player panels, log and board again.

Pan, zoom and Fit now update only the SVG viewBox. Repeated terrain tiles reference shared SVG definitions; terrain geometry is generated once per terrain type per page. Legal targets, pieces, tokens and terrain changes still update when game state changes.

## Local benchmark

Headless Chromium, 1920×1080, separate four-player Heading for New Shores room, seed 42. Thirty synchronous redraw/drag samples and ten room requests. These measure JavaScript/DOM work, not end-to-end GPU frame rate.

| Measurement | Before | After |
| --- | ---: | ---: |
| SVG DOM elements | 5,404 | 1,736 |
| Full redraw median | 25.6 ms | 5.3 ms |
| Full redraw p95 | 29.3 ms | 6.2 ms |
| Drag handler median | 25.8 ms | below timer resolution |
| Artwork model builds across 30 drag events | 1,380 | 0 |
| SVG child-list mutations across 30 drag events | 30 | 0 |
| Room GET median | 6.7 ms | 6.1 ms |

The captured board region was pixel-identical before and after. No artwork quality reduction was needed. The active server was not restarted and the user's room was not changed.

## Verification

- `python -m pytest`: 248 tests passed.
- Browser acceptance: actual setup hit targets, discard validation, checkpoint/reload, pan/zoom at desktop/tablet/phone widths, reconnect and combined expansion display.
- The viewport regression check verifies dragging does not invoke a full board redraw.
- Repeat measurement: `python scripts/profile_seafarers_ui.py --url http://127.0.0.1:8766` (creates its own test room).
