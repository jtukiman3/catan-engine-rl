# Grab-and-drag performance — 10 September 2026

The earlier optimization removed JavaScript rebuilds during dragging, but changing the SVG viewBox still repainted the detailed board and its shadow filters. This change addresses displayed movement: a clipped, stationary input frame contains an HTML compositor layer with the SVG board inside. Dragging moves the painted layer with a CSS transform while SVG geometry and click handlers remain intact.

Pointer events are coalesced into one camera update per animation frame. Release flushes the final position, and cancellation/session teardown clears pending updates. Pointer capture is attached to the fixed frame, so the map can be grabbed again over blank margins after panning. Native text/image dragging is disabled within the board: browser acceptance reproduced a second-grab pointer cancellation without this protection. Resize handling recalculates the camera scale, and wheel anchoring uses the latest logical camera even when several inputs arrive before a paint.

## Frame trace

`python scripts/profile_seafarers_frames.py` compares the old viewBox camera and the implemented compositor camera on the same seeded four-player board. Both use frame-coalesced updates, isolating the renderer change. Local headless Chromium, 2560×1440, 100 movement updates / 99 frame intervals:

| Metric | SVG camera | Composited camera |
| --- | ---: | ---: |
| Median interval | 33.3 ms | 16.7 ms |
| p95 interval | 33.4 ms | 16.8 ms |
| Intervals over 25 ms | 74 | 0 |
| Paint events in movement trace | 198 | 0 |
| Main-thread Paint duration | 475.2 ms | 0 ms |

These are local browser measurements, not a guarantee of frame rate on every display. Initial board painting and game-state updates still cost time; the improvement removes repeated painting while moving an unchanged board.

## Appearance and correctness

Same art and shadows. Settled screenshots at zoom 1, 1.6 and 2.5 differed from the old renderer by less than 0.022 mean channel levels out of 255 (small rasterization differences).

Browser acceptance covers transformed settlement/road hit targets, desktop/tablet/phone dimensions, repeated grabbing after zoom, preserved board nodes, checkpoint restoration and connection recovery. Unit checks cover frame coalescing, fixed SVG coordinates, capture cleanup, centered zoom and bursts of wheel input. The live server and user room were not restarted or modified.

Final validation: 250 tests passed; browser acceptance passed repeated grips at 1440, 800 and 390-pixel widths, including after zooming and over blank margins.
