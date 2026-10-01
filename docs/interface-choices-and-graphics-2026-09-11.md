# Card choices, 3D quality, and gold testing — 11 September 2026

Discard and gold-choice dialogs now show illustrated material cards with
increment/decrement buttons, editable counts, availability, a selection total,
and a summary before submission. Discarding previews how many of each material
will remain. Confirmation stays disabled until the exact required total is
valid. Empty stacks cannot be selected; base-game discard shows five resources,
and C&K also shows commodities. Gold offers only the five resource types.
Development and progress cards are excluded from resource discards.

The dialogs work on narrow screens and support Tab, Shift-Tab, and Escape.
Another player's discard does not reset an unchanged private selection. A
changed hand, seat, phase, required count, or gold-bank availability invalidates
the pending selection rather than submitting it against a different position.

## Graphics quality

The reported blur occurred only during movement. The previous renderer reduced
the resolution of a large canvas covering the offscreen board while rotating.
Now rotation renders only the visible viewport, with pan included in the camera
projection. The pixel budget therefore covers the visible image. Releasing or
cancelling the gesture restores the full board image used for cached panning;
window focus loss and tab hiding end the temporary movement state too.

The sidebar's **Graphics quality** options are local browser preferences:

| Mode | Pixel cap during rotation | Settled pixel cap | Maximum device pixel ratio |
| --- | ---: | ---: | ---: |
| Balanced | 450,000 | 4,000,000 | 1.5 |
| Sharper while moving | 6,000,000 | 6,000,000 | 1.5 |
| Low power | 250,000 | 1,500,000 | 1.0 |

Actual dimensions also respect the browser/device limits. Balanced and Low power
trade some rotation detail for less raster work; Sharper uses the same budget
while moving and settled. Ordinary panning retains its resolution and does not
issue additional WebGL draws or upload geometry. There is no idle rendering
loop. The context requests the browser's low-power GPU preference, and switching
back to 2D shrinks the unused 3D drawing buffer to one pixel. These measures
reduce work and memory, but performance and battery impact still vary by device.

## Gold during a bot's roll

Use a separate three-player **Heading for New Shores** room for an isolated test:

1. Fill the other seats with bots, start, and **Enable test mode**.
2. **Edit position**, choose your seat in **View / play as**, and place a
   settlement or city on a corner of a visible gold hex. Keep the robber off it.
   The editor bypasses costs and route connectivity but enforces legal terrain
   and spacing. Note the gold hex's number.
3. While still editing, select **Navigator 2**. Click **Validate & play**, choose
   **Before roll**, and apply. This automatically saves the starting checkpoint
   and keeps bots paused.
4. With Navigator 2 still selected, use **Choose dice** to match the gold number:
   for example, 2 + 3 for a 5. In C&K, choose an event die as well; Trade avoids
   advancing the barbarian fleet in this focused test.
5. Switch **View / play as** back to your seat. You should have a **Choose gold
   resources** action even though Navigator 2 is the current player. A settlement
   receives one choice and a city receives two. Select resources and confirm.
6. If a bot also has a gold claim, **Step bot** can resolve that choice while you
   inspect the human prompt. Once every claim is resolved, the game returns to
   Navigator 2's action phase. Use **Resume bots** to continue normal play.
7. **Restore checkpoint** returns to the position before that bot's roll. Choose
   the same dice again to repeat the check.

This uses the real production and choice-resolution paths with controlled dice.
It does not depend on randomly rolling the required number.

## Validation

258 automated tests passed. The existing browser suites passed actual board
placements, 2D/3D dragging, ship movement, trade flows, statistics, checkpoints,
and all six maps. `scripts/check_seafarers_choices.py` exercises actual discard
submission, a concurrent bot discard, mobile layouts, and the gold recipe above
in both Seafarers and C&K, including repeated resources, bot claims, turn
resumption, and checkpoint replay. It also checks graphics preferences, unchanged
pan resolution/draw counts, viewport-sized rotation, detail recovery, focus loss,
and buffer release in 2D. The new flow was exercised against the running server
in fresh rooms; no existing user room was joined or modified.

Final local measurements used headless Chromium with ANGLE SwiftShader software
rendering at 2560×1440 and zoom 1.6, after warm-up, over 100 measured frames:

| Movement | Median frame interval | p95 | Intervals over 25 ms |
| --- | ---: | ---: | ---: |
| 2D panning | 16.7 ms | 16.7 ms | 0 |
| Balanced 3D panning | 16.7 ms | 16.7 ms | 0 |
| Balanced 3D rotation | 16.7 ms | 16.8 ms | 4 |
| Low power 3D rotation | 16.7 ms | 16.7 ms | 1 |

Panning issued zero additional WebGL draws or uploads in both 3D quality runs.
The quality limit was tuned against this software-rendering case: a larger
rotation budget missed more frames. Reproduce with
`python scripts/profile_seafarers_views.py --quality balanced` or
`--quality economy` against an isolated server. These are local measurements,
not a guarantee for all computers; the Sharper option intentionally permits
more graphics work.

JavaScript and styles are served through existing asset paths. Refresh to load
the changes; the live Python server does not need to restart.
