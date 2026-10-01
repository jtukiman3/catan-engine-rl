# Trade visibility, dice statistics, and game history

The recipient previously received Accept/Decline buttons without seeing the pending trade. The board now displays the offer above those buttons, names both players, and uses the current seat's give/receive perspective. Accept opens the existing revision-guarded confirmation. The offer clears when resolved and returns after reload while still pending.

The left panel now has an eleven-bin roll histogram, with a counts/percentages table and the expected distribution of two fair dice. Updated game instances keep cumulative counts for every resolved roll, including controlled dice and Alchemist. End-turn does not clear these counts; checkpoint restoration rewinds them with the game. Invalid rolls do not change counts. Statistics remain independent of the truncated public log.

The right panel now separates gameplay from collapsible room/test activity, displays newest actions first, and offers filters for bots, dice, trades, building, and cards. Updated server events record the same public descriptions for human and bot actions, grouped by turn. Entries include dice totals and event dice, production card counts, build locations, bank trade ratios, player trade terms, played card names, and public outcomes. Restoring/applying test positions leaves an explicit checkpoint marker in the activity history. Chosen test dice are labelled. Discard contents, newly drawn cards, and stolen card identities are excluded.

## Live compatibility

Frontend files are served from disk and are available on browser refresh. The running server on port 8766 was left intact because its rooms/checkpoints are in memory. On that older process:

- Current offers, histogram, table, filters, and separate room activity work immediately.
- Statistics are explicitly labelled **recent** and reconstructed from the available 100-entry game-log window. They do not claim to include unavailable earlier rolls.
- Existing engine history retains its own chronology and shows player names and bot badges. Generic older room events cannot be reconstructed into detailed actions.

Full-match roll tracking and structured action history require loading the updated Python server, normally at the next restart. A restart clears existing rooms. The isolated verification server used port 8879 and was stopped after verification; no existing user room was joined or modified.

## Verification

- Full pytest suite: 257 tests passed, including JS regressions.
- Added engine coverage for log truncation, random/controlled/Alchemist dice, invalid-roll atomicity, public copies, and checkpoint rewind.
- Added public logging checks for actual bot actions, chronology, trade terms after resolution, and exclusion of private card details.
- Browser acceptance passed against both port 8766 and the isolated updated server: actual sender/recipient trade forms, confirmation, accept/decline inventories, reload, desktop/phone layout, histogram/table, checkpoint rewind, and log filtering where supported.
- Existing browser coverage also passed: SVG setup hit targets, bot controls, discards, map capability gating, repeated pan/zoom at three widths, reconnect, and expired-room cleanup. No JavaScript errors.
- Two further 500-action bot simulations (Seafarers and combined mode) exercised structured descriptions across builds, cards/choices, moves, rolls, trades, and turn endings without errors.
- Visual samples: `/tmp/catan-trade-offer.png` and `/tmp/catan-roll-distribution.png`.
