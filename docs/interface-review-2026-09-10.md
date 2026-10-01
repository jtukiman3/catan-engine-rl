# Interface review — 10 September 2026

Reviewer: Claude Opus via the read-only Claude review runner. Implementer: GPT-5.6 Sol. Independent browser verification: Codex.

Six focused review rounds cover the Seafarers interface and its expansion controls. The existing user room on port 8766 is preserved. Browser checks create separate rooms; an isolated server on 8879 exercises current Python code.

| Round | Scope | Confirmed findings |
| --- | --- | --- |
| 1 | Requests and recovery | Delayed polls could overwrite newer state; expired sessions left a stale table; a transient reload failure stranded the saved seat on the join form. |
| 2 | Test mode | Single-step could schedule more bot actions; a fresh test turn retained Merchant Fleet's temporary trade benefit. |
| 3 | Action dialogs | Mixed board/targetless choices hid Deserter's decline; player names were interpreted as HTML; resource counts could exceed holdings or contain fractions/negative values. |
| 4 | Board interaction | Dragging did not convert screen pixels to board coordinates correctly; zoom anchored at the corner. Browser checking additionally found inactive building hit areas blocking adjacent road clicks. |
| 5 | Expansion compatibility | Hardcoded map choices exceeded the running server's capabilities; pure Seafarers displayed irrelevant C&K state instead of development-card counts. Live checking additionally confirmed the legacy server silently ignores requested C&K expansion. |
| 6 | Final regression review | Room loss left stale dialogs and selection state; an unbounded request could wedge coalesced polling indefinitely. |

## Verification

- `python -m pytest`: **248 passed** after all six rounds (Sol verification; independently rerun by Codex).
- `python scripts/check_seafarers_ui.py --url http://127.0.0.1:8879`: real SVG setup clicks, normal turns, reload, checkpoint restore, resume, desktop/tablet/phone widths, temporary outage recovery and expired-room recovery. Also validates real discard ownership limits after a forced seven, screen-coordinate panning and center-preserving zoom. Passed against both servers after all six rounds. The current server also passed a combined-expansion create/reload check, confirming C&K information remains visible where applicable.
- `python scripts/check_seafarers_ui.py --url http://127.0.0.1:8766`: same acceptance checks against the older server, in a separate room. Passed with no JavaScript errors; unsupported expansion modes are not offered.
- `tests/js/seafarers_web_session.test.js`: exercises shipped JavaScript functions for response ordering, recovery, choices, input validation, pan/zoom, server capabilities, hung-request deadlines and session teardown. Passed.

## Running-server considerations

The older server reads frontend files from disk but retains its Python implementation in memory. Frontend compatibility paths let existing rooms use fixes without losing their state, including pausing before Step and resuming after disabling test mode. Requests have an eight-second deadline; timed-out moves are not automatically replayed. Server-only corrections require a new server process; the user's live process is not restarted. Checkpoints are in-memory room data, not durable saves.

All confirmed findings above are fixed. The browser script and regression tests are retained in the repository for repeatable checks.
