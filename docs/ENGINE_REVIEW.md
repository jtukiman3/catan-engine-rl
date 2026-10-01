# Combined engine review — 2026-09-08

The review covers the existing Python rules kernel, its public actions/state,
and all original tests. It compares relevant behavior with official rules and
adds focused conformance tests. It is not certification of a complete combined
Seafarers + Cities & Knights game.

The initial suite passed **25 tests**. That did not establish correctness: one
existing test explicitly expected an opponent's ship to close the current
player's shipping endpoint, while several rules had no regression coverage.

## Findings in the original implementation

| Finding | Consequence | Relevant code |
| --- | --- | --- |
| Route connection ignores opponents' knights | Building can continue through an intersection that should block it | `Engine._route_connects` |
| Knight traversal stops at friendly knights | Legal moves through the player's own pieces disappear | `Engine._knight_destinations` |
| Ship endpoints count all owners' ships | An unrelated opponent ship prevents a legal relocation | `Engine._is_open_ship_end` |
| Knight protection checks only adjacent routes | A knight touching another road can fail to close the end of a shipping route | `Engine._ship_moves` |
| No knight supply checks | Players can recruit or promote beyond two pieces of a strength | `Engine.legal_actions` |
| No building or route placement caps | Available resources permit more pieces than a standard player supply | `Engine.legal_actions` |
| Pirate hex removes existing ships from knight traversal | Legal knight travel along an existing shipping route is rejected | `Engine._knight_destinations` |
| No first-attack history | Knights can chase the robber/pirate before the first barbarian attack | `GameState`, `Engine._chase_actions` |
| Dice validation only rejects a missing event | Invalid enum values and integer-like floats/bools can be accepted | `Engine.step` |
| Knight destinations are emitted from a set | Identical states produce different action ordering across Python processes | `Engine.legal_actions` |
| Ship movement only recognizes ordinary endpoints | Both official circular-route exceptions are rejected | `Engine._ship_moves` |

Sol implemented fixes for the findings above, with regressions. The circular
route logic checks for a closed path between distinct own buildings/knights
before considering either an ordinary open end or an allowed loop. Opponents'
interrupting pieces do not turn the neighboring ships into open ends.

The review also corrected the old opponent-ship test instead of preserving its
incorrect expected result. No external engine code was imported.

Final validation: **67 tests passed** (25 initially). A separate subprocess
check verified stable knight-action ordering with four different
`PYTHONHASHSEED` values. The original implementation produced three different
orders for those same inputs.

The [official C&K FAQ](https://www.catan.com/faq/cities-knights) confirms enemy
knights block road extension. The [C&K rulebook](https://www.catan.com/sites/default/files/2021-06/catan_c_k_2020_rule_book_200708.pdf)
describes passage through friendly pieces, limited knight pieces, and robber
protection before the first attack. The
[2025 combined rules](https://www.catan.com/sites/default/files/2025-03/CN3087%20CATAN%E2%80%93Cities%26Knights_%20Rulebook.pdf)
also defer the pirate's entry until the first attack.

The [Seafarers rules](https://www.catan.com/sites/default/files/2025-03/CN3083%20CATAN%E2%80%93Seafarers%20Rulebook%202025%20secured%20reduced.pdf)
define shipping endpoints relative to the player's own ships/buildings;
the [combined-expansion guidance](https://www.catan.com/cities-knights)
explains the additional knight restriction. The
[Seafarers FAQ](https://www.catan.com/faq/seafarers) additionally describes
special circular-route cases, which require more than a simple endpoint count.
Allowing knight travel past the pirate is an inference from these combined
rules: the stated pirate prohibitions apply to ship placement and relocation,
while knights may travel on the existing route.

## Independently checked behavior

The added `tests/test_review_invariants.py` covers the 15 combinations of five
resource terrains and three building kinds, including robber blocking and input
immutability. A further test checks a failed barbarian defense that pillages
both a forest city and a gold city before resolving production. It verifies the
reduced resource yield, deferred gold choice, next turn, and exact replay.

Existing tests also exercise mixed road/ship movement, construction transitions,
pirate ship-building restrictions, activation/promotion timing, defender points,
tied defender rewards, player-selected city losses, and gold-resource choices.

## Full-game blockers

The current code explicitly rejects a roll totaling seven. There is no setup
sequence, trading, discard/theft flow, finite resource/commodity bank,
progress-card resolution, earnable city improvements, walls/merchant/metropolis
acquisition, knight displacement, longest-route calculation, total scoring, or
victory detection. `pending_progress_draws` records a reward without resolving
a card draw; a supplied metropolis participates in production and defense but
cannot be earned through play.

Circular-route tests cover the official empty-circle and single-building return
cases, a circle reached by a tail, and closure with two own buildings including
a foreign interruption. They are not exhaustive conformance checks for every
scenario or arbitrary supplied graph. Knight-only loop variants are not given
the FAQ's settlement/city return exception.

The board remains a generic graph without an official scenario catalog or display
coordinates. Tests use small constructed states, including two-player fixtures;
they do not establish a supported two-player variant or complete 3–4-player
match conformance. Arbitrary imported state validation and hidden player views
are also outside the current API.

Piece limits currently count logical buildings on the board. Pillaging can
produce a sixth settlement so the mandatory loss still resolves; the model
does not track a physical city piece laid on its side or a separate rebuilding
restriction for that piece. That inventory edge case needs an explicit chosen
rule before claiming full physical-piece conformance.

For interface architecture and reusable-project research, see
[the testing interface proposal](TEST_INTERFACE_PLAN.md).
