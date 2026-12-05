# UI declutter rollout (branch `ui-declutter`, off `trade-counters`)

Goal: the table stays readable in the worst case (C&K, 4 players, 50-card hand,
23 progress cards, barbarians close) without losing information. Art stays as is.
Rule of thumb: passive info goes onto the map or into a details popover; only
things you can act on now get a box or button.

Worst-case checks every round (UI lab, `/#lab`): "Hand with every card (pick any)",
Inventor, a 7/robber state, a trade state, plus a Seafarers-only and base position;
2D and HD-2D; ~1290px desktop and phone width.

| Round | Change | Done when |
|---|---|---|
| 1 | Inventor: glow swappable numbers, dim 2/6/8/12, slim bottom panel; outline all hex choices above the art | swappable tiles obvious at a glance; panel covers no candidate tile |
| 2 | Action tray: fewer stable slots (Roll/End · Build ▾ · Knights ▾ · Cards · Improve · Trade); costs move into the Build menu | packed C&K tray ≤ 6 buttons, positions never jump, every action still reachable in ≤ 2 taps |
| 3 | Player cards: name, VP, cards + one contextual alert; the rest in the click/tap details | four seats scan in one row; nothing lost from the details popover |
| 4 | Hand dock: "Materials · 27" / "Progress · 23" (no combined 50); progress collapsed to count + playable shortcuts; one compact improvements indicator | dock height doesn't grow from 4 to 23 progress cards |
| 5 | Top line: bank shows only resources (+ low/empty warnings), commodities/decks behind one chip; Longest Road moves onto the map/player card | single short top line; road race visible on the board |
| 6 | Board overlays: one status rail (barbarians · instruction · last roll), dice result fades to a small badge; choice panels replace the status instead of stacking | at most one status layer over the board in normal play |
| 7 | Chrome + sweep: slimmer header, unboxed passive numbers, HD-2D/phone/base/Seafarers regression pass, Codex review of the whole branch, republish lab artifact | all worst-case checks clean, tests green |

Each round: build → screenshot worst case → Codex review of the round's commit → fix → commit.
Constraint kept from earlier playtest feedback: tray buttons keep stable positions (no jumping).
