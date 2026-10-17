# Seafarers Builder: marginal route policy

Status: **completed 17 October 2026**, three official runs (clean `src/`,
committed specs) on branch `seafarers-bot`. Promoted 2026-10-17: Seafarers-only
rooms now load the Builder with `route_policy='marginal'`; C&K modes stay greedy.

Specs: `experiments/specs/seafarers-routes-ns4p.json`,
`seafarers-routes-ns4p-parts.json`, `seafarers-routes-fi4p.json`. Run
directories `work/experiments/<spec name>/` in the `seafarers-bot` worktree are
not committed.

## Why

In a 2026-10-16 human game on New Shores (4 players, room `26Y3C5`), the humans
won 14-9-4-4. Neither bot (room Builder, MCTS) built a ship or settled an
island. Bot-only probes showed the cause. In 8 Builder-only New Shores games,
the bot built 255 of 279 ships and 250 of 311 roads while it already had an
open, connected settlement site. That came to about 18 paid routes against 3
settlements per seat. `_Context.route_value` scores a route by the best site it
reaches, ignoring sites already reachable, so a paid route always scores
positive. The bot then spends the lumber and wool a settlement needs. Its bank
trades also kept feeding ROAD/SHIP targets.

## Change

`ExpansionBuilder(route_policy=...)`:

- `greedy` (the default) behaves as before.
- `marginal_score` applies only while a connected open site exists and a
  settlement piece is left. A paid route then scores
  `w_route * max(0, route_value - reach) - 1`, where `reach` is the best
  connected site's value. Free routes and setup routes are unchanged.
- `marginal_trade` applies under the same condition. It drops ROAD/SHIP from
  the bank-trade targets.
- `marginal` applies both.

The factories `seafarers_{greedy,marginal_score,marginal_trade,marginal}` load
the room weights `models/builder-seafarers.json`.

## Setup

New Shores and Four Islands, 4 players, shipped layout (the report flags a
single fixed layout), with one game seed per "board". Ports still shuffle per
seed. All seat rotations, domestic trade on, standard target. No game was
truncated or errored, and every box score verified (0 unattributed cards).

- **ns4p:** `[marginal, marginal, greedy, greedy]`, 200 seeds, 800 games.
- **ns4p-parts:** `[marginal, marginal_score, marginal_trade, greedy]`, 100
  seeds, 400 games.
- **fi4p:** `[marginal, marginal, greedy, greedy]` on Four Islands, 100 seeds,
  400 games.

## Results

Win-rate excess over the 25% fair share, with seed-clustered bootstrap 95%
intervals:

| run | greedy | marginal | marginal_score | marginal_trade |
|---|---|---|---|---|
| ns4p | 19.7% (-5.3 [-6.8, -3.9]) | **30.3%** (+5.3 [+3.9, +6.8]) | | |
| ns4p-parts | 18.0% (-7.0 [-10.0, -3.8]) | **30.2%** (+5.2 [+1.8, +8.8]) | 26.0% (+1.0 [-2.0, +4.0]) | 25.8% (+0.8 [-2.5, +4.0]) |
| fi4p | 13.9% (-11.1 [-13.1, -9.1]) | **36.1%** (+11.1 [+9.1, +13.1]) | | |

Head to head, marginal beats greedy by 10.6 pp [7.8, 13.5] on New Shores and
by 22.2 pp [18.2, 26.2] on Four Islands. Each part alone beats greedy by about
8 pp. The two parts add up: combined beats either part alone by about 4 pp,
but those intervals cross 0.

Mechanism, as means per seat-game (scratch script over `games.jsonl.gz`):

| run, policy | paid routes | settlements built | routes per settlement | new islands | median first-island turn | VP at round 19 | discarded | dev cards |
|---|---|---|---|---|---|---|---|---|
| ns4p greedy | 16.6 | 2.72 | 6.1 | 0.48 | 96 | 5.5 | 8.4 | 4.1 |
| ns4p marginal | 14.8 | 3.60 | 4.1 | 0.75 | 62 | 7.0 | 12.4 | 4.9 |
| fi4p greedy | 13.0 | 1.79 | 7.3 | 0.40 | 77 | 5.7 | 5.6 | 4.4 |
| fi4p marginal | 8.4 | 3.18 | 2.7 | 0.56 | 71 | 6.7 | 9.8 | 5.3 |

"VP at round 19" is the length of the human game.

## Reading

- The diagnosis holds. Fewer wasted routes lead to more settlements, earlier
  islands and faster VP, and the win rate rises on both layouts.
- The cost is that saved cards are now lost on 7s: discards rise by about 4
  cards a game. Some of the saving also goes to development cards (+0.8 a
  game).
- The bot is still far below human pace: 7 VP at round 19, where the humans
  had 14 and 9.

Ranked follow-ups (from the Codex design review):

1. Setup that values sea access, and planning road → coastal settlement →
   ships.
2. Reserve cards for a settlement (no development buys or 7-exposed hoards
   when it is nearly complete).
3. A frontier-difference route value instead of `max(0, rv - reach)`.
4. Ship moves aimed at a destination (`move_ship` scores -1 today).
5. Apply the same idea to MCTS, which has its own route terms.
