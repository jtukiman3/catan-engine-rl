# Expansion Builder: robber and pirate placement

Status: **completed 17 October 2026**, five official runs (clean `src/`,
committed specs) on branch `robber-pirate`. **Not promoted.** Rooms keep
`token_policy='legacy'`. The new policies are available as options.

Specs: `experiments/specs/robber-bishop-{ns4p,fi4p,ck4p}.json` and
`robber-pirate-{ns4p,fi4p}.json`. The run directories under
`work/experiments/<spec name>/` in the `robber-pirate` worktree are not
committed.

## Why

The `move_token` score in `ExpansionBuilder` sums the whole-vertex pips of the
buildings on a hex's corners: +1 for a rival's building, −2 for the bot's own.
It ignores the number on the hex being blocked and does not count cities as
two cards. It scores the pirate the same way, but the pirate blocks no
production. It only blocks building and moving ships on that sea hex's edges,
and steals from the owners of ships on those edges. The Bishop card already
uses the proper robber formula.

A replay audit of the `seafarers-routes-*` runs (100 games per map) found two
things. The pirate was chosen in only 6 of about 5,900 token moves. The
robber's spot got 81–85% of the best block value available, measured with the
Bishop formula.

## Change

`ExpansionBuilder(token_policy=...)`:

- `legacy` (the default): unchanged.
- `bishop`: the robber hex is scored with `expansion_cards.robber_hex_score`,
  the function the Bishop now calls, and the Bishop's numbers are pinned
  unchanged. The robber-or-pirate decision and the pirate hex stay legacy,
  because the legacy pirate score is on a scale about 10× larger.
- `pirate`: `bishop`, plus a pirate score of
  `PIRATE_WEIGHT * (Σ rival delay − 2 × own delay) + 0.3 per rival ship owner
  on the hex with cards`. Delay is the number of extra ship edges, capped at 3,
  that the pirate adds to a seat's shortest ship lane. A lane runs to an open
  site, preferring an island where that seat has no building. The baseline is
  the board with no pirate. `PIRATE_WEIGHT = 1.0`.

Factories: `seafarers_marginal_bishop`, `seafarers_marginal_pirate`,
`ck_bishop`.

## Results

All runs are 2v2 with every seat rotation, on random boards. The confidence
intervals come from a bootstrap that resamples whole boards.

| run | games | comparison | win-rate difference | 95% |
|---|---|---|---|---|
| robber-bishop-ns4p | 400 | bishop − legacy (New Shores) | −0.5pp | [−4.2, +3.5] |
| robber-bishop-fi4p | 400 | bishop − legacy (Four Islands) | 0.0pp | [−3.5, +3.5] |
| robber-bishop-ck4p | 800 | ck_bishop − scored_cards (C&K) | −0.9pp | [−3.9, +2.1] |
| robber-pirate-ns4p | 400 | pirate − bishop (New Shores) | −3.5pp | [−7.5, +0.5] |
| robber-pirate-fi4p | 400 | pirate − bishop (Four Islands) | **−12.2pp** | [−16.5, −8.0] |

The robber fix makes no measurable difference. The lane-blocking pirate
costs games, clearly so on Four Islands.

## Mechanism (replay audit of the two pirate runs, 100 games each)

- **Robber precision:** with `bishop` scoring, the robber gets 99.7–99.8% of
  the best available block value, up from 81–85%. Win rate does not move, so
  where exactly the robber lands matters little between these bots.
- **What the pirate gives up:** the pirate was used on 1,079 of 5,808 token
  moves. Only 33% of those moves stole a card, against about 99% for the
  robber. Each pirate move also gave up a robber spot worth about 11
  pip×cards, roughly a 6 and an 8 blocked on two settlements.
- **Why the trade loses:** in exchange, the pirate adds at least one ship edge
  to someone's lane. That delay is temporary and can be routed around. The
  bots also expand by sea slowly (see `seafarers-routes-2026-10-17.md`), so
  there is little island race to block. At weight 1.0 that trade loses.

## Open

- A lower `PIRATE_WEIGHT`, or requiring the pirate to beat the forgone steal
  and block, might reach break-even. The data gives no reason to expect a gain
  against bots that rarely sail. The case for it is stronger against humans,
  who do expand by ship.
- `bishop` is null in win rate, but it puts the robber on high numbers, which
  human players would see as more sensible. Promoting it would be a
  credibility choice, not a measured strength gain.

## Follow-up: `pirate2` (branch `pirate-b2`, 17 October 2026)

Two official runs, `robber-pirate2-{ns4p,fi4p}`: `seafarers_marginal_pirate2` ×2
against `seafarers_marginal_bishop` ×2. They use the same boards and seeds as
the runs above, so games pair by task. **Not promoted.**

### What changed

`token_policy='pirate2'` scores every robber or pirate move by the change in
the whole board, not by the destination hex alone:

- **Robber to h:** `block(h) − block(robber now) + steal`. Moving the robber
  gives up its current block, and moving it off our own hex is a gain.
- **Pirate to p:** `lane(p) − lane(pirate now) + steal`. The robber stays
  where it is.
- **Steals** are worth `STEAL_VALUE = 1.0` card, and only count if the victim
  has cards and the friendly-robber rule allows the steal.
- **Rival lane delay is weighted by threat:**
  - ×(1 + the rival's VP lead over the mean rival / 2);
  - +1 when the lane leads to a new-island VP bonus;
  - +1 when the cut extends a rival who is in the Longest Route race.

### Results

`compare-spread` is paired against the `robber-bishop-*` runs.

| | New Shores | Four Islands |
|---|---|---|
| win rate, pirate2 − bishop | −0.8pp [−5.0, +3.5] | **−5.0pp** [−9.0, −1.0] |
| (first `pirate`, for reference) | −3.5pp | −12.2pp |
| game length | **+6.7 turns** [+3.8, +9.7] | +2.9 [+0.1, +5.7] |
| finishes within 1 VP | **12.8% vs 7.5%** [+1.0, +9.5pp] | 16.0% vs 15.5% |
| VP spread after round 15 (sd) | **−0.14** [−0.24, −0.05] | −0.04 [−0.15, +0.07] |
| final VP spread (sd) | −0.09 [−0.19, +0.01] | −0.01 |
| round-15 leader wins | 55.7% vs 59.2% | 55.8% vs 48.1% (+7.7pp [+0.7, +14.5]) |

### What the box scores show

Per seat, pirate2 games against the bishop-vs-legacy baseline:

- **Targets slowed (the intended effect):**
  - first island 7 turns later on New Shores and 4 later on Four Islands;
  - more targets never settle an island (0.61 vs 0.55 New Shores, 0.62 vs 0.55
    Four Islands);
  - new islands drop from 0.51 to 0.42 (New Shores) and from 0.49 to 0.39 (Four
    Islands).
  - VP at round 20 doesn't change: 6.97 vs 7.13, and 6.81 vs 6.70.
- **The cost to the pirate2 seat itself:**
  - robber steals 4.65 vs about 6.75 (New Shores) and 4.1 vs about 6.9 (Four
    Islands), offset by only about 1.15 pirate steals, so net −1.0 and −1.7
    cards a game;
  - its own blocked rolls still go up: 6.98 vs about 6.0, and 6.12 vs about
    5.5. The robber is moved less overall, so whatever opponents put on the
    pirate2 seat stays there longer.
  - The pirate stays on the board, and it slows the pirate2 seat's own island
    expansion as well (Four Islands 0.42 new islands vs 0.49).

### Reading

pirate2 does what it was built to do: rivals reach islands later and settle
fewer of them, and New Shores games are closer and longer. Against these bots,
though, it costs about one to two stolen cards a game, plus extra robber time
on itself. That cost decides the result on Four Islands. The rooms keep
`legacy`.

**Open:** a lower `PIRATE_WEIGHT` (0.25–0.5) might keep some of the closer
games without the loss in win rate.
