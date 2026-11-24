# Port value and sea access across modes

Status: **completed 17 October 2026**. All runs are official (clean `src/`,
committed specs). They are 4 players, all seat rotations, with 2 arm seats
against 2 seats of the current room bot. Code is on branches `port-value-base`,
`port-value-expansion`, `port-value-2` (merges both and adds arm A) and
`port-value-2b` (arm B, built on `port-value-2`). Nothing is merged to main,
and no default was changed.

Pre-registered rule for every run: an arm is "better" only if the 95%
board-bootstrap interval of its win-rate difference against the control
excludes 0 on the positive side. Runs are in `work/experiments/<spec name>/`.

## Question

Neither Builder valued ports directly. Base ports entered only through trade
rates inside `afford_*`. The expansion Builder used ports only in the
maritime-trade ratio penalty. The user asked:

- How much do ports matter, given the resources a seat produces?
- Hypothesis 1: ports matter little in C&K, because the Merchant, Merchant
  Fleet and Trading House substitute for them.
- Hypothesis 2: in Seafarers, valuing ports might also pull bots to the coast
  and onto ships, killing two birds with one stone.

## Port value

`port_gain = Σ_r income_r × (1/rate_r − 1/4)`, in income units. The arm weight
is chosen so that a port-converted card counts like a produced card. A 2:1 port
is worth nothing without matching income. The weight is optional and defaults
to 0, so existing bots are unchanged; tests compare full-game traces to confirm
this.

## Results

| Arm | Mode | Boards | Arm − control (95%) |
|---|---|---|---|
| Rung 1: port term on settlement sites only | Base | 200 random | +0.5 [−1.2, +2.4] |
| | C&K | 200 random | −0.6 [−2.6, +1.2] |
| | New Shores (old greedy-route bot) | 1 layout | +0.8 [−1.1, +2.6] |
| A: port term also on route targets | **Base** | 200 random | **+7.0 [+4.1, +10.0]** |
| | C&K | 200 random | +0.6 [−2.4, +3.6] |
| | New Shores (vs `seafarers_marginal`) | 200 random | −0.9 [−3.5, +1.9] |
| | Four Islands (vs `seafarers_marginal`) | 100 random | +1.0 [−3.2, +5.0] |
| B: sea-access setup, 1× | New Shores | 200 random | +1.4 [−1.9, +4.8] |
| | Four Islands | 100 random | −3.8 [−9.1, +1.8] |
| B: sea-access setup, 2× | **New Shores** | 200 random | **+4.3 [+0.5, +8.2]** |
| | **Four Islands** | 100 random | **−6.2 [−11.8, −0.5]** |

Rung 1 changed almost no decisions; its behaviour fingerprints were identical.
Arm A changed 4.5–12.4% of route decisions. Arm B changed 8–46% of setup picks,
depending on arm and map.

### Seafarers pace (`scripts/seafarers_pace.py`, means per seat-game)

| Run, policy | VP at round 19 | first ship (median turn) | first island (median turn) | never island | never ship |
|---|---|---|---|---|---|
| NS arm A, control | 6.89 | 51 | 68 | 57% | 23% |
| NS arm A, port_route | 7.05 | 44 | 65 | 52% | 18% |
| FI arm A, control | 6.91 | | 61 | 57% | 18% |
| FI arm A, port_route | 6.99 | | 55 | 56% | 17% |
| NS arm B, control | 6.82 | 59 | 76 | 63% | 25% |
| NS arm B, sea 1× | 7.17 | 50 | 63 | 50% | 17% |
| NS arm B, sea 2× | 7.55 | 22 | 51 | 31% | 10% |
| FI arm B, control | 6.80 | 49 | 69 | 63% | 18% |
| FI arm B, sea 1× | 6.76 | 31 | 53 | 54% | 14% |
| FI arm B, sea 2× | 6.78 | 16 | 44 | 32% | 9% |

### C&K trade channels (arm C, analysis only)

These are replays of the rung-1 runs: 3,200 seat-games per mode. Counts match
the box-score `bank_by_rate` exactly. Script and tables are in
`work/port-value-2/ck-trade-channels/`.

- 79% of C&K 2:1 trades (Merchant, Fleet, Trading House) would otherwise have
  been 4:1 bank trades. Only 0.6% happened while the seat also held a matching
  2:1 port.
- Port trades per seat-game are 3.0 in C&K against 1.7 in Base.
- 85% of C&K port holders trade through their port, against 75% in Base.
- No bot ever traded with another player in either mode.

### Observational (Base, `scripts/port_synergy.py`)

Over 1,000 and 3,200 seat-games, setup `port_gain` does not predict winning once
setup income pips are controlled for; both intervals span 0. Port spots carry
fewer pips (r ≈ −0.2). Ports held at game end do track winning, but only
because winners build more.

## Reading

- **Base:** ports matter when the bot plans toward them. Valuing a port only at
  sites it can already reach does nothing. Counting the port in the value of the
  site a road leads to gains 7 pp. This is a candidate for the room Base bot,
  but first confirm it against `builder-tuned` and at 3 players.
- **C&K, hypothesis 1:** rejected for bot play. The substitutes replace 4:1 bank
  trades, not ports, and ports see more use in C&K than in Base. Port valuation
  still did not change C&K results (two nulls).
- **Seafarers, hypothesis 2:**
  - Ports themselves are not the lever: arm A was null on win rate, with small
    gains in pace.
  - Sea access is the lever for pace: at 2× it gets ships out about 3× sooner
    and halves never-island seats on both maps.
  - It only pays on New Shores (+4.3 pp, a narrow pass with two arms tested).
    On Four Islands, the 2× arm loses 6.2 pp, and its VP at round 19 is
    unchanged despite reaching islands 25 turns sooner.
  - Not promotable as is. Coastal setups cost home production, and the
    island-settling bonuses don't make up for it on Four Islands.
- **Human pace:** humans reach about 14 VP at round 19. The best arm is 7.5.

## Base robustness (18 October 2026)

These runs are on branch `port-value-2` at 95abfec, after main was merged in
(d90a1dc). They are official and use random boards. `port_route_tuned` is the
tuned_fixed weights plus `port` set to the tuned income weight (26.0), applied
to sites and routes.

| Spec | Lineup | Head-to-head (95%) |
|---|---|---|
| port-route-base-4p-vs-tuned | 2× port_route vs 2× builder-tuned | −6.1 [−9.6, −2.6] |
| port-route-base-3p | port_route vs 2× builder, 300 boards | +3.0 [−0.3, +6.3] |
| **port-route-tuned-4p** | 2× port_route_tuned vs 2× builder-tuned | **+5.2 [+2.1, +8.4]** |
| **port-route-tuned-3p** | port_route_tuned vs 2× builder-tuned, 300 boards (spec ab54289) | **+7.5 [+3.8, +11.3]** |

What these show:

- The port term adds to the CMA-ES tuned weights: +5.2 pp on top of them.
- Plain `port_route` is weaker than `builder-tuned`.
- At 3 players plain `port_route`'s direction holds, but its interval touches 0.
  `port_route_tuned` passes at 3 players.
- The promotion candidate is `port_route_tuned`, not `port_route`.

## Next

1. Base: `port_route_tuned` passes at 3 and 4 players. Promoted on
   18 October 2026: it is now the Base room Builder (`builder_models.playable_builder`);
   the old default stays selectable as `builder-classic`, and `builder-tuned` is
   unchanged. Headless `builder` stays plain BuildPolicy.
2. Seafarers sea access: make it map-aware or cap the production it gives up,
   for example add the sea bonus only between sites within N pips of the best.
   Retest on both maps.
3. Arm D: run `port_synergy.py` over the `initial-placement` runs once that
   session's runs finish.
