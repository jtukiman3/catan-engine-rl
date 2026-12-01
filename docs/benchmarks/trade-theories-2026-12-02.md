# Trading theories T1–T4 against the TTB trader (pre-registration, 2026-12-02)

**Question.** The current negotiator (`TurnsToBuildNegotiator`, "TTB", docs/TRADER.md) accepts any trade that
improves its own (min ETB, second ETB) score and ignores what the partner gains; about 10% of its offers are
accepted. Do any of four opt-in theories change how games go for the seat that uses them, in a population of
TTB traders? Nothing is promoted and no room changes from this run.

Code: `src/catan_engine/trade_theories.py` (branch `trade-theories`). `TheoryNegotiator` subclasses TTB; with
every flag off it calls TTB's own `respond`/`propose`, so the baseline is unchanged (the existing trader tests
pass unchanged, and `test_all_flags_off_is_ttb_exactly` checks identical decisions on every observation of a
game). One wrapper change in `trader.py`: a negotiator may address an offer to one seat (`"to": seat`); the
no-repeat key then includes the seat. TTB never does this, so baseline offers are unchanged.

## Theories (constructor flags, combinable)

Scalar ETB = min ETB + 0.5 × second-best ETB. A side's **gain** is the drop in that scalar ("turns saved").

- **T1 relative advantage** (`relative=λ0`). Value = my gain − λ_p × partner's gain, with
  λ_p = λ0 × (1 + max(0, VP_p − VP_me)/2) on public VP. The partner's gain uses the same ETB machinery on the
  partner's public production, port rates (ports touching its buildings) and targets (public geometry), and the
  hand tracker's expected hand (raised to hold what it gives). Accept iff my gain > 0 and my gain > λ_p × partner
  gain (TTB's threat rule on the proposer's VP is kept). Propose: over TTB's candidate offers with my gain > 0
  and recipients {all, each opponent}, the offer maximising my gain − max over plausible acceptors of λ_o × their
  gain (plausible: expected hand holds the request and I am not a threat to them). Arms λ0 = 0.5, 1.0 (round 1);
  0.25, 2.0 (sweep).
- **T2 hand tracking + acceptance-aware proposals** (`acceptance=True`). `HandTracker` keeps expected counts per
  resource for every seat from the public event window: exact material changes (production, setup, builds,
  bank/port trades, player trades, visible monopoly/plenty) apply directly; identity-hidden changes (other
  seats' discards, steals) remove cards in proportion to the estimate and the thief receives that expected
  composition; an exact loss beyond the estimate takes the shortfall from the seat's other resources; totals
  are reconciled to `public_hand_count`. Proposals: each opponent is modelled as a TTB responder on 8 hand
  samples drawn from the estimate (seeded by the step); offers to all are ranked by P(some opponent accepts)
  × my gain (gain floored at 0.1 so TTB-improving offers stay eligible); ties give fewer cards; offers no
  opponent is predicted to accept are not made. Responding is TTB's.
  With T1: value = Σ_o P(o is the first to accept) × (my gain − λ_o × o's gain), using the engine's
  ascending-seat, first-accept-wins order.
- **T3 leader embargo** (`embargo=True`). Refuse offers from, and never offer to, the opponent with the highest
  public VP when it is ≥ mine + 1. While the embargo is active, offers go to one other seat (alone: the one
  with the most public cards; with a tracker: the best-valued one).
- **T4 generous offers** (`generous=True`). When the current target's ETB ≥ 3 and my last offer was refused,
  also consider 3 surplus cards for 1 missing card, and 2 surplus for 2 missing; among offers with the best
  resulting min ETB the most generous is offered first.

Nothing was dropped: all four are computable from public information. Tracker accuracy (tests, base games):
exact until the first identity-hidden change; afterwards mean absolute error ≈ 0.9 cards per opponent hand,
against ≈ 4.0 for a uniform-by-count guess.

## Design (pre-registered before any counted game)

Specs `experiments/specs/trade-theories/*.json`, written by `scripts/make_trade_theories_specs.py`; run order in
`queue.txt`, executed by `scripts/run_trade_theories_queue.sh` (sequential, 2 workers, nice 15). Python engine,
4 players, domestic trade on, paired turn rule, cap 5000 decisions, standard target VP. Fresh board seeds:
Base random boards 2026120240, New Shores 2026120241, Four Islands 2026120242 (`seafarers-island-groups-v1`), one
dice seed per board; the same boards and dice in every spec of a map. TTB = `trader:trader_factory` (Base) /
`trader:seafarers_trader`; candidates = `trade_theories:{base,sea}_<arm>` (the same base Builders).

- **Control** `ctl-<map>`: 4 TTB traders, 250 boards (rotations dedupe to one game per board).
- **Round 1** `r1-<map>-<arm>`: 1 candidate + 3 TTB, all 4 rotations, 250 boards (1000 games per map per arm).
  Arms t1l05, t1l10, t2, t3, t4.
- **(b) combos**, same design: t1l10_t2, t1l10_t4, t2_t4, t1l10_t2_t4.
- **(a) λ0 sweep**, same design: t1l025, t1l20.
- **(c) ecosystem**, 100 boards: `-2c` 2 candidates + 2 TTB (all rotations) and `-4c` 4 candidates, for t1l10 and
  t1l10_t2; paired with the control's first 100 boards. Reported: game length, trades and proposals per game, VP
  spread, truncations; candidate role metrics in `-2c`.
- **(d) human proxy**, 100 boards: a scripted naive human (`naive_human`: Builder for everything else; once per
  turn offers a random 1-for-1 of a resource it holds ≥ 2 of, for one it holds fewest of; rejects every offer) +
  the candidate + 2 plain Builders (never accept), all rotations. Candidates: the TTB trader, t1l10, t1l10_t2.
  Reported: the candidate's acceptance rate of the naive offers and who gained (ETB gain at trade time and VP
  over the next 12 turns, both sides), compared across the three candidates on the same boards.

## Metrics (`scripts/analyze_trade_theories.py`)

Per seat, paired with the same seat in the control game on the same board and dice, split into **candidate**,
**trade partners** (completed ≥ 1 trade with the candidate in that game) and **non-partners**. Board-clustered
bootstrap 95% CIs (10,000 draws), boards of the three maps pooled as clusters; per map reported too.

Primary (game dynamics):
1. **Pace:** game turn at which the seat reaches 5, 7, 9 VP and the target (censored at game length, with the
   share reached); VP after rounds 5, 10, 15 (≈ game turns 20, 40, 60; final VP carried forward).
2. **Build tempo:** paid builds (roads, ships, settlements, cities, development cards) per 10 own turns.
   **Trade-to-build latency** (`--replay`): rolls from an accepted trade to the next paid build by each side,
   and that minus TTB's predicted rolls (min ETB after the trade).
3. **Efficiency:** cards given in bank/port trades, cards lost to 7-discards and to steals, idle own-turn share.
4. **Who gains from each trade** (`--replay`): both sides' scalar ETB gain at trade time (from each side's own
   observation) and realised VP gain over the next 12 game turns; per game, the partners' total ETB gain from
   trading with the candidate seat, paired against the same seat's trades in control.
5. **Game shape:** game length, final VP spread (leader minus the mean of the others), non-partner VP at
   rounds 5/10/15 and at the end, and the max opponent VP at rounds 10/15 and at the end (leader pace).

Secondary: candidate win-rate change vs the same seat in control (25% by construction); trades per game,
acceptance rate (accepted / offers made, pooled), cards given vs received.

**Own pace** for the decision rules = paired change in the candidate's VP after round 15 (CI as above).
"Holds" = CI lower bound > −0.25 VP; "improves" = CI lower bound > 0.

## Decision rules (per theory, on its mechanism)

- **T1:** partners' total ETB gain per game from trading with the candidate falls (paired change CI upper
  bound < 0) **and** own pace holds.
- **T2:** player trades per game and accepted offers per game both rise (CI lower bounds > 0) **and** own pace
  improves.
- **T3:** the leader is slowed: max opponent VP after round 15 falls (CI upper bound < 0).
- **T4:** own pace improves (despite more cards given; cards given vs received reported).
- Combos are judged on each component's rule. The original rule ("helps" = pooled win-rate excess CI > 0) is
  reported alongside as secondary.

## Results

Pending (queue launched 2026-12-02).
