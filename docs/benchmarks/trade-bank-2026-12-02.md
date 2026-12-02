# Trade-decision bank M1 (2026-12-02)

**Why.** Full games are a costly screen for trading rules (round 1 of docs/benchmarks/trade-theories-2026-12-02.md:
T1 λ0 0.5 halved partners' gains but cut its own trades 9.4 → 5.4/game, −0.38 VP at round 15, −3pp wins).
The bank mines trade decisions from those games, labels each alternative with paired counterfactual
play-outs, and scores many proposer/acceptor rules offline. Winners are validated in full games later (not M1).
Code: `src/catan_engine/trade_bank.py`, `trade_rules.py`, `trade_bank_score.py`; tests `tests/test_trade_bank.py`.

## Method

- **Games.** Finished runs `ctl-*`, `r1-*-t1l05`, `r1-*-t1l10`, `r1-base-t2` (Base, New Shores, Four Islands).
  One game per board (run and rotation by hash), 250 boards per map. **Holdout = boards 200–249** of every map.
- **State rebuild.** Reused from branch `luck-eval` (`counterfactual.py`, brought over verbatim): `_setup` and the
  live re-play with the stored seeds and policies, and `reseed`. Every live action is checked against the replay's
  decision list and the final state fingerprint against the stored one. The state before each candidate decision
  (env + all four policies + observation) is pickled; `validate` checks that it equals
  `SeafarersEnv.replay(prefix)` and that it re-plays the stored game exactly with the original chance.
- **Points.** (a) *propose*: a trader's first offer slot of its post-roll window; (b) *respond*: a trader answering
  an offer it can pay. Per game: 2 proposal points per phase (only if some alternative produces a trade),
  1 accepted + 1 rejected response per phase; phase early/mid/late = top true VP < 40% / < 70% / ≥ 70% of the
  target. Each point carries its stratum weight (candidates in stratum / selected).
- **Alternatives.** Respond: accept / reject (baseline). Propose: no offer (baseline) and the distinct trades
  produced by TTB's offer, every implemented proposer rule's choice over the full swap pool (1:1, 2:1, 2:2 and T4's
  3:1 / 2:2 when the target's ETB ≥ 3), and up to 4 other swaps with the highest own ETB gain that someone
  accepts; each to "all" (first accepting seat, ascending) and to each single seat. Who accepts = TTB on the
  responder's real hand (`Responder`, checked against the play-out). In every proposal branch the window is one
  offer, then closed; an offer nobody accepts is therefore the baseline (game state identical; validated).
  At most 8 trade branches per point.
- **Paired play-outs.** All TheoryNegotiators become TTB. Per seed k (K = 8, the same for every branch of a
  point): `reseed` re-deals the development deck and fog bag, `CRNRandom` draws die i from a hash of (seed, i)
  (identical dice sequence in every branch), other chance from a seeded stream, and each policy's tie-break
  RNG restarts every game turn from (seed, turn, seat).
- **Labels** per branch, seed and seat: winner, VP after +5/+10/+15 rounds (rolls / players), final VP, rounds
  to the end, truncation, the trade actually made. Proxies at the branch point: exact ETB-scalar deltas
  (every seat, own hands), public ETB deltas and race-estimate deltas from the deciding seat's view.
- **Objective.** ΔW_j(a) = P̂(j wins | a) − P̂(j wins | baseline), paired over the K seeds; truncations count as
  nobody winning (reported). J(R) = mean ΔW_self(R(s)); regret(R) = mean[max_a ΔW_self(a) − ΔW_self(R(s))].
  Board-clustered bootstrap CIs, dev and holdout separately.
- **Rules** (`trade_rules.py`): swap valuers `value(pv, seat, give, get, partner) -> per-seat deltas`
  (`EtbValuer`, `RaceValuer`); proposer rules choose (give, receive, to) over candidate swaps; acceptor rules
  answer (give, get, partner). TTB, T1 λ0 0.5 / 1.0 (tested equal to TheoryNegotiator on live decisions),
  A, B, C, D, F, G, W (race), T1-fitted (OLS of ΔW_self on ETB gains, fitted on dev).

- **For later learners (M2).** Each point stores the deciding seat's compact observation, tracker hands,
  public and own VP, phase, the logged action and its branch (the logging policies are deterministic, so the
  logged propensity is 1 for the chosen alternative), and per alternative the swap, partner, public/exact ETB
  deltas, race deltas and the per-seat play-out labels: usable for contextual-bandit / doubly robust fits
  with full-information (all-arm) labels.

## Results

Pending (pilot and full labelling below).
