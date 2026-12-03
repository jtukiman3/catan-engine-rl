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

## M2 Phase 1 — semantic CRN + gold set (2026-12-03, 9fba8a0)

Run: `work/trade-bank/phase1.sh` → `phase1.log`, `crn-compare.md`, `gold-labels.jsonl`, `gold-summary.jsonl`.

**Semantic CRN does not reduce variance.** Every engine draw is keyed by (turn, actor, method, n) and
development cards by (turn, actor, n). On the same 150 pilot points at K=8, the paired variance ratio
dice-only / semantic is:

| kind | ΔW_self | ΔVP@+15 |
|---|---|---|
| propose | 1.11 [0.93, 1.34] | 1.03 [0.88, 1.20] |
| respond | 0.90 [0.70, 1.14] | 0.97 [0.78, 1.19] |

The unpaired/paired ratio stays about 1.2–1.7 in both modes. The mean branch ΔW agrees between modes within the
CIs, so no bias is visible. Determinism checks pass (6/6). Reading: after a trade, the continuation outcome is
dominated by divergent play, not by misaligned chance, so better coupling cannot buy much. Variance reduction has
to come from the outcome side (Phase 2: a value model on truncated playouts).

**Gold set:** 200 points on boards 150–199, balanced 11–12 per map × kind × phase, K=64 semantic. 0 errors,
4.4 h at 2 workers. Mean per-branch SE of ΔW_self = 0.040.
- Proposal alternatives (566): mean ΔW_self +0.005. The true spread between alternatives (SD after removing
  noise) is ≈0.049. |z|>2: 24 positive and 23 negative, against ≈26 expected from noise alone.
- Response accepts (99): mean −0.003, true SD ≈0.031.
- Self vs partner ΔW for the same trade is negatively correlated (−0.55 proposals, −0.37 responses). Both means
  are slightly positive (partner +0.010/+0.011), so at the win level the two parties gain mostly at the
  non-parties' expense, and a trade's split between the two parties is close to zero-sum.

## M2 Phase 2 — value model + truncated play-outs (2026-12-03, 65d4081)

Run: `work/trade-bank/phase2.sh` → `v-fit.txt`, `gold-cap/` (200 gold points × all branches × 64 seeds, features
at +3/+6/+10 rounds; 0 determinism mismatches vs the gold labels), `mf-eval.md`.

**V (board-grouped 5-fold OOF, 293k rows from 1500 baseline play-outs on boards < 150):**

| model | log loss | Brier |
|---|---|---|
| VP share | 0.519 | 0.171 |
| logistic | 0.441 | 0.139 |
| MLP 2×64 | **0.418** | **0.132** |

The logistic model is over-confident at the extremes; the MLP is better on every map and round bucket.

**On the gold set (566 proposal + 99 response alternatives), the MLP surrogate:**

| H | per-seed var ΔV / ΔW | cheap-only bias vs gold (95% CI) | branch corr with gold ΔW | propose top-choice agreement |
|---|---|---|---|---|
| 3 | 0.12 | −0.001 [−0.008, +0.006] | 0.60 | 0.33 |
| 6 | 0.23 | −0.001 [−0.007, +0.006] | 0.63 | 0.38 |
| 10 | 0.37 | −0.001 [−0.007, +0.005] | **0.68** | **0.46** |

- Ceiling for top-choice agreement: two independent K=32 halves of the gold labels agree only 0.38. So the
  surrogate mean at H=10 picks the best alternative as reliably as 32 full play-outs.
- Correlation ceiling: the gold labels are noisy (true SD 0.049 vs SE 0.040), which caps the correlation at
  ≈ sqrt(0.6) = 0.77. 0.68 is close to that.
- No mean bias is detectable overall or by map, kind or phase, at about ±0.007.

**The unbiased multi-fidelity correction does NOT pay.**
- Per-seed ΔV and ΔW are weakly correlated, so Var(ΔW − ΔV) ≈ Var(ΔW).
- A truncated play-out still costs 0.23 / 0.41 / 0.64 of a full one at H = 3 / 6 / 10, because snapshot setup
  and early rounds dominate.
- The best debiased mix only matches plain full play-outs (SE ratio ≥ 1.0 in every configuration).
- The report's automatic "recommendation" line just restates n_full = 8, i.e. plain play-outs.

**Decision for Phase 3 (deviation from SPEC):**
- Screen with the cheap-only MLP surrogate at H=10. Per-seed variance is 0.37× and cost 0.64× a full play-out,
  so it is ≈4× cheaper per unit of variance.
- It is biased in principle, so guard it in two ways:
  1. a rule-level bias check on the gold set (J_V vs J_W for every rule);
  2. Phase 5 full-game validation.
