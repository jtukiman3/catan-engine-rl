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

## M2 Phase 3 — surrogate labels on the bank, sizing, ranked holdout (2026-12-03, 24320ac)

The run labelled 2271 points: all 1771 holdout points (boards 200–249) plus 500 dev points. Each point got K=8 play-outs per alternative, stopped at +10 rounds and scored by the MLP V (target v10). Cost was 14 s per point, 0.42 s per play-out, about 4.5 h wall at 2 workers. Outputs: `work/trade-bank/surrogate-scores.md`, `sizing.md`, `goldcheck.md`.

**Gold rule-bias check (200 gold points, real win labels vs surrogate):**
- On real wins, every rule is within ±0.003 win per decision of TTB.
- At v10, every rule−TTB contrast-bias CI includes 0. The v6 surrogate overstates rule W by 0.007, so v6 is not used.

**Ranked holdout (ΔW_self per decision vs TTB, stratum-weighted, board-clustered CI, Holm across rules of a kind):**

| kind | best rule | J − J(TTB) | raw p | Holm p | other rules |
|---|---|---|---|---|---|
| propose (896) | W (race-estimator value) | +0.0070 [+0.0011, +0.0133] | 0.018 | 0.18 | all within [−0.003, +0.0004]; T1 λ0.5 −0.0015, λ1.0 −0.0020 |
| respond (875) | W | +0.0039 [−0.0003, +0.0093] | 0.084 | 0.84 | all within [−0.0016, 0] |

- **No rule beats TTB after Holm adjustment.** The SPEC acceptance ("any winner survives Holm") gives no winner.
- W is the only candidate. Treat it with caution:
  - on gold real-win labels, W−TTB for proposals was −0.0022;
  - its v10 contrast bias on gold was +0.0030 [−0.0016, +0.0073], so up to about half its surrogate edge may be bias;
  - on the dev split its proposal contrast was −0.0018.
- The additive pairing table projects W/W at +0.16 win per seat-game. That implausible number is just 22 decisions × a per-decision edge. Interactions are ignored, so do not read it as a forecast.
- The T1 relative-advantage rules lose a little on every split (−0.0015 to −0.002 per proposal decision). This matches the full-game FAIL.
- The fitted λ is noise: its holdout MSE equals that of predicting zero.

**Sizing (dev, method of moments):**
- Monte Carlo variance at K=8 dominates. Board and point components are mostly about 0.
- A pooled half-width of 0.005 needs about 100–550 points for most rules, and 850–990 for W and t1fit.
- The 875–896 holdout points per kind reach about that precision. Effects of 0.005 or more per decision are ruled out for every rule except W.

**Who gains from an executed trade (562 accepted trades, accept vs reject, shared dice):**

| role | ΔW | ΔVP@+10 |
|---|---|---|
| proposer | +0.0085 [−0.0003, +0.0176] | +0.150 [+0.098, +0.203] |
| acceptor | +0.0075 [−0.0033, +0.0184] | +0.022 [−0.026, +0.072] |
| non-party | −0.0080 [−0.0140, −0.0019] | −0.049 [−0.088, −0.011] |

- Under TTB, the proposer captures most of the tempo surplus.
- Early trades matter most: proposer +0.022 W.
- When the acceptor is the leader, non-parties lose the most (−0.016 W). This is the effect the user's relative-advantage idea targets, but it is small per trade, and refusing costs more (round 1).

**Conclusion:**
- Per-decision rule choice is not where the gain is. All refinements sit within about ±0.003 to 0.007 of TTB.
- The executed-trade table says the value comes from trades happening, especially early proposals.
- W goes to the Phase 5 full-game check as the only candidate.

## M2 Phase 4: learned rules and the joint-surplus heuristic (2026-12-03, d646e22)

**Data and method.**
- Decision-time features cover every labelled branch (2271 points, 9587 branches, 0.013 s per point): the MLP V's
  static ΔV right after the trade, plus the ETB, race and offer-shape features.
- The learners are cross-fitted over 5 board-grouped folds. Each point's choice comes from a model that never saw
  its board, so scoring it on its own labels is unbiased.
- Outputs: `work/trade-bank/learn-scores.md`, `decision-feats.npz`.

**Holdout, ΔW_self per decision vs TTB (Holm over all 17 rules of a kind):**

| kind | rule | J − J(TTB) | Holm p | trade rate | gold (real wins) J − J(TTB) |
|---|---|---|---|---|---|
| propose | **L-ridge** (cross-fitted ridge) | **+0.0168 [+0.0087, +0.0255]** | **<0.001 ✱** | 0.78 | +0.0052 [−0.0070, +0.0173] |
| propose | L-mlp | +0.0072 [−0.0008, +0.0160] | 1.0 | 0.82 | +0.0029 [−0.0077, +0.0127] |
| propose | W (race value) | +0.0070 [+0.0011, +0.0133] | 0.27 | 0.24 | −0.0022 (Phase 3) |
| propose | V1 (argmax static ΔV) | +0.0047 [−0.0010, +0.0107] | 1.0 | 0.31 | +0.0009 [−0.0083, +0.0097] |
| propose | JS-L (joint surplus, learned) | +0.0054 [−0.0019, +0.0134] | 1.0 | 0.46 | **−0.0118 [−0.0225, −0.0023]** |
| propose | JS-V (joint surplus, static V) | −0.0028 [−0.0064, +0.0007] | 1.0 | 0.04 | −0.0034 [−0.0091, +0.0016] |
| respond | best: W | +0.0039 [−0.0003, +0.0093] | 1.0 | 0.21 | |
| respond | L-ridge | −0.0004 [−0.0035, +0.0026] | 1.0 | 0.21 | +0.0021 [−0.0023, +0.0077] |

- **L-ridge proposals are the first Holm-surviving rule.** Its edge comes mostly from *proposing far more often*
  (trade rate 0.78 vs TTB's 0.16). Its top standardized coefficients are race_delta_self (+0.011), cards_received
  (+0.010), g_self (+0.005), gap (−0.004) and cards_given (−0.004).
  - The partner and non-party terms are small.
  - The static ΔV terms carry little weight (|coef| ≤ 0.003).
- The out-of-fold fit is weak (r = 0.14, R² = 0.017), but it ranks well enough to beat TTB. Label noise at K=8
  dominates the R².
- On the gold set's real wins, the edge is positive but not significant (+0.005, CI includes 0). The surrogate may
  overstate it, so a full-game check (Phase 5) is required.
- Responses: no rule separates from TTB. The response decision barely matters.
- **The joint-surplus welfare heuristic fails.** Requiring the partner to gain too cuts trades (JS-V trades 4% of
  the time). JS-L is significantly negative on gold.
  - This agrees with T1 and T3: conditioning on the partner's gain costs more than it protects.
- Deployment caveat: V's features are omniscient (they include opponents' hidden hands). L-ridge's weight is mostly on public
  features. Phase 5 must refit it with public-only features (dropping the static ΔV) and confirm that the holdout
  edge holds before going live.

## M2 Phase 5 pre-registration

Before any Phase 5 games are run, freeze the public-only L-ridge model and compare its live proposer, plus the
public W propose/respond rule, with TTB on fresh paired boards. Seeds are 2026120350 (Base), 2026120351 (New
Shores), and 2026120352 (Four Islands). Controls use 250 boards; one-candidate arms use 250 boards and every seat
rotation; four-candidate self-play uses the first 100 matched control boards. All games use domestic trading,
paired turns, a 5000-step cap, and saved replays.

The primary result is the candidate's own VP at round 15 against the same seat in control, pooled over maps.
**PASS** requires a non-negative point estimate and a board-clustered 95% CI lower bound at least -0.05;
**IMPROVES** requires the lower bound to exceed zero; otherwise the result is **FAIL**. Win-rate change, trades per
game, the per-trade gain split, and the strongest opponent's VP change are secondary. Self-play reports mean VP at
round 15 per seat, game length, and trades per game against the four-TTB control. These thresholds and specs are
generated by `scripts/make_trade_bank_p5_specs.py`; no live-rule default changes based on this run.
Frozen model: `work/trade-bank/l-ridge-public.json` (7316 rows, sha256 5f54187d…a20185). Public holdout (offline):
L-ridge-pub propose +0.0174 [+0.0099, +0.0253], Holm < 0.001; L-mlp-pub +0.0088 (Holm 0.28). Expected cost:
7350 games at ≈17–21 s/game on 2 workers ≈ 19 h.
