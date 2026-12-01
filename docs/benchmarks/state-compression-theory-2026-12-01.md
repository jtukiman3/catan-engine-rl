# Why compression adds stability but not shift robustness — derivation (2026-12-01)

Companion to `state-compression-2026-11-30.md`, whose R1–R5 results are the evidence cited here.
The user's claim was: *compression barely changes mean decision quality, but regularisation adds robustness.*
This note states what can be proved, under which assumptions, and where the data agree or disagree.

## Setup

- A position offers options a = 1..m with afterstate features x_a ∈ ℝ^p (Builder-56: p = 56; raw: p = 743).
- A linear value model scores options as s(x) = wᵀx (a logit), and the bot picks â = argmax_a ŵᵀx_a.
  Only **differences** matter: for options a, b let d = x_a − x_b; the estimated gap is Δ̂ = ŵᵀd.
- **Compression** with a fixed (or validation-chosen) k×p matrix P (PCA, PLS, or a bottleneck's first layer):
  the model is restricted to w = Pᵀu, u ∈ ℝ^k.
- Training: n games, log loss, Fisher information per game I (p×p). Assumptions A1–A3:
  - **A1 (asymptotics):** the estimator is approximately normal around its limit, ŵ ≈ N(w̄, I⁻¹/n) for the full model and
    û ≈ N(ū, (P I Pᵀ)⁻¹/n) for the compressed one (standard M-estimator asymptotics; treats P as fixed).
  - **A2 (truth):** there is a best full-feature weight w*; the full model's limit is w̄ = w*. The compressed limit
    w_P = Pᵀū is the I-weighted projection of w* onto the row space of P. Its **bias** in direction d is β(d) = (w_P − w*)ᵀd.
  - **A3:** label noise enters through I. Noisier labels (a win is one Bernoulli draw per game; 4 vs 64 continuations)
    mean less information per game, so a smaller I and a larger I⁻¹/n.

## Proposition 1 — compression never increases the variance of any score difference

For every direction d: Var(Δ̂_P) = dᵀPᵀ(P I Pᵀ)⁻¹P d / n ≤ dᵀI⁻¹d / n = Var(Δ̂_full).

*Proof.* Let A = I^{1/2}Pᵀ. Then Pᵀ(P I Pᵀ)⁻¹P = I^{-1/2} A(AᵀA)⁻¹Aᵀ I^{-1/2} = I^{-1/2} Π I^{-1/2},
where Π is an orthogonal projection, so Π ⪯ Id. Hence Pᵀ(P I Pᵀ)⁻¹P ⪯ I^{-1/2} I^{-1/2} = I⁻¹. ∎

Equality holds only when I^{-1/2}d lies in the span of A. Summed over random directions, the variance scales like k/n instead of p/n.
**What it does not say:** nothing about the mean. The bias β(d) can be anything.

## Proposition 2 — pick stability is governed by gap / noise

Take two options with estimated gap Δ̂ ~ N(μ, σ²), where μ = gap of the model's limit (w*ᵀd for full, w_Pᵀd for compressed),
and σ² is from Proposition 1. Two independent retrains pick the same option with probability

  agree(μ/σ) = Φ(μ/σ)² + Φ(−μ/σ)² = 1 − 2Φ(|μ|/σ)Φ(−|μ|/σ),

which increases in |μ|/σ: it is ½ when μ = 0 (a coin flip) and tends to 1 as |μ|/σ grows.

**Corollary.** Compression raises pick agreement iff |w_Pᵀd|/σ_P > |w*ᵀd|/σ_full. Proposition 1 gives σ_P ≤ σ_full, so it holds
whenever compression keeps the gap direction (|w_Pᵀd| ≈ |w*ᵀd|). It fails when compression shrinks the gap toward 0, which
happens when the options differ only in directions P throws away.

Predictions this makes, checked against the data:

| prediction | evidence | status |
|---|---|---|
| PLS-d2 is more stable than logistic-56 when labels are noisy (small I) | R3: agreement .961 vs .820 (part 1); .941 vs .655 converged, 800 games | ✔ |
| the gain shrinks when labels carry more information about the gap (larger I in the d directions) | R3 pairwise training: PLS-d2 ≈ logistic-56 (.80 vs .78) | ✔ |
| the graph bottleneck is more stable than the full graph if it keeps the gap | converged R3: +.09 agreement [+.05, +.14], equal mean | ✔ |
| the depth-1 graph is *less* stable: road options often differ beyond its 1-hop receptive field, so μ → 0 and picks become coin flips | converged R3: depth-1 −.08 agreement | ✔ (explained by the corollary's failure case) |
| the full graph is unstable on road picks because turn-start labels give it no reason to separate roads (μ ≈ 0) | G2/G3: Δwin ≈ 0, agreement .37 | ✔ |

## Proposition 3 — correctness, not just stability: bias against variance

The pick between a and b is wrong with probability P(sign Δ̂ ≠ sign g) = Φ(−(|g| + sign(g)·β)/σ), where g = w*ᵀd is the true gap.
Compression lowers σ (Prop. 1) but adds β. It helps on a decision iff (|g| + sign(g)β)/σ_P > |g|/σ_full.
Small n and noisy labels inflate σ_full, so compression helps (R1: PLS-d2 +.019 vs logistic-56 +.009 at 25 games).
With large n and on-target labels, σ_full shrinks and any bias β ≠ 0 dominates.
This is why the user's "mean unchanged" half holds only approximately: at small n compression **improves** the mean.

## Proposition 4 — under covariate shift, compression wins only if the dropped signal stays unimportant

Train on source distribution S (Fisher I_S), evaluate on target T (Fisher I_T), same w*. A second-order expansion of the target log loss
around w* gives the excess risk

  E[R_T(ŵ)] − R_T(w*) ≈ ½ (w̄ − w*)ᵀ I_T (w̄ − w*) + ½ tr(I_T Σ),   with Σ = Cov(ŵ).

- Full model: no bias, so the excess is ½ tr(I_T I_S⁻¹)/n.
- Compressed model: ½ (w_P − w*)ᵀ I_T (w_P − w*) + ½ tr(I_T Pᵀ(P I_S Pᵀ)⁻¹P)/n.

**Compression wins under shift iff** (w_P − w*)ᵀ I_T (w_P − w*) < tr(I_T [I_S⁻¹ − Pᵀ(P I_S Pᵀ)⁻¹P])/n.

- The left side is a **fixed** bias, weighted by how much the *target* cares about the discarded directions.
- The right side is a variance saving that **decays as 1/n**.
- So with much source data, or when the target moves signal into discarded directions (I_T large where w_P ≠ w*), compression loses.
- The variance term also explains **raw → 56**. Raw fields have many directions with tiny I_S, so I_S⁻¹ is huge there.
  If the target excites those directions (I_T larger), tr(I_T I_S⁻¹) explodes. Builder-56 removes those directions.

| prediction | evidence | status |
|---|---|---|
| trained on all bbb (large n), the most compressed models degrade most when opponents change, because what separates weak opponents is in the discarded directions | R5a: PLS-d2 worse than logistic-56 on bwr (+.059 [+.056, +.061]); graph bottleneck worse than full (+.053, but within seed noise) | ✔ (flat); graph inconclusive |
| raw collapses under shift (variance term with I_T ≫ I_S in noise directions) | R5a: raw .347 vs logistic-56 .087 on bwr | ✔ |
| label noise alone (same distribution) separates arms only through σ | R2: no difference among the Builder-56 arms | ~ (no effect found; 5 seeds) |

Under **concept** shift (w* itself changes, e.g. the value of a feature depends on opponent strength), Proposition 4 applies with w*_T
in the bias term. Compression then only helps if P happens to keep the directions where w*_T differs, which cannot be known from the source.

## Proposition 5 (qualitative) — locality and transfer across modes

A depth-L message-passing network's output depends only on the multiset of L-hop neighbourhoods. Its behaviour on a target board
is a fit, not an extrapolation, only where those neighbourhoods were seen in training (Yehudai et al. 2021, size generalisation in GNNs).
The number of distinct L-hop patterns grows with L, so a shallower network leaves fewer target patterns unseen.

- Predicts depth-1 transfers best zero-shot across modes. R5b: it is best in all three modes (C&K .515 vs .524, Seafarers .530 vs .631,
  combined .459 vs .513). ✔, but one seed and no paired CI.
- Combined with Prop. 2, depth-1 transfers better but is less stable within Base. **Locality compression trades within-distribution
  stability for cross-distribution transfer.** Bandwidth compression (bottleneck) does the reverse.

## Summary — the provable statement

> Compression (PCA/PLS, bottleneck, any fixed projection) **never increases the variance** of the value differences a bot
> decides on (Prop. 1). It therefore yields **more stable decisions** wherever it keeps the decision-relevant direction
> (Prop. 2), and **better decisions** when data are scarce or labels are noisy (Prop. 3). It does **not** in general make
> decisions robust to **distribution shift**: that depends on whether the shift moves signal into the discarded directions
> (Prop. 4), and with plentiful source data it usually loses. The robust step in this data is removing high-variance,
> low-information raw fields (raw → Builder-56), not compressing a good summary further.

Measured in Catan Base (Builder self-play): all five propositions' within-distribution predictions hold, and Props. 1–2 are confirmed directly on the scores (next section). The shift predictions hold for
flat models; graph-model shift differences are within seed noise.

## Direct check of Props. 1–2 (flat models)

Fifty board-bootstrap retrains per arm, refit with every option's score kept (commit 656dc15, report `work/.../theory-check/REPORT.md`, 6 min).
The refits reproduce the stored R3 picks exactly (10,000/10,000 per arm). There are 2,148 within-position option pairs.

**Prop. 1 (variance of score differences):**

| pair | share of pairs with Var(first) ≤ Var(second) | median variance ratio |
|---|---|---|
| PLS-d2, P held fixed (the theorem's assumption) vs logistic-56 | 1.000 | 0.013 |
| PLS-d2, P re-fitted per bootstrap vs logistic-56 | 1.000 [.999, 1] | 0.10 |
| PLS-d8 vs logistic-56 | 0.64 | 0.89 |

Confirmed. Re-fitting P adds about 8× variance (the selection variance A1 ignores) but stays well inside the bound. Most of the gain comes from going
down to 2 dimensions, not 8. Raw-743 is not a projection of Builder-56, so the proposition does not cover it.

**Prop. 2 (agreement law):** predicted agreement 1 − 2Φ(|μ|/σ)Φ(−|μ|/σ) against observed, per position:

| arm | predicted | observed | correlation | out-of-sample MAE |
|---|---|---|---|---|
| PLS-d2 | .964 | .962 | .997 | .009 |
| PLS-d8 | .888 | .885 | .992 | .026 |
| logistic-56 | .867 | .870 | .992 | .032 |
| raw-743 | .710 | .703 | .998 | .026 |

Out of sample means μ, σ and the top-2 pair are estimated on 25 retrains and agreement is measured on the other 25. Confirmed and calibrated,
with one exception: raw at 800 games, where the top-2 pair itself is unstable.

**Where PLS-d2's stability comes from:** median |μ| is .076 for PLS-d2 vs .088 for logistic-56, so the gaps are no larger. Median σ is .0096 vs .039, 4× smaller.
σ_PLS ≤ σ_logit at 98% of positions. Swap test: logistic-56's gaps with PLS-d2's σ predict .966 agreement (PLS-d2 actually gets .964).
PLS-d2's gaps with logistic-56's σ predict .866 (logistic-56 actually gets .867). **The stability gain is entirely the variance reduction of Prop. 1,**
as the theory says, and not larger gaps.

## Limits

- Props. 1–4 are local (asymptotic, linear-in-features) results. They apply to the linear/PLS models exactly and to the graph only through its
  final layers. P chosen on the same data adds selection variance that A1 ignores.
- Development data (A38 boards), Builder-generated labels, one decision bank of 100 positions; CIs condition on the fitted models.
- Prop. 5 is a heuristic with one seed of evidence.
- Props. 1–2 are checked directly only for the flat models (below). For the graph they rest on pick agreement alone.
