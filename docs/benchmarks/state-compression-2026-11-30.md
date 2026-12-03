# State compression for decision making — interim note (2026-11-30)

Spec: `docs/superpowers/specs/2026-11-30-state-compression-design.md` (with the Codex-review revision).
Branch `state-compression`. Run outputs live under `work/state-compression-20261130/` (not in git):
`m1a/`, `m1c/`, `m2b/`, `m1d/`, `bank/`, `data/`.

**Status:** Base milestone 1 is done, and so is the decision test (M2b) on the full 100-position bank, plus the graph line (G1–G3). The expansion runs (M1d) are
paused: the C&K fit hit a memory limit and was stopped. Its rerun with ≤ 800 games is ready but waits for approval.
All numbers are on **development data**: Base Builder self-play (A38 bbb boards, already examined in A38), so
they are exploratory, not confirmatory.

## The question

The user's hypothesis: you don't need the whole state to judge a position, and something like attention should
pick out what matters *per position*. It splits into two claims:

- **H-static (compressibility):** a small, fixed summary keeps almost all of the outcome-relevant information.
- **H-dynamic (attention):** at the same budget, choosing *which* parts to read per position beats one fixed choice.

## Results on Base (3 players, Builder self-play, 3,600 games, test = 360 games)

Win-prediction log loss on the test split. Lower is better; constant = .6365.

| representation | budget | test log loss |
|---|---|---|
| own VP + VP margin | 2 numbers | .5404 |
| Builder-56 hand features, logistic / boosted trees | 56 | .4745 / .4636 |
| raw flat state (744 varying fields), logistic / boosted trees | all | .4779 / .4732 |
| set transformer over entity tokens | all tokens | **.4624** |
| Builder-56, best 8 features (forward selection) | 8 | .4844 |
| Builder-56 → PLS | 2 / 8 dims | .4958 / .4770 |
| raw tokens: 3 player tokens + own best building (greedy slots) | 4 tokens | .479 (logistic) / .465 (transformer) |
| raw fields, L1 | 8 / 64 fields | .508 / .476 |

**H-static: supported.** Four entity tokens predict as well as the whole board: the three players' public
scores and cards, plus your best building. Two PLS numbers built from Builder's features recover 78% of the gain.
The hand-made Builder-56 summary is as good as the raw state; the difference has a CI that includes 0.

**H-dynamic: not supported on Base win prediction.** Two cheap tests both came out null or negative:

1. Context-specific feature subsets (by game stage or by position cluster), with a fair control that gives the
   static subset its own coefficients per context: ≈0 at k = 4 and 8, −0.003 at k = 16 (M1a).
2. Keeping each position's top-k tokens by the transformer's own attention score, versus a fixed k-slot choice:
   dynamic is **worse** by +0.108 (k = 4), +0.058 (k = 8) and +0.011 (k = 16) nats. All CIs exclude 0 (M1c). The pooling
   attention was almost uniform across tokens (0.9–1.2× uniform), so it is not a measure of what matters.

What does shift by stage is *which* features carry the information. Early on it is income margin, robber cost and
expansion sites. Late it is VP margin, development cards and route margin. A fixed model that
sees all of them handles that shift by itself.

## Decisions, not predictions (M2b, 100 positions)

The decision bank holds 100 Base positions on fresh boards (board seeds 900000+). At each position the mover has at least 3
options (7.2 on average). Every option is valued by 64 paired continuations, with opponents' hidden cards re-dealt each time.
Each model picks the option it values highest, and is scored by the win difference between its pick and
Builder's pick. CIs are optimistic, because positions come two per game. Report: `work/.../m2b-full/REPORT.md`.

| model | Δ win vs Builder [95% CI] | tie-avg Δ win | ties |
|---|---|---|---|
| PLS d=2 on Builder-56 | **+0.029 [+0.006, +0.057]** | +0.029 | 4 |
| logistic on Builder-56 (projected) | **+0.027 [+0.005, +0.053]** | +0.027 | 4 |
| PLS d=8 on Builder-56 (projected) | +0.025 [+0.003, +0.052] | +0.025 | 3 |
| boosted trees on Builder-56 | +0.020 [−0.001, +0.046] | +0.021 | 14 |
| static k=8 of Builder-56 | +0.017 [−0.005, +0.044] | +0.019 | 25 |
| 4 greedy token slots, logistic | +0.003 [−0.020, +0.031] | +0.012 | 66 |
| set transformer (raw tokens) | +0.002 [−0.022, +0.029] | +0.011 | 66 |
| random option (expected) | −0.010 | | |
| always end turn | −0.022 [−0.036, −0.010] | | |
| raw L1 k=8 / VP margin | −0.024 [−0.042, −0.007] | −0.010 | 74–76 |

- At n=30 the best gain was +0.058. At n=100 it is about +0.03, but the CIs for PLS-d2 and logistic-56 still exclude 0.
- **The gain is roads.** Builder ends its turn in 44% of positions. A road is the best option in 83 of 100 (that oracle figure
  is biased upward). PLS-d2 picks a road in 84 positions, at +0.034 each. Builder's other picks (settlements, cities) are matched or
  slightly improved. Takeaway: Builder undervalues building a road over ending its turn. Two numbers built from its own features
  are enough to see that.
- **Prediction ≠ decision.** The set transformer predicts best (val .455), but at decisions it is no better than random.
  It ties in 66 of 100 positions, because the encoder has no per-edge road tokens. A representation can predict the
  winner as well as anything else and still be blind to what differs between the options. Compression for decisions has to keep
  *what differs between the options*, not only what predicts the outcome.
- Caveats: the models were trained on turn-start rows and are scored on afterstates (out of distribution). The continuations are
  Builder's own. This is development data.

## Graph representation (G1, G2)

The board as a graph: 19 hexes, 54 intersections and **72 road places as nodes**, plus player and global nodes
(`state_graph.py`). A 3-layer attention GNN reads it (`compression_graph.py`). The board layout is stored once per game and
only changes per turn, as small ints: the Base store is 24 MB, against 5.5 GB for the token/flat cache.
Training peaks at about 3 GB. Reports: `work/.../g1/REPORT.md`, `work/.../g2/REPORT.md`.

- **Prediction (G1):** test log loss .4607, against the set transformer's .4624 and HGB-56's .4646. That is a tie overall;
  the graph model is better than HGB-56 late in the game (−0.021 [−0.039, −0.004]). Readout attention is concentrated, unlike the
  token model's: 26–35 effective nodes of 149, with 0.3–0.5 of the mass on the observer's own player node. But the two seeds
  disagree on where the board attention goes, so there is no stable "what matters" map yet.
- **Decisions (G2):** the graph model separates every road (0 tied maxima, against 66 for the set transformer), yet
  **Δwin vs Builder is +0.002 [−0.013, +0.017]**. Paired against PLS-d2 it is **−0.027 [−0.052, −0.009]**.
- **Reading:** being able to *see* the difference between options is necessary but not sufficient. A model trained
  on turn-start outcomes learns which positions win, not which of two nearly identical afterstates is better.
  Road-to-road differences are tiny next to the noise in its labels. PLS-d2 wins because Builder's features already encode
  the useful direction (expansion and route potential). The fix this points to: train on afterstate
  pairs/differences (option A vs option B from the same position, labelled by paired continuations), not on turn-start rows.

## Pairwise afterstate training (G3)

A fresh training bank of 300 positions (board seeds 920000+, none shared with the eval bank) with 16 paired continuations per option.
Models were trained to rank the options inside each position with a Bradley–Terry loss on discordant continuations
(one option won, the other lost, same random numbers), then evaluated on the same 100-position bank. Report: `work/.../g3/REPORT.md`.

| model (as_is arm) | Δwin vs Builder [board CI] |
|---|---|
| graph, turn-start training (G2) | +0.001 [−0.014, +0.016] |
| graph, fine-tuned on pairs (G3) | +0.011 [−0.009, +0.036] |
| linear Builder-56, trained on pairs | **+0.028 [+0.006, +0.053]** |
| PLS d=2 on Builder-56 (M2b) | **+0.029 [+0.007, +0.054]** |

- Pairwise training moves the graph the right way (+0.010 vs G2, CI includes 0), but it stays **below the Builder-56 models**:
  −0.017 [−0.030, −0.006] against linear-56 trained the same way, and −0.018 against PLS-d2. The projected arm agrees.
- Linear-56 trained on pairs equals PLS-d2 (−0.001, same pick in 86% of positions): pairwise labels add nothing on top of
  Builder's features. Both find the same road effect.
- Reading: with ~240 training positions, a 144k-parameter graph model cannot learn what Builder's hand features already
  encode. The graph's attention is not the limit here; the data is. The graph also over-buys development cards (12–16
  picks at about −0.004 to −0.021 each).
- **For decisions, the best compression found is still two PLS numbers built from Builder's 56 features.**

## Robustness of compression (R1–R4, flat models)

Theory under test: compression barely changes *mean* decision quality but makes decisions more robust: less variance,
lighter tails. Arms: PLS d ∈ {2,4,8,16}, logistic-56, ridge-56 (λ tuned on val), L1 k ∈ {2,8}, raw 743-field logistic.
Report: `work/.../r/REPORT.md` (commit 8b566b7, 11 min, peak 2 GB). Δwin vs Builder on the 100-position bank, projected arm.

| test | finding | verdict |
|---|---|---|
| R1 sample size (25 → all games, 5 resamples) | PLS-d2 is the best mean at every n (+.019 at 25 games, +.029 at all); logistic-56 +.009 → +.026; raw −.022 → +.001. Ridge = PLS at n ≤ 100, worse at 200–800 | mean gain, not a variance gain (sd differences not detectable with 5 resamples) |
| R2 label noise (4/8/16 continuations, pairwise training) | PLS, logistic-56 and ridge flat at ≈ +.022–.028; raw ≈ +.007 | Builder-56 vs raw robust; 2 vs 56 dims no difference |
| R3 pick stability (50 bootstrap retrains) | turn-start training: PLS-d2 agreement .961 vs .820 (+.14 [+.09, +.19]), p5 +.026 vs +.016; raw .679. Pairwise training: no difference (≈ .80) | **supported** for turn-start training only |
| R4 tail risk (split-half oracle) | worst-10% regret: PLS-d2 .160, logistic-56 .197, raw .301. 56 vs raw CI excludes 0; 2 vs 56 leans PLS but CI includes 0 | supported for 56 vs raw; leaning for 2 vs 56 |

- **Reading:** the big robustness gain is **raw state → Builder-56**: better mean, lighter tails, and less sensitivity to small data.
  Going further to **2 PLS dimensions** buys **pick stability** (the same move across retrains) and a slightly better mean, under
  noisy turn-start labels. When the labels are pairwise and on-target, every Builder-56 model is equally stable.
  Ridge does not reproduce PLS's stability (val chose almost no penalty), so in this data the stability comes from
  compression itself, not from a generic penalty.
- So the theory's two halves split: "compression doesn't change the mean" is **false** here, since PLS-d2 is better at small n.
  "Compression adds robustness" is **true for stability**, and only when labels are noisy and off-target.
- Codex's review of the older files flagged a sklearn L1 configuration issue and Monopoly afterstates in the bank. Neither affects these
  results: sklearn 1.9 takes the L1 branch, and no bank position involves Monopoly.

## Robustness of graph compression (R part 2, provisional; superseded by converged R3 below)

Graph variants through the same harness (commit 2f99092, report `work/.../r-graph/REPORT.md`). R3/R4 used 10 bootstrap retrains
on 800 games, with pls_d2/logit_56 rerun on the same games. Projected arm:

| arm | mean Δwin | pick agreement | CVaR10 |
|---|---|---|---|
| g_full (3 layers) | +0.000 | .250 | .256 |
| g_bneck2 (2-number readout) | −0.008 | .216 | .302 |
| g_depth1 (1 layer) | −0.008 | .281 | .302 |
| g_b56 (Builder-56 into the global node) | +0.023 | .711 | .183 |
| g_b56_bneck2 | +0.022 | .728 | .195 |
| pls_d2 | +0.026 | .946 | .170 |
| logit_56 | +0.022 | .677 | .182 |

- Structural compression (bottleneck, depth 1) did **not** add stability, and its tails got heavier. Builder-56 inside the
  graph did; PLS-d2 is still the most stable at equal mean (agreement +.22 over g_b56_bneck2).
- **Caveat: under-trained.** Each graph fit got 450 steps × 64, about 4% of G1's training. Treat this as provisional until the
  converged rerun (overnight 2026-11-30 → 12-01, `work/.../r5/`).

## Overnight R5 + converged R3 (2026-12-01)

Chain from commit 761c727, finished 07:13 with every stage at exit 0. Report: `work/.../r5/REPORT.md`. This supersedes the provisional part-2 graph rows.

**Converged R3** (graph fits trained to val early stopping, 6 bootstrap retrains on 800 games; projected arm):

| arm | mean Δwin | pick agreement | CVaR10 |
|---|---|---|---|
| g_full | +0.008 | .373 | .224 |
| g_bneck2 (2-number readout) | +0.013 | .465 | .224 |
| g_depth1 | +0.001 | .296 | .273 |
| g_b56_bneck2 | +0.019 | .598 | .204 |
| pls_d2 | **+0.027** | **.941** | **.167** |
| logit_56 | +0.022 | .655 | .178 |

- Once trained properly, **bandwidth compression in the graph adds stability**: bottleneck-2 vs full gives +.09 agreement [+.05, +.14]
  at an equal mean. This reverses the under-trained part-2 result. **Locality compression (1 layer) loses stability** (−.08).
  PLS-d2 is again the most stable and has the best mean.

**R5a, opponent shift** (train on bbb, test on bwr = Builder + weighted + random seats). bwr labels are easy, because the Builder seat nearly always wins,
so the absolute log loss falls for every arm. Compare arms on bwr log loss directly:
- raw 743 fields .347 against logistic-56 .087: the raw model is **not** robust to the new opponents (−.26 [−.30, −.22]).
- **Compression beyond Builder-56 hurts under shift:** PLS-d2 .146 against logistic-56 .087 (+.059 [+.056, +.061]); g_bneck2 against g_full +.053.
  The two dimensions PLS keeps are the ones that predict Builder-vs-Builder outcomes, so they miss what separates weak opponents.
- Graph-arm differences on bwr are the same size as the **seed** difference (G1 s1 − s0 = −.046), so the graph pairs are inconclusive.

**R5b, cross-mode transfer of the Base-trained graph** (≤ 800 games per mode; zero-shot uses an intercept recalibration):
- Zero-shot transfer is weak. It never beats the mode's own-VP logistic. Against a constant it gains .04 on C&K (CI includes 0), and on Seafarers
  g_full is *worse* than a constant (+.070).
- **The 1-layer graph transfers best in all three modes:** C&K .515 against .524 for g_full, Seafarers .530 against .631, combined .459 against .513 (the last is
  −.095 against a constant [−.150, −.044]). That fits the locality argument: a smaller receptive field carries fewer Base-specific patterns.
  This is one seed, with no paired CI.
- Fine-tuning from Base beats scratch only on Seafarers at n = 640 (g_full −.032, depth1 −.030, CI excludes 0); elsewhere it is ≈ 0.
  Only 34 of 144 curve fits finished (1 seed; n = 100/640), so there is no small-n curve.

**Synthesis for the theory.**
1. Compression reduces **variance**: decisions are more stable across data resamples at an equal or better mean. This is supported for PLS-d2 over
   logistic-56 and for the graph bottleneck over the full graph.
2. Compression does **not** buy robustness to **shift** by itself. Under the opponent shift, the most compressed models lose most, because the
   dropped directions matter in the new distribution. That is the bias term of the bound, as predicted when the shift moves signal into
   dropped dimensions. The robust step is raw → Builder-56, which removes noisy, non-transferable fields.
3. Different kinds of compression transfer differently: locality (1 layer) transfers best across modes but is the least stable within Base.
   Bandwidth (bottleneck) is the reverse.

## Next steps

1. Rerun M1d on C&K, Seafarers and combined with ≤ 800 games each, to see what matters per mode.
2. The road effect held at n = 100, so it suggests a Builder tweak: value road-vs-end-turn afterstates with PLS-d2 / logistic-56,
   and test it in play, head to head, through the experiments framework. Needs approval.
3. Graph line (G1–G3) parked: it fixes ties and pairwise training helps a little, but it loses to Builder-56. Reopening it
   would need about 10x more pairwise positions (≥ 3,000, ~15 h on 3 cores) or Builder-56 features added to the graph's
   player/global nodes. Neither is worth it before the road tweak (2) is tested in play.
