# State compression for decision making — interim note (2026-11-30)

Spec: `docs/superpowers/specs/2026-11-30-state-compression-design.md` (with the Codex-review revision).
Branch `state-compression`. Run outputs live under `work/state-compression-20261130/` (not in git):
`m1a/`, `m1c/`, `m2b/`, `m1d/`, `bank/`, `data/`.

**Status:** Base milestone 1 is done, and so is the decision test (M2b) on the full 100-position bank. The expansion runs (M1d) are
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

## Next steps

1. Rerun M1d on C&K, Seafarers and combined with ≤ 800 games each, to see what matters per mode.
2. The road effect held at n = 100, so it suggests a Builder tweak: value road-vs-end-turn afterstates with PLS-d2 / logistic-56,
   and test it in play, head to head, through the experiments framework. Needs approval.
3. If attention is revisited, add edge tokens and train on afterstate pairs (option A vs option B), not on
   turn-start rows.
