# State compression for decision making — interim note (2026-11-30)

Spec: `docs/superpowers/specs/2026-11-30-state-compression-design.md` (with the Codex-review revision).
Branch `state-compression`. Run outputs live under `work/state-compression-20261130/` (not in git):
`m1a/`, `m1c/`, `m2b/`, `m1d/`, `bank/`, `data/`.

**Status:** Base milestone 1 is done. The decision test (M2b) is partial, at 30 of 100 positions. The expansion runs (M1d) are
paused: the C&K fit hit a memory limit and was stopped, and its rerun with smaller samples is ready.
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

## Decisions, not predictions (M2b, partial)

The decision bank holds Base positions on fresh boards. At each position the mover has at least 3 options. Every option is valued by 64 paired
continuations, with opponents' hidden cards re-dealt each time. Each model picks the option it values highest, and is scored
by the win difference between its pick and Builder's pick.

Partial results, 30 positions. CIs are optimistic, because positions come two per game.

| model | Δ win vs Builder's pick |
|---|---|
| PLS d=2 on Builder-56 | +0.058 [+0.008, +0.128] |
| logistic on Builder-56 | +0.048 [+0.001, +0.117] |
| boosted trees on Builder-56 | +0.042 [−0.006, +0.113] |
| set transformer (raw tokens) | +0.019 [−0.040, +0.094] |
| raw L1 k=8 / VP margin | −0.018 |

- The gain comes almost entirely from roads. Builder ends its turn in 43% of these positions, and a road is
  the best option in 25 of 30.
- **Lesson:** the raw-token encoder has no per-edge (road) tokens, only per-player route summaries. Raw models
  therefore cannot tell one road from another: they tie in 21–25 of 30 positions. A representation can predict the
  winner as well as anything else and still be blind to the differences a decision needs. Compression for
  decisions has to keep *what differs between the options*, not only what predicts the outcome.

## Next steps

1. Rerun M2b on the full bank (100 positions) once it finishes.
2. Rerun M1d on C&K, Seafarers and combined with ≤ 800 games each, to see what matters per mode.
3. If the road effect holds at n = 100, it suggests a Builder tweak: value road afterstates with PLS-d2 / logistic-56.
   Test it in play, head to head, through the experiments framework.
4. If attention is revisited, add edge tokens and train on afterstate pairs (option A vs option B), not on
   turn-start rows.
