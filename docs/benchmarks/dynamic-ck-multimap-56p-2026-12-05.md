# Dynamic Objectives & Search on Cities & Knights, Combined, 5–6 Players and Extra Seafarers Maps — 2026-12-05

## Executive Summary

The overnight campaign ran **25 standardized `catan_engine.experiments` specs, 4,890 games** (C&K 1,860 · Combined 1,750 · Base 5–6p + Seafarers extra maps 1,280) between `2026-12-04 22:22` and `23:02 UTC` on 6 workers.

**Integrity:** every run reports **`0` errored, `0` truncated, `0` warnings**, and all box scores are `ok` with 0 card-attribution or waterfall mismatches. `experiments ledger --check` reports **`0` shared boards for the candidate in all 25 specs** (every spec `fresh`). Every run is `status: exploratory`, because it was produced from commit `2ef76fc` with 32 dirty `src/` paths and uncommitted spec files. Treat these as development evidence, not holdout verdicts.

`*` marks a board-clustered 95% bootstrap CI (5,000 draws) that excludes 0. Win diffs are candidate minus reference on per-seat win rate.

### Headline findings

1. **Search over the regime-gated Builder is the result that holds up.**
   - `ck_dynamic_search` beat `ck_carbon` at every player count tested: **`+14.4pp*` (3p), `+11.2pp*` (4p), `+9.4pp*` (6p)**.
   - `base_dynamic_search` beat `base_carbon` at **`+9.2pp*` (5p)** and **`+7.4pp*` (6p)**.
   - `combined_dynamic_search` was positive in all 3 cells (`+5.0pp` NS 4p, `+6.7pp` TTD 4p, `+5.0pp` NS 6p), but none is significant at 60 boards.
   - `seafarers_dynamic_puct` at 6p NS is null (`+0.6pp`).
2. **No selected search uses a learned leaf value, but the rule is weaker than "always crushes."** All four Tier-3 checkpoints selected `use_ck_value=False` or `mlp_alpha=0`.
   - **Combined:** every configuration that blended in the `V_ck` leaf value had negative excess at SHA Rung 1 (mean `-8.1pp`, versus `+7.3pp` for unblended search). The blend was also about 2.8× slower at p95 on average (`235.3` vs `84.8 ms`).
   - **C&K:** the blend was competitive (Rung 2: `+7.7pp` blended versus `+9.0pp` for the winner) but cost **2.4× p95 latency** (`111.4` vs `46.6 ms`).
   - `V_ck` was trained only on Base C&K 4p, so on Combined it is out of distribution (audit bug 7).
3. **Tier-1 regime objectives alone are small at 3–4p, and their validation gains did not replicate on fresh boards.**
   - Validation excess was `+4.97pp` (C&K) and `+4.75pp` (Combined).
   - Fresh C&K head-to-head: `-3.3pp` (3p) and `+1.0pp` (4p). Fresh Combined: `-0.4pp` (NS 4p), `-2.5pp` (TTD), `+3.0pp` (Oceania), `+1.5pp` (NS 3p). None is significant.
   - Same-board paired against Carbon v2, `ck_dynamic` gains **`+3.3pp*`** over `ck_carbon`. `combined_dynamic` is flat (`-1.3pp` NS, `+0.7pp` Fog).
   - At **5–6p** Tier-1 is larger: C&K **`+5.8pp`** (5p, CI touches 0) and **`+5.2pp*`** (6p), Combined NS 6p **`+5.8pp`** (CI touches 0). Disaster-loss rate falls by `7–13pp*`. This is where `SmartSetup` hands setup to the dynamic body's Ore/Grain/Wool floor, so setup and play effects are mixed.
4. **`seafarers_dynamic` transfers zero-shot to two unseen maps.** It was tuned only on New Shores and Four Islands panels, yet beat `seafarers_carbon` by **`+8.5pp*` on Through the Desert** and **`+8.5pp*` on Fog Islands**, with comebacks `+7.8pp*` / `+7.3pp*` and lead conversion at R12 `+11.7pp*` / `+11.8pp*`. Oceania (`+2.5pp`) and 6p Four Islands (`+1.1pp`) are not significant.

**`early_city_shield` did not fix `early_city_wipe` at 3–4p.** In C&K 4p it is still `39.6%` of `ck_dynamic` losses versus `41.9%` for `ck_carbon`; on Combined Oceania it is `51.0%` vs `52.6%`. It fell sharply only at 5–6p (C&K 5p: `24.8%` vs `34.8%` of seat-games; Combined NS 6p: `19.1%` vs `34.0%`). That points at the setup floor as the active ingredient, not the in-game shield.

---

## 1. Learned 8D Regime Vectors & Tier-3 SHA Tuning

### 1a. Tier-1 regime vectors (`theta`)

Tuning was CMA-ES with 6 generations × 10 candidates. Fitness was `win_excess + 0.06·vp_margin_norm + 0.04·blowout − 0.08·disaster − 0.002·|θ|²`. The winner was selected on validation-panel mean win excess and was never allowed to fall below θ = 0. The Base and Seafarers 6D columns are from the [2026-12-04 report](file:///home/meta_arcuz/code/catan/docs/benchmarks/dynamic-objectives-depth-2026-12-04.md), for context.

| Regime Gate | Bounds | C&K [`dynamic-ck-v1.json`](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-ck-v1.json) | Combined [`dynamic-combined-v1.json`](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-combined-v1.json) | Base (12-04) | Seafarers (12-04) | Interpretation |
|---|---|---:|---:|---:|---:|---|
| `closing_focus` (θ0) | [-2, 2] | `+0.010` | `+0.35` | `+0.302` | `+0.196` | C&K CMA-ES switched it off. Metropolis VP already closes C&K games. |
| `comeback_swing` (θ1) | [-2, 2] | `+0.025` | `+0.55` | `+0.279` | `+0.697` | Off in C&K. There is no Largest Army, and Longest Road is a minor C&K swing award. |
| `comeback_engine` (θ2) | [-2, 2] | `+0.296` | `+0.25` | `-0.549` | `+0.008` | Opposite sign to Base: when trailing in C&K, investing in the city-improvement engine pays. |
| `award_lock` (θ3) | [-2, 2] | `+0.144` | `+0.50` | `-0.625` | `+0.587` | Mild protection of Defender and Longest Road. |
| `saturation_pivot` (θ4) | [-2, 2] | `+0.302` | `+0.85` | `+0.523` | `+2.000` | Positive in all four modes. Pivot to cities and improvements once sites saturate. |
| `hand_risk_tempo` (θ5) | **[-0.1, 2]** | `+0.185` | `+0.25` | `-0.823` | `-0.555` | Clamped. Both C&K winners are *more* discard-averse, unlike Base and Seafarers (see below). |
| `early_city_shield` (θ6) | [-0.2, 2] | `+0.227` | `+0.70` | — | — | Knight tempo before the first barbarian attack, plus the setup Ore/Grain/Wool floor. |
| `metropolis_lock` (θ7) | [-1, 2] | **`+0.461`** | `+0.65` | — | — | The largest C&K weight: L3→L4/L5 urgency when a Metropolis is contestable. |

How each winner was selected (validation summaries inside each checkpoint):

| Checkpoint | Winner | Val Games | θ=0 Excess | Prior Excess | CMA Mean | Winner Excess | Winner City-Wipe / Disaster (θ=0) |
|---|---|---:|---:|---:|---:|---:|---|
| `dynamic-ck-v1` | `gen_best3_g1` (a gen-1 CMA-ES sample) | 318 | `+1.25pp` | `+1.81pp` | `+1.04pp` | **`+4.97pp`** | `25.8%` / `42.1%` (`29.6%` / `48.7%`) |
| `dynamic-combined-v1` | **`prior`** (`DEFAULT_PRIOR_CK`, hand-set) | 284 | `0.00pp` | **`+4.75pp`** | `+2.64pp` | **`+4.75pp`** | `26.4%` / `47.5%` (`34.2%` / `52.8%`) |

**Why the `hand_risk_tempo >= -0.1` clamp behaved cleanly:**
- Base Tier 1 drifted to `θ5 = -0.82` and raised `discard_coercion_bleed`.
- Both C&K checkpoints sit inside the bound at positive values (`+0.185`, `+0.25`). Tier-1 discard volume did not rise in any fresh run: C&K Δ discarded cards `-0.22` (3p), `+0.10` (4p), `-0.21` (5p), `+0.02` (6p); Combined `-0.55` (NS 4p), `-0.665` (TTD), `-0.63*` (NS 6p); paired versus Carbon on Fog `-0.89*`.
- One caveat: losses tagged `discard_coercion_bleed` still rose for `ck_dynamic` at 3p/4p/6p (`14.4%` vs `10.8%`, `19.2%` vs `15.0%`, `19.1%` vs `15.7%` of seat-games). Primary loss tags are exclusive, so some losses that used to be tagged city-wipe are now tagged bleed.

**Did `DEFAULT_PRIOR_CK` "generalize 5/5" on Combined?** Only on the validation panels.
- The prior was positive on all 5 panels: Fog `+1.7`, NS 3p `+8.3`, NS 4p `+6.3`, Oceania `+4.2`, TTD `+3.3pp`. Those panels have 36–80 games each, and no CMA-ES candidate beat it (best `+4.36pp`), so it shipped.
- On fresh standardized boards it did **not** generalize at 3–4p: NS 4p `-0.4pp`, TTD `-2.5pp`, Oceania `+3.0pp`, NS 3p `+1.5pp`. Its only clear effect is at 6p (Section 3).
- The C&K winner shows the same winner's curse. One standard error of a 318-game validation win rate is about `2.5pp`, so a `+3.7pp` margin over θ = 0 is weak evidence for its ranking.

### 1b. Tier-3 Successive-Halving (SHA) tuning of `DynamicCKSearchV3`

`search_margin > 0` enables a fast path: the Builder's move is returned without running PUCT when it beats the runner-up safe action by more than the margin.

**C&K** ([`dynamic-ck-search-v1.json`](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-ck-search-v1.json); Rung 1 = C&K 3p + 4p, Rung 2 = 3p + 4p + 6p; winner in bold):

| Rung | Config | `use_ck_value` (weight) | `search_margin` | Games | Win Excess | Blowout | Disaster | City-Wipe | Fast-Path Rate | p50 / p95 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`i24_d4_c40_nov_m1.5`** | False | 1.5 | 100 | +11.6pp | 25.0% | 41.0% | 27.0% | 32.9% | 6.9 / 41.5 |
| 1 | `i48_d4_c28_v35_m1.5` | **True** (0.35) | 1.5 | 100 | +6.8pp | 22.0% | 42.0% | 24.0% | 31.8% | 7.6 / 115.1 |
| 1 | `i32_d4_c28_nov_m0` | False | 0.0 | 100 | +3.6pp | 20.0% | 41.0% | 27.0% | 0.0% | 8.3 / 52.9 |
| 1 | `i32_d4_c28_v20_m3` | **True** (0.2) | 3.0 | 100 | +3.6pp | 18.0% | 42.0% | 21.0% | 22.5% | 8.1 / 109.8 |
| 1 | `no_search` | — (no search) | — | 100 | +2.8pp | 18.0% | 44.0% | 22.0% | — | 0.4 / 1.4 |
| 1 | `i24_d3_c22_v20_m0` | **True** (0.2) | 0.0 | 100 | +0.6pp | 13.0% | 36.0% | 24.0% | 0.0% | 23.6 / 113.9 |
| 1 | `i48_d3_c22_v50_m3` | **True** (0.5) | 3.0 | 100 | -2.1pp | 14.0% | 47.0% | 23.0% | 20.9% | 8.9 / 109.0 |
| 1 | `i32_d4_c28_v35_m0` | **True** (0.35) | 0.0 | 100 | -3.5pp | 13.0% | 39.0% | 21.0% | 0.0% | 20.8 / 125.9 |
| 1 | `i32_d3_c40_v50_m0` | **True** (0.5) | 0.0 | 100 | -6.1pp | 9.0% | 39.0% | 20.0% | 0.0% | 23.1 / 121.5 |
| 2 | **`i24_d4_c40_nov_m1.5`** | False | 1.5 | 236 | +9.0pp | 17.8% | 36.9% | 22.5% | 32.4% | 7.1 / 46.6 |
| 2 | `i48_d4_c28_v35_m1.5` | **True** (0.35) | 1.5 | 236 | +7.7pp | 11.9% | 36.4% | 22.9% | 30.4% | 8.4 / 111.4 |
| 2 | `i32_d4_c28_nov_m0` | False | 0.0 | 236 | +5.2pp | 14.8% | 41.5% | 23.7% | 0.0% | 9.1 / 58.5 |
| 2 | `no_search` | — (no search) | — | 236 | -1.8pp | 11.4% | 40.3% | 25.0% | — | 0.4 / 1.6 |

**Combined** ([`dynamic-combined-search-v1.json`](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-combined-search-v1.json); Rung 1 = NS 4p + TTD 4p, Rung 2 = NS 3p + NS 4p + TTD 4p):

| Rung | Config | `use_ck_value` (weight) | `search_margin` | Games | Win Excess | Blowout | Disaster | City-Wipe | Fast-Path Rate | p50 / p95 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **`i32_d4_c40_nov_m3`** | False | 3.0 | 80 | +8.9pp | 20.0% | 42.5% | 23.8% | 22.5% | 11.2 / 91.6 |
| 1 | `i24_d3_c28_nov_m1.5` | False | 1.5 | 80 | +8.3pp | 17.5% | 45.0% | 25.0% | 36.9% | 11.0 / 70.7 |
| 1 | `no_search` | — (no search) | — | 80 | +5.7pp | 13.8% | 46.2% | 25.0% | — | 0.5 / 2.6 |
| 1 | `i32_d4_c28_nov_m0` | False | 0.0 | 80 | +4.7pp | 21.2% | 42.5% | 27.5% | 0.0% | 13.5 / 92.2 |
| 1 | `i32_d3_c28_v35_m1.5` | **True** (0.35) | 1.5 | 80 | -4.7pp | 12.5% | 36.2% | 20.0% | 34.7% | 13.2 / 225.6 |
| 1 | `i32_d4_c28_v35_m0` | **True** (0.35) | 0.0 | 80 | -7.8pp | 7.5% | 47.5% | 20.0% | 0.0% | 47.2 / 263.2 |
| 1 | `i24_d3_c28_v35_m1.5` | **True** (0.35) | 1.5 | 80 | -7.8pp | 10.0% | 36.2% | 20.0% | 34.7% | 12.5 / 203.3 |
| 1 | `i24_d4_c40_v35_m0` | **True** (0.35) | 0.0 | 80 | -8.9pp | 10.0% | 47.5% | 20.0% | 0.0% | 43.1 / 219.2 |
| 1 | `i32_d4_c40_v35_m3` | **True** (0.35) | 3.0 | 80 | -11.5pp | 8.8% | 50.0% | 12.5% | 23.1% | 26.0 / 264.9 |
| 2 | **`i32_d4_c40_nov_m3`** | False | 3.0 | 196 | +12.5pp | 25.5% | 36.2% | 21.4% | 23.4% | 10.4 / 81.6 |
| 2 | `i24_d3_c28_nov_m1.5` | False | 1.5 | 196 | +9.6pp | 23.5% | 37.8% | 15.8% | 35.9% | 10.4 / 68.6 |
| 2 | `no_search` | — (no search) | — | 196 | +7.1pp | 21.4% | 45.9% | 24.0% | — | 0.5 / 2.2 |
| 2 | `i32_d4_c28_nov_m0` | False | 0.0 | 196 | +6.5pp | 19.9% | 37.8% | 17.3% | 0.0% | 13.6 / 93.4 |

What the SHA tables show:
- **`use_ck_value`:**
  - Combined Rung 1: all 5 blended configs were negative (best `-4.7pp`; mean `-8.1pp`, versus `+7.3pp` for the 3 unblended). None reached Rung 2.
  - C&K Rung 1: blended configs averaged `-0.1pp` (n = 6), versus `+7.6pp` unblended (n = 2). The one blended config to reach Rung 2 came second (`+7.7pp` vs `+9.0pp`).
  - In the 4 like-for-like pairs that differ only in the value flag, the unblended version won every time.
- **Fast-path savings:**
  - C&K winner (`margin = 1.5`): fast path on `32.4%` of decisions at Rung 2. Latency `7.1 / 46.6 ms` (p50 / p95), versus `9.1 / 58.5 ms` with `margin = 0`, and it scored higher (`+9.0` vs `+5.2pp`).
  - Combined winner (`margin = 3.0`): fast path on `23.4%`. Latency `10.4 / 81.6 ms`, versus `13.6 / 93.4 ms` with `margin = 0` (`+12.5` vs `+6.5pp`).
- **Search versus no search:** the C&K winner is `+10.8pp` over the no-search reference at Rung 2 (`+9.0` vs `-1.8pp`). The Combined winner is `+5.4pp` over it (`+12.5` vs `+7.1pp`).

---

## 2. Complete 25-Spec Standardized Results

All runs used `domestic_trade: false`, `turn_rule: paired`, `seating: all_rotations`, `backend: rust`, random boards, 1 dice stream per board, and `analysis.dynamics: true`. Diffs are candidate minus reference. Blowout and disaster are rates per seat-game; comeback is the win rate after trailing by ≥2 VP. Fair share differs by player count (3p `33.3%`, 4p `25%`, 5p `20%`, 6p `16.7%`).

### Track 1 — Cities & Knights (3p–6p, Base map, 13 VP)

| Spec | Mode | Games (Boards) | Lineup | Cand WR [95% CI] | Ref WR [95% CI] | H2H Diff [95% CI] | Δ Mean VP | Δ Blowout (+4 VP) | Δ Comeback (≥2 VP) | Δ Disaster Loss | Report |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---|
| `dynamic-ck3p-dynamics` | Base 3p C&K | 360 (120) | `ck_dynamic` ×1 vs `ck_carbon` ×2 | 31.1% [28.1, 34.2] | 34.4% [32.9, 36.0] | -3.3pp [-7.9, +1.2] | +0.13 | -1.1pp | -4.2pp | -4.0pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck3p-dynamics/DYNAMICS.md) |
| `dynamic-ck3p-search-dynamics` | Base 3p C&K | 240 (80) | `ck_dynamic_search` ×1 vs `ck_carbon` ×2 | 42.9% [37.5, 48.3] | 28.5% [25.8, 31.2] | +14.4pp* [+6.2, +22.5] | +0.96* | +7.3pp* | +5.1pp | -8.8pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck3p-search-dynamics/DYNAMICS.md) |
| `dynamic-ck4p-paired-dynamics` | Base 4p C&K | 300 (150) | `ck_dynamic` ×2 vs `ck_room_builder_full` ×2 | 31.2% [28.5, 33.8] | 18.8% [16.2, 21.5] | +12.3pp* [+7.0, +17.7] | +0.65* | +6.7pp* | +9.8pp* | -3.5pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck4p-paired-dynamics/DYNAMICS.md) |
| `dynamic-ck4p-2v2-dynamics` | Base 4p C&K | 300 (150) | `ck_dynamic` ×2 vs `ck_carbon` ×2 | 25.5% [23.2, 27.8] | 24.5% [22.2, 26.8] | +1.0pp [-3.7, +5.7] | +0.20 | +1.0pp | -0.4pp | -0.7pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck4p-2v2-dynamics/DYNAMICS.md) |
| `dynamic-ck4p-search-2v2-dynamics` | Base 4p C&K | 160 (80) | `ck_dynamic_search` ×2 vs `ck_carbon` ×2 | 30.6% [27.2, 33.8] | 19.4% [16.2, 22.8] | +11.2pp* [+4.4, +17.5] | +0.99* | +7.5pp* | +7.8pp* | -9.4pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck4p-search-2v2-dynamics/DYNAMICS.md) |
| `dynamic-ck5p-paired-dynamics` | Base 5p C&K | 200 (40) | `ck_dynamic` ×2 vs `ck_carbon` ×3 | 23.5% [20.0, 27.0] | 17.7% [15.3, 20.0] | +5.8pp [+0.0, +11.7] | +0.64* | +2.1pp | +2.7pp | -9.3pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck5p-paired-dynamics/DYNAMICS.md) |
| `dynamic-ck6p-3v3-dynamics` | Base 6p C&K | 180 (90) | `ck_dynamic` ×3 vs `ck_carbon` ×3 | 19.3% [17.0, 21.7] | 14.1% [11.7, 16.3] | +5.2pp* [+0.7, +10.0] | +0.77* | +2.6pp | +3.4pp | -7.4pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck6p-3v3-dynamics/DYNAMICS.md) |
| `dynamic-ck6p-search-3v3-dynamics` | Base 6p C&K | 120 (60) | `ck_dynamic_search` ×3 vs `ck_carbon` ×3 | 21.4% [18.6, 23.9] | 11.9% [9.4, 14.7] | +9.4pp* [+3.9, +14.4] | +1.30* | +4.7pp* | +4.4pp | -14.4pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck6p-search-3v3-dynamics/DYNAMICS.md) |

### Track 2 — Combined Seafarers + C&K (3p / 4p / 6p across NS, Fog, TTD, Oceania)

| Spec | Mode | Games (Boards) | Lineup | Cand WR [95% CI] | Ref WR [95% CI] | H2H Diff [95% CI] | Δ Mean VP | Δ Blowout (+4 VP) | Δ Comeback (≥2 VP) | Δ Disaster Loss | Report |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---|
| `dynamic-combined3p-ns-dynamics` | NS 3p | 300 (100) | `combined_dynamic` ×1 vs `combined_carbon` ×2 | 34.3% [30.7, 38.3] | 32.8% [30.8, 34.7] | +1.5pp [-4.0, +7.5] | +0.04 | +0.8pp | -1.1pp | -1.7pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined3p-ns-dynamics/DYNAMICS.md) |
| `dynamic-combined4p-ns-paired-dynamics` | NS 4p | 150 (75) | `combined_dynamic` ×2 vs `combined_all_fixes` ×2 | 33.0% [29.3, 36.3] | 17.0% [13.7, 20.7] | +16.0pp* [+8.7, +22.7] | +1.68* | +11.3pp* | +11.5pp* | -16.7pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-ns-paired-dynamics/DYNAMICS.md) |
| `dynamic-combined4p-fog-paired-dynamics` | Fog 4p | 150 (75) | `combined_dynamic` ×2 vs `combined_all_fixes` ×2 | 31.3% [28.0, 35.0] | 18.7% [15.0, 22.0] | +12.7pp* [+6.0, +20.0] | +1.54* | +10.7pp* | +8.7pp* | -14.7pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-fog-paired-dynamics/DYNAMICS.md) |
| `dynamic-combined4p-ns-2v2-dynamics` | NS 4p | 240 (120) | `combined_dynamic` ×2 vs `combined_carbon` ×2 | 24.8% [22.1, 27.5] | 25.2% [22.5, 27.9] | -0.4pp [-5.8, +5.0] | +0.08 | +2.5pp | +0.6pp | -1.0pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-ns-2v2-dynamics/DYNAMICS.md) |
| `dynamic-combined4p-search-ns-2v2-dynamics` | NS 4p | 120 (60) | `combined_dynamic_search` ×2 vs `combined_carbon` ×2 | 27.5% [22.9, 32.1] | 22.5% [17.9, 27.1] | +5.0pp [-4.2, +14.2] | +0.68 | +2.1pp | +3.9pp | -7.9pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-search-ns-2v2-dynamics/DYNAMICS.md) |
| `dynamic-combined4p-ttd-2v2-dynamics` | TTD 4p | 200 (100) | `combined_dynamic` ×2 vs `combined_carbon` ×2 | 23.8% [20.5, 26.8] | 26.2% [23.2, 29.5] | -2.5pp [-9.0, +3.5] | -0.09 | -2.0pp | -3.1pp | -1.0pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-ttd-2v2-dynamics/DYNAMICS.md) |
| `dynamic-combined4p-search-ttd-2v2-dynamics` | TTD 4p | 120 (60) | `combined_dynamic_search` ×2 vs `combined_carbon` ×2 | 28.3% [23.8, 32.9] | 21.7% [17.1, 26.2] | +6.7pp [-2.5, +15.8] | +1.06* | +6.2pp | +4.8pp | -12.1pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-search-ttd-2v2-dynamics/DYNAMICS.md) |
| `dynamic-combined4p-oceania-2v2-dynamics` | Oceania 4p | 200 (100) | `combined_dynamic` ×2 vs `combined_carbon` ×2 | 26.5% [23.5, 29.5] | 23.5% [20.5, 26.5] | +3.0pp [-3.0, +9.0] | +0.18 | +0.5pp | +4.8pp | -1.2pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-oceania-2v2-dynamics/DYNAMICS.md) |
| `dynamic-combined6p-ns-3v3-dynamics` | NS 6p | 150 (75) | `combined_dynamic` ×3 vs `combined_carbon` ×3 | 19.6% [16.7, 22.4] | 13.8% [10.9, 16.7] | +5.8pp [+0.0, +11.6] | +1.10* | +4.0pp | +3.2pp | -12.9pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined6p-ns-3v3-dynamics/DYNAMICS.md) |
| `dynamic-combined6p-search-ns-3v3-dynamics` | NS 6p | 120 (60) | `combined_dynamic_search` ×3 vs `combined_carbon` ×3 | 19.2% [16.1, 22.2] | 14.2% [11.1, 17.2] | +5.0pp [-1.1, +11.1] | +1.35* | +3.9pp | +2.6pp | -12.2pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined6p-search-ns-3v3-dynamics/DYNAMICS.md) |

The two paired specs use `combined_all_fixes` as the reference, which is weaker than Carbon. Read them through the paired table below, not as gains over Carbon.

### Track 3 — Base 5–6p Search & Seafarers Extra Maps / 6p

| Spec | Mode | Games (Boards) | Lineup | Cand WR [95% CI] | Ref WR [95% CI] | H2H Diff [95% CI] | Δ Mean VP | Δ Blowout (+4 VP) | Δ Comeback (≥2 VP) | Δ Disaster Loss | Report |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---|
| `dynamic-base5p-search-dynamics` | Base 5p | 200 (40) | `base_dynamic_search` ×2 vs `base_carbon` ×3 | 25.5% [21.2, 29.5] | 16.3% [13.7, 19.2] | +9.2pp* [+2.1, +15.8] | +0.43* | +2.6pp | +9.8pp* | -1.0pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-base5p-search-dynamics/DYNAMICS.md) |
| `dynamic-base6p-search-3v3-dynamics` | Base 6p | 180 (90) | `base_dynamic_search` ×3 vs `base_carbon` ×3 | 20.4% [18.0, 22.8] | 13.0% [10.6, 15.4] | +7.4pp* [+2.6, +12.2] | +0.38* | +0.7pp | +6.6pp* | -0.6pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-base6p-search-3v3-dynamics/DYNAMICS.md) |
| `dynamic-seafarers4p-ttd-2v2-dynamics` | TTD 4p | 200 (100) | `seafarers_dynamic` ×2 vs `seafarers_carbon` ×2 | 29.2% [27.0, 31.5] | 20.8% [18.5, 23.0] | +8.5pp* [+4.0, +13.0] | +0.65* | +3.2pp | +7.8pp* | -8.0pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-ttd-2v2-dynamics/DYNAMICS.md) |
| `dynamic-seafarers4p-fog-2v2-dynamics` | Fog 4p | 200 (100) | `seafarers_dynamic` ×2 vs `seafarers_carbon` ×2 | 29.2% [27.3, 31.2] | 20.8% [18.8, 22.8] | +8.5pp* [+4.5, +12.5] | +0.40* | +2.0pp | +7.3pp* | -2.8pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-fog-2v2-dynamics/DYNAMICS.md) |
| `dynamic-seafarers4p-oceania-2v2-dynamics` | Oceania 4p | 200 (100) | `seafarers_dynamic` ×2 vs `seafarers_carbon` ×2 | 26.2% [24.2, 28.2] | 23.8% [21.8, 25.8] | +2.5pp [-1.5, +6.5] | +0.12 | -0.8pp | +2.2pp | +2.0pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-oceania-2v2-dynamics/DYNAMICS.md) |
| `dynamic-seafarers6p-sixislands-3v3-dynamics` | Four Islands 6p | 180 (90) | `seafarers_dynamic` ×3 vs `seafarers_carbon` ×3 | 17.2% [15.2, 19.3] | 16.1% [14.1, 18.1] | +1.1pp [-3.0, +5.2] | +0.30* | -1.1pp | +2.6pp | -5.9pp* | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers6p-sixislands-3v3-dynamics/DYNAMICS.md) |
| `dynamic-seafarers6p-puct-ns-3v3-dynamics` | NS 6p | 120 (60) | `seafarers_dynamic_puct` ×3 vs `seafarers_carbon` ×3 | 16.9% [14.2, 19.7] | 16.4% [13.6, 19.2] | +0.6pp [-5.0, +6.1] | +0.23 | +0.6pp | -1.1pp | -4.4pp | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers6p-puct-ns-3v3-dynamics/DYNAMICS.md) |

`dynamic-seafarers6p-sixislands-3v3` runs the **Four Islands** scenario at 6p, despite its name.

### Paired game-by-game comparison against Carbon v2 (same boards, same seats, same reference)

Each row pairs the candidate run (A) with the Carbon v2 run (B) on the same board seeds (`2026120401/02/03`) and the same reference arm. Outcomes and CIs come from each run's `paired_vs_carbon/DYNAMICS.md` (linked in the last column). The comeback and `early_city_wipe` columns are aggregate A-versus-B rates computed from the two runs' `dynamics.json`, without a paired CI.

| Pair (A vs B) | Seat-Games | A Won / B Lost | A Lost / B Won | Both Won / Both Lost | Win Diff [95% CI] | Margin When Both Won | Δ VP | Δ Disaster | Δ Discards | Comeback ≥2 VP (A / B) | `early_city_wipe` share of losses (A / B) | Report |
|---|---:|---:|---:|---|---|---|---|---|---|---:|---:|---|
| `ck_dynamic` vs `ck_carbon` (C&K 4p, ref `ck_room_builder_full`) | 600 | **60** | 40 | 127 / 373 | **`+3.3pp*` [+0.7, +5.8]** | 4.03 vs 4.24 (`-0.21` [-0.54, +0.12]) | `+0.20` [-0.01, +0.41] | `-1.2pp` [-4.5, +2.2] | `-0.29` [-0.70, +0.11] | 22.3% / 17.9% (`+4.4pp`) | 39.7% / 43.4% | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-ck4p-paired-dynamics/paired_vs_carbon/DYNAMICS.md) |
| `combined_dynamic` vs `combined_carbon` (NS 4p, ref `combined_all_fixes`) | 300 | 38 | **42** | 61 / 159 | `-1.3pp` [-5.7, +3.0] | 5.57 vs 5.70 (`-0.13` [-0.94, +0.68]) | `+0.18` [-0.23, +0.58] | `+1.7pp` [-4.7, +8.3] | `-0.33` [-1.17, +0.50] | 23.4% / 25.9% (`-2.5pp`) | 35.8% / 46.2% | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-ns-paired-dynamics/paired_vs_carbon/DYNAMICS.md) |
| `combined_dynamic` vs `combined_carbon` (Fog 4p, ref `combined_all_fixes`) | 300 | **38** | 36 | 56 / 170 | `+0.7pp` [-3.7, +5.0] | 4.98 vs 5.57 (`-0.59` [-1.20, +0.00]) | `+0.18` [-0.12, +0.51] | `-3.0pp` [-7.7, +1.7] | **`-0.89*`** [-1.50, -0.29] | 21.4% / 19.8% (`+1.6pp`) | 51.0% / 55.8% | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-combined4p-fog-paired-dynamics/paired_vs_carbon/DYNAMICS.md) |

How to read the large paired numbers:
- `ck_dynamic`'s `+12.3pp*` over `ck_room_builder_full` breaks down as Carbon v2's own edge over that reference (`+5.7pp*` in the B run) plus a `+3.3pp*` same-board gain from the dynamic gates.
- On Combined, the `+16.0pp*` (NS) and `+12.7pp*` (Fog) are almost entirely Carbon v2's edge: Carbon alone scores `+18.7pp*` and `+11.3pp*` against `combined_all_fixes` on those boards.
- In both Combined pairs, `combined_dynamic` cut the `early_city_wipe` share of its losses (`-10.4pp` NS, `-4.8pp` Fog) without winning more games. Its wins are also slightly smaller.

---

## 3. Mechanistic Dynamics Analysis

### 3a. Did `early_city_shield` fix `early_city_wipe`?

| Run | Arm (cand / ref) | `early_city_wipe` primary share of losses | `early_city_wipe` losses per seat-game | Disaster-loss rate | Δ Disaster [95% CI] | `discard_coercion_bleed` losses per seat-game |
|---|---|---:|---:|---:|---|---:|
| C&K 3p | `ck_dynamic` / `ck_carbon` | 32.7% / 38.6% | 22.5% / 25.3% | 33.9% / 37.9% | -4.0pp* [-7.6, -0.6] | 14.4% / 10.8% |
| C&K 4p | `ck_dynamic` / `ck_carbon` | 39.6% / 41.9% | 29.5% / 31.7% | 44.0% / 44.7% | -0.7pp [-4.7, +3.0] | 19.2% / 15.0% |
| C&K 5p | `ck_dynamic` / `ck_carbon` | 32.4% / 42.3% | 24.8% / 34.8% | 41.0% / 50.3% | -9.3pp* [-16.2, -2.4] | 11.5% / 12.2% |
| C&K 6p | `ck_dynamic` / `ck_carbon` | 31.4% / 38.8% | 25.4% / 33.3% | 43.3% / 50.7% | -7.4pp* [-12.6, -2.0] | 19.1% / 15.7% |
| Comb NS 3p | `combined_dynamic` / `combined_carbon` | 29.4% / 34.5% | 19.3% / 23.2% | 42.3% / 44.0% | -1.7pp [-7.2, +3.5] | 12.7% / 13.8% |
| Comb NS 4p | `combined_dynamic` / `combined_carbon` | 36.8% / 40.4% | 27.7% / 30.2% | 48.5% / 49.6% | -1.0pp [-7.1, +4.8] | 19.4% / 20.2% |
| Comb TTD 4p | `combined_dynamic` / `combined_carbon` | 43.3% / 48.1% | 33.0% / 35.5% | 48.5% / 49.5% | -1.0pp [-6.5, +4.2] | 14.5% / 14.0% |
| Comb Oceania 4p | `combined_dynamic` / `combined_carbon` | 51.0% / 52.6% | 37.5% / 40.2% | 49.8% / 51.0% | -1.2pp [-7.2, +4.5] | 13.0% / 14.5% |
| Comb NS 6p | `combined_dynamic` / `combined_carbon` | 23.8% / 39.4% | 19.1% / 34.0% | 52.0% / 64.9% | -12.9pp* [-19.1, -6.9] | 22.2% / 18.2% |
| C&K 4p search | `ck_dynamic_search` / `ck_carbon` | 36.0% / 38.0% | 25.0% / 30.6% | 35.3% / 44.7% | -9.4pp* [-15.9, -2.8] | 20.6% / 20.0% |
| C&K 6p search | `ck_dynamic_search` / `ck_carbon` | 34.3% / 44.5% | 26.9% / 39.2% | 41.9% / 56.4% | -14.4pp* [-21.1, -7.5] | 21.9% / 12.2% |
| Comb NS 6p search | `combined_dynamic_search` / `combined_carbon` | 26.8% / 42.4% | 21.7% / 36.4% | 49.7% / 61.9% | -12.2pp* [-18.9, -5.8] | 23.6% / 18.1% |

- **At 3–4p, mostly no.**
  - At C&K 4p the `early_city_wipe` share of losses moved `41.9% → 39.6%`, and the disaster-loss rate is flat (`-0.7pp`).
  - The same holds on every 4p Combined map: NS `40.4% → 36.8%`, TTD `48.1% → 43.3%`, Oceania `52.6% → 51.0%`. Disaster-rate changes there are within ±`1.2pp`.
  - C&K 3p is the exception, with a small significant drop in disaster losses (`-4.0pp*`).
- **At 5–6p, yes, and strongly.**
  - `early_city_wipe` per seat-game fell `34.8% → 24.8%` (C&K 5p), `33.3% → 25.4%` (C&K 6p) and `34.0% → 19.1%` (Combined NS 6p).
  - Disaster-loss rate fell `-9.3pp*`, `-7.4pp*` and `-12.9pp*` respectively.
- **Why the effect depends on player count.** `SmartSetup` skips its own setup logic at ≥5 seats ([`smart_setup.py:176`](file:///home/meta_arcuz/code/catan/src/catan_engine/smart_setup.py)) and hands setup to the body. At 5–6p, `DynamicCKBuilder` then applies its Ore/Grain/Wool setup floor ([`dynamic_ck.py:13`](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_ck.py), `shield_floor` at line 115). The `ck_carbon` and `combined_carbon` bodies fall back to the default `ExpansionBuilder` setup.
  - At 3–4p, both arms keep `SmartSetup`'s learned scoring, and the floor is only a smooth term inside it.
  - The Tier-1 win gains follow the same pattern: `+5.2pp*` to `+5.8pp` at 5–6p versus `-3.3pp` / `+1.0pp` at 3p / 4p.
  - **Inference, not yet tested:** the setup floor, not the in-game knight shield, is what removes early city-wipes. The 5–6p Tier-1 gain is therefore part setup and part play.
- **Search arms cut disaster losses at every player count** (`-8.8pp*` at C&K 3p, `-9.4pp*` 4p, `-14.4pp*` 6p, `-12.1pp*` Combined TTD, `-12.2pp*` Combined NS 6p). Search reduces collapses even where the setup floor is inactive.

### 3b. Capitalization vs. comebacks: how the search arms win

| Run | Search arm | H2H Win Diff | Δ Blowout | Δ Lead R12 → Win | Δ Comeback ≥2 VP | Δ `metropolises_vp` | Δ `defender_vp` | Δ `longest_road_vp` | Δ Discarded Cards | `metropolis_rush` share of wins (cand / ref) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C&K 3p | `ck_dynamic_search` | +14.4pp* [+6.2, +22.5] | +7.3pp* | +22.7pp* | +5.1pp | +1.02* | +0.18* | +0.03 | +0.45 | 72.8% / 55.5% |
| C&K 4p | `ck_dynamic_search` | +11.2pp* [+4.4, +17.5] | +7.5pp* | +13.1pp* | +7.8pp* | +0.95* | -0.10 | +0.12 | +1.76* | 74.5% / 71.0% |
| C&K 6p | `ck_dynamic_search` | +9.4pp* [+3.9, +14.4] | +4.7pp* | +17.1pp | +4.4pp | +1.19* | +0.14* | -0.06 | +2.22* | 83.1% / 69.8% |
| Comb NS 4p | `combined_dynamic_search` | +5.0pp [-4.2, +14.2] | +2.1pp | +11.9pp | +3.9pp | +1.42* | -0.10 | +0.28* | +2.80* | 89.4% / 66.7% |
| Comb TTD 4p | `combined_dynamic_search` | +6.7pp [-2.5, +15.8] | +6.2pp | -0.8pp | +4.8pp | +1.47* | +0.01 | +0.07 | +4.31* | 82.3% / 55.8% |
| Comb NS 6p | `combined_dynamic_search` | +5.0pp [-1.1, +11.1] | +3.9pp | -8.2pp | +2.6pp | +1.44* | +0.29* | +0.04 | +2.35* | 66.7% / 51.0% |
| Base 5p | `base_dynamic_search` | +9.2pp* [+2.1, +15.8] | +2.6pp | +10.0pp | +9.8pp* | — | — | +0.17* | -0.35 | — |
| Base 6p | `base_dynamic_search` | +7.4pp* [+2.6, +12.2] | +0.7pp | +13.5pp | +6.6pp* | — | — | +0.13* | +0.21 | — |

- **C&K and Combined search wins by rushing metropolises.**
  - `metropolises_vp` rises by `+0.95*` to `+1.47*` VP per seat-game in all 6 C&K and Combined cells.
  - `metropolis_rush` makes up `72.8–89.4%` of search wins, versus `51.0–71.0%` for Carbon.
  - C&K search converts leads (`+22.7pp*` at R12 for 3p, `+13.1pp*` for 4p) and blows games open (`+4.7pp*` to `+7.5pp*`).
  - Comebacks are significant only at 4p (`+7.8pp*`).
  - `defender_vp` is not the driver: it is mixed, `-0.10` to `+0.29*`.
- **Search pays for this in discards.** Discarded cards rise `+1.76*` (C&K 4p), `+2.22*` (C&K 6p), `+2.80*` (Combined NS 4p), `+4.31*` (Combined TTD) and `+2.35*` (Combined NS 6p). `discard_coercion_bleed` primary loss share rises with it: Combined NS 4p `40.2%` vs `18.8%`, TTD `36.6%` vs `18.1%`. PUCT holds cards toward L4/L5 improvements and accepts 7-roll losses. It still wins net, but this is the clearest remaining leak.
- **Base 5–6p search wins differently: by comebacks and roads, not blowouts.** Comebacks rise `+9.8pp*` (5p) and `+6.6pp*` (6p), and `longest_road_vp` rises `+0.17*` / `+0.13*`. Blowouts (`+2.6pp`, `+0.7pp`) and disaster rate (`-1.0pp`, `-0.6pp`) barely move. This matches the 3p ladder result from 12-04 (comebacks `+8.5pp*`).

### 3c. Cross-map generalization (zero-shot transfer)

`seafarers_dynamic` (θ from [`dynamic-seafarers-v1.json`](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-seafarers-v1.json)) was tuned and validated only on `ns_4p`, `ns_3p` and `fi_4p` panels:

| Map (players) | Seen in tuning? | H2H Win Diff [95% CI] | Δ Comeback ≥2 VP | Δ Lead R12 → Win | Δ `longest_road_vp` | Largest Army VP in wins (dyn / carbon) | `army_dev_control` wins (dyn / carbon) |
|---|---|---|---:|---:|---:|---:|---:|
| Through the Desert (4p) | No | +8.5pp* [+4.0, +13.0] | +7.8pp* | +11.7pp* | -0.12* | 0.91 / 0.43 | 2 / 1 |
| Fog Islands (4p) | No | +8.5pp* [+4.5, +12.5] | +7.3pp* | +11.8pp* | -0.08 | 0.87 / 0.58 | 38 / 20 |
| Oceania (4p) | No | +2.5pp [-1.5, +6.5] | +2.2pp | +3.9pp | -0.06 | 0.93 / 0.57 | 31 / 17 |
| Four Islands (6p) | Map yes (4p only); 6p no | +1.1pp [-3.0, +5.2] | +2.6pp | +0.4pp | -0.10* | 0.80 / 0.62 | 22 / 12 |

- **The transfer mechanism is the same one found on New Shores.** `saturation_pivot = +2.0` (at the clip bound) and `award_lock = +0.59` move investment from roads into dev cards: Largest Army VP in wins roughly doubles on every map (`0.91` vs `0.43` TTD, `0.87` vs `0.58` Fog, `0.93` vs `0.57` Oceania), and Longest Road VP falls slightly (`-0.12*` on TTD). On Fog, `army_dev_control` wins nearly double (`38` vs `20`).
  - The TTD taxonomy files almost all wins as `island_route_expansion` (`95.7%` vs `98.8%`), so the archetype counts carry no signal there.
- **Oceania shows the same Largest Army shift without a significant win gain** (`+2.5pp` [-1.5, +6.5]). Its disaster rate even ticks up (`+2.0pp`).
- **6p does not transfer.** On Four Islands at 6p, `seafarers_dynamic` is `+1.1pp`; mean VP is up `+0.30*` and disasters down `-5.9pp*`, but wins are smaller (`-0.56*` VP). The 6p PUCT arm on NS is `+0.6pp`. Hand-risk scaling with player count (audit bug 6) and `SmartSetup` ≥5 delegation both apply here.
- **Combined across maps:** `combined_dynamic` against `combined_carbon` is null on NS (`-0.4pp`), TTD (`-2.5pp`) and Oceania (`+3.0pp`), and flat paired on Fog (`+0.7pp`). Combined search is positive on NS (`+5.0pp`) and TTD (`+6.7pp`) but under-powered. Tier-1 transfer is strong in plain Seafarers and absent in Combined: in Combined, the metropolis and barbarian dynamics dominate, and the shared Combined θ was never improved past the hand-set prior.

### 3d. Scaling curve (3p → 4p → 5p → 6p) and caveats

Head-to-head win diff against the Carbon v2 reference of the same mode. The 3p/4p values in brackets are from the [2026-12-04 report](file:///home/meta_arcuz/code/catan/docs/benchmarks/dynamic-objectives-depth-2026-12-04.md). Lineups: 3p 1v2, 4p 2v2, 5p 2v3, 6p 3v3.

| Players | C&K Tier-1 `ck_dynamic` | C&K Search `ck_dynamic_search` | Combined NS Tier-1 | Combined NS Search | Base Search `base_dynamic_search` | Seafarers Tier-1 / Search |
|---|---|---|---|---|---|---|
| 3p | `-3.3pp` [-7.9, +1.2] | **`+14.4pp*`** [+6.2, +22.5] | `+1.5pp` [-4.0, +7.5] | — | (`-1.2pp` 1v2; ladder `+9.4pp*`) | (NS `+2.5pp`) |
| 4p | `+1.0pp` [-3.7, +5.7] | **`+11.2pp*`** [+4.4, +17.5] | `-0.4pp` [-5.8, +5.0] | `+5.0pp` [-4.2, +14.2] | (`+5.3pp*`) | TTD **`+8.5pp*`**, Fog **`+8.5pp*`**, Oceania `+2.5pp` (NS `+3.3pp`) |
| 5p | `+5.8pp` [+0.0, +11.7] | — | — | — | **`+9.2pp*`** [+2.1, +15.8] | — |
| 6p | **`+5.2pp*`** [+0.7, +10.0] | **`+9.4pp*`** [+3.9, +14.4] | `+5.8pp` [+0.0, +11.6] | `+5.0pp` [-1.1, +11.1] | **`+7.4pp*`** [+2.6, +12.2] | Four Islands `+1.1pp`; PUCT NS `+0.6pp` |

**Search keeps a `+7–14pp` edge from 3p through 6p.** Tier-1 C&K and Combined go from null at 3–4p to `+5–6pp` at 5–6p, which is the setup-delegation boundary.

Shared-engine caveats at 5–6p (from the [5–6p / multi-map audit](file:///home/meta_arcuz/.gemini/antigravity-cli/brain/ebb9d781-b51c-4d06-80e6-a996715d9151/scratch/audit_56p_multimap.md)):

1. **Base `Position` is wrong for 5–6p** (bugs 1–3).
   - The dev deck is hard-coded at 25 cards with a 14-knight mix ([`builder_features.py:121`](file:///home/meta_arcuz/code/catan/src/catan_engine/builder_features.py), `builder.py:46`). 5–6p uses 34 cards with 20 knights. In 20 of 265 sampled decisions, `buy_development` was legal but pruned.
   - The resource supply is hard-coded at 19 per resource (`builder_features.py:413`, `dynamic_base.py:573`). 5–6p uses 24.
   - Both `base_carbon` and `base_dynamic_search` share this, so the `+9.2pp*` / `+7.4pp*` are fair relative comparisons. Absolute 5–6p Base strength is understated.
2. **`SmartSetup` delegates setup at ≥5 seats** (bug 9). This makes the C&K, Combined and Seafarers 5–6p comparisons a mix of setup and play (Section 3a). Base policies are not wrapped in `SmartSetup`.
3. **The paired-turn comeback gate opens early** (bug 5). `dynamic_base.py` and `dynamic_seafarers.py` gate on `turn >= 6·players`, which opens at about round 3 under paired turns. `dynamic_ck.py:177–178` gates on roll count and is unaffected.
4. **Seafarers search scope.** The rollout search is 3–4p only (`seafarers_search.py:77`); at 5–6p it would equal `seafarers_dynamic`, which is why the 6p cell used PUCT. PUCT does run searches on NS, FI and TTD at 5–6p, but none on Fog or Oceania at any player count.
5. **Hand-risk extrapolates linearly in player count** (bug 6) in `dynamic_base` and `dynamic_seafarers`. Their θ was tuned on 3–4p.
6. **Behavior fingerprints cannot separate the Tier-1 arms.** `ck_dynamic` and `ck_carbon` share a `behavior_hash` at 3p, 4p and 5p. The decision bank does not trigger the regime gates, even though the games diverge. Use `policy_hash` to tell these arms apart.
7. **Sample sizes.** C&K 5p and Base 5p use only 40 boards. All search cells use 60–80 boards, which is why the Combined search CIs are wide.

---

## 4. Recommended Next Steps & Reproducibility Index

### Next steps (ordered)

1. **Holdout confirmation before any promotion.** Run `ck_dynamic_search` (C&K 3p/4p) and `seafarers_dynamic` (TTD/Fog 4p) on reserved holdout seeds through the `overfit` generalization audit. These are the only arms whose dev results are significant against the current room-default family. Promotion stays the user's decision.
2. **Decouple setup from play at 5–6p.** Add a matched-setup control: `ck_carbon` with the Ore/Grain/Wool floor body setup, or `ck_dynamic` with the default body setup. That tells us whether the 5–6p Tier-1 gain and the `early_city_wipe` drop come from setup. If they do, the floor is a cheap fix worth porting to `SmartSetup` at ≥5 seats.
3. **Fix the Base 5–6p `Position`** before more Base 5–6p tuning:
   - In [`builder_features.py`](file:///home/meta_arcuz/code/catan/src/catan_engine/builder_features.py), use `view["supply"]["development"]` and `view["supply"]["resources"]` instead of the hard-coded 25 and 19.
   - Select the deck by player count in `builder.py:46`.
   - Fix the Monopoly prune in `dynamic_base.py:573`.
   - Switch the comeback gates to roll count.
   - Then rerun `dynamic-base5p-search` / `dynamic-base6p-search-3v3` on fresh seeds.
4. **Fix the discard leak in search.** All five C&K and Combined search cells with significant discard changes were up `+1.8` to `+4.3` cards. Add a hand-size or 7-roll penalty to the PUCT leaf, or a `search_margin`-style guard on hoarding lines, and re-SHA on C&K 4p and Combined TTD.
5. **Resolve Combined search** with ≥150 boards on NS 4p and TTD 4p (currently `+5.0pp` and `+6.7pp`, not significant).
6. **Wiring and arena.** Expose `ck_dynamic_search`, `combined_dynamic_search`, `base_dynamic_search` and `seafarers_dynamic` as opt-in options in [`playable_carbon`](file:///home/meta_arcuz/code/catan/src/catan_engine/carbon_policies.py) (line 225), not as defaults. Then run a `domestic_trade=True` human-archetype arena, because all 25 specs here banned domestic trade.

### Reproducibility index

- **Core modules:**
  - [dynamic_ck.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_ck.py) (`DynamicCKBuilder`, `DynamicCKSmartSetup`, `DynamicCKSearchV3`, `DEFAULT_PRIOR_CK`)
  - [dynamic_objectives.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_objectives.py) (all factories)
  - [dynamic_base.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_base.py), [dynamic_seafarers.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_seafarers.py)
  - [carbon_policies.py](file:///home/meta_arcuz/code/catan/src/catan_engine/carbon_policies.py), [smart_setup.py](file:///home/meta_arcuz/code/catan/src/catan_engine/smart_setup.py), [expansion_mcts_v3.py](file:///home/meta_arcuz/code/catan/src/catan_engine/expansion_mcts_v3.py)
  - [ck_value.py](file:///home/meta_arcuz/code/catan/src/catan_engine/ck_value.py), [dynamics.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamics.py), [experiments.py](file:///home/meta_arcuz/code/catan/src/catan_engine/experiments.py)
- **Frozen checkpoints:**
  - [dynamic-ck-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-ck-v1.json), [dynamic-ck-search-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-ck-search-v1.json)
  - [dynamic-combined-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-combined-v1.json), [dynamic-combined-search-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-combined-search-v1.json)
  - [dynamic-seafarers-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-seafarers-v1.json), [dynamic-seafarers-search-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-seafarers-search-v1.json)
  - [dynamic-base-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-base-v1.json), [dynamic-base-search-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-base-search-v1.json)
- **Tuning scripts:** [tune_dynamic_ck.py](file:///home/meta_arcuz/code/catan/scripts/tune_dynamic_ck.py), [tune_dynamic_objectives.py](file:///home/meta_arcuz/code/catan/scripts/tune_dynamic_objectives.py)
- **Tests:** [test_dynamic_ck.py](file:///home/meta_arcuz/code/catan/tests/test_dynamic_ck.py), [test_dynamic_objectives.py](file:///home/meta_arcuz/code/catan/tests/test_dynamic_objectives.py), [test_dynamics.py](file:///home/meta_arcuz/code/catan/tests/test_dynamics.py)
- **Specs:** `experiments/specs/dynamic-*-dynamics.json` (25 specs, board seeds `2026120401–2026120522`). Carbon v2 paired baselines: `experiments/specs/carbon-ck4p-2v2-dynamics.json`, `carbon-combined4p-ns-2v2-dynamics.json`, `carbon-combined4p-fog-2v2-dynamics.json`.
- **Reproduce one cell:** `PYTHONPATH=src python3 -m catan_engine.experiments run experiments/specs/<name>.json`. Board-overlap check: `PYTHONPATH=src python3 -m catan_engine.experiments ledger --check experiments/specs/<name>.json`.
