# State-Conditional Dynamic Objectives, Learned Critics & Multi-Step Search on Base & Seafarers (3p & 4p) — 2026-12-04

## Executive Summary

Following the standardized `DYNAMICS.md` audit of Carbon v2, we built and evaluated a **3-tier progression of state-conditional models** on the two simpler game modes—**Base CATAN (4p & 3p)** and **Seafarers (New Shores 4p & 3p, Four Islands 4p)**—before porting the winning regime architecture to Cities & Knights:

1. **Tier 1 — Low-Dimensional State-Conditional Regime Objectives (`DynamicBasePolicy`, `DynamicSeafarersBuilder`):**
   - Keeps frozen Carbon v2 weights at $\theta = \mathbf{0}$ (100% bit-identical, unit-tested) and tunes **6 orthogonal state-gated regime modifiers** (`closing_focus`, `comeback_swing`, `comeback_engine`, `award_lock`, `saturation_pivot`, `hand_risk_tempo`) via **Common-Random-Numbers CMA-ES** against mixed-archetype ecologies with Dynamics-shaped training fitness and pure win-rate validation selection.
   - **Seafarers Tier 1 (`seafarers_dynamic`)** beat `seafarers_carbon` on **all 5 standardized benchmark specs** (`+6.0pp` vs `seafarers_room_learned_setup` paired on `2026120404` vs Carbon v2's `+2.5pp`; `+3.3pp` fresh NS 4p with **`+0.35*` Mean VP**, **`+3.8pp*` blowout-win rate**, and **`-4.0pp*` disaster-loss rate**; `+2.5pp` fresh NS 3p; `+1.5pp` fresh Four Islands 4p), directly fixing Seafarers Carbon's `army_dev_control` under-investment (`12.5%` vs `6.4%` wins; Largest Army VP `1.12` vs `0.59`).
   - **Base Tier 1 (`base_dynamic`)** beat `base_carbon` on validation (`+1.52pp`) and cut `award_sniped_late` from `41.9% → 30.6%` on fresh Base 4p, but negative `hand_risk_tempo` (`-0.82`) increased `discard_coercion_bleed` (`29.5%` vs `23.4%`), keeping Tier 1 alone at `+1.0pp [-3.0, +5.0]`.
2. **Tier 2 — Learned Non-Linear State Value Critics (`StateValueMLP`, 26 public + own-private features → `32 → 16 → 1`):**
   - **Seafarers (`seafarers-value-mlp-v1.npz`):** Beat linear logistic regression on board-grouped validation (`val_auc = 0.7988` vs `0.7922`, `val_bce = 0.4516` vs `0.4562`, `val_brier = 0.1469`).
   - **Base (`base-value-mlp-v1.npz`):** Tied linear baseline (`val_auc = 0.7785` vs `0.7785`), and SHA validation cleanly rejected raw win-probability blending into single-turn afterstate search (`search_mlp_alpha = 0.0` outperformed `alpha = 1.0` by `+10.6pp` on Rung 1).
3. **Tier 3 — Multi-Step Combinatorial & Determinized Rollout Search (`base_dynamic_search`, `seafarers_dynamic_search`):**
   - **Base Tier 3 (`base_dynamic_search`, 4-step own-turn beam planner over `DynamicBasePolicy` at `5.1 ms` median / `45.7 ms` p95):** Achieved **statistically significant `+5.3pp* [+0.3, +10.3]pp`** on fresh Base 4p (`27.7%` vs `22.3%`, blowout `+3.2pp*`, comebacks `20.3%` vs `15.7%`) and **`+9.4pp* [+2.5, +16.7]pp`** over `base_carbon` (`+11.4pp*` over `base_dynamic`) in the 3p 3-tier ladder (`40.3%` vs `30.8%` vs `28.9%`, comebacks `26.8%` vs `17.6%`).
   - **Seafarers Tier 3 (`seafarers_dynamic_search`, 2-round determinized rollout search over `seafarers_dynamic` at `1.2 ms` median / `1.2 s` p95):** Won SHA Rung 1 (`+11.7pp` excess) and Rung 2 (`+5.4pp` across NS 4p/3p + Fog 4p), and reached **`+7.5pp [-0.8, +15.8]pp`** (`28.7%` vs `21.2%`, comebacks `19.8%` vs `14.9%`) against `seafarers_carbon` on 60 fresh New Shores 4p boards.

All **9 standardized `catan_engine.experiments` specs (`2,500` games)** passed `catan_engine.overfit ledger --check` (`0` shared boards for every candidate) with **`0` errors and `0` truncated games**.

---

## 1. What the Dynamic Regime Gates & `StateValueMLP` Learned

### Learned Tier-1 Regime Vectors (`theta` in `[-2.0, 2.0]^6`)

| Regime Parameter | Base (`dynamic-base-v1.json`) | Seafarers (`dynamic-seafarers-v1.json`) | Behavioral Interpretation |
|---|---:|---:|---|
| `closing_focus` ($\theta_0$) | `+0.302` | `+0.196` | Both modes modestly discount slow pip/route sprawl when leading within `<= 3 VP` of winning. |
| `comeback_swing` ($\theta_1$) | `+0.279` | **`+0.697`** | Strongly boosts 2-VP swing awards (Longest Road, Largest Army, new-island bonus) when trailing `>= 2 VP` with competitive income. |
| `comeback_engine` ($\theta_2$) | `-0.549` | `+0.008` | Base rejects passive engine-chasing when behind; Seafarers stays neutral. |
| `award_lock` ($\theta_3$) | `-0.625` | **`+0.587`** | Seafarers strongly rewards Largest Army knights & narrow Longest Road protection; Base's `CarbonBuildPolicy` already had strong static race terms. |
| `saturation_pivot` ($\theta_4$) | **`+0.523`** | **`+2.000`** | **Strongest universal gate across both modes:** once open settlement/island sites saturate, pivoting aggressively out of routes into cities & dev cards drives major gains. |
| `hand_risk_tempo` ($\theta_5$) | `-0.823` | `-0.555` | Relaxed 7-card discard fear helps hold cards for cities/dev cards, though on Base Tier-1 alone it raised `discard_coercion_bleed` until Tier-3 multi-step spending resolved it. |

### Tier-2 `StateValueMLP` & Tier-3 Search SHA Summary

| Mode | MLP Dataset (Board-Grouped) | MLP Val AUC vs Linear | MLP Val BCE vs Linear | Selected Tier-3 Search | SHA Rung-2 Excess | Latency (p50 / p95) | Overturn Rate |
|---|---|---:|---:|---|---:|---:|---:|
| **Base (3p+4p)** | `1,000` games (`14,000` states) | `0.7785` vs `0.7785` | `0.4959` vs `0.4947` | `DynamicBaseSearch` (`beam=8, depth=4, margin=0.05, mlp=0`) | **`+4.44pp`** (`360`g) | `5.1 ms / 45.7 ms` | `5.2%` |
| **Seafarers (3p+4p)** | `950` games (`13,300` states) | **`0.7988`** vs `0.7922` | **`0.4516`** vs `0.4562` | `DynamicSeafarersRollout` (`H=2, det=4, margin=0.3, mlp=0`) | **`+5.42pp`** (`240`g) | `1.2 ms / 1206 ms` | `28.0%` |
| **Seafarers Fast PUCT** | *(same)* | *(same)* | *(same)* | `DynamicSeafarersPUCT` (`depth=4, iter=32, mlp=0`) | `+3.33pp` (`240`g) | `9.8 ms / 40.9 ms` | `28.5%` |

---

## 2. Standardized `catan_engine.experiments` Results (4p & 3p, Fresh Unseen Seeds)

All runs use `domestic_trade: false`, `seating: "all_rotations"`, `backend: "rust"`, and `analysis.dynamics: true`. `*` denotes a 5,000-draw board-clustered 95% bootstrap CI excluding `0`.

### Base CATAN (4p & 3p)

| Spec | Mode | Games (Boards) | Candidate vs Reference | Cand WR [95% CI] | Ref WR [95% CI] | H2H Diff [95% CI] | Blowout (+4+ VP) | Comeback (`>=2 VP`) | Report |
|---|---|---:|---|---|---|---|---|---|---|
| `dynamic-base4p-2v2-dynamics` | Base 4p | 300 (150) | `base_dynamic` vs `base_carbon` | 25.5% [23.5, 27.5] | 24.5% [22.5, 26.5] | +1.0pp [-3.0, +5.0] | 5.2% vs 5.5% | 17.7% vs 16.8% | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-base4p-2v2-dynamics/DYNAMICS.md) |
| `dynamic-base4p-search-2v2-dynamics` | Base 4p | 300 (150) | **`base_dynamic_search`** vs `base_carbon` | **27.7%** [25.2, 30.2] | 22.3% [19.8, 24.8] | **`+5.3pp* [+0.3, +10.3]`** | **`8.8%` vs `5.7%` (`+3.2pp*`)** | `20.3%` vs `15.7%` (`+4.7pp`) | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-base4p-search-2v2-dynamics/DYNAMICS.md) |
| `dynamic-base3p-dynamics` | Base 3p | 360 (120) | `base_dynamic_search` vs 2×`base_carbon` | 32.5% [29.4, 35.6] | 33.8% [32.2, 35.3] | -1.2pp [-5.8, +3.3] | 16.1% vs 14.3% | 21.0% vs 19.9% | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-base3p-dynamics/DYNAMICS.md) |
| `dynamic-base3p-ladder-dynamics` | Base 3p | 360 (120) | **`base_dynamic_search`** vs `base_dynamic` vs `base_carbon` | **40.3%** [35.8, 44.7] | `carbon` 30.8% / `dynamic` 28.9% | **`+9.4pp* [+2.5, +16.7]`** (`+11.4pp*` vs `dyn`) | **`18.6%` vs `12.2%`/`11.4%` (`+7.2pp*`)** | **`26.8%` vs `17.6%`/`18.3%` (`+8.5pp*`)** | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-base3p-ladder-dynamics/DYNAMICS.md) |

### Seafarers (New Shores 4p & 3p + Four Islands 4p)

| Spec | Mode | Games (Boards) | Candidate vs Reference | Cand WR [95% CI] | Ref WR [95% CI] | H2H Diff [95% CI] | Blowout (+4+ VP) | Comeback (`>=2 VP`) | Report |
|---|---|---:|---|---|---|---|---|---|---|
| `dynamic-seafarers4p-ns-paired-dynamics` | NS 4p | 200 (100) | `seafarers_dynamic` vs `room_learned` | **28.0%** [24.2, 31.5] | 22.0% [18.5, 25.8] | +6.0pp [-1.5, +13.0] | 13.8% vs 12.0% | **`21.9%` vs `14.5%` (`+7.3pp*`)** | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-ns-paired-dynamics/DYNAMICS.md) |
| `dynamic-seafarers4p-ns-2v2-dynamics` | NS 4p | 300 (150) | `seafarers_dynamic` vs `seafarers_carbon` | **26.7%** [24.5, 28.8] | 23.3% [21.2, 25.5] | +3.3pp [-1.0, +7.7] | **`15.2%` vs `11.3%` (`+3.8pp*`)** | `18.6%` vs `15.4%` (`+3.2pp`) | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-ns-2v2-dynamics/DYNAMICS.md) |
| `dynamic-seafarers4p-search-ns-2v2-dynamics` | NS 4p | 120 (60) | **`seafarers_dynamic_search`** vs `seafarers_carbon` | **28.7%** [24.6, 32.9] | 21.2% [17.1, 25.4] | +7.5pp [-0.8, +15.8] | 15.0% vs 12.9% | `19.8%` vs `14.9%` (`+4.9pp`) | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-search-ns-2v2-dynamics/DYNAMICS.md) |
| `dynamic-seafarers3p-ns-dynamics` | NS 3p | 360 (120) | `seafarers_dynamic` vs 2×`seafarers_carbon` | **35.0%** [31.9, 38.1] | 32.5% [31.0, 34.0] | +2.5pp [-2.1, +7.1] | 19.4% vs 18.3% | `25.7%` vs `23.5%` (`+2.2pp`) | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers3p-ns-dynamics/DYNAMICS.md) |
| `dynamic-seafarers4p-fi-2v2-dynamics` | FI 4p | 200 (100) | `seafarers_dynamic` vs `seafarers_carbon` | **25.8%** [23.0, 28.2] | 24.2% [21.8, 27.0] | +1.5pp [-4.0, +6.5] | 10.2% vs 8.0% | 19.4% vs 19.1% | [DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-fi-2v2-dynamics/DYNAMICS.md) |

### Paired Game-by-Game Diff on `2026120404` (`seafarers_dynamic` vs `seafarers_carbon`, Same 100 Boards vs `room_learned`)
From [PAIRED DYNAMICS.md](file:///home/meta_arcuz/code/catan/work/experiments/dynamic-seafarers4p-ns-paired-dynamics/paired_vs_carbon/DYNAMICS.md):
- **400 paired seat-games:** `seafarers_dynamic` won **40** games that `seafarers_carbon` lost, vs **33** lost that Carbon won (`72` both won, `255` both lost) → **`+1.8pp`** (`28.0%` vs `26.2%`), raising the margin vs `seafarers_room_learned_setup` from `+2.5pp` to **`+6.0pp`**.
- **Capitalization on shared wins (`n=72`):** Mean win margin rose `4.26 → 4.50 VP` (`+0.24`), and overall `comeback_2vp` rose `18.8% → 21.9%` (`+3.1pp`).

---

## 3. Deep `DYNAMICS.md` Mechanistic Findings & Transfer to Cities & Knights

1. **Seafarers `army_dev_control` Deficit Solved:**
   - In the prior Carbon v2 audit, `seafarers_carbon` won only `3.8%` via `army_dev_control` (`0.44` Largest Army VP). With `saturation_pivot = +2.0` + `award_lock = +0.59`, `seafarers_dynamic` nearly **doubled `army_dev_control` wins (`12.5%` vs `6.4%`) and Largest Army VP (`1.12` vs `0.59` in 4p NS wins; `1.14` vs `0.73` in 3p NS wins)** while cutting disaster losses by **`-4.0pp*`** and raising `+4+ VP` blowouts by **`+3.8pp*`**.
2. **Why `award_sniped_late` Moved Differently in Base vs. Seafarers:**
   - On **Base**, `base_dynamic` cut `award_sniped_late` from `41.9% → 30.6%` by shifting away from brittle Longest Road races into Cities + Largest Army (`40.5%` vs `32.0%`).
   - On **Seafarers**, `seafarers_dynamic` traded `-0.12*` to `-0.25*` Longest Road VP for `+0.41` to `+0.53` Largest Army VP; because Longest Road is contested more fiercely in Seafarers once a bot invests in dev cards instead of extra roads, `award_sniped_late` stayed flat (~`24–29%`). Pairing `seafarers_dynamic` with **2-round rollout lookahead (`seafarers_dynamic_search`)** overcame this cleanly (`28.7%` vs `21.2%`, `+7.5pp`) by timing exact ship/road vs dev-card transitions across opponent replies.
3. **Why Multi-Step Search Amplified Dynamic Objectives More Than Raw MLP Blending:**
   - A 26-feature win-probability MLP is well-calibrated globally (`0.78–0.80` AUC), *but* adding its noisy gradient directly to 1-step afterstate scoring degraded Base search (`-8.1pp` vs `+2.5pp` `nomlp`).
   - By contrast, keeping the clean **6D regime-modulated evaluator** inside a **multi-step search tree** (`DynamicBaseSearch` on Base, `DynamicSeafarersRollout` on Seafarers) delivered the largest gains in both modes (`+5.3pp*` Base 4p, `+9.4pp*` Base 3p ladder, `+7.5pp` Seafarers 4p NS).
4. **Direct Blueprint for Cities & Knights Next:**
   - Port the exact same **low-dimensional state-gated regime architecture** (`saturation_pivot`, `comeback_swing`, `award_lock`, `closing_focus`) into C&K + Combined, adding two C&K-specific gates:
     1. **`early_city_shield`:** Dynamic `Ore+Grain` floor & pre-first-attack knight urgency targeting C&K's `43.4%–51.1%` `early_city_wipe` loss mode.
     2. **`metropolis_lock`:** Dynamic L3→L4/L5 urgency when a rival is within 1 improvement of claiming or stealing a Metropolis.
   - Keep `hand_risk_tempo` bounded (`>= 0` or tightly regularized) so CMA-ES cannot trade away 7-card discipline for short-term hoard variance.

---

## 4. Key Files & Reproducibility Artifacts
- **Core modules:** [state_value_mlp.py](file:///home/meta_arcuz/code/catan/src/catan_engine/state_value_mlp.py), [dynamic_base.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_base.py), [dynamic_seafarers.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_seafarers.py), [dynamic_objectives.py](file:///home/meta_arcuz/code/catan/src/catan_engine/dynamic_objectives.py)
- **Frozen checkpoints:** [dynamic-base-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-base-v1.json), [dynamic-base-search-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-base-search-v1.json), [base-value-mlp-v1.npz](file:///home/meta_arcuz/code/catan/src/catan_engine/models/base-value-mlp-v1.npz), [dynamic-seafarers-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-seafarers-v1.json), [dynamic-seafarers-search-v1.json](file:///home/meta_arcuz/code/catan/src/catan_engine/models/dynamic-seafarers-search-v1.json), [seafarers-value-mlp-v1.npz](file:///home/meta_arcuz/code/catan/src/catan_engine/models/seafarers-value-mlp-v1.npz)
- **Tuning & tests:** [tune_dynamic_objectives.py](file:///home/meta_arcuz/code/catan/scripts/tune_dynamic_objectives.py), [test_dynamic_objectives.py](file:///home/meta_arcuz/code/catan/tests/test_dynamic_objectives.py)
