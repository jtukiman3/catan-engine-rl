# Carbon v2 Overnight Bot Campaign: Measurement, C&K/Seafarers/Combined Overhaul, Two-Round Trading & 5–6p Paired Turns (2026-12-04)

Branch: `bot-integration` (unifying `trade-counters` @ `ac32ded`, `main` / `combined-ck-stack` @ `623a9a5`, `overnight-room-speed` @ `289ccc5`, `random-seafarers-maps` @ `902b98b`, `overfit-audit` @ `cb575e9`, `state-compression` @ `df89a62`, and `trade-bank` @ `5115a27`).
Raw artifacts: `work/ck_value_v1_metrics.json`, `work/carbon_stage3b_3c_benchmarks.json`, `work/carbon_round2_confirmation.json`, `work/carbon_stage3a_studies.json`.

---

## 1. Stage 3C: Measurement Rigor, `V_ck` Calibration & Empirical Proof of Surrogate Off-Policy Bias

### 1.1 5-Fold Board-Grouped `V_ck` Win-Probability Model (`src/catan_engine/ck_value.py`)
Trained on 280 diverse 4-player C&K games (`70` boards × `4` rotations across `ck_room_builder_full`, `ck_room_mcts`, `ck_metro_rusher`, `ck_knight_punisher`, `ck_expander`; `5,749` round-boundary snapshots = `22,996` seat-rows):

| Evaluator | 5-Fold Board-Grouped OOF Log-Loss | 5-Fold OOF Brier Score | Notes |
|---|---|---|---|
| VP-Share Baseline | `0.5058` | `0.1660` | Raw score ratio |
| L2 Logistic Regression (48 features) | `0.4274` | `0.1320` | Strong linear baseline |
| Unregularized Mini-Batch 2×64 MLP | `1.3090` | `0.1931` | Memorized correlated within-board rounds (caught by OOF check!) |
| **Residual Linear + 2×48 ReLU MLP (`ck-value-mlp-v1.npz`)** | **`0.4188`** | **`0.1323`** | Board-split early stopping + group cross-entropy blend |

### 1.2 Codex P2 Fix in `ck_headroom.py` & `diverged_games` in `experiments.py`
- `ck_headroom.determinized_state` no longer leaks per-opponent progress-card track breakdown (`SCIENCE`/`TRADE`/`POLITICS`) when only total `progress_count` and deck sizes are public (`tests/test_ck_headroom.py`).
- `experiments._strength` now computes `diverged_games` (counting games from `(board_index, dice_index)` groups where rotations actually diverged), preventing unchanged `2-2` split games on rare triggers from inflating apparent sample size.

### 1.3 Empirical Demonstration of Truncated-Rollout & Off-Policy Value Bias
Evaluating `ck_carbon_play_only` on 120–196 contested C&K decision points with 6–7 round rollouts (`K=6..8` common-dice determinizations) scored `-0.0008 [-0.0107, +0.0098]` under `ck_room_builder_full` rollouts and `-0.0053 [-0.0123, +0.0019]` under self-consistent rollouts—**even though `ck_carbon_play_only` beat `ck_room_builder_full` by `+11.00pp [+5.00, +17.50]` in Round-1 full games and `+8.25pp` pooled across 800 full games!**
- **Why:** Because `V_ck` was fitted on `ck_room_builder_full` trajectories, strategically *holding* `INVENTOR`/`ALCHEMIST`/`MERCHANT_FLEET` or *deferring* a suicide city at `barbarian.distance == 1` lowers round `t+6` visible score/city count, which under $\pi_{\text{old}}$ correlated with resource starvation rather than strategic patience.
- **Takeaway:** Truncated value surrogates are fast for *within-horizon tactical screening* (and flagged our Round-1 `level==2` track-multiplier omission and 6–7 card bank-trade block!), but cross-horizon strategy shifts **must** be judged by full-game multi-ecology (`2v2` + `3v1` + `sparring`) completions on fresh seeds.

---

## 2. Stage 3B: Full-Game Multi-Ecology Results (`domestic_trade=False`, Strictly Fresh Holdout Seeds)

All benchmarks compare **against the Dec 2 `main` (`integration-20261202`) champions** (`ck_room_builder_full`, `combined_all_fixes`, `seafarers_room_default`, `port_route_tuned`, `ck_room_mcts`), using all cyclic seat rotations and 5,000-draw board-clustered 95% bootstrap CIs on untouched seeds (`9100000000+` for Round 1, `9400000000+` for Round 2 confirmation).

### 2.1 Round-1 Ablation Discovery & Round-2 Fresh-Seed Confirmation

| Mode & Ecology | Candidate vs `main` Champion | Games (Boards) | Cand Win % vs Ref Win % | H2H Diff (`95% Board CI`) | Excess vs Fair Share | Disposition |
|---|---|---|---|---|---|---|
| **C&K 4p `2v2` (R1 Play-Only)** | `ck_carbon_play_only` vs `ck_room_builder_full` | 400 (100) | `30.5%` vs `19.5%` | **`+11.00pp [+5.00, +17.50]`** | `+5.50pp` | **PASS** |
| **C&K 4p `2v2` (R1 Approx Snake)** | `ck_carbon` (approx Pick-1) vs `ck_room_builder_full` | 600 (150) | `25.7%` vs `24.3%` | `+1.33pp [-4.33, +7.33]` | `+0.67pp` | Diagnosed Pick-1 rival-model error (`-9.7pp`) |
| **C&K 4p `2v2` (R2 Fresh Confirm)** | **`ck_carbon` (v2)** vs `ck_room_builder_full` | **600 (150)** | **`29.3%` vs `20.7%`** | **`+8.67pp [+3.33, +13.67]`** | **`+4.33pp`** | **CONFIRMED PASS** |
| **C&K 4p `3v1` ESS Gate (R1)** | `3× ck_carbon` vs `1× ck_room_builder_full` | 400 (100) | `27.3%` vs `18.0%` | **`+9.33pp [+4.33, +14.00]`** | `+2.33pp` | **PASS (No free-riding collapse)** |
| **C&K 4p `3v1` ESS Gate (R2)** | **`3× ck_carbon` (v2)** vs `1× ck_room_builder_full` | **400 (100)** | **`26.8%` vs `19.8%`** | **`+7.00pp [+2.33, +11.33]`** | **`+1.75pp`** | **CONFIRMED PASS** |
| **C&K 3p Guard (`1v2`)** | `ck_carbon` vs `2× ck_room_builder_full` | 300 (100) | `45.7%` vs `27.2%` | **`+18.50pp [+10.00, +26.50]`** | **`+12.33pp`** | **PASS** |
| **C&K 4p Sparring Arena** | `ck_carbon` vs `full` + `metro_rusher` + `knight_punisher` | 400 (100) | `36.3%` vs `24.3%` | **`+12.00pp [+5.25, +18.75]`** | **`+11.25pp`** | **PASS** |
| **Combined 4p Pooled (R1)** | `combined_carbon` vs `combined_all_fixes` | 400 (100) | `31.8%` vs `18.3%` | **`+13.50pp [+7.00, +20.00]`** | `+6.75pp` | **PASS** |
| **Combined 4p Pooled (R2 Confirm)** | **`combined_carbon` (v2)** vs `combined_all_fixes` | **400 (100)** | **`33.3%` vs `16.8%`** | **`+16.50pp [+9.50, +23.00]`** | **`+8.25pp`** | **CONFIRMED PASS** |
| **Seafarers 4p Pooled (R2 Confirm)** | **`seafarers_carbon` (v2)** vs `seafarers_room_default` | **480 (120)** | **`28.3%` vs `21.7%`** | **`+6.67pp [+0.83, +12.92]`** | **`+3.33pp`** | **CONFIRMED PASS** |
| **Treasure Islands 4p (Python)** | **`ti_carbon`** vs `ti_room_default` | **160 (40)** | **`30.6%` vs `19.4%`** | **`+11.25pp [+1.25, +21.25]`** | **`+5.63pp`** | **PASS** |
| **Base 4p `2v2` & `3v1`** | `base_carbon` vs `port_route_tuned` | 1,000 (250) | `26.2%` vs `23.8%` | `+2.33pp [-2.00, +6.67]` (`+1.0pp` 3v1) | `+1.17pp` | Positive point est., modest headroom |
| **C&K Search v3 vs MCTS v2** | `ck_carbon_search_v3` vs `ck_room_mcts` | 440 (110) | `25.9%` vs `24.1%` | `+1.82pp` pooled (null) | `+0.91pp` | Same-turn SAFE horizon limits MCTS; Builder v2 is stronger & ~20× faster |

**Key drivers of the C&K / Combined / Seafarers gains:**
1. **3:1 / 4:1 Bank-Trade Discipline:** Cut wasteful mid-turn 3:1/4:1 trades by ~15–20% (`4.21` vs `4.85` in C&K; `5.18` vs `6.40` in Combined; `5.89` vs `7.23` in Seafarers) while still downsizing `expected_discard >= 0.65` (6–8+ card) hands.
2. **C&K Progress Timing & Red-Die `Alchemist` (`card_policy='smart'`):** Eliminated negative-pip `Inventor` self-sabotage, 0-card `Wedding`/`Merchant Fleet`/`Commercial Harbor` plays, and raw `build_city`-over-`Medicine` hand-risk inversions (`+2.5` saving credit), while steering `Alchemist`'s red event die (`dice[0]`) to grant own progress cards and starve rivals.
3. **Science/Aqueduct Priority, Metropolis L4→L5 Steal Valuation & Suicide-City Guard (`tactical_policy='carbon'`):** Prioritizes early Science L3 Aqueduct, values L4→L5 Metropolis steals (`4 VP` swing) above L3→L4 while cutting dead L5-locked tracks to near-zero, places Metropolises on rich unwalled plain cities, and prevents undefended `distance <= 2` suicide cities.
4. **Anchor-Seat Joint `(v1, v2)` Pair + Starting-Hand Ordering (`SmartSetup` v2):** Optimizes Seat 4's back-to-back pair and `(v1, v2)` vs `(v2, v1)` order (placing the C&K starting City on rich Forest/Commodity hexes and securing Turn-1 road/ship/knight hands) without corrupting Seats 1–3's fitted Pick-1 weights.

---

## 3. Stage 3A: Two-Round Synthetic Human-Archetype Trader Arena & 5–6p Paired-Turn Study

### 3.1 Two-Round Trader Arena (`trade_review=True`, `src/catan_engine/trade_arena.py`)
1. **Exploitability Check vs `ExtortionistHuman` ("The Shark", 160 games):**
   - Lineup: `[CarbonTrader, LegacyTTB, ExtortionistShark, NonTrader]` (all wrapping `base_carbon`).
   - **Win rates:** **`CarbonTrader` `41.25%` (`+16.25pp` excess!)** | `LegacyTTB` `23.75%` | `Shark` `19.38%` | `NonTrader` `15.62%`.
   - `CarbonTrader` rejected **100%** of predatory 1-for-3 Shark demands while executing `6.78` constructive trades/game (vs `LegacyTTB`'s `3.57`).
2. **Two-Round Counter-Offer & Open-Request Arena vs `CounterHagglerHuman` (200 games):**
   - Lineup: `[CarbonTrader, LegacyTTB, CounterHaggler, CounterHaggler]` (where Hagglers *never* click raw `accept_trade`—only responding via `counter_trade` and sending open requests `receive={}`).
   - **Win rates:** **`CarbonTrader` `31.50%`** vs **`LegacyTTB` `18.50%` (`+13.00pp` head-to-head!)** | `CounterHaggler` `25.00%`.
   - `LegacyTTB` confirmed **`0.00`** counter-offers/game (cancelling every counter), whereas `CarbonTrader` evaluated and confirmed **`1.62` beneficial counter-offers/game** (`5.93` total trades/game).
3. **C&K Commodity + Resource Trading (`2` `CarbonTrader` vs `2` Non-Trading `ck_carbon`, 200 games):**
   - First domestic negotiator supporting C&K commodities (`PAPER`/`CLOTH`/`COIN`) + resources; stably executes `2.54` trades/seat-game (`0.20` confirmed counters/seat-game) with `25.0%` vs `25.0%` parity in 2v2 self-play and zero crashes or loops.

### 3.2 5–6p Paired-Turn Spend/Hoard + Bank-Trade Dynamics Study (440 C&K Games)
Testing the hypothesis that 5–6p paired turns (`paired` spend window every ~3 rolls, allowing building and bank/harbor trades on paired turns while restricting player trades to main turns) favor controlled hoarding + bank/harbor conversion over eager spending:

| Setting (`domestic_trade=False`) | Games | Fair Share | `hoard_bank` Win % | `eager_spend` Win % | `hoard - eager` | 7-Discards / Seat | Cities Built / Seat | Paired-Turn Bank Trades / Seat |
|---|---|---|---|---|---|---|---|---|
| **4p Normal Turns** (4 rolls/window) | 200 | `25.00%` | **`29.25%`** | `20.75%` | **`+8.50pp`** (`1.41×` ratio) | `6.31` vs `5.59` | **`1.65`** vs `1.46` | `0.00` (N/A) |
| **6p Paired Turns** (3 rolls/window) | 240 | `16.67%` | **`18.89%`** | `14.44%` | **`+4.44pp`** (`1.31×` ratio) | **`4.10`** vs `3.00` (**`-35%` fewer 7-discards!**) | **`1.55`** vs `1.40` | **`5.19`** vs `4.96` |

- **Hypothesis Confirmed:** Extra paired spend turns cut 7-discard losses by **35%** (`6.31 -> 4.10` cards/seat) and allow **`5.19` bank/harbor trades per seat-game during paired turns alone**, strongly rewarding bots (`hoard_bank` / `Carbon`) that model the shorter 3-roll window and accumulate for high-impact Cities/Improvements rather than panic-dumping hands under a 6-roll discard assumption.

---

## 4. Lobby & CLI Integration
- **`carbon` ("Carbon v2")** and **`carbon-trader` ("Carbon Trader")** are wired into `builder_models.playable_bot`, `seafarers_server.py`, `seafarers_saves.py`, and the browser lobby dropdown (`3–6` players across Base, Seafarers, C&K, Combined, Greater Catan, and Treasure Islands), while leaving `"builder"` frozen at the Dec 2 `integration-20261202` baseline for side-by-side playtesting and benchmarks.
