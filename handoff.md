# Handoff: learned Catan bot, next milestone "Φ v0"

Written 2026-10-01 for an agent (Codex) starting with no prior context. Read it
fully before acting. The repository owner is "the user" below.

## 1. Project in one paragraph

This repo is a stdlib-only Python engine for CATAN covering the base game,
five Seafarers maps and Cities & Knights (C&K). It has a browser table for
human play (`python -m catan_engine.seafarers_server`), an RL boundary
(`catan_engine.rl.SeafarersEnv`), seat-rotated benchmarks, full session
recording, and a separate paid LLM policy called **JEV** (`jev.py`, the
TypeSafe API). The user has playtested the Seafarers engine extensively. They now
want a **learned bot that is separate from JEV**, and they have little or no
human game data. This file covers what was decided, what exists, and the next
milestone.

Key files:
- `src/catan_engine/seafarers.py`: `SeafarersGame`, the rules controller shared
  by the browser, RL and the headless tools.
- `src/catan_engine/rl.py`: `SeafarersEnv`, `RandomPolicy`, the `Policy`
  protocol (`choose_action(observation) -> action dict`), and replay records.
- `src/catan_engine/headless.py`: terminal runner and inspector (section 3).
- `src/catan_engine/visibility.py`: what each seat may see.
  `src/catan_engine/benchmark.py` and `src/catan_engine/recording.py`: heavy
  journaled benchmark runs.
- `README.md`: the sections "Seafarers RL and policy benchmarks" and "Headless
  runs and position inspection".
- `docs/SEAFARERS_STATUS.md`: the project status note. Add a short dated entry
  in its existing style when you finish something.

Run the tests from the repo root with `python -m pytest`; pyproject sets
`pythonpath=src`. CLI commands need `PYTHONPATH=src`. The machine has Python
3.14 and **numpy 2.4.2**. torch, scipy and sklearn are **not installed**.

## 2. State of git and the working tree (important)

- Branch `main`. The commits relevant here:
  - `22061a3`: baseline
  - `ba992cb`: env fast mode, `target_score`, `domestic_trade`
  - `a5d72e0`: headless CLI
  - `aded593`, `d1a9db1`: fixes from the Codex review
  - `4511a32`: `work/` ignored
- On a clean `git archive HEAD` export, **520 tests pass**.
- **Another session is concurrently editing this working tree, uncommitted.**
  Its work is a dark theme, map-delta previews in the log, and room options:
  - `seafarers.py`, `seafarers_maps.py`, `seafarers_server.py` and
    `seafarers_snapshot.py`
  - `seafarers_web/*`
  - `tests/test_seafarers_server.py`, `tests/js/...`, the new
    `tests/test_seafarers_options.py`, and `docs/SEAFARERS_STATUS.md`

  Do not commit, revert, stash, reformat or "fix" those files.
- **Work in a separate worktree** so neither of you breaks the other:
  `git worktree add ../catan-phi -b rl-phi-v0` from `main`. Commit there in
  small logical commits, staging only your own files. Leave the merge into
  `main` to the user unless they ask otherwise. Don't push.
- Known consequence of the other session's edits, verified: on its working
  tree, **existing replay files no longer verify**, because new game fields
  change `SeafarersEnv.fingerprint()`. On `HEAD` they verify. Generate your
  datasets from your worktree, which is based on `HEAD`. Don't rely on old
  replays from `work/`. A Codex review also claimed those edits expose the game
  seed in room views. That is unverified and not your task; just don't build on
  it.
- `work/` is git-ignored local evidence. Put experiment outputs in a new
  `work/<topic>-<date>/` directory, and never overwrite an existing one.

## 3. Already built and verified (use it, don't rebuild it)

`SeafarersEnv(scenario, players, max_steps, *, cities_knights=False, fast=False,
target_score=None, domestic_trade=True)`:
- **`fast=True`** applies actions in place instead of deep-copying the game each
  step. It produced trajectories and fingerprints identical to the default mode
  in the tests. If an action raises after validation, for example a malformed
  discard, the env is marked failed and refuses further steps; nothing is
  rolled back. Policies that may emit invalid parameters should use
  `fast=False` (CLI `--safe`) or validate first.
- **`target_score`** sets VP to win (5–30). It is stored in replay records, and
  older records still replay.
- **`domestic_trade=False`** removes player-to-player trade offers.

`python -m catan_engine.headless run`: parallel batch matchups.
- Options:
  - `--policies weighted,random,random` (one per seat)
  - `--rotate` (every cyclic seat rotation)
  - `--seed-range 1:301`, `--workers N`
  - `--target-vp`, `--no-domestic-trade`, `--max-steps`
  - `--output DIR` (summary.json + games.jsonl), `--save-replays`
- It reports win rate with a Wilson 95% CI per policy, truncation and error
  rates, steps and turns, action-type counts, and throughput.
- Results are identical for any worker count with local policies.
- Policies are named via `headless.POLICIES` (`random`, `weighted`), or as
  `module:factory` where `factory(seed) -> Policy`. Add new policies at import
  time, because worker processes re-import the module.
- `jev` must be named explicitly. It defaults to one worker and is flagged as
  non-reproducible.

`python -m catan_engine.headless show`: a text or `--json` view of any position.
- Sources: `--seed S --steps N`, `--replay FILE --step K`, or `--snapshot FILE`
  (a browser test-case download, base or Seafarers only).
- `--as-player P` hides other seats' private information.
- Python API: `make_env`, `play_game`, `run_batch`, `summarize`, `describe`,
  `position_json(env, viewer)`, `production(game)` (expected cards per roll per
  player, robber hex excluded), `env_from_replay`, `env_from_snapshot`.

Measured (one core, all seats weighted, while another heavy project was loading
the machine, so these are pessimistic):

| Setup | Default mode | `fast=True` |
|---|---|---|
| base | 296 steps/s | 838 steps/s |
| new-shores | 89 steps/s | 133 steps/s |
| base + C&K | 278 steps/s | 753 steps/s |

- 200 base games on 8 workers took 153 s.
- Random-policy base games average **about 1,800 steps and 245 turns**.
- Seafarers maps are slower because legal-move generation for `move_ship` costs
  about 3 ms per call and runs twice per step. That code is shared with the
  server; don't optimize it in this milestone.
- In a 60-game check, `weighted` won 46.7% (95% CI 35–59%) against two `random`
  seats, where chance is 33%.

Evidence and Codex review outputs are in `work/headless-20261001/`:
`EVIDENCE.md`, `review-dispositions.md` and `codex-*.txt`.

## 4. What the user decided (respect these; don't re-litigate)

**Research context.** Citations were verified. On base Catan, search plus hand
knowledge has been strongest:
- MCTS with domain priors: Szita et al. 2009; Dobre & Lascarides 2017/2018;
  Rubin et al. 2017.
- Catanatron's depth-2 AlphaBeta on a hand-tuned value function.

Pure RL has been expensive and modest:
- Gendre & Kaneko 2020: 2 players, no trading, 5 weeks on 32 cores and 2 GPUs,
  56.5% against JSettlers.
- Charlesworth 2021: PPO on the full game, about 450M decisions, "not close to
  a good human".

No published learned agents exist for Seafarers or C&K. Conclusion: don't train
from scratch. Bootstrap from a strong evaluation function.

**The plan:**
1. A fast env. Done.
2. A potential function Φ and a Φ-greedy heuristic bot. This is the next
   milestone.
3. Behavior cloning from the heuristic bot.
4. PPO self-play against a pool of opponents (random, weighted, heuristic and
   past checkpoints).
5. Optionally, expert iteration.

**Reward design, which the user explicitly liked:**
- The true objective stays the terminal reward: +1 for a win, −1 for a loss.
- Add **potential-based shaping**, `F = γΦ(s') − Φ(s)`, with Φ = **P(win |
  features), fitted from simulated games**. Shaping of this form doesn't change
  the optimal policy even if Φ is imperfect, so the user's intuitions only need
  to be useful, not exact.
- Fitting puts every feature in one currency, win probability. No hand-picked
  reward weights.
- The user wants **"gradients" as diagnostics**: ∂P/∂feature at given positions,
  converted to VP-equivalents (divided by ∂P/∂VP). They expect these exchange
  rates to vary by game state; that is fine and should be shown.
- Later, a privileged critic (trained on `research_state()`, which sees
  everything) and auxiliary prediction heads (final VP, winner, turns left).

**The user's playing intuitions, to encode as features and then test with
data:**
1. Some resource pairs are complementary: lumber with brick, wool with grain,
   ore with grain.
2. Ports break rule 1.
3. Longest road is worth VP but produces no resources.
4. Resources become less valuable when no remaining build can use them.

These are all captured by deriving complementarity from build costs rather than
hard-coding pairs:

| Build | Cost |
|---|---|
| Road | brick + lumber |
| Ship | lumber + wool |
| Settlement | brick + lumber + wool + grain |
| City | 2 grain + 3 ore |
| Development card | wool + grain + ore |
| C&K knight | wool + ore |
| C&K wall | 2 brick |

The costs are constants at the top of `seafarers.py`. Ships pair lumber with
wool, so base-game pair rules would be wrong on Seafarers maps.

**Trading:**
- No domestic (player-to-player) trading in phase 1: use `domestic_trade=False`.
  Bank and port trades stay.
- The user's later trade rule is "trade only if it gives an immediate benefit",
  that is, it enables a build this turn. Also refuse trades with the VP leader.

**Other decisions:**
- **VP target:** the user dislikes lowering it. They agreed to run **a portion of
  games at 8 VP** to observe behavior. Keep 10 (the scenario default) as the main
  setting.
- **Initial placement** is treated as its own subproblem later, with labels from
  rollouts.
- **JEV** is a possible warm start or opponent. The user says it is "very
  fast". Its quality and cost are untested; `recording.py` assumes $0.042 per
  million input tokens. **Make no paid JEV calls without the user's explicit
  go-ahead.**

## 5. Next milestone: Φ v0 (features, win-probability fit, Φ-greedy bot)

Scope: 3-player **base** game first, then the Seafarers maps. C&K is out of
scope for v0 (commodities, barbarians, improvements); raise a clear
`NotImplementedError` or document what is ignored. Run all games for this
milestone with `--no-domestic-trade`.

### 5a. Feature extraction: `src/catan_engine/features.py` (stdlib only)

`features(game_or_view, player) -> dict[str, float]` with stable names.

- **Hard rule: only information player `player` could know.** That means the
  public board, their own hand and cards, opponents' hand *counts*, and public
  history. Never read opponents' card identities, deck order, RNG state or fog
  truth.
- Computing features from `headless.position_json(env, viewer=player)` or the
  seat's observation makes this automatic. If you read the game object directly
  for speed, add the leak test below.
- Keep the feature definitions in one clearly separated, well-commented place.
  The user may want to write or edit them; this is their domain knowledge, and
  learning is part of their goal.

Minimum feature set, for the player and relative to the best opponent:

1. **Score:** VP (public plus own hidden VP cards), VP still needed, the leader's
   VP, and the margin to the leader.
2. **Production:** expected cards per roll by resource and in total, from
   `headless.production`. Also resource variety (count of non-zero resources),
   gold rate, and the robber's cost to you.
3. **Trade rates per resource:** 4 (bank), 3 (generic port) or 2 (resource
   port).
4. **Turns to afford each build**, in rounds, where one round is N rolls and
   income per round is `r_x = N × per-roll rate`. With hand `h`, cost `c`, trade
   rate `t_x` and gold rate `g`:
   - shortfall `D(T) = Σ_x max(0, c_x − h_x − T·r_x)`
   - tradeable surplus `S(T) = Σ_x max(0, h_x + T·r_x − c_x) / t_x + T·g·N`
   - the result is the smallest `T` in [0, 50] with `D(T) ≤ S(T)`, found by
     binary search to 0.05. Use 50 when no such `T` exists.

   This is a continuous approximation (no flooring); document that.
5. **Dead builds:** a build is dead when you have no pieces left, no legal
   target, or (for settlements) no open legal site reachable within 2 new road
   or ship segments. A dead build gets a turns-to-afford of 50 and a flag.
   Optional: a **marginal card value** per resource, meaning how much one more
   card of it reduces Σ turns-to-afford over live builds. This is the user's
   "unusable resources" point.
6. **Expansion:** the number of reachable open settlement sites (within 2
   segments) and the best pip total among them. On Seafarers maps, also
   reachable island bonuses and unexplored hexes next to your network.
7. **Longest route:** your length, your margin to the best opponent, and whether
   you hold the award. **Largest army:** knights played, the margin, and whether
   you hold it.
8. **Risk:** hand size, and expected cards lost to a 7. Each roll is a 7 with
   probability 1/6; anyone holding more than 7 cards discards half.
9. **Intuition tests:** pair-interaction terms lumber×brick, ore×grain and
   wool×grain income. These exist so the fit can say whether the pairs add
   anything beyond turns-to-afford.

Tests, written first:
- Turns-to-afford examples computed by hand:
  - a plain case;
  - a case where a 2:1 port makes a city reachable sooner;
  - a dead-build case;
  - a gold case.
- **No-leak test:** changing hidden information, such as the identities in an
  opponent's hand at the same count, the development deck order or the RNG
  state, leaves every feature unchanged.
- Features compute for base and all five Seafarers maps on seeded positions.

### 5b. Dataset and fit (numpy allowed here only; keep the engine stdlib-only)

- **Generate games:** `headless run --save-replays --no-domestic-trade` across
  many seeds. Round 0 uses `weighted` and `random` seats. Replay each game; at
  the start of every player's turn (phase `roll`), record each seat's features
  and the label "this seat won". Exclude truncated and errored games.
- **Avoid the classic leak:** positions from one game are correlated, so
  **split train and test by seed**, never by row.
- **Model:** L2-regularized logistic regression on standardized features (numpy
  IRLS or gradient descent). If you think it necessary, add numpy as an optional
  dependency group in pyproject (e.g. `research`), but **don't install anything
  new without asking the user**.
- **Report** (markdown and JSON in a new `work/phi-v0-<date>/`):
  - held-out log loss and AUC, compared with a constant (1/N) baseline and a
    VP-only model;
  - a calibration table by deciles;
  - standardized coefficients;
  - feature-group ablations (change in held-out log loss);
  - **VP-equivalents per feature**, plus ∂P/∂feature at representative early,
    mid and late positions.

  It must explicitly answer the user's intuition questions:
  - Do the pair terms beat or add to turns-to-afford?
  - Does including port rates improve fit?
  - What is longest-route margin worth compared with expansion features?
- **Iterate:** weights fitted on random-play data describe random play, which
  is the trap Catanatron fell into. After 5c, refit once on games played by the
  Φ bot (round 1) and compare.

### 5c. Φ-greedy bot

- Register it as a headless policy (for example `phi`, or `module:factory`). It
  scores each legal move by Φ of the resulting position for its own seat.
- Only evaluate afterstates that don't depend on hidden information: builds,
  bank and port trades, `end_turn`, and robber placement.
- Handle chance moves without peeking:
  - **Development card purchase:** expected value over the deck composition the
    player can infer. Never draw from a copied real deck.
  - **Steal:** take from the leader.
  - **Rolls:** forced.
- Choose discard and gold parameters greedily by Φ.
- If you copy the game to compute afterstates, keep the no-leak guarantee and
  test it.
- **Initial placement:** greedy by Φ for now; a dedicated solver comes later.
- Watch decision speed. Copying a game costs about 3.5 ms on base and about
  7 ms on new-shores, so prefer computing features from small deltas, or
  pruning, over full copies when a turn has many options.

### 5d. Evaluation and acceptance

- `headless run --policies phi,weighted,weighted --rotate --seed-range 1:301
  --no-domestic-trade`. Also run against `random,random`, and against
  `phi_round0` vs `phi_round1` after the refit.
- **Done when all of the following hold:**
  1. All tests pass in your worktree, including the new feature, no-leak and
     bot tests.
  2. The fit report exists and answers the intuition questions with held-out
     numbers.
  3. `phi`'s win-rate 95% CI lower bound against two `weighted` seats is above
     33.3% on base.
  4. A smaller comparison at `--target-vp 8` on part of the games, reporting
     game length and win rates against the 10-VP runs.
- Report what is implemented, what is verified, and what is still untested, as
  separate lists.

## 6. After Φ v0 (outline only; confirm with the user before starting)

1. Seafarers features and evaluation, then C&K features.
2. Initial placement as a separate subproblem: rank candidate sites by Φ, label
   the top ~10 by Φ-bot rollouts, then train a placement model.
3. A bounded JEV evaluation, about 20 games against weighted on base. **Needs
   the user's approval for paid calls.** It measures quality, cost and latency.
   If JEV is good, use it as an opponent and for labelling high-leverage
   decisions.
4. Behavior cloning from the Φ bot, then PPO self-play from that start, with
   the shaping reward and auxiliary heads. **Needs torch: ask before
   installing.**
   - Use a graph or entity network over hexes, vertices and edges so one model
     covers all map shapes.
   - Choose actions in two steps: action type first, then target and
     parameters, with masking.
5. Domestic trading as its own later problem, using the user's
   "immediate-benefit" rule as the baseline.

## 7. Working agreements

- **Tests first.** Don't change the default behavior of `SeafarersEnv`,
  `benchmark`, the server, the UI or JEV. Keep the engine stdlib-only.
- Match the surrounding style: compact typed Python, short docstrings that
  explain why, and comment density like `rl.py`.
- Get an adversarial review of your diff before calling the milestone done. A
  second model is ideal. Verify each finding yourself, then record each as
  fixed, rejected with a reason, or deferred, in your `work/` directory.
- Explain consequential decisions briefly. Keep the user's preferences in mind:
  - the smallest useful milestone;
  - "implemented", "verified" and "usable" kept distinct;
  - no endless polishing.
- **End with:** what is now usable, what remains for the milestone, and one
  recommended next action.

**Open questions for the user** (ask; don't assume):
- Do they want to write or edit the feature definitions themselves?
- May numpy become an optional `research` dependency, and torch later?
- Budget and approval for a JEV evaluation.
- Whether the other session's change that breaks replay fingerprints should
  exclude UI-only fields from the fingerprint, or bump the replay schema.
