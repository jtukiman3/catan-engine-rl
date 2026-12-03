# General measurement module — design (2026-12-03)

User direction: use the state-compression work **for measurement**, so experiments need fewer games, and make it
**general**, not specific to initial placement. Builds on `catan_engine.compression` (Track A, efc5cd0).

## The one rule: covariates must be pre-treatment

An experiment compares arms that differ in some decision layer: setup, play, trade, robber, and so on. A covariate may adjust the estimate only if
the treatment cannot have affected it. The module makes the user (or spec) declare the **treatment point**:

| treatment point | legal covariates |
|---|---|
| `board` (e.g. map generator) | seat only |
| `setup` (initial placement differs) | board features, seat, dice luck |
| `play` (same setup, different main-phase policy) | the above + the compressed post-setup state value |
| `turn:N` (policies identical before round N) | the above + the compressed state value at round N start |

Dice luck counts as pre-treatment because the dice are exogenous given the seed. Its effect, though, passes through state. The module uses the
existing luck measure (branch luck-eval 28397e8, `luck-adjusted-evaluation`), and only in its exogenous form (dice outcomes, not resources
gained, which do depend on placement). If unclear, leave it out.

Covariate models are **cross-fitted**: the predictor for a game is trained on other boards' folds. The result is an unbiased adjusted estimator
(AIPW / CUPED-style, with arms randomised by seat rotation).

## Package `catan_engine.measure`

```
python -m catan_engine.measure estimate RUN [--treatment-point setup|play|turn:N|board] [--policy P] [--covariates auto|none|LIST]
python -m catan_engine.measure maps RUN [RUN ...]      # map axes + where an effect varies across them
python -m catan_engine.measure power RUN --effect 0.02  # games needed, naive vs adjusted
```

1. **estimate**: per policy, win-rate excess (and any per-game metric, e.g. VP, game length). Reports:
   - naive vs adjusted estimate;
   - board-bootstrap CIs for both;
   - the **variance-reduction factor** and "equivalent games" (n_naive / n_adjusted for the same CI width).
   - Paired version for A vs B on the same boards/seeds.
2. **maps**: board-only features (pips per resource, resource scarcity, port types and reachability, best-spot quality, spot-quality spread,
   desert/robber position, Seafarers sea/islands where applicable).
   - Readable **map axes** via PCA/PLS, named by their top loadings, as Track A names components.
   - Heterogeneous effects: how a policy's excess (or seat advantage) varies along the axes, with stability flags (bootstrap) as in Track A.
   - Works for any mode whose board can be featurised; mode-specific features are optional groups.
3. **power**: given a pilot run, the games needed to detect a given effect, naive vs adjusted. This is the "how many simulations" answer.
4. Spec hook: `"analysis": {"measure": {"treatment_point": ...}}`. It runs after report and is outside identity/hashes, as the compression hook is.
   `COMPRESSION.md` sibling: `MEASURE.md` + `measure.json`.

## Validation (acceptance; must be in the note, not just tests)

- **A/A coverage:** on runs where arms are identical (or relabelled seats of one policy), the 95% adjusted CI must cover 0 at ≈95% over
  resampled subsets. Bias ≈ 0.
- **Real gain:** on existing runs (B1 4×3000 games, port-route-base-3p, the setup-play-factorial runs if present, a Seafarers run), report the
  variance-reduction factor per treatment point. Expected from earlier R²: setup point ≈ 1.1–1.3×, play point larger.
- **Agreement:** the adjusted estimate on a random half of the games is within its CI of the naive estimate on all games.
- **Leakage test:** a deliberate post-treatment covariate (e.g. post-setup state at treatment_point=setup) must be **refused**, with a message.

Limits: ≤4 workers, <4 GB, cached extraction (reuse Track A's cache).
