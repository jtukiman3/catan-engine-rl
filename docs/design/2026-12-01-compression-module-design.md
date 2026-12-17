# State-compression module + confidence-gated decisions — design (2026-12-01)

Follow-up to `docs/benchmarks/state-compression-2026-11-30.md` and `state-compression-theory-2026-12-01.md`.
The user's direction: turn the compression work into a **reusable module that runs alongside future experiments** and
shows **which parts of the state matter**, for human interpretability. Also experiment on top of the results.

## Track A — `catan_engine.compression` (the push)

A package in `src/` (not `scripts/`), so any experiment run can be analysed:

```
PYTHONPATH=src python -m catan_engine.compression analyze <experiments-run-dir> [--out DIR] [--max-games N]
PYTHONPATH=src python -m catan_engine.compression compare <run-dir-A> <run-dir-B>
```

Input: an experiments-framework run directory (spec + rows + `replays/*.json.gz`). Works for Base, Seafarers, C&K, combined.

1. **Extract** (`extract.py`). Re-walk replays and verify against the stored outcome. Per seat, at each turn start: the seat's own view →
   - named flat fields (`state_tokens.Layout.flat_names`);
   - field **groups** (own player, opponents, hexes, buildings, routes, global, mode-specific);
   - Builder-56 where defined (Base);
   - optionally the graph store (`state_graph`).
   Labels: win, final VP, VP gained over the next 5 rounds. float32 throughout; sample ≤ R rows per game; never a dense float64 corpus (the earlier OOM).
   Cache by run identity, so a second analysis of the same run is instant.
2. **Fit** (`fit.py`), split by board when boards vary, else by game:
   - constant and own-VP baselines;
   - logistic on all fields (ridge, λ on val);
   - PLS-d for d ∈ {1, 2, 4, 8};
   - an L1 path to k ∈ {2, 4, 8, 16} fields.
   Game-weighted log loss with board-bootstrap CIs.
3. **Interpret** (`interpret.py`): the human-readable part.
   - **What matters:** forward-selected top-k fields with marginal gain each; group importance by drop-group refit (loss increase when a
     whole group is removed); PLS component loadings, named by their top fields ("component 1 = VP margin + income + …").
   - **When it matters:** the same by game stage (early/mid/late by round tercile).
   - **How sure:** every importance claim gets a bootstrap stability score (the share of resamples where a field is in the top-k; rank CI).
     The report flags unstable claims rather than printing them as findings. This is Prop. 1–2 applied to interpretation.
   - **Information curve:** loss vs k and vs d. "k fields recover X% of the full model's gain."
4. **Compare** (`compare.py`): for two runs (e.g. policy A vs B), which fields' distributions and win-weights shift. It answers "what did the
   new policy change about the positions it reaches?".
5. **Report** (`report.py`): `COMPRESSION.md` + `compression.json` (allow_nan=False) in the run dir or `--out`. One page with plain
   language first and tables after.
6. **Hook:** an optional `"analysis": {"compression": {...}}` block in experiment specs, run after `report`. Off by default, so existing specs and
   hashes are unchanged. Must not affect `policy_hash` or `behavior_hash`.

Limits: memory < 4 GB at the default sample size; ≤ 4 workers; a 1,000-game run analysed in ≤ 10 min.
Tests: extraction alignment on a tiny run, group coverage (every field in exactly one group), drop-group correctness on synthetic data,
stability scores, report JSON NaN-safety, and the spec hook leaving hashes unchanged.

Acceptance: run on existing runs (port-route-base-3p, port-route-ck-4p, port-route-ns-4p, seafarers-l1-*) and check the Base
result agrees with M1a/M1c (VP margin, income, expansion and dev cards on top; PLS-d2 ≈ 78% of the gain).

## Track B — decisions on top of the theory

B1. **PLS-picker policy (the road tweak).** `builder-pls`: Builder's candidate build options, re-ranked by the PLS-d2 / logistic-56
afterstate value (the M2b models, saved as an artifact under `src/catan_engine/models/`). A head-to-head through the experiments framework,
3-player Base, random boards. Primary metric: win rate vs Builder, with board-clustered CI.

B2. **Confidence-gated search.** At each build decision, a bootstrap ensemble (K ≈ 20) of PLS-d2 models gives μ and σ for the top-2 gap.
If |μ|/σ ≥ τ, take the cheap pick (Builder or PLS). Else spend an MCTS search on that decision. Compare at **matched average compute**:
gated vs MCTS-always vs Builder. Sweep τ. The theory predicts that search is wasted on high-|μ|/σ decisions, so gating should keep most of
MCTS's gain at a fraction of its cost.

B2 depends on B1's artifact. Neither changes room defaults or merges anything; promotion is the user's call.
