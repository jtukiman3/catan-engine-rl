"""Interpret: which fields and groups carry the win-relevant information, when, and how sure we are.

- **What matters:** forward-selected top-k fields with each one's marginal val gain; group importance
  by refitting the full model without a group ("unique": share of the full model's gain lost) and
  with only that group ("alone": share recovered); PLS components named by their largest weights.
- **When:** the same per game stage (early / mid / late by train round terciles).
- **How sure:** the top-k selection is refit on ``boots`` board-bootstrap resamples of the training
  games; each field gets the share of resamples where it is in the top-k and a rank interval. Claims
  below ``STABLE`` are flagged unstable, not reported as findings. Group claims use a paired board
  bootstrap over test games (share of draws where removing the group hurts; rank interval).
- **Information curve:** test loss and recovered share of the full model's gain vs k and vs d.

Losses are cross-fitted (``fit`` module docstring): every game is scored by models that never saw its
board. Recovery = (L_constant - L) / (L_constant - L_full); ``recovery_beyond_vp`` uses own VP as the
reference instead of the constant (the M1a convention, there against boosted trees).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from . import fit as F
from .groups import groups_for, pretty

STAGES = ("early", "mid", "late")
STABLE = 0.8
TOP_K = 8
STAGE_K = 5
KMAX = 16
DEFAULT_BOOTS = 30
DRAWS = 2000


def stage_cutpoints(rounds: np.ndarray) -> tuple[int, int]:
    """Integer cutpoints (c1, c2): early = round < c1, mid = c1 <= round < c2, late = round >= c2 (~1/3 each)."""
    values = np.arange(int(rounds.max()) + 2)
    below = np.array([(rounds < c).mean() for c in values])
    c1 = int(values[np.argmin(np.abs(below - 1 / 3))])
    c2 = int(values[np.argmin(np.abs(below - 2 / 3))])
    return c1, max(c2, c1 + 1)


def stage_of(rounds: np.ndarray, cuts: tuple[int, int]) -> np.ndarray:
    return (rounds >= cuts[0]).astype(np.int64) + (rounds >= cuts[1]).astype(np.int64)


def _recovery(loss: float, ref: float, full: float) -> float | None:
    return (ref - loss) / (ref - full) if ref - full > 1e-9 else None


def _boot_weights(data: F.Data, base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training weights times each board's multiplicity in one bootstrap resample of the training boards."""
    games = np.unique(data.g[base > 0])
    boards, inverse = np.unique(data.board[games], return_inverse=True)
    mult = np.bincount(rng.integers(0, len(boards), len(boards)), minlength=len(boards)).astype(np.float64)
    per_game = np.zeros(len(data.board))
    per_game[games] = mult[inverse]
    return base * per_game[data.g]


def _stability(main: list[int], boots: list[list[int]], k: int, names: list[str]) -> dict[str, Any]:
    """Share of resamples with each field in the top-k, its rank interval, and the stable/unstable split."""
    count = len(boots)
    shares: dict[int, float] = {}
    ranks: dict[int, list[int]] = {}
    for order in boots:
        for rank, j in enumerate(order[:k], start=1):
            shares[j] = shares.get(j, 0) + 1 / count
            ranks.setdefault(j, []).append(rank)

    def entry(j: int) -> dict:
        r = ranks.get(j, []) + [k + 1] * (count - len(ranks.get(j, [])))
        lo, hi = np.percentile(r, [5, 95]) if r else (k + 1, k + 1)
        return {"field": names[j], "label": pretty(names[j]), "share": round(shares.get(j, 0.0), 4),
                "rank_lo": int(lo), "rank_hi": int(hi), "rank_note": f">{k} = not in the top {k}"}

    claims = [entry(j) for j in main[:k]]
    others = sorted((j for j in shares if j not in main[:k] and shares[j] >= 0.25), key=lambda j: -shares[j])
    return {"k": k, "resamples": count, "threshold": STABLE, "claims": claims,
            "stable": [c["field"] for c in claims if c["share"] >= STABLE],
            "unstable": [c["field"] for c in claims if c["share"] < STABLE],
            "alternatives": [entry(j) for j in others]}


def fit_models(data: F.Data, fold: int | None, *, own_vp: int | None, groups: dict[str, list[int]],
               screen: int | None, kmax: int) -> dict[str, Any]:
    """Every model of one fit (a cross-fit fold, or the main fit when ``fold`` is None).

    Returns {"pred": {model: test predictions} (cross-fit only), "val": {model: val loss}, and the
    fitted pieces the report names (lambda, forward order, PLS weights)}."""
    w, val, test = data.splits(fold)
    whole = data.whole()
    targets = [val] + ([test] if test is not None else [])
    pred: dict[str, np.ndarray] = {}
    vals: dict[str, float] = {}

    def add(name: str, predict) -> None:
        outs = [predict(t.X) for t in targets]
        vals[name] = F.game_loss(outs[0], val)
        if test is not None:
            pred[name] = outs[1]

    use = w > 0
    rate = float(np.average(data.y[use], weights=w[use]))
    add("constant", lambda X: np.full(len(X), rate))
    if own_vp is not None:
        b = F.fit_small(whole.X, [own_vp], whole.y, w)
        add("own_vp", lambda X, b=b: F.predict_small(X, [own_vp], b))
    lam, full_beta, ridge_path = F.ridge_on_val(whole, w, val)
    add("full", lambda X: F.predict_ridge(X, full_beta))
    Wm, center, rotations = F.pls_weights(whole.X, whole.y, w, max(F.PLS_DIMS))
    pls_betas = {}
    for d in F.PLS_DIMS:
        if d > len(rotations):
            continue
        R = rotations[d - 1]
        b = F.fit_small(F.pls_scores(whole.X, center, R), list(range(d)), whole.y, w)
        pls_betas[d] = b
        add(f"pls_d{d}", lambda X, R=R, b=b, d=d: F.predict_small(F.pls_scores(X, center, R), list(range(d)), b))
    l1 = F.l1_path(whole, w, val)
    for k, e in l1["chosen"].items():
        add(f"l1_k{k}", lambda X, e=e: F.predict_small(X, e["support"], e["beta"]))
    fwd = F.forward_select(whole, val, kmax, w=w, screen=screen)
    for step in fwd["path"]:
        cols = fwd["order"][:step["k"]]
        add(f"top_k{step['k']}", lambda X, cols=cols, b=step["beta"]: F.predict_small(X, cols, b))
    for g, cols in groups.items():
        free = np.ones(len(data.names), dtype=bool)
        free[cols] = False
        b = F.fit_ridge(whole.X, whole.y, w, lam=lam, beta0=full_beta, free=free)
        add(f"drop:{g}", lambda X, b=b: F.predict_ridge(X, b))
        b = F.fit_ridge(whole.X, whole.y, w, lam=lam, free=~free)
        add(f"alone:{g}", lambda X, b=b: F.predict_ridge(X, b))
    return {"pred": pred, "val": vals, "lambda": lam, "ridge_path": ridge_path, "forward": fwd, "pls_w": Wm,
            "pls_betas": pls_betas, "l1": l1}


def analyse(X: np.ndarray, names: list[str], y: np.ndarray, game: np.ndarray, rounds: np.ndarray,
            board_of_game: np.ndarray, *, feature_set: str, own_vp: str, seed: int, boots: int = DEFAULT_BOOTS,
            top_k: int = TOP_K, kmax: int = KMAX, draws: int = DRAWS, log=None) -> dict[str, Any]:
    """Every fit and interpretation for one feature set; returns a JSON-ready dict."""
    t0 = time.time()
    say = log or (lambda msg: None)
    data = F.make_data(X, names, y, game, rounds, board_of_game, seed=seed)
    names = data.names
    K = data.folds
    screen = None if len(names) <= 64 else 16
    groups = groups_for(names, feature_set)
    vp_col = names.index(own_vp) if own_vp in names else None
    out: dict[str, Any] = {
        "feature_set": feature_set, "fields": len(names), "dropped_constant": len(data.dropped),
        "rows": int(len(data.y)), "games": int(len(data.board)), "boards": int(len(np.unique(data.board))),
        "folds": K, "evaluation": f"{K}-fold cross-fit by board: each fold trained on {K - 2} folds, tuned on the "
                                  "next fold, scored on its own; every game scored once",
        "selection": "exhaustive forward selection" if screen is None else
                     f"forward selection, each step trying the {screen} fields with the largest score statistic"}

    # ---- cross-fitted predictions: every game is a test game exactly once
    oof: dict[str, np.ndarray] = {}
    val_losses: dict[str, list[float]] = {}
    lambdas = []
    for f in range(K):
        fitted = fit_models(data, f, own_vp=vp_col, groups=groups, screen=screen, kmax=kmax)
        a, b = data.fold_rows[f]
        for m, p in fitted["pred"].items():
            oof.setdefault(m, np.full(len(data.y), np.nan))[a:b] = p
        for m, v in fitted["val"].items():
            val_losses.setdefault(m, []).append(v)
        lambdas.append(fitted["lambda"])
        say(f"[{feature_set}] cross-fit fold {f + 1}/{K} {time.time() - t0:.0f}s")
    models = [m for m in oof if not np.isnan(oof[m]).any()]   # a model every fold produced

    # ---- the main fit names things: field order, PLS loadings, stage subsets
    main = fit_models(data, None, own_vp=vp_col, groups=groups, screen=screen, kmax=kmax)
    out["full_model"] = {"lambda_main": main["lambda"], "lambda_folds": lambdas, "ridge_path_main": main["ridge_path"]}
    say(f"[{feature_set}] main fit {time.time() - t0:.0f}s")

    whole = data.whole()
    cuts = stage_cutpoints(data.rounds)
    stage = stage_of(data.rounds, cuts)
    G = len(data.board)
    loss = {m: F.per_game(F.row_log_loss(oof[m], data.y), data.g, G) for m in models}
    stage_loss = {m: {s: F.per_game(F.row_log_loss(oof[m], data.y), data.g, G, stage == i)
                      for i, s in enumerate(STAGES)} for m in models}
    L = {m: float(np.nanmean(v)) for m, v in loss.items()}
    full, const = L["full"], L["constant"]
    vp_ref = L.get("own_vp")

    def summary(m: str) -> dict:
        return {"val": float(np.mean(val_losses[m])), "test": L[m], "recovery": _recovery(L[m], const, full),
                "recovery_beyond_vp": None if vp_ref is None else _recovery(L[m], vp_ref, full),
                "minus_full": F.board_bootstrap(loss[m] - loss["full"], data.board, draws=draws, seed=seed),
                "stage": {s: float(np.nanmean(stage_loss[m][s])) for s in STAGES}}

    out["models"] = {m: summary(m) for m in models}
    fwd = main["forward"]
    val0 = main["val"]["constant"]
    out["curve"] = {
        "k": [{"k": st["k"], "field": names[st["field"]], "label": pretty(names[st["field"]]), "val": st["val"],
               "marginal_val_gain": (fwd["path"][i - 1]["val"] if i else val0) - st["val"],
               "test": L.get(f"top_k{st['k']}"), "recovery": out["models"].get(f"top_k{st['k']}", {}).get("recovery")}
              for i, st in enumerate(fwd["path"])],
        "pls": [{"d": d, "test": L[f"pls_d{d}"], "recovery": out["models"][f"pls_d{d}"]["recovery"],
                 "recovery_beyond_vp": out["models"][f"pls_d{d}"]["recovery_beyond_vp"]}
                for d in F.PLS_DIMS if f"pls_d{d}" in L],
        "l1": [{"k": k, "nnz": len(e["support"]), "fields": [names[j] for j in e["support"]], "test": L[f"l1_k{k}"],
                "recovery": out["models"][f"l1_k{k}"]["recovery"]}
               for k, e in main["l1"]["chosen"].items() if f"l1_k{k}" in L],
        "note": "test losses are cross-fitted (each fold runs its own selection); the fields listed are the main fit's",
    }

    # ---- PLS components of the main fit, named by their largest weights (+ = raises the win chance)
    Wm, pls_betas = main["pls_w"], main["pls_betas"]
    ref = pls_betas.get(2, pls_betas.get(max(pls_betas))) if pls_betas else None
    comps = []
    for c in range(min(Wm.shape[1], 4)):
        sign = -1.0 if ref is not None and c + 1 < len(ref) and ref[c + 1] < 0 else 1.0
        wv = sign * Wm[:, c]
        top = np.argsort(-np.abs(wv))[:5]
        share = {g: float(np.sum(wv[cols] ** 2)) for g, cols in groups.items()}
        comps.append({"component": c + 1,
                      "top": [{"field": names[j], "label": pretty(names[j]), "weight": float(wv[j])} for j in top],
                      "name": " ".join(f"{'+' if wv[j] > 0 else '-'}{pretty(names[j])}" for j in top[:3]),
                      "top5_weight_share": float(np.sum(wv[top] ** 2)),
                      "group_share": dict(sorted(share.items(), key=lambda kv: -kv[1]))})
    out["pls_components"] = comps

    # ---- group importance: paired board bootstrap over all (cross-fitted) games
    group_rows, unique_draws = [], {}
    for g in groups:
        if f"drop:{g}" not in L:
            continue
        diff = loss[f"drop:{g}"] - loss["full"]
        unique_draws[g] = F.bootstrap_means(diff, data.board, draws=draws, seed=seed)
        group_rows.append({
            "group": g, "fields": len(groups[g]),
            "unique": (L[f"drop:{g}"] - full) / (const - full) if const - full > 1e-9 else None,
            "alone": out["models"][f"alone:{g}"]["recovery"],
            "loss_increase": F.board_bootstrap(diff, data.board, draws=draws, seed=seed),
            "share_draws_hurts": float(np.mean(unique_draws[g] > 0)),
            "stage_unique": {s: _stage_share(stage_loss, g, s) for s in STAGES}})
    if group_rows:
        matrix = np.array([unique_draws[r["group"]] for r in group_rows])
        ranks = (-matrix).argsort(axis=0).argsort(axis=0) + 1
        for i, r in enumerate(group_rows):
            lo, hi = np.percentile(ranks[i], [5, 95])
            r["rank_lo"], r["rank_hi"] = int(lo), int(hi)
            r["stable"] = r["share_draws_hurts"] >= STABLE
    group_rows.sort(key=lambda r: -(r["unique"] or 0))
    out["groups"] = group_rows

    # ---- stages (main split): per-stage selection, and the full model's gain per stage
    w_main, val_main, _ = data.splits(None)
    stage_val = stage_of(val_main.rounds, cuts)
    stage_fits = [(w_main * (stage == i), val_main.mask(np.flatnonzero(stage_val == i))) for i in range(3)]
    stage_main = [F.forward_select(whole, va, STAGE_K, w=ws / ws[ws > 0].mean(), screen=screen)["order"]
                  for ws, va in stage_fits]
    say(f"[{feature_set}] stage selection {time.time() - t0:.0f}s")

    # ---- stability: refit the main selections on bootstrap resamples of training boards
    rng = np.random.default_rng(seed + 1)
    boot_orders: list[list[int]] = []
    boot_stage: list[list[list[int]]] = [[] for _ in STAGES]
    for b in range(boots):
        wb = _boot_weights(data, w_main, rng)
        boot_orders.append(F.forward_select(whole, val_main, top_k, w=wb, screen=screen)["order"])
        for i, (_, va) in enumerate(stage_fits):
            ws = wb * (stage == i)
            boot_stage[i].append(F.forward_select(whole, va, STAGE_K, w=ws / max(ws[ws > 0].mean(), 1e-12),
                                                  screen=screen)["order"])
        if (b + 1) % 10 == 0:
            say(f"[{feature_set}] bootstrap {b + 1}/{boots} {time.time() - t0:.0f}s")
    out["stability"] = _stability(fwd["order"], boot_orders, top_k, names)
    out["stages"] = {
        "cutpoints": {"early": f"round < {cuts[0]}", "mid": f"{cuts[0]} <= round < {cuts[1]}",
                      "late": f"round >= {cuts[1]}"},
        "rows": [int((stage == i).sum()) for i in range(3)],
        "by_stage": {s: {"full_gain": float(np.nanmean(stage_loss["constant"][s]) - np.nanmean(stage_loss["full"][s])),
                         "stability": _stability(stage_main[i], boot_stage[i], STAGE_K, names)}
                     for i, s in enumerate(STAGES)}}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _stage_share(stage_loss: dict, g: str, s: str) -> float | None:
    drop = float(np.nanmean(stage_loss[f"drop:{g}"][s]))
    full = float(np.nanmean(stage_loss["full"][s]))
    const = float(np.nanmean(stage_loss["constant"][s]))
    return (drop - full) / (const - full) if const - full > 1e-9 else None
