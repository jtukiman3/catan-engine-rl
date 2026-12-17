#!/usr/bin/env python3
"""State-compression milestone 1a: how few Builder-56 features predict "this seat wins"?

Access curve (greedy forward selection, logistic), context-conditional subsets
(per game stage and per k-means cluster, each against a static subset with the
same per-context coefficients), bandwidth curve (PCA-d / PLS-d -> logistic), and
full-state references (logistic, HistGradientBoosting).

Everything is chosen on train/val; test is scored once, at the end. Log loss is
averaged over a game's rows, then equally over games; CIs are paired bootstraps
over boards. Development data: results are exploratory.

Spec: docs/superpowers/specs/2026-11-30-state-compression-design.md (milestone 1a)
Needs scikit-learn (KMeans, HistGradientBoosting): ``pip install -e .[compression]``.

    python scripts/compression_baselines.py --rows work/.../seqval-bbb --out work/.../m1a
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "3")

import argparse  # noqa: E402
from dataclasses import dataclass  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

EPS = 1e-7
STAGES = ("early", "mid", "late")


@dataclass
class Split:
    X: np.ndarray        # [rows, F] float64, standardised with train statistics
    y: np.ndarray        # [rows] float64
    g: np.ndarray        # [rows] game index within this split, 0..games-1
    rounds: np.ndarray   # [rows] int: turn // players
    board: np.ndarray    # [games] board id per game

    @property
    def games(self) -> int:
        return len(self.board)

    def subset(self, mask: np.ndarray) -> "Split":
        return Split(self.X[mask], self.y[mask], self.g[mask], self.rounds[mask], self.board)


# ---------- metrics ----------

def row_log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def per_game(values: np.ndarray, g: np.ndarray, games: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Mean of ``values`` over each game's rows (NaN for a game with no rows under ``mask``)."""
    if mask is not None:
        values, g = values[mask], g[mask]
    total = np.bincount(g, values, minlength=games)
    count = np.bincount(g, minlength=games)
    out = np.full(games, np.nan)
    out[count > 0] = total[count > 0] / count[count > 0]
    return out


def game_loss(p: np.ndarray, split: Split, mask: np.ndarray | None = None) -> float:
    return float(np.nanmean(per_game(row_log_loss(p, split.y), split.g, split.games, mask)))


def game_weights(g: np.ndarray, games: int) -> np.ndarray:
    """Row weights 1 / rows-in-game, scaled to mean 1, so every game counts equally in a fit."""
    count = np.bincount(g, minlength=games).astype(np.float64)
    w = 1.0 / count[g]
    return w / w.mean()


def board_bootstrap(diff: np.ndarray, board: np.ndarray, *, draws: int, seed: int) -> dict:
    """Mean per-game paired difference with a 95% CI from resampling whole boards."""
    ok = ~np.isnan(diff)
    diff, board = diff[ok], board[ok]
    boards, inverse = np.unique(board, return_inverse=True)
    total = np.bincount(inverse, diff)
    count = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(boards), size=(draws, len(boards)))
    samples = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "games": int(len(diff)),
            "boards": int(len(boards)), "draws": int(draws)}


# ---------- logistic regression (ridge, Newton) ----------

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def design(X: np.ndarray, cols: list[int]) -> np.ndarray:
    out = np.empty((len(X), len(cols) + 1))
    out[:, 0] = 1.0
    if cols:
        out[:, 1:] = X[:, cols]
    return out


def fit_logistic(D: np.ndarray, y: np.ndarray, w: np.ndarray, *, lam: float = 1e-4,
                 beta: np.ndarray | None = None, iters: int = 50, tol: float = 1e-7) -> np.ndarray:
    """Weighted logistic regression on design ``D`` (column 0 = intercept, unpenalised) by damped Newton."""
    n, m = D.shape
    beta = np.zeros(m) if beta is None else np.asarray(beta, dtype=np.float64).copy()
    penalty = np.full(m, lam)
    penalty[0] = 0.0
    wsum = w.sum()

    def objective(b):
        return float(w @ row_log_loss(sigmoid(D @ b), y)) / wsum + 0.5 * float(penalty @ (b * b))

    current = objective(beta)
    for _ in range(iters):
        p = sigmoid(D @ beta)
        grad = D.T @ (w * (p - y)) / wsum + penalty * beta
        H = (D * (w * p * (1 - p))[:, None]).T @ D / wsum + np.diag(penalty + 1e-10)
        step = np.linalg.solve(H, grad)
        scale = 1.0
        while True:
            candidate = beta - scale * step
            value = objective(candidate)
            if value <= current + 1e-12 or scale < 1e-4:
                break
            scale *= 0.5
        beta, improvement, current = candidate, current - value, value
        if np.max(np.abs(scale * step)) < tol or improvement < 1e-12:
            break
    return beta


def predict_logistic(X: np.ndarray, cols: list[int], beta: np.ndarray) -> np.ndarray:
    return sigmoid(design(X, cols) @ beta)


def fit_predict(train: Split, cols: list[int], others: list[Split], lam: float) -> tuple[np.ndarray, list[np.ndarray]]:
    beta = fit_logistic(design(train.X, cols), train.y, game_weights(train.g, train.games), lam=lam)
    return beta, [predict_logistic(s.X, cols, beta) for s in others]


def forward_select(train: Split, val: Split, kmax: int, *, lam: float, log=None, label: str = "") -> dict:
    """Greedy forward selection: add the feature that most lowers game-averaged val log loss."""
    w = game_weights(train.g, train.games)
    features = train.X.shape[1]
    selected: list[int] = []
    beta = None
    path = []
    for step in range(min(kmax, features)):
        best = None
        for j in range(features):
            if j in selected:
                continue
            cols = selected + [j]
            start = None if beta is None else np.r_[beta, 0.0]
            b = fit_logistic(design(train.X, cols), train.y, w, lam=lam, beta=start)
            loss = game_loss(predict_logistic(val.X, cols, b), val)
            if best is None or loss < best[0]:
                best = (loss, j, b)
        selected.append(best[1])
        beta = best[2]
        path.append({"k": step + 1, "feature": best[1], "val_loss": best[0], "beta": beta.tolist()})
        if log:
            log(f"select {label} k={step + 1} +{best[1]} val {best[0]:.5f}")
    return {"order": selected, "path": path}


# ---------- contexts ----------

def stage_cutpoints(rounds: np.ndarray) -> tuple[int, int]:
    """Integer cutpoints (c1, c2): early = round < c1, mid = c1 <= round < c2, late = round >= c2, each ~1/3 of rows."""
    values = np.arange(int(rounds.max()) + 2)
    below = np.array([(rounds < c).mean() for c in values])
    c1 = int(values[np.argmin(np.abs(below - 1 / 3))])
    c2 = int(values[np.argmin(np.abs(below - 2 / 3))])
    if c2 <= c1:
        c2 = c1 + 1
    return c1, c2


def stage_of(rounds: np.ndarray, cuts: tuple[int, int]) -> np.ndarray:
    return (rounds >= cuts[0]).astype(np.int64) + (rounds >= cuts[1]).astype(np.int64)


def fit_kmeans(X: np.ndarray, clusters: int, *, seed: int, sample: int = 200_000):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    return KMeans(n_clusters=clusters, n_init=4, random_state=seed).fit(X[rows])


def context_predictions(train: Split, others: list[Split], ctx_train: np.ndarray, ctx_others: list[np.ndarray],
                        cols_per_ctx: list[list[int]], lam: float) -> list[np.ndarray]:
    """One logistic model per context (its own columns), predictions assembled over all rows."""
    outs = [np.zeros(len(s.y)) for s in others]
    for c, cols in enumerate(cols_per_ctx):
        sub = train.subset(ctx_train == c)
        beta = fit_logistic(design(sub.X, cols), sub.y, game_weights(sub.g, sub.games), lam=lam)
        for out, s, ctx in zip(outs, others, ctx_others):
            mask = ctx == c
            out[mask] = predict_logistic(s.X[mask], cols, beta)
    return outs


# ---------- bandwidth: PCA and weighted PLS1 ----------

def pca_rotation(X: np.ndarray, dmax: int) -> np.ndarray:
    cov = np.cov(X, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    return vectors[:, np.argsort(values)[::-1][:dmax]]


def pls_rotations(X: np.ndarray, y: np.ndarray, w: np.ndarray, dmax: int) -> list[np.ndarray]:
    """Weighted PLS1 (NIPALS); returns R_d (F x d) with scores = (X - mean) @ R_d, for d = 1..dmax."""
    mean = (w[:, None] * X).sum(0) / w.sum()
    E = X - mean
    f = y - (w @ y) / w.sum()
    W, P = [], []
    for _ in range(dmax):
        wv = E.T @ (w * f)
        norm = np.linalg.norm(wv)
        if norm < 1e-12:
            break
        wv /= norm
        t = E @ wv
        tt = (w * t) @ t
        p = E.T @ (w * t) / tt
        q = (w * t) @ f / tt
        E -= np.outer(t, p)
        f = f - q * t
        W.append(wv)
        P.append(p)
    Wm, Pm = np.array(W).T, np.array(P).T
    return [Wm[:, :d] @ np.linalg.inv(Pm[:, :d].T @ Wm[:, :d]) for d in range(1, Wm.shape[1] + 1)]


# ---------- boosted trees ----------

def fit_hgb(train: Split, val: Split, cols: list[int], *, leaf_grid: tuple[int, ...], max_iter: int,
            every: int, seed: int, log=None, label: str = "") -> dict:
    """HistGradientBoosting per leaf count; the iteration count and leaf count are chosen on val log loss."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    w = game_weights(train.g, train.games)
    best = None
    for leaves in leaf_grid:
        model = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=max_iter, max_leaf_nodes=leaves,
                                               min_samples_leaf=100, l2_regularization=1.0,
                                               early_stopping=False, random_state=seed)
        model.fit(train.X[:, cols], train.y.astype(int), sample_weight=w)
        for i, proba in enumerate(model.staged_predict_proba(val.X[:, cols]), start=1):
            if i % every and i != max_iter:
                continue
            loss = game_loss(proba[:, 1], val)
            if best is None or loss < best["val_loss"]:
                best = {"val_loss": loss, "leaves": leaves, "iters": i, "model": model}
        if log:
            log(f"hgb {label} leaves={leaves} best so far {best['leaves']}/{best['iters']} val {best['val_loss']:.5f}")
    return best


def hgb_predict(fit: dict, X: np.ndarray, cols: list[int]) -> np.ndarray:
    for i, proba in enumerate(fit["model"].staged_predict_proba(X[:, cols]), start=1):
        if i == fit["iters"]:
            return proba[:, 1]
    raise RuntimeError("staged prediction ended early")


# ---------- the experiment ----------

def run(splits: dict[str, Split], names: list[str], *, ks=(4, 8, 16), kmax: int = 16, dims=(1, 2, 4, 8, 16),
        clusters: int = 4, lam: float = 1e-4, leaf_grid=(15, 63), hgb_iters: int = 400, hgb_every: int = 25,
        draws: int = 1000, seed: int = 20261130, log=print) -> dict:
    if kmax < max(ks):
        raise ValueError(f"kmax {kmax} is below the largest reported budget {max(ks)}")
    train, val, test = splits["train"], splits["val"], splits["test"]
    t0 = time.time()
    vp, margin = names.index("vp"), names.index("vp_margin")
    preds: dict[str, dict[str, np.ndarray]] = {}   # method -> {"val": p, "test": p}
    info: dict = {"config": {"ks": list(ks), "kmax": kmax, "dims": list(dims), "clusters": clusters, "lam": lam,
                             "leaf_grid": list(leaf_grid), "hgb_iters": hgb_iters, "draws": draws, "seed": seed},
                  "rows": {k: int(len(s.y)) for k, s in splits.items()},
                  "games": {k: int(s.games) for k, s in splits.items()},
                  "boards": {k: int(len(np.unique(s.board))) for k, s in splits.items()}, "names": names}

    def add(method, p_val, p_test):
        preds[method] = {"val": p_val, "test": p_test}

    # 1. baselines
    base_rate = float(np.average(train.y, weights=game_weights(train.g, train.games)))
    add("constant", np.full(len(val.y), base_rate), np.full(len(test.y), base_rate))
    for method, cols in (("vp", [vp]), ("vp_margin", [vp, margin]), ("logit_full", list(range(len(names))))):
        _, (pv, pt) = fit_predict(train, cols, [val, test], lam)
        add(method, pv, pt)
    log(f"baselines done {time.time() - t0:.0f}s")
    hgb_full = fit_hgb(train, val, list(range(len(names))), leaf_grid=leaf_grid, max_iter=hgb_iters,
                       every=hgb_every, seed=seed, log=log, label="full")
    add("hgb_full", hgb_predict(hgb_full, val.X, list(range(len(names)))),
        hgb_predict(hgb_full, test.X, list(range(len(names)))))
    info["hgb"] = {"full": {k: v for k, v in hgb_full.items() if k != "model"}}
    leaves = hgb_full["leaves"]

    # 2. static access curve
    static = forward_select(train, val, kmax, lam=lam, log=log, label="global")
    info["static"] = {"order": [names[j] for j in static["order"]],
                      "val_curve": [s["val_loss"] for s in static["path"]]}
    test_curve = []
    for step in static["path"]:
        cols = static["order"][:step["k"]]
        p_test = predict_logistic(test.X, cols, np.array(step["beta"]))
        test_curve.append(game_loss(p_test, test))
        if step["k"] in ks:
            add(f"static_k{step['k']}", predict_logistic(val.X, cols, np.array(step["beta"])), p_test)
    info["static"]["test_curve"] = test_curve
    for k in ks:
        cols = static["order"][:k]
        fit = fit_hgb(train, val, cols, leaf_grid=(leaves,), max_iter=hgb_iters, every=hgb_every, seed=seed,
                      log=log, label=f"static_k{k}")
        add(f"hgb_static_k{k}", hgb_predict(fit, val.X, cols), hgb_predict(fit, test.X, cols))
        info["hgb"][f"static_k{k}"] = {key: v for key, v in fit.items() if key != "model"}
    log(f"static done {time.time() - t0:.0f}s")

    # 3. contexts
    cuts = stage_cutpoints(train.rounds)
    km = fit_kmeans(train.X, clusters, seed=seed)
    contexts = {
        "stage": [stage_of(s.rounds, cuts) for s in (train, val, test)],
        "cluster": [km.predict(s.X).astype(np.int64) for s in (train, val, test)],
    }
    info["stage_cutpoints"] = {"early": f"round < {cuts[0]}", "mid": f"{cuts[0]} <= round < {cuts[1]}",
                               "late": f"round >= {cuts[1]}"}
    info["contexts"] = {}
    for kind, (c_tr, c_va, c_te) in contexts.items():
        count = int(c_tr.max()) + 1
        labels = list(STAGES) if kind == "stage" else [f"c{c}" for c in range(count)]
        block = {"labels": labels, "train_rows": [int((c_tr == c).sum()) for c in range(count)], "subsets": {}}
        if kind == "cluster":
            block["centroid_top"] = {labels[c]: [f"{names[j]}={km.cluster_centers_[c, j]:+.2f}" for j in
                                                 np.argsort(-np.abs(km.cluster_centers_[c]))[:6]]
                                     for c in range(count)}
            block["stage_mix"] = {labels[c]: [float(((c_tr == c) & (contexts['stage'][0] == s)).sum()
                                                    / max((c_tr == c).sum(), 1)) for s in range(3)]
                                  for c in range(count)}
        orders = []
        for c in range(count):
            sel = forward_select(train.subset(c_tr == c), val.subset(c_va == c), kmax, lam=lam, log=log,
                                 label=f"{kind}:{labels[c]}")
            orders.append(sel["order"])
            block["subsets"][labels[c]] = {"order": [names[j] for j in sel["order"]],
                                           "val_curve": [s["val_loss"] for s in sel["path"]]}
        pv, pt = context_predictions(train, [val, test], c_tr, [c_va, c_te], [list(range(len(names)))] * count, lam)
        add(f"{kind}_full", pv, pt)
        for k in ks:
            pv, pt = context_predictions(train, [val, test], c_tr, [c_va, c_te], [static["order"][:k]] * count, lam)
            add(f"{kind}_shared_k{k}", pv, pt)
            pv, pt = context_predictions(train, [val, test], c_tr, [c_va, c_te], [o[:k] for o in orders], lam)
            add(f"{kind}_subset_k{k}", pv, pt)
        info["contexts"][kind] = block
        log(f"{kind} contexts done {time.time() - t0:.0f}s")

    # 4. bandwidth
    rot = pca_rotation(train.X, max(dims))
    plsr = pls_rotations(train.X, train.y, game_weights(train.g, train.games), max(dims))
    mean_w = game_weights(train.g, train.games)
    pls_mean = (mean_w[:, None] * train.X).sum(0) / mean_w.sum()
    for d in dims:
        for method, R, center in (("pca", rot[:, :d], 0.0), ("pls", plsr[d - 1] if d <= len(plsr) else None, pls_mean)):
            if R is None:
                continue
            Ztr, Zva, Zte = ((s.X - center) @ R for s in (train, val, test))
            cols = list(range(d))
            beta = fit_logistic(design(Ztr, cols), train.y, game_weights(train.g, train.games), lam=lam)
            add(f"{method}_d{d}", predict_logistic(Zva, cols, beta), predict_logistic(Zte, cols, beta))
    log(f"bandwidth done {time.time() - t0:.0f}s")

    # 5. metrics
    stage_masks = {name: stage_of(test.rounds, cuts) == i for i, name in enumerate(STAGES)}
    stage_masks_val = {name: stage_of(val.rounds, cuts) == i for i, name in enumerate(STAGES)}
    losses = {m: row_log_loss(p["test"], test.y) for m, p in preds.items()}
    games_loss = {m: per_game(v, test.g, test.games) for m, v in losses.items()}
    stage_games = {m: {s: per_game(v, test.g, test.games, mask) for s, mask in stage_masks.items()}
                   for m, v in losses.items()}
    metrics = {}
    l_vp, l_ref = float(np.nanmean(games_loss["vp"])), float(np.nanmean(games_loss["hgb_full"]))
    for m, p in preds.items():
        l_test = float(np.nanmean(games_loss[m]))
        metrics[m] = {"val": game_loss(p["val"], val), "test": l_test,
                      "val_stage": {s: game_loss(p["val"], val, mask) for s, mask in stage_masks_val.items()},
                      "test_stage": {s: float(np.nanmean(v)) for s, v in stage_games[m].items()},
                      "recovery": (l_vp - l_test) / (l_vp - l_ref) if l_vp != l_ref else None}
    info["metrics"] = metrics

    def diff(a, b):
        out = {"overall": board_bootstrap(games_loss[a] - games_loss[b], test.board, draws=draws, seed=seed)}
        for s in STAGES:
            out[s] = board_bootstrap(stage_games[a][s] - stage_games[b][s], test.board, draws=draws, seed=seed)
        return out

    pairs = [("logit_full", "hgb_full"), ("vp_margin", "vp"), ("logit_full", "vp_margin")]
    for k in ks:
        pairs += [(f"static_k{k}", "hgb_full"), (f"hgb_static_k{k}", "hgb_full")]
        for kind in contexts:
            pairs += [(f"{kind}_subset_k{k}", f"{kind}_shared_k{k}"), (f"{kind}_shared_k{k}", f"static_k{k}"),
                      (f"{kind}_subset_k{k}", f"static_k{k}")]
    for kind in contexts:
        pairs.append((f"{kind}_full", "logit_full"))
    for d in dims:
        pairs += [(f"pca_d{d}", "hgb_full"), (f"pls_d{d}", "hgb_full")]
    info["paired"] = {f"{a} - {b}": diff(a, b) for a, b in pairs if a in preds and b in preds}
    info["seconds"] = round(time.time() - t0, 1)
    return info


# ---------- data loading + report ----------

def load_splits(rows_dir: Path, *, train_games: int | None, seed: int) -> tuple[dict[str, Split], list[str], dict]:
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts" / "compression"))
    sys.path.insert(0, str(root / "src"))
    import sequence_value_data as svd
    summary = json.loads((Path(rows_dir) / "extract.json").read_text())
    dropped = [d for path in sorted((Path(rows_dir) / "rows").glob("*.json"))
               for d in json.loads(path.read_text()).get("dropped", [])]
    if dropped or summary.get("extracted") != summary.get("games"):
        raise SystemExit(f"incomplete corpus: {len(dropped)} dropped games, extracted {summary.get('extracted')} "
                         f"of {summary.get('games')}; regenerate the whole corpus (spec revision item 5)")
    data = svd.load_rows(rows_dir)
    bad = [g["task_id"] for g in data.games if g.get("status") != "completed" or g.get("winner") is None]
    if bad or len(data.games) != summary["games"]:
        raise SystemExit(f"{len(bad)} games without a winner (e.g. {bad[:3]}); loaded {len(data.games)} games")
    split_of_game = np.array([g["split"] for g in data.games])
    board_of_game = np.array([g["board_index"] for g in data.games])
    rounds = data.keys[:, 0] // data.players
    note = {"source": str(rows_dir), "split_rule": "A38 split_of: board_index % 10 == 8 -> val, 9 -> test, else train"}
    keep_train = np.flatnonzero(split_of_game == "train")
    if train_games is not None and train_games < len(keep_train):
        keep_train = np.sort(np.random.default_rng(seed).choice(keep_train, size=train_games, replace=False))
        note["train_subsample_games"] = int(train_games)
    raw = {}
    for name in ("train", "val", "test"):
        game_ids = keep_train if name == "train" else np.flatnonzero(split_of_game == name)
        remap = np.full(len(data.games), -1)
        remap[game_ids] = np.arange(len(game_ids))
        mask = remap[data.game_id] >= 0
        raw[name] = (data.features[mask].astype(np.float64), data.won[mask].astype(np.float64),
                     remap[data.game_id[mask]], rounds[mask].astype(np.int64), board_of_game[game_ids])
    mean = raw["train"][0].mean(0)
    std = raw["train"][0].std(0)
    std[std == 0] = 1.0
    splits = {name: Split((X - mean) / std, y, g, r, b) for name, (X, y, g, r, b) in raw.items()}
    return splits, list(data.names), note


def _f(x, digits=4):
    return "—" if x is None else f"{x:.{digits}f}"


def _ci(d):
    return f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"


def _table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def write_report(info: dict, out: Path) -> None:
    m = info["metrics"]
    ks = info["config"]["ks"]

    def row(name, label=None):
        x = m[name]
        return [label or name, _f(x["val"]), _f(x["test"])] + [_f(x["test_stage"][s]) for s in STAGES] + [
            _f(x["recovery"], 3)]

    header = ["method", "val", "test", "test early", "test mid", "test late", "recovery"]
    lines = ["# State compression M1a: feature subsets, contexts and bandwidth (Builder-56, bbb)", "",
             "**Development data, exploratory.** Rows: A38 seqval-bbb (base 3-player Builder self-play). "
             "The A38 test boards were already examined in A38, so nothing here is confirmatory.", "",
             f"- Split (by board, A38 rule): {info['data']['split_rule']}; games {info['games']}, boards {info['boards']}, "
             f"rows {info['rows']}.",
             f"- Stages (cutpoints from train row terciles): {info['stage_cutpoints']}.",
             "- Log loss: mean over a game's rows, then equally over games. Recovery = (L_vp − L)/(L_vp − L_hgb_full) "
             "on test. CIs: 95% paired bootstrap over test boards "
             f"({info['config']['draws']} resamples). Selection, cutpoints, C and HGB settings chosen on train/val.",
             f"- HGB full reference: {info['hgb']['full']['leaves']} leaves, {info['hgb']['full']['iters']} iterations.",
             f"- Runtime {info['seconds']:.0f}s." + (f" Train subsampled to {info['data']['train_subsample_games']} games."
                                                     if "train_subsample_games" in info["data"] else ""), "",
             "## Baselines and full-state references", "",
             _table([row(n) for n in ("constant", "vp", "vp_margin", "logit_full", "hgb_full")], header), "",
             "## Access: static forward selection (logistic)", "",
             _table([[k + 1, info["static"]["order"][k], _f(info["static"]["val_curve"][k]),
                      _f(info["static"]["test_curve"][k])] for k in range(len(info["static"]["order"]))],
                    ["k", "added feature", "val", "test"]), "",
             "## Same k: global, static subset + per-context fits, context-specific subsets", ""]
    rows = []
    for k in ks:
        rows += [row(f"static_k{k}"), row(f"hgb_static_k{k}")]
        for kind in info["contexts"]:
            rows += [row(f"{kind}_shared_k{k}"), row(f"{kind}_subset_k{k}")]
    for kind in info["contexts"]:
        rows.append(row(f"{kind}_full"))
    lines += [_table(rows, header), "",
              "`static_kK` = one global subset and model; `<ctx>_shared_kK` = the global subset with separate "
              "coefficients per context; `<ctx>_subset_kK` = subset AND model chosen per context; `<ctx>_full` = "
              "all 56 features, separate model per context.", "",
              "## Paired test differences (A − B; negative = A better)", ""]
    prow = [[name, _ci(d["overall"])] + [_ci(d[s]) for s in STAGES] for name, d in info["paired"].items()]
    lines += [_table(prow, ["A − B", "overall", "early", "mid", "late"]), "",
              "## Bandwidth: PCA-d and PLS-d → logistic", ""]
    bw = [[d, _f(m[f"pca_d{d}"]["test"]), _f(m[f"pca_d{d}"]["recovery"], 3),
           _f(m[f"pls_d{d}"]["test"]) if f"pls_d{d}" in m else "—",
           _f(m[f"pls_d{d}"]["recovery"], 3) if f"pls_d{d}" in m else "—"] for d in info["config"]["dims"]]
    lines += [_table(bw, ["d", "PCA test", "PCA recovery", "PLS test", "PLS recovery"]), "",
              "## Features chosen per context (greedy order; the first k are the k-subset)", ""]
    for kind, block in info["contexts"].items():
        lines.append(f"### {kind}")
        lines.append("")
        for label, sub in block["subsets"].items():
            rows_ = block["train_rows"][block["labels"].index(label)]
            lines.append(f"- **{label}** ({rows_} train rows): " + ", ".join(
                f"{i + 1}.{n}" for i, n in enumerate(sub["order"])))
        if "centroid_top" in block:
            lines += ["", "Cluster centroids (largest standardised coordinates) and stage mix (early/mid/late):", ""]
            for label, top in block["centroid_top"].items():
                mix = "/".join(f"{x:.2f}" for x in block["stage_mix"][label])
                lines.append(f"- {label}: {', '.join(top)}; stages {mix}")
        lines.append("")
    lines.append(f"- Global static order: {', '.join(f'{i + 1}.{n}' for i, n in enumerate(info['static']['order']))}")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=Path, required=True, help="A38 spec directory (holds extract.json and rows/)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-games", type=int, default=None, help="subsample whole train games")
    parser.add_argument("--kmax", type=int, default=16)
    parser.add_argument("--hgb-iters", type=int, default=400)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    if args.kmax < 16:
        parser.error("--kmax must be at least 16 (the reported budgets are k = 4, 8, 16)")
    args.out.mkdir(parents=True, exist_ok=True)
    splits, names, note = load_splits(args.rows, train_games=args.train_games, seed=args.seed)
    logfile = (args.out / "run.log").open("a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logfile.write(line + "\n")
        logfile.flush()

    info = run(splits, names, kmax=args.kmax, hgb_iters=args.hgb_iters, draws=args.draws, seed=args.seed, log=log)
    info["data"] = note
    (args.out / "report.json").write_text(json.dumps(info, indent=1))
    write_report(info, args.out)
    log(f"wrote {args.out / 'report.json'} and REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
