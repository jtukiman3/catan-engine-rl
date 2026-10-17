"""Fit per-mode opening-priority models to initial-placement seat rows.

Input: one or more row CSVs written by ``initial_placement extract`` (one row
per seat per game; see docs/INITIAL_PLACEMENT.md). Each CSV is one condition
(mode x post-setup policy); the condition name is the file stem without the
``ip-`` prefix and ``-rows`` suffix (``ip-base-builder-rows.csv`` ->
``base-builder``).

Per condition:

* Win model: conditional logit, outcome = the seat that won, one choice set
  per game. Only within-game differences between seats identify the
  coefficients, so effects shared by the whole table cancel. Coefficients are
  conditional predictive associations under the setup sampler and the
  post-setup policy, not causal resource values.
* Pace model: VP after round 19 (final VP if the game ended sooner) on the
  same features with game fixed effects (within-game demeaning),
  cluster-robust standard errors by game.
* Game-level bootstrap (resample whole games) for both models, plus analytic
  standard errors (delta method for derived quantities).
* Resource scales: raw per-pip coefficients; mean-centred (minus the mean of
  the resource coefficients); ratio to that mean (invariant to a common
  rescaling of all coefficients); and, where a setup city exists (C&K), the
  same three for a pip under the city (pips_r + city_pips_terrain(r)).
* k-fold game-grouped cross-validation of held-out win log loss for the full
  model against position-only, total-pips + position and per-resource
  pips + position baselines.

Across conditions with the same post-setup policy kind, bootstrap CIs on the
hypothesis contrasts (C&K vs Base: wool, ore, grain; Seafarers vs Base:
lumber, wool; combined vs Seafarers: wool, ore, grain).

Outputs in ``--output``: ``coefficients.csv``, ``summary.json``,
``tables.md`` (the report tables) and ``priorities.png``.

Usage::

    PYTHONPATH=src python -m catan_engine.initial_placement_fit \\
        runs/full/ip-*-rows.csv --output runs/fit
    PYTHONPATH=src python -m catan_engine.initial_placement_fit export runs/fit \\
        --output-dir src/catan_engine/initial_placement_weights

``export`` writes ``<condition>.json`` per condition: the win model's point
estimates without the setup-position dummies, for
``initial_placement_learned.LearnedSetup``.

Requires numpy, pandas and matplotlib (``pip install .[analysis]``).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

RESOURCES = ("brick", "lumber", "wool", "grain", "ore")

# One shared schema. total_pips is deliberately absent: it is the exact sum
# of the per-resource pips, so including it would be perfectly collinear.
PIP_FEATURES = [f"pips_{r}" for r in RESOURCES] + ["pips_gold"]
CITY_FEATURES = [
    f"city_pips_{t}" for t in ("hills", "forest", "pasture", "fields", "mountains", "gold")
]
OTHER_FEATURES = [
    "distinct_resources",
    "duplicate_numbers",
    "port_3to1",
    "port_2to1_any",
    "port_2to1_matching",
    "sea_access",
    "island_distance",
    "island_reachable",
]
BOARD_SUFFIX = "-random"  # condition name suffix for random-board data of a mode first fitted on a fixed layout
SEAT_FEATURES = ["pos_1", "pos_2", "pos_3"]  # setup_position dummies, 0 = reference
FEATURES = PIP_FEATURES + CITY_FEATURES + OTHER_FEATURES + SEAT_FEATURES

# Hypothesis contrasts: (mode A, mode B, resources expected higher in A).
CONTRASTS = [
    ("ck", "base", ("wool", "ore", "grain")),
    ("seafarers", "base", ("lumber", "wool")),
    ("combined", "seafarers", ("wool", "ore", "grain")),
]


# ---------------------------------------------------------------------------
# Data


@dataclass
class Condition:
    name: str
    mode: str
    kind: str  # post-setup policy kind, e.g. "builder" or "mcts"
    features: list[str]
    dropped: dict[str, str]
    X: np.ndarray  # (games, seats, features)
    winner: np.ndarray  # (games,) index of the winning seat
    vp19: np.ndarray | None  # (games, seats) or None when unavailable
    total_pips: np.ndarray  # (games, seats)
    winner_position: np.ndarray  # (games,) setup position of the winner
    ended_before_19: int  # games over before round 19 (pace outcome = final VP)
    n_rows: int
    n_games_dropped: int
    notes: list[str] = field(default_factory=list)


def condition_name(path: Path) -> str:
    stem = path.stem
    if stem.startswith("ip-"):
        stem = stem[3:]
    if stem.endswith("-rows"):
        stem = stem[:-5]
    return stem


def _usable_features(X: np.ndarray, names: Sequence[str]) -> tuple[list[int], dict[str, str]]:
    """Keep features with within-game variation that add rank, in order."""
    G, S, K = X.shape
    D = (X - X.mean(axis=1, keepdims=True)).reshape(G * S, K)
    keep: list[int] = []
    dropped: dict[str, str] = {}
    for k in range(K):
        col = D[:, k]
        if not np.any(X[:, :, k]):
            dropped[names[k]] = "all zero"
            continue
        if float(col @ col) < 1e-9:
            dropped[names[k]] = "no within-game variation"
            continue
        trial = D[:, keep + [k]]
        if np.linalg.matrix_rank(trial) < len(keep) + 1:
            dropped[names[k]] = "collinear with earlier features"
            continue
        keep.append(k)
    return keep, dropped


def load_condition(path: Path) -> Condition:
    df = pd.read_csv(path)
    name = condition_name(Path(path))
    modes = df["mode"].unique()
    if len(modes) != 1:
        raise ValueError(f"{path}: expected one mode, got {list(modes)}")
    mode = str(modes[0])
    kind = name[len(mode) + 1 :] if name.startswith(mode + "-") else name.split("-")[-1]
    # A "-random" suffix names the board distribution (rung 2), not the post-setup policy.
    kind = kind.removesuffix(BOARD_SUFFIX) or kind
    n_rows = len(df)

    for k in (1, 2, 3):
        df[f"pos_{k}"] = (df["setup_position"] == k).astype(float)
    for col in FEATURES:
        if col not in df.columns:
            df[col] = 0.0

    players = int(df["players"].max())
    g = df.groupby("task_id", sort=True)
    ok = (g["seat"].transform("size") == players) & (g["won"].transform("sum") == 1)
    if "outcome" in df.columns:
        ok &= df["outcome"].eq("completed").groupby(df["task_id"]).transform("all")
    n_games_total = df["task_id"].nunique()
    df = df[ok].sort_values(["task_id", "seat"])
    G = df["task_id"].nunique()

    Xall = df[FEATURES].to_numpy(float).reshape(G, players, len(FEATURES))
    keep, dropped = _usable_features(Xall, FEATURES)
    X = Xall[:, :, keep]
    won = df["won"].to_numpy(int).reshape(G, players)
    winner = won.argmax(axis=1)
    winner_position = df["setup_position"].to_numpy(int).reshape(G, players)[np.arange(G), winner]
    vp = df["vp_round19"].to_numpy(float).reshape(G, players)
    notes = []
    vp_ok = ~np.isnan(vp).any(axis=1)
    if not vp_ok.all():
        notes.append(f"pace model drops {int((~vp_ok).sum())} games missing vp_round19")
    return Condition(
        name=name,
        mode=mode,
        kind=kind,
        features=[FEATURES[k] for k in keep],
        dropped=dropped,
        X=X,
        winner=winner,
        vp19=vp,
        total_pips=df["total_pips"].to_numpy(float).reshape(G, players),
        winner_position=winner_position,
        ended_before_19=int((df["rounds"].to_numpy(float).reshape(G, players)[:, 0] < 19).sum())
        if "rounds" in df.columns
        else 0,
        n_rows=n_rows,
        n_games_dropped=n_games_total - G,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Conditional logit


def _softmax(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = U.max(axis=1, keepdims=True)
    E = np.exp(U - m)
    s = E.sum(axis=1, keepdims=True)
    return E / s, (m + np.log(s))[:, 0]


def clogit_loglik(X: np.ndarray, winner: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    U = X @ b
    _, lse = _softmax(U)
    ll = U[np.arange(len(winner)), winner] - lse
    return float(ll.sum() if w is None else (w * ll).sum())


def clogit_fit(
    X: np.ndarray,
    winner: np.ndarray,
    w: np.ndarray | None = None,
    b0: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
    info: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Newton-Raphson for the conditional logit. Returns (beta, covariance).

    ``w`` are per-game frequency weights (used by the bootstrap). The
    covariance is the inverse observed information at the returned beta.
    ``info``, if given, receives ``converged``, ``iterations`` and
    ``max_abs_score`` (score divided by the total weight).
    """
    G, S, K = X.shape
    if w is None:
        w = np.ones(G)
    b = np.zeros(K) if b0 is None else b0.astype(float).copy()
    Xw = X[np.arange(G), winner]  # (G, K)
    Xf = X.reshape(G * S, K)

    def score_info(b):
        P, _ = _softmax(X @ b)
        xbar = np.einsum("gs,gsk->gk", P, X)
        grad = (w[:, None] * (Xw - xbar)).sum(axis=0)
        pw = (P * w[:, None]).reshape(G * S)
        H = (Xf * pw[:, None]).T @ Xf - (xbar * w[:, None]).T @ xbar
        return grad, H

    ll = clogit_loglik(X, winner, b, w)
    it = 0
    for it in range(1, max_iter + 1):
        grad, H = score_info(b)
        step = np.linalg.solve(H + 1e-12 * np.eye(K), grad)
        t = 1.0
        while True:
            nb = b + t * step
            nll = clogit_loglik(X, winner, nb, w)
            if nll >= ll - 1e-12 or t < 1e-8:
                break
            t *= 0.5
        if nll < ll:  # line search failed: keep the better point
            break
        b, gain, ll = nb, nll - ll, nll
        if abs(gain) < tol * max(1.0, abs(ll)) and np.max(np.abs(t * step)) < 1e-8:
            break
    grad, H = score_info(b)
    max_score = float(np.max(np.abs(grad)) / max(w.sum(), 1.0)) if K else 0.0
    if info is not None:
        info.update(converged=bool(max_score < 1e-6), iterations=it, max_abs_score=max_score)
    return b, np.linalg.inv(H)


def clogit_game_logloss(X: np.ndarray, winner: np.ndarray, b: np.ndarray) -> np.ndarray:
    U = X @ b
    _, lse = _softmax(U)
    return lse - U[np.arange(len(winner)), winner]


# ---------------------------------------------------------------------------
# Pace model (game fixed effects)


def fe_ols(
    X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Within-game OLS. Returns (beta, cluster-robust covariance by game).

    ``w`` are per-game frequency weights; the covariance is only meaningful
    for ``w is None`` (the bootstrap uses the coefficients only).
    """
    G, S, K = X.shape
    Xd = X - X.mean(axis=1, keepdims=True)
    yd = y - y.mean(axis=1, keepdims=True)
    if w is None:
        w = np.ones(G)
    Xf = Xd.reshape(G * S, K)
    ws = np.repeat(w, S)
    XtX = (Xf * ws[:, None]).T @ Xf
    b = np.linalg.solve(XtX, (Xf * ws[:, None]).T @ yd.reshape(-1))
    u = yd - Xd @ b
    score = np.einsum("gsk,gs->gk", Xd, u)  # per-game score
    meat = score.T @ score
    bread = np.linalg.inv(XtX)
    N = G * S
    # CR1 small-sample factor as in Stata's xtreg fe vce(cluster): game
    # effects are nested in the clusters, so K excludes them.
    c = G / (G - 1) * (N - 1) / (N - K) if G > 1 else 1.0
    return b, c * bread @ meat @ bread


# ---------------------------------------------------------------------------
# Derived quantities (resource scales)

# Terrain under a C&K city for each resource (city_pips_* columns).
TERRAIN = {"brick": "hills", "lumber": "forest", "wool": "pasture", "grain": "fields", "ore": "mountains"}

# Resource scales, each a function of the coefficient vector giving one value
# per resource present:
#   raw            per-pip coefficient (settlement-level production)
#   relative       raw minus the mean of the resource coefficients
#   ratio          raw divided by that mean (invariant to a common rescaling
#                  of all coefficients, e.g. noisier outcomes in one mode)
#   city_raw       pip under the setup city: pips_r + city_pips_terrain(r)
#   city_relative  / city_ratio as above, on the city-pip values
RESOURCE_SCALES = ("raw", "relative", "ratio", "city_raw", "city_relative", "city_ratio")


def _resource_transforms(features: Sequence[str]) -> dict[str, tuple[list[str], callable]]:
    idx = {f: i for i, f in enumerate(features)}
    res = [r for r in RESOURCES if f"pips_{r}" in idx]
    pi = np.array([idx[f"pips_{r}"] for r in res], dtype=int)
    out: dict[str, tuple[list[str], callable]] = {}

    def add(prefix, base):
        out[prefix + "raw"] = (res, base)
        out[prefix + "relative"] = (res, lambda b: base(b) - base(b).mean(axis=-1, keepdims=True))
        out[prefix + "ratio"] = (res, lambda b: base(b) / base(b).mean(axis=-1, keepdims=True))

    add("", lambda b: b[..., pi])
    if any(f"city_pips_{TERRAIN[r]}" in idx for r in res):
        ci = [idx.get(f"city_pips_{TERRAIN[r]}") for r in res]
        mask = np.array([c is not None for c in ci])
        cidx = np.array([c if c is not None else 0 for c in ci], dtype=int)
        add("city_", lambda b: b[..., pi] + np.where(mask, b[..., cidx], 0.0))
    return out


def _derived_terms(features: Sequence[str]) -> dict[str, np.ndarray]:
    """Linear combinations reported as totals (row vectors over features)."""
    out = {}
    if "port_2to1_any" in features and "port_2to1_matching" in features:
        v = np.zeros(len(features))
        v[features.index("port_2to1_any")] = 1
        v[features.index("port_2to1_matching")] = 1
        out["port_2to1_matching_total"] = v
    return out


def _jacobian(fn, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    f0 = fn(b)
    J = np.empty((len(f0), len(b)))
    for k in range(len(b)):
        e = np.zeros_like(b)
        e[k] = eps
        J[:, k] = (fn(b + e) - fn(b - e)) / (2 * eps)
    return J


# ---------------------------------------------------------------------------
# Fitting one condition


def _fold_ids(G: int, folds: int, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(np.arange(G) % folds)


def cross_validate(cond: Condition, folds: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    G, S, _ = cond.X.shape
    fid = _fold_ids(G, folds, rng)
    seat_cols = [cond.features.index(f) for f in SEAT_FEATURES if f in cond.features]
    seat = cond.X[:, :, seat_cols]
    res_cols = [cond.features.index(f) for f in PIP_FEATURES if f in cond.features]
    models = {
        "seat_only": seat,
        "total_pips_seat": np.concatenate([cond.total_pips[:, :, None], seat], axis=2),
        # Total pips with a separate slope per resource.
        "resource_pips_seat": cond.X[:, :, res_cols + seat_cols],
        "full": cond.X,
    }
    losses = {m: np.zeros(G) for m in models}
    for f in range(folds):
        tr, te = fid != f, fid == f
        for m, Xm in models.items():
            b, _ = clogit_fit(Xm[tr], cond.winner[tr])
            losses[m][te] = clogit_game_logloss(Xm[te], cond.winner[te], b)
    out = {
        "folds": folds,
        "games": G,
        "uniform": math.log(S),
        "mean_logloss": {m: float(v.mean()) for m, v in losses.items()},
        # Per-game paired SE; ignores dependence from overlapping training
        # folds, so treat it as descriptive.
        "se_note": "paired per-game SE, conditional on the fitted folds",
    }
    diffs = {}
    for a, b in (
        ("total_pips_seat", "seat_only"),
        ("resource_pips_seat", "total_pips_seat"),
        ("full", "total_pips_seat"),
        ("full", "resource_pips_seat"),
        ("full", "seat_only"),
    ):
        d = losses[a] - losses[b]
        diffs[f"{a}_minus_{b}"] = {
            "mean": float(d.mean()),
            "se": float(d.std(ddof=1) / math.sqrt(G)),
        }
    out["paired_differences"] = diffs
    return out


@dataclass
class Fit:
    cond: Condition
    win_b: np.ndarray
    win_cov: np.ndarray
    win_boot: np.ndarray  # (B, K)
    pace_b: np.ndarray | None
    pace_cov: np.ndarray | None
    pace_boot: np.ndarray | None
    pace_games: int
    cv: dict
    convergence: dict
    transforms: dict
    derived: dict

    def model(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if name == "win":
            return self.win_b, self.win_cov, self.win_boot
        if self.pace_b is None:
            return None
        return self.pace_b, self.pace_cov, self.pace_boot

    def scale(self, model: str, scale: str, resource: str):
        """(estimate, analytic variance, bootstrap draws) for one resource."""
        est, cov, boot = self.model(model)
        names, fn = self.transforms[scale]
        j = names.index(resource)
        J = _jacobian(lambda b: fn(b), est)[j]
        return float(fn(est)[j]), float(J @ cov @ J), fn(boot)[:, j]


def fit_condition(cond: Condition, n_boot: int, folds: int, seed: int) -> Fit:
    G = cond.X.shape[0]
    info: dict = {}
    b, cov = clogit_fit(cond.X, cond.winner, info=info)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(b)))
    vp_ok = ~np.isnan(cond.vp19).any(axis=1)
    Xp, yp = cond.X[vp_ok], cond.vp19[vp_ok]
    Gp = int(vp_ok.sum())
    pace_b = pace_cov = pace_boot = None
    if Gp > 10:
        pace_b, pace_cov = fe_ols(Xp, yp)
        pace_boot = np.empty((n_boot, len(b)))
    not_converged = 0
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        bi: dict = {}
        boots[i], _ = clogit_fit(cond.X, cond.winner, w=w, b0=b, info=bi)
        not_converged += not bi["converged"]
        if pace_boot is not None:
            # Resample exactly the complete pace games.
            wp = w if Gp == G else np.bincount(rng.integers(0, Gp, Gp), minlength=Gp).astype(float)
            pace_boot[i], _ = fe_ols(Xp, yp, w=wp)
    cv = cross_validate(cond, folds, seed + 1)
    convergence = {"full_fit": info, "bootstrap_not_converged": int(not_converged)}
    return Fit(
        cond, b, cov, boots, pace_b, pace_cov, pace_boot, Gp, cv, convergence,
        _resource_transforms(cond.features), _derived_terms(cond.features),
    )


def _rows(fit: Fit) -> list[dict]:
    c = fit.cond
    rows = []

    def emit(model, kind, names, est, se, boot):
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        bse = boot.std(axis=0, ddof=1)
        for j, n in enumerate(names):
            rows.append(
                {
                    "condition": c.name,
                    "mode": c.mode,
                    "policy": c.kind,
                    "model": model,
                    "kind": kind,
                    "term": n,
                    "coef": est[j],
                    "se": se[j],
                    "ci_lo": est[j] - 1.96 * se[j],
                    "ci_hi": est[j] + 1.96 * se[j],
                    "boot_se": bse[j],
                    "boot_lo": lo[j],
                    "boot_hi": hi[j],
                }
            )

    for model in ("win", "pace"):
        m = fit.model(model)
        if m is None:
            continue
        est, cov, boot = m
        # kind "coef": every fitted coefficient, terms = feature names.
        emit(model, "coef", c.features, est, np.sqrt(np.diag(cov)), boot)
        for scale, (names, fn) in fit.transforms.items():
            J = _jacobian(fn, est)
            emit(model, scale, names, fn(est), np.sqrt(np.diag(J @ cov @ J.T)), fn(boot))
        if fit.derived:
            names = list(fit.derived)
            D = np.array([fit.derived[n] for n in names])
            emit(model, "derived", names, D @ est, np.sqrt(np.diag(D @ cov @ D.T)), boot @ D.T)
    return rows


def contrasts(fits: Sequence[Fit]) -> list[dict]:
    """Hypothesis contrasts A - B per resource, model and scale.

    For ``city_*`` scales, a condition without a setup city (Base,
    Seafarers) contributes its ordinary pip scale: the comparison is then
    "a pip under the C&K city" against "a pip in the other mode".
    """
    by = {(f.cond.mode, f.cond.kind): f for f in fits}
    if len(by) != len(fits):
        raise ValueError("two conditions share a mode and post-setup policy; contrasts would be ambiguous")
    out = []
    for a_mode, b_mode, resources in CONTRASTS:
        for kind in sorted({f.cond.kind for f in fits}):
            fa, fb = by.get((a_mode, kind)), by.get((b_mode, kind))
            if fa is None or fb is None:
                continue
            B = min(len(fa.win_boot), len(fb.win_boot))
            for model in ("win", "pace"):
                if fa.model(model) is None or fb.model(model) is None:
                    continue
                for r in resources:
                    for scale in RESOURCE_SCALES:
                        if scale not in fa.transforms and scale not in fb.transforms:
                            continue
                        sa = scale if scale in fa.transforms else scale.replace("city_", "")
                        sb = scale if scale in fb.transforms else scale.replace("city_", "")
                        ea, va, ba = fa.scale(model, sa, r)
                        eb, vb, bb = fb.scale(model, sb, r)
                        diff = ea - eb
                        se = math.sqrt(va + vb)
                        # Conditions are independent samples, so combining the
                        # i-th resample of each gives draws of the difference.
                        lo, hi = np.percentile(ba[:B] - bb[:B], [2.5, 97.5])
                        verdict = "higher" if lo > 0 else "lower" if hi < 0 else "inconclusive"
                        out.append(
                            {
                                "a": fa.cond.name,
                                "b": fb.cond.name,
                                "model": model,
                                "scale": scale,
                                "a_scale": sa,
                                "b_scale": sb,
                                "resource": r,
                                "hypothesis": "a > b",
                                "a_coef": float(ea),
                                "b_coef": float(eb),
                                "diff": float(diff),
                                "se": se,
                                "boot_lo": float(lo),
                                "boot_hi": float(hi),
                                "verdict": verdict,
                            }
                        )
    return out


# ---------------------------------------------------------------------------
# Outputs

MODE_STYLE = {
    # Reference categorical palette slots 1-4 (validated adjacent, light mode)
    # plus a distinct marker per mode as secondary encoding.
    "base": ("#2a78d6", "o"),
    "ck": ("#eb6834", "s"),
    "seafarers": ("#1baf7a", "D"),
    "combined": ("#eda100", "^"),
}
MODE_LABEL = {
    "base": "Base",
    "ck": "C&K",
    "seafarers": "Seafarers (New Shores)",
    "combined": "SF+C&K (New Shores)",
}


def plot(coef: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    win = coef[coef["model"] == "win"]
    series = []  # (condition, prefix) where prefix "" = settlement pip, "city_" = pip under city
    for cname in dict.fromkeys(win["condition"]):
        series.append((cname, ""))
        if (win[(win["condition"] == cname)]["kind"] == "city_raw").any():
            series.append((cname, "city_"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True, facecolor=surface)
    panels = [
        ("raw", "Per-pip win coefficient (log-odds per pip)"),
        ("relative", "Mean-centred within the condition"),
    ]
    n = len(series)
    offsets = (np.arange(n) - (n - 1) / 2) * (0.75 / max(n, 1))
    for ax, (kind, title) in zip(axes, panels):
        ax.set_facecolor(surface)
        for si, (cname, prefix) in enumerate(series):
            rows = win[(win["condition"] == cname) & (win["kind"] == prefix + kind)]
            mode, pol = rows["mode"].iloc[0], rows["policy"].iloc[0]
            color, marker = MODE_STYLE.get(mode, ("#6250d6", "v"))
            if prefix:
                marker = "X"
            ys, xs, lo, hi = [], [], [], []
            for ri, r in enumerate(RESOURCES):
                row = rows[rows["term"] == r]
                if row.empty:
                    continue
                ys.append(ri + offsets[si])
                xs.append(row["coef"].iloc[0])
                lo.append(row["boot_lo"].iloc[0])
                hi.append(row["boot_hi"].iloc[0])
            hollow = pol != "builder"
            ax.hlines(ys, lo, hi, color=color, linewidth=2)
            has_city = (cname, "city_") in series
            label = f"{MODE_LABEL.get(mode, mode)}, {pol}" + (
                ", pip under setup city" if prefix else ", settlement pip" if has_city else ""
            )
            ax.scatter(
                xs, ys, s=64, marker=marker, zorder=3, linewidths=1.5,
                facecolors="none" if hollow else color, edgecolors=color if hollow else surface,
                label=label,
            )
        ax.axvline(0, color=muted, linewidth=1)
        ax.grid(axis="x", color=grid, linewidth=1)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, labelsize=10, length=0)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
    axes[0].set_yticks(range(len(RESOURCES)), [r.capitalize() for r in RESOURCES], color=ink, fontsize=11)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = 2 if n > 3 else n
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=10, labelcolor=ink)
    fig.suptitle(
        "Opening resource priorities by mode (conditional logit on who won; 95% game-bootstrap CIs)",
        fontsize=12, color=ink, x=0.01, ha="left",
    )
    rows_legend = math.ceil(n / ncol)
    fig.tight_layout(rect=(0, 0.03 + 0.045 * rows_legend, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def _fmt(x: float, d: int = 3) -> str:
    return f"{x:+.{d}f}"


def _cell(row: pd.DataFrame) -> str:
    if row.empty:
        return "-"
    r = row.iloc[0]
    return f"{_fmt(r.coef)} [{_fmt(r.boot_lo)}, {_fmt(r.boot_hi)}]"


SCALE_LABEL = {
    "raw": "raw per-pip",
    "relative": "mean-centred",
    "ratio": "ratio to mean",
    "city_raw": "pip under setup city, raw",
    "city_relative": "pip under setup city, mean-centred",
    "city_ratio": "pip under setup city, ratio to mean",
}


def tables_md(fits: Sequence[Fit], coef: pd.DataFrame, cons: list[dict]) -> str:
    lines = []
    for model, label in (
        ("win", "Win (conditional logit, log-odds)"),
        ("pace", "Pace (VP at round 19 or at the end if sooner, FE OLS)"),
    ):
        for kind in RESOURCE_SCALES:
            sub = coef[(coef["model"] == model) & (coef["kind"] == kind)]
            if sub.empty:
                continue
            conds = list(dict.fromkeys(sub["condition"]))
            lines.append(f"**{label}, {SCALE_LABEL[kind]} resource coefficients** (estimate [95% bootstrap CI])\n")
            lines.append("| resource | " + " | ".join(conds) + " |")
            lines.append("|---|" + "---|" * len(conds))
            for r in RESOURCES:
                cells = [_cell(sub[(sub["condition"] == cn) & (sub["term"] == r)]) for cn in conds]
                lines.append(f"| {r} | " + " | ".join(cells) + " |")
            lines.append("")
    conds = list(dict.fromkeys(coef["condition"]))
    for model in ("win", "pace"):
        sub = coef[(coef["model"] == model) & coef["kind"].isin(["coef", "derived"])]
        sub = sub[~sub["term"].str.startswith("pips_")]
        if sub.empty:
            continue
        terms = [t for t in FEATURES if t in set(sub["term"]) and not t.startswith("pips_")]
        terms += sorted(set(sub[sub["kind"] == "derived"]["term"]))
        lines.append(f"**{model.capitalize()} model, other terms** (estimate [95% bootstrap CI])\n")
        lines.append("| term | " + " | ".join(conds) + " |")
        lines.append("|---|" + "---|" * len(conds))
        for t in terms:
            cells = [_cell(sub[(sub["condition"] == cn) & (sub["term"] == t)]) for cn in conds]
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
        lines.append("")
    if cons:
        lines.append("**Hypothesis contrasts** (A minus B; 95% CI from independent per-condition bootstraps)\n")
        lines.append("| A vs B | model | scale | resource | A | B | A-B [95% CI] | verdict |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for c in cons:
            lines.append(
                f"| {c['a']} vs {c['b']} | {c['model']} | {c['scale']} | {c['resource']} | "
                f"{_fmt(c['a_coef'])} | {_fmt(c['b_coef'])} | "
                f"{_fmt(c['diff'])} [{_fmt(c['boot_lo'])}, {_fmt(c['boot_hi'])}] | {c['verdict']} |"
            )
        lines.append("")
    cv0 = fits[0].cv
    lines.append(
        f"**Held-out win log loss** ({cv0['folds']}-fold, game-grouped; lower is better; "
        f"uniform = ln {fits[0].cond.X.shape[1]} = {cv0['uniform']:.4f}; SEs are paired per game, descriptive)\n"
    )
    lines.append(
        "| condition | games | position only | total pips + position | resource pips + position | full "
        "| resource - total (SE) | full - resource (SE) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for f in fits:
        cv = f.cv
        pdiff = cv["paired_differences"]
        d1, d2 = pdiff["resource_pips_seat_minus_total_pips_seat"], pdiff["full_minus_resource_pips_seat"]
        ml = cv["mean_logloss"]
        lines.append(
            f"| {f.cond.name} | {cv['games']} | {ml['seat_only']:.4f} | {ml['total_pips_seat']:.4f} | "
            f"{ml['resource_pips_seat']:.4f} | {ml['full']:.4f} | "
            f"{d1['mean']:+.4f} ({d1['se']:.4f}) | {d2['mean']:+.4f} ({d2['se']:.4f}) |"
        )
    lines.append("")
    lines.append("**Data checks**\n")
    lines.append("| condition | games | dropped games | games ended before round 19 | bootstrap fits not converged |")
    lines.append("|---|---|---|---|---|")
    for f in fits:
        lines.append(
            f"| {f.cond.name} | {f.cond.X.shape[0]} | {f.cond.n_games_dropped} | "
            f"{f.cond.ended_before_19} | {f.convergence['bootstrap_not_converged']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run(paths: Sequence[Path], output: Path, n_boot: int = 1000, folds: int = 5, seed: int = 20261017) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    fits = []
    conds = [load_condition(Path(p)) for p in paths]
    keys = [(c.mode, c.kind) for c in conds]
    if len(set(keys)) != len(keys):
        raise ValueError(f"two inputs share a mode and post-setup policy {keys}; fit them separately")
    for i, cond in enumerate(conds):
        fits.append(fit_condition(cond, n_boot, folds, seed + 1000 * i))
        print(f"fitted {cond.name}: {cond.X.shape[0]} games, {len(cond.features)} features", flush=True)
    coef = pd.DataFrame([r for f in fits for r in _rows(f)])
    coef.to_csv(output / "coefficients.csv", index=False)
    cons = contrasts(fits)
    summary = {
        "inputs": [str(p) for p in paths],
        "bootstrap_resamples": n_boot,
        "seed": seed,
        "conditions": [
            {
                "name": f.cond.name,
                "mode": f.cond.mode,
                "policy": f.cond.kind,
                "rows": f.cond.n_rows,
                "games": int(f.cond.X.shape[0]),
                "games_dropped": f.cond.n_games_dropped,
                "pace_games": f.pace_games,
                "games_ended_before_round19": f.cond.ended_before_19,
                "features": f.cond.features,
                "dropped_features": f.cond.dropped,
                "win_rate_by_setup_position": [
                    float(np.mean(f.cond.winner_position == s)) for s in range(f.cond.X.shape[1])
                ],
                "convergence": f.convergence,
                "cv": f.cv,
                "notes": f.cond.notes,
            }
            for f in fits
        ],
        "contrasts": cons,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    (output / "tables.md").write_text(tables_md(fits, coef, cons))
    plot(coef, output / "priorities.png")
    return summary


WEIGHTS_FORMAT = "catan-initial-placement-weights"
WEIGHTS_VERSION = 1
SUPPORT_COLUMNS = [f"pips_{r}" for r in RESOURCES] + ["total_pips"]


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_weights(fit_dir: Path, output_dir: Path, conditions: Sequence[str] | None = None) -> list[Path]:
    """One weights JSON per fitted condition: the win model's point estimates without the
    setup-position dummies (read by ``initial_placement_learned.LearnedSetup``), plus the
    training rows' per-resource pip percentiles (the support check)."""
    fit_dir, output_dir = Path(fit_dir), Path(output_dir)
    coef = pd.read_csv(fit_dir / "coefficients.csv")
    summary = json.loads((fit_dir / "summary.json").read_text())
    names = [c["name"] for c in summary["conditions"]]
    missing = sorted(set(conditions or []) - set(names))
    if missing:
        raise ValueError(f"{fit_dir}: no fitted condition {missing}; have {names}")
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for cond, rows_path in zip(summary["conditions"], summary["inputs"]):
        if conditions and cond["name"] not in conditions:
            continue
        sel = coef[(coef["condition"] == cond["name"]) & (coef["model"] == "win") & (coef["kind"] == "coef")]
        terms = dict(zip(sel["term"], sel["coef"].astype(float)))
        if set(terms) != set(cond["features"]):
            raise ValueError(f"{cond['name']}: coefficients do not match the fitted features")
        rows_path = Path(rows_path)
        rows = pd.read_csv(rows_path, usecols=SUPPORT_COLUMNS)
        support = {
            col: {"p99": float(np.percentile(rows[col], 99)), "max": float(rows[col].max())}
            for col in SUPPORT_COLUMNS
        }
        payload = {
            "format": WEIGHTS_FORMAT,
            "version": WEIGHTS_VERSION,
            "name": cond["name"],
            "mode": cond["mode"],
            "post_setup_policy": cond["policy"],
            "model": "win (conditional logit, point estimates)",
            "weights": {t: v for t, v in terms.items() if t not in SEAT_FEATURES},
            "excluded": {t: v for t, v in terms.items() if t in SEAT_FEATURES},
            "dropped": cond["dropped_features"],
            "games": cond["games"],
            "source": {
                "coefficients_sha256": _sha256(fit_dir / "coefficients.csv"),
                "rows": rows_path.name,
                "rows_sha256": _sha256(rows_path),
            },
            "support": support,
        }
        path = output_dir / f"{cond['name']}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n")
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["export"]:
        ex = argparse.ArgumentParser(prog="initial_placement_fit export",
                                     description="write per-condition weights JSON for the learned setup wrapper")
        ex.add_argument("fit_dir", type=Path, help="a fit --output directory (coefficients.csv, summary.json)")
        ex.add_argument("--output-dir", type=Path, required=True)
        ex.add_argument("--conditions", nargs="+", help="condition names (default: all)")
        e = ex.parse_args(argv[1:])
        for path in export_weights(e.fit_dir, e.output_dir, e.conditions):
            print(f"wrote {path}")
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", nargs="+", type=Path, help="row CSVs, one per condition")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261017)
    a = ap.parse_args(argv)
    run(a.rows, a.output, a.bootstrap, a.folds, a.seed)
    print(f"wrote {a.output}/coefficients.csv, summary.json, tables.md, priorities.png")


if __name__ == "__main__":
    main()
