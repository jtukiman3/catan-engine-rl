"""Fit per-mode opening-priority models to initial-placement seat rows.

Input: one or more row CSVs written by ``initial_placement extract`` (one row
per seat per game; see docs/INITIAL_PLACEMENT.md). Each CSV is one condition
(mode x post-setup policy); the condition name is the file stem without the
``ip-`` prefix and ``-rows`` suffix (``ip-base-builder-rows.csv`` ->
``base-builder``).

Per condition:

* Win model: conditional logit, outcome = the seat that won, one choice set
  per game. Only within-game differences between seats identify the
  coefficients, so board quality and dice luck shared by the table cancel.
* Pace model: VP after round 19 on the same features with game fixed effects
  (within-game demeaning), cluster-robust standard errors by game.
* Game-level bootstrap (resample whole games) for both models, plus analytic
  standard errors.
* Relative priorities: each resource's per-pip coefficient minus the mean of
  the five resource coefficients (the shape of the priorities, independent of
  how much a pip is worth overall in that mode).
* 5-fold game-grouped cross-validation of held-out win log loss for the full
  model against seat-order-only, total-pips + seat-order and per-resource
  pips + seat-order (the resource mix alone) baselines.

Across conditions with the same post-setup policy kind, bootstrap CIs on the
hypothesis contrasts (C&K vs Base: wool, ore, grain; Seafarers vs Base:
lumber, wool; combined vs Seafarers: wool, ore, grain).

Outputs in ``--output``: ``coefficients.csv``, ``summary.json``,
``tables.md`` (the report tables) and ``priorities.png``.

Usage::

    PYTHONPATH=src python -m catan_engine.initial_placement_fit \\
        runs/full/ip-*-rows.csv --output runs/fit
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
) -> tuple[np.ndarray, np.ndarray]:
    """Newton-Raphson for the conditional logit. Returns (beta, covariance).

    ``w`` are per-game frequency weights (used by the bootstrap). The
    covariance is the inverse observed information.
    """
    G, S, K = X.shape
    if w is None:
        w = np.ones(G)
    b = np.zeros(K) if b0 is None else b0.astype(float).copy()
    Xw = X[np.arange(G), winner]  # (G, K)
    Xf = X.reshape(G * S, K)
    ll = clogit_loglik(X, winner, b, w)
    H = np.eye(K)
    for _ in range(max_iter):
        P, _ = _softmax(X @ b)
        xbar = np.einsum("gs,gsk->gk", P, X)
        grad = (w[:, None] * (Xw - xbar)).sum(axis=0)
        pw = (P * w[:, None]).reshape(G * S)
        H = (Xf * pw[:, None]).T @ Xf - (xbar * w[:, None]).T @ xbar
        step = np.linalg.solve(H + 1e-12 * np.eye(K), grad)
        t = 1.0
        while True:
            nb = b + t * step
            nll = clogit_loglik(X, winner, nb, w)
            if nll >= ll - 1e-12 or t < 1e-8:
                break
            t *= 0.5
        b, gain, ll = nb, nll - ll, nll
        if abs(gain) < tol * max(1.0, abs(ll)) and np.max(np.abs(t * step)) < 1e-8:
            break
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
# Fitting one condition


def _relative_matrix(features: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Rows map beta to (resource coefficient - mean resource coefficient)."""
    idx = [features.index(f"pips_{r}") for r in RESOURCES if f"pips_{r}" in features]
    names = [features[i] for i in idx]
    C = np.zeros((len(idx), len(features)))
    for row, i in enumerate(idx):
        C[row, idx] = -1.0 / len(idx)
        C[row, i] += 1.0
    return C, [n.replace("pips_", "rel_") for n in names]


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
        # Same as total pips but split by resource: isolates the resource mix.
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
    rel_C: np.ndarray
    rel_names: list[str]


def fit_condition(cond: Condition, n_boot: int, folds: int, seed: int) -> Fit:
    G = cond.X.shape[0]
    b, cov = clogit_fit(cond.X, cond.winner)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, len(b)))
    vp_ok = ~np.isnan(cond.vp19).any(axis=1)
    Xp, yp = cond.X[vp_ok], cond.vp19[vp_ok]
    pace_b = pace_cov = pace_boot = None
    if vp_ok.sum() > 10:
        pace_b, pace_cov = fe_ols(Xp, yp)
        pace_boot = np.empty((n_boot, len(b)))
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        boots[i], _ = clogit_fit(cond.X, cond.winner, w=w, b0=b)
        if pace_boot is not None:
            pace_boot[i], _ = fe_ols(Xp, yp, w=w[vp_ok])
    C, rel_names = _relative_matrix(cond.features)
    cv = cross_validate(cond, folds, seed + 1)
    return Fit(cond, b, cov, boots, pace_b, pace_cov, pace_boot, int(vp_ok.sum()), cv, C, rel_names)


def _rows(fit: Fit) -> list[dict]:
    c = fit.cond
    rows = []

    def emit(model, kind, names, est, cov, boot):
        se = np.sqrt(np.diag(cov))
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

    C = fit.rel_C
    emit("win", "raw", c.features, fit.win_b, fit.win_cov, fit.win_boot)
    emit("win", "relative", fit.rel_names, C @ fit.win_b, C @ fit.win_cov @ C.T, fit.win_boot @ C.T)
    if fit.pace_b is not None:
        emit("pace", "raw", c.features, fit.pace_b, fit.pace_cov, fit.pace_boot)
        emit(
            "pace", "relative", fit.rel_names, C @ fit.pace_b, C @ fit.pace_cov @ C.T, fit.pace_boot @ C.T
        )
    return rows


def contrasts(fits: Sequence[Fit]) -> list[dict]:
    by = {(f.cond.mode, f.cond.kind): f for f in fits}
    out = []
    for a_mode, b_mode, resources in CONTRASTS:
        for kind in sorted({f.cond.kind for f in fits}):
            fa, fb = by.get((a_mode, kind)), by.get((b_mode, kind))
            if fa is None or fb is None:
                continue
            B = min(len(fa.win_boot), len(fb.win_boot))
            for model in ("win", "pace"):
                if model == "pace" and (fa.pace_b is None or fb.pace_b is None):
                    continue
                for r in resources:
                    for scale in ("raw", "relative"):
                        vals = []
                        for f in (fa, fb):
                            est = f.win_b if model == "win" else f.pace_b
                            cov = f.win_cov if model == "win" else f.pace_cov
                            boot = f.win_boot if model == "win" else f.pace_boot
                            if scale == "raw":
                                j = f.cond.features.index(f"pips_{r}")
                                vals.append((est[j], cov[j, j], boot[:B, j]))
                            else:
                                j = f.rel_names.index(f"rel_{r}")
                                Cj = f.rel_C[j]
                                vals.append((Cj @ est, Cj @ cov @ Cj, boot[:B] @ Cj))
                        (ea, va, ba), (eb, vb, bb) = vals
                        diff = ea - eb
                        se = math.sqrt(va + vb)
                        # Conditions are independent samples, so pairing the
                        # i-th resample of each gives draws of the difference.
                        lo, hi = np.percentile(ba - bb, [2.5, 97.5])
                        verdict = "higher" if lo > 0 else "lower" if hi < 0 else "inconclusive"
                        out.append(
                            {
                                "a": fa.cond.name,
                                "b": fb.cond.name,
                                "model": model,
                                "scale": scale,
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
MODE_LABEL = {"base": "Base", "ck": "C&K", "seafarers": "Seafarers (New Shores)", "combined": "SF+C&K (New Shores)"}


def plot(coef: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    win = coef[coef["model"] == "win"]
    conds = list(dict.fromkeys(win["condition"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, facecolor=surface)
    panels = [
        ("raw", "pips_", "Per-pip win coefficient (log-odds per pip)"),
        ("relative", "rel_", "Relative to the mode's mean resource coefficient"),
    ]
    n = len(conds)
    offsets = (np.arange(n) - (n - 1) / 2) * (0.7 / max(n, 1))
    for ax, (kind, prefix, title) in zip(axes, panels):
        ax.set_facecolor(surface)
        sub = win[win["kind"] == kind]
        for ci, cname in enumerate(conds):
            rows = sub[sub["condition"] == cname]
            mode, pol = rows["mode"].iloc[0], rows["policy"].iloc[0]
            color, marker = MODE_STYLE.get(mode, ("#6250d6", "v"))
            ys, xs, lo, hi = [], [], [], []
            for ri, r in enumerate(RESOURCES):
                row = rows[rows["term"] == prefix + r]
                if row.empty:
                    continue
                ys.append(ri + offsets[ci])
                xs.append(row["coef"].iloc[0])
                lo.append(row["boot_lo"].iloc[0])
                hi.append(row["boot_hi"].iloc[0])
            xs, lo, hi = map(np.array, (xs, lo, hi))
            hollow = pol != "builder"
            ax.hlines(ys, lo, hi, color=color, linewidth=2)
            ax.scatter(
                xs, ys, s=64, marker=marker, zorder=3, linewidths=2,
                facecolors="none" if hollow else color, edgecolors=color if hollow else surface,
                label=f"{MODE_LABEL.get(mode, mode)}, {pol}",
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
    fig.legend(handles, labels, loc="lower center", ncol=min(n, 4), frameon=False, fontsize=10, labelcolor=ink)
    fig.suptitle(
        "Opening resource priorities by mode (conditional logit on who won; 95% game-bootstrap CIs)",
        fontsize=12, color=ink, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0.08 if n <= 4 else 0.13, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def _fmt(x: float, d: int = 3) -> str:
    return f"{x:+.{d}f}"


def tables_md(fits: Sequence[Fit], coef: pd.DataFrame, cons: list[dict]) -> str:
    lines = []
    for model, label in (("win", "Win (conditional logit, log-odds)"), ("pace", "Pace (VP at round 19, FE OLS)")):
        for kind in ("raw", "relative"):
            sub = coef[(coef["model"] == model) & (coef["kind"] == kind)]
            if sub.empty:
                continue
            prefix = "pips_" if kind == "raw" else "rel_"
            conds = list(dict.fromkeys(sub["condition"]))
            lines.append(f"**{label}, {kind} per-pip resource coefficients** (estimate [95% bootstrap CI])\n")
            lines.append("| resource | " + " | ".join(conds) + " |")
            lines.append("|---|" + "---|" * len(conds))
            for r in RESOURCES:
                cells = []
                for cn in conds:
                    row = sub[(sub["condition"] == cn) & (sub["term"] == prefix + r)]
                    cells.append(
                        "-" if row.empty else
                        f"{_fmt(row.coef.iloc[0])} [{_fmt(row.boot_lo.iloc[0])}, {_fmt(row.boot_hi.iloc[0])}]"
                    )
                lines.append(f"| {r} | " + " | ".join(cells) + " |")
            lines.append("")
    # Other win-model terms
    sub = coef[(coef["model"] == "win") & (coef["kind"] == "raw") & ~coef["term"].str.startswith("pips_")]
    conds = list(dict.fromkeys(coef["condition"]))
    terms = [t for t in FEATURES if t in set(sub["term"]) and not t.startswith("pips_")]
    lines.append("**Win model, other terms** (estimate [95% bootstrap CI])\n")
    lines.append("| term | " + " | ".join(conds) + " |")
    lines.append("|---|" + "---|" * len(conds))
    for t in terms:
        cells = []
        for cn in conds:
            row = sub[(sub["condition"] == cn) & (sub["term"] == t)]
            cells.append(
                "-" if row.empty else
                f"{_fmt(row.coef.iloc[0])} [{_fmt(row.boot_lo.iloc[0])}, {_fmt(row.boot_hi.iloc[0])}]"
            )
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("")
    if cons:
        lines.append("**Hypothesis contrasts** (A minus B; 95% CI from paired independent bootstraps)\n")
        lines.append("| A vs B | model | scale | resource | A | B | A-B [95% CI] | verdict |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for c in cons:
            lines.append(
                f"| {c['a']} vs {c['b']} | {c['model']} | {c['scale']} | {c['resource']} | "
                f"{_fmt(c['a_coef'])} | {_fmt(c['b_coef'])} | "
                f"{_fmt(c['diff'])} [{_fmt(c['boot_lo'])}, {_fmt(c['boot_hi'])}] | {c['verdict']} |"
            )
        lines.append("")
    lines.append("**Held-out win log loss** (5-fold, game-grouped; lower is better; uniform = ln 4 = 1.3863)\n")
    lines.append(
        "| condition | games | seat only | total pips + seat | resource pips + seat | full "
        "| resource - total (SE) | full - total (SE) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for f in fits:
        cv = f.cv
        pd_ = cv["paired_differences"]
        d1, d2 = pd_["resource_pips_seat_minus_total_pips_seat"], pd_["full_minus_total_pips_seat"]
        ml = cv["mean_logloss"]
        lines.append(
            f"| {f.cond.name} | {cv['games']} | {ml['seat_only']:.4f} | {ml['total_pips_seat']:.4f} | "
            f"{ml['resource_pips_seat']:.4f} | {ml['full']:.4f} | "
            f"{d1['mean']:+.4f} ({d1['se']:.4f}) | {d2['mean']:+.4f} ({d2['se']:.4f}) |"
        )
    lines.append("")
    return "\n".join(lines)


def run(paths: Sequence[Path], output: Path, n_boot: int = 400, folds: int = 5, seed: int = 20261017) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    fits = []
    for i, p in enumerate(paths):
        cond = load_condition(Path(p))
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
                "features": f.cond.features,
                "dropped_features": f.cond.dropped,
                "win_rate_by_setup_position": [
                    float(np.mean(f.cond.winner == s)) for s in range(f.cond.X.shape[1])
                ],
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


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rows", nargs="+", type=Path, help="row CSVs, one per condition")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=400)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261017)
    a = ap.parse_args(argv)
    run(a.rows, a.output, a.bootstrap, a.folds, a.seed)
    print(f"wrote {a.output}/coefficients.csv, summary.json, tables.md, priorities.png")


if __name__ == "__main__":
    main()
